"""
Read a dataset in the default standardised format (cnsp_datasets.standardise.default_sink).

`read_dataset(root)` returns one row per trial file, with MultiIndex columns grouped by what you filter on:

    trial       dataset subject session run task acq datatype ns_type neural_path sfreq duration_s bads stimuli
    condition   label, plus one column per condition factor (attend_side, snr_db, ...; strings)
    provenance  alignment_method, trigger_type, drift_ppm, ... (whatever the adaptor recorded)
    attended    name modality onset duration audio envelope textgrid ...   one group per stimulus slot:
    ignored     ...                                                         attended, ignored, ignored_2, ...,
    stimulus    ...                                                         stimulus (no role), stimulus_2, ...

Datasets differ in which factors, provenance fields, stimulus slots and features they have; absent ones are NaN
(or missing columns). Feature columns hold absolute paths. Examples:

    from cnsp_datasets.reader import read_dataset, with_stimulus, load_neural, load_feature
    df = read_dataset("/path/to/standardised/fuglsang2018")
    left = df[(df["trial", "task"] == "competing_speakers") & (df["condition", "attend_side"] == "left")]
    story = df[with_stimulus(df, "story_a")]            # attended, ignored or unmarked
    for _, row in left.iterrows():
        raw = load_neural(row["trial", "neural_path"])  # bads, channel types, positions, annotations restored
        env = load_feature(row["attended", "envelope"])  # {"fs": ..., "data": float32 (n_channels, n_times)}

`stimuli_long(df)` unfolds the stimulus slots into one row per trial x stimulus; `read_events` gives the
non-stimulus events (switch cues, BAD spans); `read_datasets` concatenates datasets; `DefaultSource(root)` yields
TrialRecords (validator, alignment code). Only the small text files are read; data are loaded on demand.

Continuous layout (standardise/continuous_sink.py; dataset_description.json CnspLayout "continuous"): one file per
recording as recorded, the trials as events.tsv rows. The table and DefaultSource are the same as for the default
layout (one row / record per trial), the trial sliced from the recording at read time (ALIGN); neural_path is the
recording file, ("trial", "onset_s") the trial's exact onset in it and ("trial", "start") the nearest sample.
`load_trial(row)` loads one trial in either layout; `load_neural(path)` the whole recording, trials as `trial/<n>`.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import warnings
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

import mne
import numpy as np
import pandas as pd
import soundfile

from cnsp_datasets.standardise.default_sink import NA, to_snake
from cnsp_datasets.standardise.clock import resample_on_audio_clock
from cnsp_datasets.standardise.continuous_sink import EVENT_COLUMNS, KEEP_ANNOTATIONS, LAYOUT as CONTINUOUS
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

log = logging.getLogger(__name__)

ENTITY = re.compile(r"^sub-(?P<sub>[0-9A-Za-z]+)_ses-(?P<ses>[0-9A-Za-z]+)_task-(?P<task>[0-9A-Za-z]+)"
                    r"(?:_acq-(?P<acq>[0-9A-Za-z]+))?_run-(?P<run>\d+)(?:_split-(?P<split>\d+))?"
                    r"_(?P<datatype>eeg|ieeg|meg)$")
FROM_BIDS_TYPE = {"EEG": "eeg", "EOG": "eog", "VEOG": "eog", "HEOG": "eog", "ECG": "ecg", "EMG": "emg",
                  "MISC": "misc", "TRIG": "stim", "MEGMAG": "mag", "MEGGRADPLANAR": "grad", "MEGREFMAG": "ref_meg",
                  "SEEG": "seeg", "ECOG": "ecog", "DBS": "dbs", "RESP": "resp", "GSR": "gsr", "TEMP": "temperature",
                  "SYSCLOCK": "syst"}
FIXED_GROUPS = ("trial", "condition", "provenance")
PRELOAD_BYTES = 2 ** 29  # recording data files up to this size are read whole on first use (one read per file)
# continuous layout, how a trial is sliced from its recording (the default layout's trials are stored aligned):
#   shift: at its exact onset (sub-sample shift by quintic spline, the package resampler; default). This is a
#          second interpolation, of the stored rate, after the adaptor's anti-alias resample of the recording
#   round: from the sample nearest to the onset (samples as stored; error up to half a sample)
#   drift: shift, and the recording's drift estimate applied over the trial (as the default layout stores it)
ALIGN = ("shift", "round", "drift")
STIM_FIELDS = ("name", "modality", "onset", "duration")


# ---------------------------------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------------------------------

def _read_tsv(path: Path, floats: Iterable[str] = ()) -> pd.DataFrame:
    """Every column as strings ('n/a' -> NaN), except `floats`."""
    df = pd.read_csv(path, sep="\t", na_values=[NA], keep_default_na=False, dtype=str)
    for c in floats:
        if c in df:
            df[c] = df[c].astype(float)
    return df


def _layout(root: Path) -> str:
    """'trial' (default layout) or 'continuous', from dataset_description.json."""
    path = root / "dataset_description.json"
    if not path.exists():
        return "trial"
    return json.loads(path.read_text(encoding="utf-8")).get("CnspLayout") or "trial"


def _neural_files(root: Path) -> List[Path]:
    """Every trial's (continuous layout: recording's) neural file (for split MEG files, the first part)."""
    files = []
    for datatype, ext in (("eeg", "vhdr"), ("ieeg", "vhdr"), ("meg", "fif")):
        files += root.glob(f"sub-*/ses-*/{datatype}/*_{datatype}.{ext}")
    keep = []
    for f in files:
        m = ENTITY.match(f.name.rsplit(".", 1)[0])
        hidden = any(p.startswith(".") for p in f.relative_to(root).parts)
        if m and not hidden and m["split"] in (None, "01"):
            keep.append(f)
    return sorted(keep)


def _base(path: Path) -> Path:
    """'<entities>[_split-01]_eeg.vhdr' -> '<dir>/<entities>' (the stem of _channels.tsv, _events.tsv, ...)."""
    stem = re.sub(r"_split-\d+", "", path.name.rsplit(".", 1)[0])
    return path.parent / stem.rsplit("_", 1)[0]


def _sidecar_path(path: Path) -> Path:
    m = ENTITY.match(path.name.rsplit(".", 1)[0])
    return Path(f"{_base(path)}_{m['datatype']}.json")


def _scans(root: Path) -> Dict[Path, Dict[str, Any]]:
    out = {}
    for scans in sorted(root.glob("sub-*/ses-*/sub-*_ses-*_scans.tsv")):
        for row in _read_tsv(scans).to_dict("records"):
            out[(scans.parent / row.pop("filename")).resolve()] = row
    return out


def _subjects(root: Path) -> Dict[str, Any]:
    """Subject label -> the TrialRecord subject (int or original str), from participants.tsv."""
    out = {}
    path = root / "participants.tsv"
    if path.exists():
        for row in _read_tsv(path).to_dict("records"):
            label = row["participant_id"][len("sub-"):]
            out[label] = int(row["original_label"]) if row.get("label_type") == "int" else row["original_label"]
    return out


def _stimuli(root: Path, events: pd.DataFrame) -> List[Dict[str, Any]]:
    """Stimulus rows of events.tsv -> {"role", "name", "modality", "onset", "duration", <feature>: path}."""
    out = []
    for s in events[events.stim_name.notna()].to_dict("records"):
        entry = {"role": s["role"] if isinstance(s["role"], str) else None, "name": s["stim_name"],
                 "modality": s["stim_modality"], "onset": s["onset"], "duration": s["duration"]}
        if isinstance(s.get("stim_file"), str):
            entry["audio"] = root / "stimuli" / s["stim_file"]
        for k, v in s.items():
            m = re.fullmatch(r"stim_feature_(.+)_file", k)
            if m and isinstance(v, str):
                entry[m.group(1)] = root / v
        out.append(entry)
    return out


def _factor_json(root: Path) -> Path:
    """The root json recording the factor types: scans.json, or events.json in the continuous layout."""
    return root / ("events.json" if _layout(root) == CONTINUOUS else "scans.json")


def _factor_types(root: Path) -> Dict[str, str]:
    path = _factor_json(root)
    if not path.exists():
        return {}
    return {k: v.get("CnspType", "str") for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def _typed(value: Any, t: str) -> Any:
    """A scans.tsv string as the factor's recorded type (NaN stays NaN)."""
    if not isinstance(value, str) or t == "str":
        return value
    if t == "bool":
        return {"True": True, "False": False}.get(value, value)
    number = float(value)
    return int(number) if t == "int" else number


def _trials(root: Path) -> tuple[List[Dict[str, Any]], dict]:
    """One dict per trial file: {"trial": {...}, "condition": {...}, "provenance": {...}, "stimuli": [...]}."""
    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    dataset = description.get("CnspDataset", root.name)
    scans, subjects, types = _scans(root), _subjects(root), _factor_types(root)
    if description.get("CnspLayout") == CONTINUOUS:
        return [t for path in _neural_files(root)
                for t in _recording_trials(root, path, dataset, scans, subjects, types)], description
    out = []
    for path in _neural_files(root):
        m = ENTITY.match(path.name.rsplit(".", 1)[0])
        base = _base(path)
        sidecar = json.loads(_sidecar_path(path).read_text(encoding="utf-8"))
        channels = _read_tsv(Path(f"{base}_channels.tsv"))
        scan = dict(scans.get(path.resolve(), {}))
        sfreq = float(sidecar["SamplingFrequency"])
        stimuli = _stimuli(root, _read_tsv(Path(f"{base}_events.tsv"), floats=("onset", "duration")))
        trial = {
            "dataset": dataset, "subject": subjects.get(m["sub"], m["sub"]), "session": int(m["ses"]),
            "run": int(m["run"]),
            "task": scan.pop("task", None) or sidecar.get("CnspTask") or to_snake(m["task"]),
            "acq": m["acq"], "datatype": m["datatype"],
            "ns_type": scan.pop("ns_type", sidecar.get("CnspMontage")),
            "neural_path": path, "sfreq": sfreq, "n_times": int(round(sidecar["RecordingDuration"] * sfreq)),
            "duration_s": sidecar["RecordingDuration"],
            "bads": channels.loc[channels.status == "bad", "name"].tolist(),
            "stimuli": tuple(s["name"] for s in stimuli),
        }
        label = scan.pop("condition", sidecar.get("CnspCondition"))
        scan.pop("trial", None)
        scan = {k: _typed(v, types.get(k, "str")) for k, v in scan.items()}
        provenance = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                      for k, v in (sidecar.get("Provenance") or {}).items()}
        out.append({"trial": trial, "condition": {"label": label, **scan}, "provenance": provenance,
                    "stimuli": stimuli})
    return out, description


def _n_samples(duration: float, sfreq: float) -> int:
    """Samples of a trial of `duration` s, counted as maddox_base.load_trial and the adaptors count them."""
    return int(np.ceil(round(duration * sfreq, 6)))


def _recording_trials(root: Path, path: Path, dataset: str, scans: dict, subjects: dict, types: dict
                      ) -> List[Dict[str, Any]]:
    """_trials for one recording file: one dict per trial row of its events.tsv (stimulus onsets relative to the
    trial, as in the default layout)."""
    m = ENTITY.match(path.name.rsplit(".", 1)[0])
    sidecar = json.loads(_sidecar_path(path).read_text(encoding="utf-8"))
    events = _read_tsv(Path(f"{_base(path)}_events.tsv"), floats=("onset", "duration"))
    scan = dict(scans.get(path.resolve(), {}))
    sfreq = float(sidecar["SamplingFrequency"])
    common = sidecar.get("Provenance") or {}
    factors = [c for c in events.columns if c not in EVENT_COLUMNS and not c.startswith("stim_feature_")]
    by_trial = {int(k): g for k, g in events[events.cnsp_kind == "stimulus"].groupby("cnsp_trial")}
    out = []
    for row in events[events.cnsp_kind == "trial"].to_dict("records"):
        run = int(row["cnsp_trial"])
        stim_rows = by_trial.get(run, events.iloc[:0]).copy()
        stim_rows["onset"] = stim_rows["onset"] - row["onset"]
        stimuli = _stimuli(root, stim_rows)
        n_times = _n_samples(row["duration"], sfreq)
        trial = {
            "dataset": dataset, "subject": subjects.get(m["sub"], m["sub"]), "session": int(m["ses"]), "run": run,
            "task": scan.get("task") or sidecar.get("CnspTask") or to_snake(m["task"]),
            "acq": m["acq"], "datatype": m["datatype"], "ns_type": scan.get("ns_type", sidecar.get("CnspMontage")),
            "neural_path": path, "recording_run": int(m["run"]), "onset_s": float(row["onset"]),
            "start": int(row["sample"]), "sfreq": sfreq, "n_times": n_times, "duration_s": n_times / sfreq,
            "bads": json.loads(row["cnsp_bads"]) if isinstance(row["cnsp_bads"], str) else [],
            "stimuli": tuple(s["name"] for s in stimuli),
        }
        own = json.loads(row["cnsp_provenance"]) if isinstance(row.get("cnsp_provenance"), str) else {}
        provenance = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in {**common, **own}.items()}
        condition = {k: _typed(row[k], types.get(k, "str")) for k in factors}
        out.append({"trial": trial, "condition": {"label": row["condition"], **condition}, "provenance": provenance,
                    "stimuli": stimuli})
    return out


def _slot_names(stimuli: List[Dict[str, Any]]) -> List[str]:
    """One slot per stimulus, named by its role (attended, ignored_2, mixture, ...; stimulus without one)."""
    counts: Dict[str, int] = {}
    names = []
    for s in stimuli:
        base = s["role"] or "stimulus"
        counts[base] = counts.get(base, 0) + 1
        names.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return names


SLOT_ORDER = ("attended", "attended_initially", "ignored", "ignored_initially", "background", "mixture", "stimulus")


def _slot_base(slot: str) -> tuple[str, int]:
    """'ignored_initially_2' -> ('ignored_initially', 2); 'attended' -> ('attended', 1)."""
    m = re.fullmatch(r"(.+?)(?:_(\d+))?", slot)
    return m.group(1), int(m.group(2) or 1)


def _slot_order(slot: str) -> tuple:
    base, n = _slot_base(slot)
    return (SLOT_ORDER.index(base) if base in SLOT_ORDER else len(SLOT_ORDER), base, n)


def _field_order(field: str) -> tuple:
    return (STIM_FIELDS.index(field) if field in STIM_FIELDS else len(STIM_FIELDS) + (field != "audio"), field)


# ---------------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------------

_DTYPES = {"int": "Int64", "float": "float64", "bool": "boolean", "str": "object"}


def _typed_conditions(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Condition factor columns converted to the types the sink recorded in scans.json."""
    path = _factor_json(root)
    if not path.exists():
        return df
    for name, meta in json.loads(path.read_text(encoding="utf-8")).items():
        col = ("condition", name)
        t = meta.get("CnspType", "str")
        if col in df.columns and t != "str" and "CnspType" in meta:
            values = df[col]
            if t == "bool":
                values = values.map(lambda v: {"True": True, "False": False}.get(v, v) if isinstance(v, str) else v)
            df[col] = pd.to_numeric(values) if t in ("int", "float") else values
            df[col] = df[col].astype(_DTYPES[t])
    return df


def read_dataset(root: str | Path) -> pd.DataFrame:
    """
    The dataset at `root`: one row per trial file, MultiIndex columns (group, field) as in the module docstring.
    df.attrs: "dataset" (the dataset.json metadata), "root".
    """
    root = Path(root).resolve()
    trials, description = _trials(root)
    rows = []
    for t in trials:
        row = {(g, k): v for g in FIXED_GROUPS for k, v in t[g].items()}
        for slot, s in zip(_slot_names(t["stimuli"]), t["stimuli"]):
            row.update({(slot, k): v for k, v in s.items() if k != "role"})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.columns = pd.MultiIndex.from_tuples(list(df.columns))
    df = _typed_conditions(_sorted_columns(df), root)
    df.attrs.update(dataset=description.get("CnspMetadata", {}), root=root,
                    layout=description.get("CnspLayout") or "trial")
    return df


def _sorted_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Fixed groups first, then the stimulus slots, each slot with the same fields (the union; NaN if absent)."""
    slots = sorted({c[0] for c in df.columns if c[0] not in FIXED_GROUPS}, key=_slot_order)
    fields = {c[1] for c in df.columns if c[0] in slots}
    missing = [(s, f) for s in slots for f in fields if (s, f) not in df.columns]
    if missing:
        df = pd.concat([df, pd.DataFrame(np.nan, index=df.index, columns=pd.MultiIndex.from_tuples(missing))],
                       axis=1)
    fixed = {g: [c for c in df.columns if c[0] == g] for g in FIXED_GROUPS}
    order = fixed["trial"] + [("condition", "label")] * (("condition", "label") in df.columns)
    order += sorted(c for c in fixed["condition"] if c != ("condition", "label")) + sorted(fixed["provenance"])
    for slot in slots:
        order += sorted((c for c in df.columns if c[0] == slot), key=lambda c: _field_order(c[1]))
    return df[order]


def stimulus_slots(df: pd.DataFrame) -> List[str]:
    """The stimulus groups of a read_dataset table (attended, ignored, ..., stimulus, ...)."""
    return sorted({c[0] for c in df.columns if c[0] not in FIXED_GROUPS}, key=_slot_order)


def with_stimulus(df: pd.DataFrame, name: str) -> pd.Series:
    """Mask of the trials that have stimulus `name` in any slot (attended, ignored or unmarked)."""
    return df["trial", "stimuli"].apply(lambda names: name in names)


def stimuli_long(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per trial x stimulus: the trial and condition columns (flat), slot, role, name, modality, onset,
    duration and one column per feature (paths). Handy to load every stimulus of a filtered selection.
    """
    keep = [c for c in df.columns if c[0] in ("trial", "condition")]
    rows = []
    for _, r in df.iterrows():
        base = {f"{g}_{k}" if g == "condition" else k: r[(g, k)] for g, k in keep}
        for slot in stimulus_slots(df):
            if (slot, "name") in df.columns and isinstance(r[(slot, "name")], str):
                fields = {k: r[(slot, k)] for g, k in df.columns if g == slot}
                role = _slot_base(slot)[0]
                rows.append({**base, "slot": slot, "role": None if role == "stimulus" else role, **fields})
    return pd.DataFrame(rows)


def read_datasets(roots: Iterable[str | Path]) -> pd.DataFrame:
    """Several datasets in one table (the ("trial", "dataset") column tells them apart; columns are united)."""
    frames = [read_dataset(r) for r in roots]
    df = pd.concat(frames, ignore_index=True, sort=False)
    df = _sorted_columns(df)
    df.attrs["datasets"] = {f.attrs["root"]: f.attrs["dataset"] for f in frames}
    return df


def read_events(root: str | Path) -> pd.DataFrame:
    """Non-stimulus events of every trial (annotations: switch cues, BAD/EDGE spans, ...), with neural_path."""
    root = Path(root).resolve()
    frames = []
    continuous = _layout(root) == CONTINUOUS
    for path in _neural_files(root):
        events = _read_tsv(Path(f"{_base(path)}_events.tsv"), floats=("onset", "duration"))
        if continuous:  # the recording's annotations (onsets from its first sample)
            events = events[events.cnsp_kind == "annotation"][["onset", "duration", "trial_type"]].copy()
        else:
            events = events[events.stim_name.isna()][["onset", "duration", "trial_type"]].copy()
        events["neural_path"] = path
        frames.append(events)
    if not frames:
        return pd.DataFrame(columns=["onset", "duration", "trial_type", "neural_path"])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
# loading data
# ---------------------------------------------------------------------------------------------------------------

def load_trial(row, align: str = "shift") -> mne.io.BaseRaw:
    """One trial of a read_dataset row, in either layout (continuous layout: sliced as `align` says, see ALIGN)."""
    onset = row.get(("trial", "onset_s"))
    if onset is None or pd.isna(onset):
        return load_neural(row["trial", "neural_path"])
    return load_neural(row["trial", "neural_path"], trial=int(row["trial", "run"]), align=align)


def load_neural(path: str | Path, preload: bool = False, trial: int | None = None,
                align: str = "shift") -> mne.io.BaseRaw:
    """
    The trial's recording as an mne Raw, in SI units. For BrainVision files the channel types, bad channels,
    electrode positions, annotations (from events.tsv) and provenance (raw.info["description"]) are restored from
    the sidecars; .fif files carry them already (split files are joined by MNE).

    Continuous layout: without `trial`, the whole recording (bads of the recording and of any trial, the shared
    provenance, annotations including `trial/<n>` spanning each trial). With `trial` (its number, the run of the
    default layout), that trial sliced out as `align` says (ALIGN), with its own bads and provenance and the
    recording's BAD/EDGE annotations that overlap it: a preloaded RawArray, sample 0 = the trial's onset.
    """
    path = Path(path)
    if trial is not None:
        if align not in ALIGN:
            raise ValueError(f"align={align!r}: expected one of {ALIGN}")
        return _recording_file(path.resolve()).trial(int(trial), align)
    if path.suffix == ".fif":
        return mne.io.read_raw_fif(path, preload=preload, verbose="ERROR")
    raw = _read_brainvision(path, preload)
    events = _read_tsv(Path(f"{_base(path)}_events.tsv"), floats=("onset", "duration"))
    if "cnsp_kind" in events:  # continuous layout
        events = events[events.cnsp_kind.isin(["annotation", "trial"])].copy()
        is_trial = events.cnsp_kind == "trial"
        events.loc[is_trial, "trial_type"] = "trial/" + events.loc[is_trial, "cnsp_trial"].astype(str)
    else:
        events = events[events.stim_name.isna()]
    raw.set_annotations(mne.Annotations(events.onset.values + raw.first_time, events.duration.values,
                                        events.trial_type.astype(str).values, orig_time=raw.annotations.orig_time))
    return raw


def _read_brainvision(path: Path, preload: bool = False) -> mne.io.BaseRaw:
    """A BrainVision file with channel types, bads, positions and provenance restored (no annotations)."""
    with warnings.catch_warnings():  # channels without coordinates are typed misc; their types are restored below
        warnings.filterwarnings("ignore", message="No coordinate information found")
        raw = mne.io.read_raw_brainvision(path, preload=preload, verbose="ERROR")
    channels = _read_tsv(Path(f"{_base(path)}_channels.tsv")).set_index("name")
    types = {n: (row["cnsp_mne_type"] if isinstance(row.get("cnsp_mne_type"), str)
                 else FROM_BIDS_TYPE.get(row["type"], "misc")) for n, row in channels.iterrows()}
    raw.set_channel_types({n: t for n, t in types.items() if n in raw.ch_names}, on_unit_change="ignore",
                          verbose="ERROR")
    raw.info["bads"] = [n for n in channels.index[channels.status == "bad"] if n in raw.ch_names]
    _restore_positions(raw, path)
    sidecar = json.loads(_sidecar_path(path).read_text(encoding="utf-8"))
    if sidecar.get("Provenance"):
        raw.info["description"] = json.dumps(sidecar["Provenance"])
    return raw


class _RecordingFile:
    """
    A continuous-layout file opened once: header, sidecars, trial rows and BAD/EDGE annotations, and its data (read
    whole on first use if the data file is at most PRELOAD_BYTES, else per trial).
    """

    def __init__(self, path: Path):
        self.path = path
        self.raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR") if path.suffix == ".fif" else \
            _read_brainvision(path)
        self.common = json.loads(self.raw.info["description"]) if self.raw.info["description"] else {}
        sidecar = json.loads(_sidecar_path(path).read_text(encoding="utf-8"))
        self.drift = float(sidecar.get("CnspDriftPpm") or 0.0) * 1e-6
        events = _read_tsv(Path(f"{_base(path)}_events.tsv"), floats=("onset", "duration"))
        self.trials = {int(r["cnsp_trial"]): r for r in events[events.cnsp_kind == "trial"].to_dict("records")}
        ann = events[events.cnsp_kind == "annotation"]
        self.marks = ann[ann.trial_type.str.match(KEEP_ANNOTATIONS)]
        data = path.with_suffix(".eeg") if path.suffix == ".vhdr" else path
        self.preload = data.exists() and data.stat().st_size <= PRELOAD_BYTES
        self._lock = threading.Lock()  # the validator reads trials from threads; MNE readers are not thread-safe

    def _data(self, start: int, stop: int) -> np.ndarray:
        with self._lock:
            if not self.preload:
                return self.raw.get_data(start=start, stop=stop)
            if not self.raw.preload:
                self.raw.load_data(verbose="ERROR")
        return self.raw._data[:, start:stop]

    def trial(self, run: int, align: str) -> mne.io.RawArray:
        """Trial `run` (its number) sliced as `align` says (ALIGN)."""
        if run not in self.trials:
            raise KeyError(f"{self.path.name} has no trial {run}")
        row = self.trials[run]
        sfreq = self.raw.info["sfreq"]
        onset = float(row["sample"]) if align == "round" else row["onset"] * sfreq
        n_out = _n_samples(row["duration"], sfreq)
        data = resample_on_audio_clock(self._data, self.raw.n_times, sfreq, onset, n_out,
                                       self.drift if align == "drift" else 0.0, strict=True,
                                       label=f"{self.path.name} trial {run}")
        info = self.raw.info.copy()
        info["bads"] = json.loads(row["cnsp_bads"]) if isinstance(row["cnsp_bads"], str) else []
        own = json.loads(row["cnsp_provenance"]) if isinstance(row.get("cnsp_provenance"), str) else {}
        provenance = {**self.common, **own, "cnsp_align": align}
        with info._unlock():
            info["description"] = json.dumps(provenance)
        raw = mne.io.RawArray(data, info, verbose="ERROR")  # resample_on_audio_clock returns a new array
        start, stop = onset / sfreq, onset / sfreq + n_out / sfreq
        marks = self.marks[(self.marks.onset < stop) & (self.marks.onset + self.marks.duration >= start)]
        if len(marks):
            rel = np.clip(marks.onset.values - start, 0, None)
            end = np.minimum(marks.onset.values + marks.duration.values - start, n_out / sfreq)
            raw.set_annotations(mne.Annotations(rel, end - rel, marks.trial_type.astype(str).values),
                                verbose="ERROR")
        return raw


_RECORDING_LOCK = threading.Lock()


def _recording_file(path: Path) -> _RecordingFile:
    """The cached _RecordingFile of path (built once even when several threads ask at the same time)."""
    with _RECORDING_LOCK:
        return _cached_recording_file(path, path.stat().st_mtime_ns)  # a rewritten file is opened afresh


@lru_cache(maxsize=4)
def _cached_recording_file(path: Path, mtime_ns: int) -> _RecordingFile:
    return _RecordingFile(path)


def _electrodes_stem(path: Path) -> Path:
    """'<dir>/sub-<s>_ses-<s>[_acq-<a>]': the stem of a recording's electrodes.tsv and coordsystem.json."""
    m = ENTITY.match(path.name.rsplit(".", 1)[0])
    return path.parent / (f"sub-{m['sub']}_ses-{m['ses']}" + (f"_acq-{m['acq']}" if m["acq"] else ""))


def read_channels(path: str | Path) -> pd.DataFrame:
    """
    A recording's channels from its sidecars, without reading the data: channels.tsv (name, type, status, ...)
    with the MNE channel type `mne_type` (as load_neural sets it) and the positions x, y, z from electrodes.tsv
    (MNE head coordinates; NaN where absent).
    """
    path = Path(path)
    channels = _read_tsv(Path(f"{_base(path)}_channels.tsv"))
    mne_type = channels["cnsp_mne_type"] if "cnsp_mne_type" in channels else pd.Series(np.nan, channels.index)
    channels["mne_type"] = [t if isinstance(t, str) else FROM_BIDS_TYPE.get(b, "misc")
                            for t, b in zip(mne_type, channels["type"])]
    electrodes = Path(f"{_electrodes_stem(path)}_electrodes.tsv")
    pos = _read_tsv(electrodes, floats=("x", "y", "z")) if electrodes.exists() else pd.DataFrame(
        columns=["name", "x", "y", "z"])
    return channels.merge(pos[["name", "x", "y", "z"]], on="name", how="left")


def _restore_positions(raw: mne.io.BaseRaw, path: Path) -> None:
    """Positions from electrodes.tsv (the `reference` row as the EEG reference position), fiducials from
    coordsystem.json, in MNE head coordinates."""
    stem = _electrodes_stem(path)
    electrodes = Path(f"{stem}_electrodes.tsv")
    if not electrodes.exists():
        return
    pos = _read_tsv(electrodes, floats=("x", "y", "z"))
    ch_pos = {}
    for r in pos.to_dict("records"):
        xyz = np.array([r["x"], r["y"], r["z"]], float)
        if not np.isfinite(xyz).all():
            continue
        if r.get("cnsp_role") == "reference" and r["name"] not in raw.ch_names:
            ch_pos["REF"] = xyz  # MNE: the reference position (loc[3:6] of every EEG channel)
        elif r["name"] in raw.ch_names:
            ch_pos[r["name"]] = xyz
    if not ch_pos:
        return
    coordsystem = Path(f"{stem}_coordsystem.json")
    landmarks = {}
    if coordsystem.exists():
        landmarks = json.loads(coordsystem.read_text(encoding="utf-8")).get("AnatomicalLandmarkCoordinates") or {}
    fiducials = {k: np.asarray(landmarks[b], float) for k, b in (("nasion", "NAS"), ("lpa", "LPA"), ("rpa", "RPA"))
                 if b in landmarks}
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head", **fiducials),
                    on_missing="ignore", verbose="ERROR")


def load_feature(path: str | Path):
    """A stimulus file: wav or npz -> {"fs", "data": float32 (n_channels, n_times), ...}; text -> str."""
    path = Path(path)
    if path.suffix == ".wav":
        data, fs = soundfile.read(path, dtype="float32", always_2d=True)
        return {"fs": int(fs), "data": np.ascontiguousarray(data.T)}
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as npz:
            out = {k: npz[k] for k in npz.files}
        fs = float(out["fs"])
        out["fs"] = int(fs) if fs.is_integer() else fs
        return out
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------
# TrialRecords
# ---------------------------------------------------------------------------------------------------------------

def open_source(root: str | Path, assume_first_attended: bool = False, align: str = "shift"):
    """
    A source of TrialRecords for a standardised directory: DefaultSource for the default format (it has a
    dataset_description.json; align: how continuous-layout trials are sliced, ALIGN), else the legacy flat reader
    (FlatSourceV1, for outputs written before 2026-11-26).
    """
    if (Path(root) / "dataset_description.json").exists():
        return DefaultSource(root, align=align)
    from cnsp_datasets.standardise.legacy_flat import FlatSourceV1
    return FlatSourceV1(root, assume_first_attended=assume_first_attended)


class DefaultSource:
    """
    TrialRecords of a dataset in the default format (is_attended from events.tsv roles). align: how trials of the
    continuous layout are sliced (ALIGN).
    """

    def __init__(self, root: str | Path, align: str = "shift"):
        if align not in ALIGN:
            raise ValueError(f"align={align!r}: expected one of {ALIGN}")
        self.root = Path(root).resolve()
        self.align = align

    def iter_trials(self) -> Iterator[TrialRecord]:
        trials, _ = _trials(self.root)
        for t in trials:
            stimuli = [StimulusRecord(s["modality"], s["name"], partial(load_feature, p), role=s["role"],
                                      feature_name=feature)
                       for s in t["stimuli"] for feature, p in s.items() if isinstance(p, Path)]
            info = t["trial"]
            factors = {k: v for k, v in t["condition"].items() if k != "label" and not pd.isna(v)}
            loader = partial(load_neural, info["neural_path"], trial=info["run"], align=self.align) \
                if "onset_s" in info else partial(load_neural, info["neural_path"])
            yield TrialRecord(subject=info["subject"], session=info["session"], trial=info["run"],
                              condition=t["condition"]["label"], ns_type=info["ns_type"], stimulus=stimuli,
                              neural_data_fn=loader, task=info["task"], factors=factors)
