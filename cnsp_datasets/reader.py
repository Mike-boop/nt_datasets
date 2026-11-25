"""
Read a dataset in the default standardised format (cnsp_datasets.standardise.default_sink) as a pandas DataFrame.

    from cnsp_datasets.reader import read_dataset, load_neural, load_feature

    df = read_dataset("/path/to/standardised/fuglsang2018")      # one row per trial file x stimulus
    att = df[(df.task == "competing_speakers") & (df.role == "attended") & df.envelope_path.notna()]
    for row in att.itertuples():
        raw = load_neural(row.neural_path)       # mne Raw; bads, channel types, positions, annotations restored
        env = load_feature(row.envelope_path)    # {"fs": ..., "data": float32 (n_channels, n_times)}

Only the small text files (tsv, json) are read; data are loaded on demand. Paths are absolute pathlib.Paths, and
features a trial lacks are NaN. Condition factors (scans.tsv) are columns with string values. Provenance fields
are columns too; one whose name is taken (e.g. `run`) is prefixed `prov_`. `trials(df)` folds a (filtered) long
table into one row per trial file, `read_events` gives the non-stimulus events (switch cues, BAD spans),
`read_datasets` concatenates several datasets, and `DefaultSource(root).iter_trials()` yields TrialRecords (for
the validator and the alignment code).
"""
from __future__ import annotations

import json
import logging
import re
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

import mne
import numpy as np
import pandas as pd
import soundfile

from cnsp_datasets.standardise.default_sink import NA, RESERVED_FACTORS, to_snake
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

log = logging.getLogger(__name__)

ENTITY = re.compile(r"^sub-(?P<sub>[0-9A-Za-z]+)_ses-(?P<ses>[0-9A-Za-z]+)_task-(?P<task>[0-9A-Za-z]+)"
                    r"(?:_acq-(?P<acq>[0-9A-Za-z]+))?_run-(?P<run>\d+)(?:_split-(?P<split>\d+))?"
                    r"_(?P<datatype>eeg|ieeg|meg)$")
FROM_BIDS_TYPE = {"EEG": "eeg", "EOG": "eog", "VEOG": "eog", "HEOG": "eog", "ECG": "ecg", "EMG": "emg",
                  "MISC": "misc", "TRIG": "stim", "MEGMAG": "mag", "MEGGRADPLANAR": "grad", "MEGREFMAG": "ref_meg",
                  "SEEG": "seeg", "ECOG": "ecog", "DBS": "dbs", "RESP": "resp", "GSR": "gsr", "TEMP": "temperature",
                  "SYSCLOCK": "syst"}
STIM_COLUMNS = ["stim_name", "stim_modality", "role", "stim_onset", "stim_duration", "audio_path"]


def _read_tsv(path: Path, floats: Iterable[str] = ()) -> pd.DataFrame:
    """Every column as strings ('n/a' -> NaN), except `floats`."""
    df = pd.read_csv(path, sep="\t", na_values=[NA], keep_default_na=False, dtype=str)
    for c in floats:
        if c in df:
            df[c] = df[c].astype(float)
    return df


def _neural_files(root: Path) -> List[Path]:
    """Every trial's neural file (for split MEG files, the first part)."""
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


def read_dataset(root: str | Path, long: bool = True) -> pd.DataFrame:
    """
    The dataset at `root` as a DataFrame: one row per trial file x stimulus (long=True; a trial without stimuli has
    one row with NaN stimulus columns), or one row per trial file (long=False, same as trials(read_dataset(root))).

    Columns: dataset, subject, session, run (the trial), task (snake_case), acq (montage), datatype, condition,
    ns_type, the condition factors (scans.tsv), neural_path, sfreq, n_times, duration_s, bads, the provenance
    fields (alignment_method, trigger_type, drift_ppm, ...), and per stimulus stim_name, stim_modality, role
    (attended / ignored / NaN), stim_onset, stim_duration, audio_path and one <feature>_path per feature
    (envelope_path, textgrid_path, ...). df.attrs: "dataset" (dataset.json metadata), "factors", "root".
    """
    root = Path(root).resolve()
    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    dataset = description.get("CnspDataset", root.name)
    scans, subjects = _scans(root), _subjects(root)
    rows: List[Dict[str, Any]] = []
    factor_keys: set = set()
    for path in _neural_files(root):
        m = ENTITY.match(path.name.rsplit(".", 1)[0])
        base = _base(path)
        sidecar = json.loads(_sidecar_path(path).read_text(encoding="utf-8"))
        channels = _read_tsv(Path(f"{base}_channels.tsv"))
        scan = dict(scans.get(path.resolve(), {}))
        sfreq = float(sidecar["SamplingFrequency"])
        trial = {
            "dataset": dataset, "subject": subjects.get(m["sub"], m["sub"]), "session": int(m["ses"]),
            "run": int(m["run"]),
            "task": scan.pop("task", None) or sidecar.get("CnspTask") or to_snake(m["task"]),
            "acq": m["acq"], "datatype": m["datatype"],
            "condition": scan.pop("condition", sidecar.get("CnspCondition")),
            "ns_type": scan.pop("ns_type", sidecar.get("CnspMontage")),
            "neural_path": path, "sfreq": sfreq,
            "n_times": int(round(sidecar["RecordingDuration"] * sfreq)), "duration_s": sidecar["RecordingDuration"],
            "bads": channels.loc[channels.status == "bad", "name"].tolist(),
        }
        scan.pop("trial", None)
        factor_keys |= set(scan)
        trial.update(scan)  # condition factors
        for key, value in (sidecar.get("Provenance") or {}).items():
            name = f"prov_{key}" if key in trial or key in RESERVED_FACTORS else key
            trial[name] = json.dumps(value) if isinstance(value, (dict, list)) else value
        events = _read_tsv(Path(f"{base}_events.tsv"), floats=("onset", "duration"))
        stims = [_stim_entry(root, s) for s in events[events.stim_name.notna()].to_dict("records")]
        if not long:
            rows.append({**trial, "stimuli": stims})
        elif not stims:
            rows.append(trial)
        else:
            rows += [{**trial, **s} for s in stims]
    df = pd.DataFrame(rows)
    if long:
        for c in STIM_COLUMNS:
            if c not in df:
                df[c] = np.nan
    else:
        df = _fold_rows(df)
    df.attrs.update(dataset=description.get("CnspMetadata", {}), factors=sorted(factor_keys), root=root)
    return df


def _stim_entry(root: Path, s: Dict[str, Any]) -> Dict[str, Any]:
    entry = {"stim_name": s["stim_name"], "stim_modality": s["stim_modality"],
             "role": s["role"] if isinstance(s["role"], str) else np.nan,
             "stim_onset": s["onset"], "stim_duration": s["duration"],
             "audio_path": (root / "stimuli" / s["stim_file"]) if isinstance(s.get("stim_file"), str) else np.nan}
    for k, v in s.items():
        m = re.fullmatch(r"stim_feature_(.+)_file", k)
        if m:
            entry[f"{m.group(1)}_path"] = (root / v) if isinstance(v, str) else np.nan
    return entry


def _fold_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a `stimuli` list -> attended_* columns (or stim_* for a single unmarked stimulus), ignored_stims."""
    out = []
    for row in df.to_dict("records"):
        stims = row["stimuli"]
        attended = [s for s in stims if s["role"] == "attended"]
        first = attended[0] if attended else (stims[0] if len(stims) == 1 else None)
        prefix = "attended" if attended else "stim"
        if first is not None:
            row.update({f"{prefix}_{k[5:] if k.startswith('stim_') else k}": v for k, v in first.items()
                        if k != "role"})
        row["ignored_stims"] = [s["stim_name"] for s in stims if s["role"] == "ignored"]
        out.append(row)
    return pd.DataFrame(out)


def trials(df: pd.DataFrame) -> pd.DataFrame:
    """Fold a (possibly filtered) long read_dataset table into one row per trial file (stimuli as a list)."""
    stim_cols = [c for c in df.columns if c in STIM_COLUMNS or (c.endswith("_path") and c != "neural_path")]
    rows = []
    for _, group in df.groupby("neural_path", sort=True):
        row = group.iloc[0].drop(labels=stim_cols).to_dict()
        row["stimuli"] = [s for s in group[stim_cols].to_dict("records") if isinstance(s.get("stim_name"), str)]
        rows.append(row)
    out = _fold_rows(pd.DataFrame(rows))
    out.attrs.update(df.attrs)
    return out


def read_datasets(roots: Iterable[str | Path], long: bool = True) -> pd.DataFrame:
    """Several datasets in one DataFrame (the `dataset` column tells them apart)."""
    frames = [read_dataset(r, long=long) for r in roots]
    df = pd.concat(frames, ignore_index=True, sort=False)
    df.attrs["datasets"] = {f.attrs["root"]: f.attrs["dataset"] for f in frames}
    return df


def read_events(root: str | Path) -> pd.DataFrame:
    """Non-stimulus events of every trial (annotations: switch cues, BAD/EDGE spans, ...), with neural_path."""
    root = Path(root).resolve()
    frames = []
    for path in _neural_files(root):
        events = _read_tsv(Path(f"{_base(path)}_events.tsv"), floats=("onset", "duration"))
        events = events[events.stim_name.isna()][["onset", "duration", "trial_type"]].copy()
        events["neural_path"] = path
        frames.append(events)
    if not frames:
        return pd.DataFrame(columns=["onset", "duration", "trial_type", "neural_path"])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
# loading data
# ---------------------------------------------------------------------------------------------------------------

def load_neural(path: str | Path, preload: bool = False) -> mne.io.BaseRaw:
    """
    The trial's recording as an mne Raw, in SI units. For BrainVision files the channel types, bad channels,
    electrode positions, annotations (from events.tsv) and provenance (raw.info["description"]) are restored from
    the sidecars; .fif files carry them already (split files are joined by MNE).
    """
    path = Path(path)
    if path.suffix == ".fif":
        return mne.io.read_raw_fif(path, preload=preload, verbose="ERROR")
    raw = mne.io.read_raw_brainvision(path, preload=preload, verbose="ERROR")
    base = _base(path)
    channels = _read_tsv(Path(f"{base}_channels.tsv")).set_index("name")
    types = {n: (row["cnsp_mne_type"] if isinstance(row.get("cnsp_mne_type"), str)
                 else FROM_BIDS_TYPE.get(row["type"], "misc")) for n, row in channels.iterrows()}
    raw.set_channel_types({n: t for n, t in types.items() if n in raw.ch_names}, on_unit_change="ignore",
                          verbose="ERROR")
    raw.info["bads"] = [n for n in channels.index[channels.status == "bad"] if n in raw.ch_names]
    _restore_positions(raw, path)
    events = _read_tsv(Path(f"{base}_events.tsv"), floats=("onset", "duration"))
    events = events[events.stim_name.isna()]
    raw.set_annotations(mne.Annotations(events.onset.values + raw.first_time, events.duration.values,
                                        events.trial_type.astype(str).values, orig_time=raw.annotations.orig_time))
    sidecar = json.loads(_sidecar_path(path).read_text(encoding="utf-8"))
    if sidecar.get("Provenance"):
        raw.info["description"] = json.dumps(sidecar["Provenance"])
    return raw


def _restore_positions(raw: mne.io.BaseRaw, path: Path) -> None:
    m = ENTITY.match(path.name.rsplit(".", 1)[0])
    stem = f"sub-{m['sub']}_ses-{m['ses']}" + (f"_acq-{m['acq']}" if m["acq"] else "")
    electrodes = path.parent / f"{stem}_electrodes.tsv"
    if not electrodes.exists():
        return
    pos = _read_tsv(electrodes, floats=("x", "y", "z"))
    ch_pos = {r["name"]: np.array([r["x"], r["y"], r["z"]]) for r in pos.to_dict("records")
              if r["name"] in raw.ch_names and np.isfinite([r["x"], r["y"], r["z"]]).all()}
    if ch_pos:
        raw.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head"), on_missing="ignore",
                        verbose="ERROR")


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

def open_source(root: str | Path, assume_first_attended: bool = False):
    """
    A source of TrialRecords for a standardised directory: DefaultSource for the default format (it has a
    dataset_description.json), else the legacy flat reader (FlatSourceV1, for outputs written before 2026-11-26).
    """
    if (Path(root) / "dataset_description.json").exists():
        return DefaultSource(root)
    from cnsp_datasets.standardise.legacy_flat import FlatSourceV1
    return FlatSourceV1(root, assume_first_attended=assume_first_attended)


class DefaultSource:
    """TrialRecords of a dataset in the default format (is_attended from events.tsv roles)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def iter_trials(self) -> Iterator[TrialRecord]:
        df = read_dataset(self.root, long=False)
        for row in df.to_dict("records"):
            stimuli = []
            for s in row["stimuli"]:
                files = {"audio": s.get("audio_path")}
                files.update({k[:-5]: v for k, v in s.items() if k.endswith("_path") and k != "audio_path"})
                for feature, p in files.items():
                    if isinstance(p, Path):
                        stimuli.append(StimulusRecord(s["stim_modality"], s["stim_name"], partial(load_feature, p),
                                                      is_attended=s["role"] == "attended", feature_name=feature))
            factors = {k: row[k] for k in df.attrs["factors"] if not pd.isna(row.get(k))}
            yield TrialRecord(subject=row["subject"], session=row["session"], trial=row["run"],
                              condition=row["condition"], ns_type=row["ns_type"], stimulus=stimuli,
                              neural_data_fn=partial(load_neural, row["neural_path"]), task=row["task"],
                              factors=factors)
