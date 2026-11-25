"""
Read a dataset in the default standardised format (cnsp_datasets.standardise.default_sink) as a pandas DataFrame.

    from cnsp_datasets.reader import read_dataset, load_neural, load_feature

    df = read_dataset("/path/to/standardised/fuglsang2018")      # one row per trial file x stimulus
    att = df[(df.task == "competing_speakers") & (df.role == "attended") & df.envelope_path.notna()]
    for row in att.itertuples():
        raw = load_neural(row.neural_path)       # mne Raw; bads, channel types, positions, annotations restored
        env = load_feature(row.envelope_path)    # {"fs": ..., "data": float32 (n_channels, n_times)}

Only the small text files (tsv, json) are read; data are loaded on demand. Paths are absolute pathlib.Paths, and
features a trial lacks are NaN. `trials(df)` folds the stimuli into one row per trial file, `read_events` gives the
non-stimulus events (switch cues, BAD spans), `read_datasets` concatenates several datasets, and
`DefaultSource(root).iter_trials()` yields TrialRecords (for the validator and the alignment code).
"""
from __future__ import annotations

import json
import re
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

import mne
import numpy as np
import pandas as pd

from cnsp_datasets.standardise.default_sink import NA, to_snake
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

ENTITY = re.compile(r"^sub-(?P<sub>[0-9A-Za-z]+)_ses-(?P<ses>[0-9A-Za-z]+)_task-(?P<task>[0-9A-Za-z]+)"
                    r"(?:_acq-(?P<acq>[0-9A-Za-z]+))?_run-(?P<run>\d+)_(?P<datatype>eeg|ieeg|meg)$")
FROM_BIDS_TYPE = {"EEG": "eeg", "EOG": "eog", "VEOG": "eog", "HEOG": "eog", "ECG": "ecg", "EMG": "emg",
                  "MISC": "misc", "TRIG": "stim", "MEGMAG": "mag", "MEGGRADPLANAR": "grad", "MEGREFMAG": "ref_meg",
                  "SEEG": "seeg", "ECOG": "ecog", "DBS": "dbs", "RESP": "resp", "GSR": "gsr", "TEMP": "temperature",
                  "SYSCLOCK": "syst"}
TRIAL_COLUMNS = ["dataset", "subject", "session", "run", "task", "acq", "datatype", "condition", "ns_type",
                 "neural_path", "sfreq", "n_times", "duration_s", "bads"]
STIM_COLUMNS = ["stim_name", "stim_modality", "role", "stim_onset", "stim_duration", "audio_path"]


def _read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", na_values=[NA], keep_default_na=False)


def _neural_files(root: Path) -> List[Path]:
    files = []
    for datatype, ext in (("eeg", "vhdr"), ("ieeg", "vhdr"), ("meg", "fif")):
        files += root.glob(f"sub-*/ses-*/{datatype}/*_{datatype}.{ext}")
    return sorted(f for f in files if not any(p.startswith(".") for p in f.relative_to(root).parts))


def _stem(path: Path) -> str:
    return path.name.rsplit(".", 1)[0]


def _sidecar_base(path: Path) -> str:
    """'<entities>_eeg.vhdr' -> '<entities>' (the stem shared by _channels.tsv, _events.tsv)."""
    return _stem(path).rsplit("_", 1)[0]


def _scans(root: Path) -> Dict[Path, Dict[str, Any]]:
    out = {}
    for scans in sorted(root.glob("sub-*/ses-*/sub-*_ses-*_scans.tsv")):
        for row in _read_tsv(scans).to_dict("records"):
            out[(scans.parent / row.pop("filename")).resolve()] = row
    return out


def _flatten(provenance: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in provenance.items()}


def _subject_value(label: str):
    return int(label) if label.isdigit() else label


def read_dataset(root: str | Path, long: bool = True) -> pd.DataFrame:
    """
    The dataset at `root` as a DataFrame: one row per trial file x stimulus (long=True; a trial without stimuli has
    one row with NaN stimulus columns), or one row per trial file (long=False, same as trials(read_dataset(root))).

    Columns: dataset, subject, session, run (the trial), task (snake_case), acq (montage), datatype, condition,
    ns_type, the condition factors (scans.tsv), neural_path, sfreq, n_times, duration_s, bads, the provenance
    fields (alignment_method, trigger_type, drift_ppm, ...), and per stimulus stim_name, stim_modality, role
    (attended / ignored / NaN), stim_onset, stim_duration, audio_path and one <feature>_path per feature
    (envelope_path, textgrid_path, ...). df.attrs["dataset"] holds the dataset metadata (dataset.json).
    """
    root = Path(root).resolve()
    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    dataset = description.get("CnspDataset", root.name)
    scans = _scans(root)
    rows: List[Dict[str, Any]] = []
    factor_keys: set = set()
    for path in _neural_files(root):
        m = ENTITY.match(_stem(path))
        if not m:
            raise ValueError(f"{path}: file name does not follow the default format")
        base = path.parent / _sidecar_base(path)
        sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) if path.suffix == ".fif" else \
            json.loads((path.parent / f"{_stem(path)}.json").read_text(encoding="utf-8"))
        channels = _read_tsv(Path(f"{base}_channels.tsv"))
        scan = dict(scans.get(path.resolve(), {}))
        sfreq = float(sidecar["SamplingFrequency"])
        trial = {
            "dataset": dataset, "subject": _subject_value(m["sub"]), "session": int(m["ses"]), "run": int(m["run"]),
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
        trial.update(_flatten(sidecar.get("Provenance") or {}))
        events = _read_tsv(Path(f"{base}_events.tsv"))
        stims = events[events.trial_type == "stimulus"]
        if not long or stims.empty:
            if not long:
                trial["stimuli"] = [_stim_entry(root, s) for s in stims.to_dict("records")]
            rows.append(trial)
            continue
        for s in stims.to_dict("records"):
            rows.append({**trial, **_stim_entry(root, s)})
    df = pd.DataFrame(rows)
    if long:
        for c in STIM_COLUMNS:
            if c not in df:
                df[c] = np.nan
    else:
        df = _fold(df)
    df.attrs["dataset"] = description.get("CnspMetadata", {})
    df.attrs["factors"] = sorted(factor_keys)
    df.attrs["root"] = root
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


def _fold(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trial file from read_dataset(long=False) rows: attended_* columns + an ignored_stims list."""
    out = []
    for row in df.to_dict("records"):
        stims = row.pop("stimuli", [])
        attended = [s for s in stims if s["role"] == "attended"]
        first = attended[0] if attended else (stims[0] if len(stims) == 1 else None)
        prefix = "attended" if attended else "stim"
        if first is not None:
            row.update({f"{prefix}_{k[5:] if k.startswith('stim_') else k}": v for k, v in first.items()
                        if k != "role"})
        row["ignored_stims"] = [s["stim_name"] for s in stims if s["role"] == "ignored"]
        row["stimuli"] = stims
        out.append(row)
    return pd.DataFrame(out)


def trials(df: pd.DataFrame) -> pd.DataFrame:
    """Fold a long read_dataset table into one row per trial file (see read_dataset(long=False))."""
    root = df.attrs.get("root")
    if root is None:
        raise ValueError("trials() needs a DataFrame from read_dataset")
    return read_dataset(root, long=False)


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
        events = _read_tsv(Path(f"{path.parent / _sidecar_base(path)}_events.tsv"))
        events = events[events.trial_type != "stimulus"][["onset", "duration", "trial_type"]].copy()
        events["neural_path"] = path
        frames.append(events)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["onset", "duration", "trial_type", "neural_path"])


# ---------------------------------------------------------------------------------------------------------------
# loading data
# ---------------------------------------------------------------------------------------------------------------

def load_neural(path: str | Path, preload: bool = False) -> mne.io.BaseRaw:
    """
    The trial's recording as an mne Raw, in SI units. For BrainVision files the channel types, bad channels,
    electrode positions, annotations (from events.tsv) and provenance (raw.info["description"]) are restored from
    the sidecars; .fif files carry them already.
    """
    path = Path(path)
    if path.suffix == ".fif":
        return mne.io.read_raw_fif(path, preload=preload, verbose="ERROR")
    raw = mne.io.read_raw_brainvision(path, preload=preload, verbose="ERROR")
    base = path.parent / _sidecar_base(path)
    channels = _read_tsv(Path(f"{base}_channels.tsv")).set_index("name")
    types = {n: (row["cnsp_mne_type"] if isinstance(row.get("cnsp_mne_type"), str)
                 else FROM_BIDS_TYPE.get(row["type"], "misc")) for n, row in channels.iterrows()}
    raw.set_channel_types({n: t for n, t in types.items() if n in raw.ch_names}, on_unit_change="ignore",
                          verbose="ERROR")
    raw.info["bads"] = [n for n in channels.index[channels.status == "bad"] if n in raw.ch_names]
    _restore_positions(raw, path)
    events = _read_tsv(Path(f"{base}_events.tsv"))
    events = events[events.trial_type != "stimulus"]
    raw.set_annotations(mne.Annotations(events.onset.astype(float).values, events.duration.astype(float).values,
                                        events.trial_type.astype(str).values,
                                        orig_time=raw.annotations.orig_time))
    sidecar = json.loads((path.parent / f"{_stem(path)}.json").read_text(encoding="utf-8"))
    if sidecar.get("Provenance"):
        raw.info["description"] = json.dumps(sidecar["Provenance"])
    return raw


def _restore_positions(raw: mne.io.BaseRaw, path: Path) -> None:
    m = ENTITY.match(_stem(path))
    ses_dir = path.parent.parent
    stem = f"sub-{m['sub']}_ses-{m['ses']}" + (f"_acq-{m['acq']}" if m["acq"] else "")
    electrodes = ses_dir / f"{stem}_electrodes.tsv"
    if not electrodes.exists():
        return
    pos = _read_tsv(electrodes)
    ch_pos = {r["name"]: np.array([r["x"], r["y"], r["z"]], float) for r in pos.to_dict("records")
              if r["name"] in raw.ch_names}
    if ch_pos:
        raw.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head"), on_missing="ignore",
                        verbose="ERROR")


def load_feature(path: str | Path):
    """A stimulus file: wav or npz -> {"fs", "data": float32 (n_channels, n_times), ...}; text -> str."""
    path = Path(path)
    if path.suffix == ".wav":
        import soundfile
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
    """A source of TrialRecords for a standardised directory: DefaultSource for the default format (it has a
    dataset_description.json), else the legacy flat reader (FlatSourceV1, for outputs written before 2026-11-26)."""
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
