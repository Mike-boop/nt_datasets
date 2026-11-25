"""
The default standardised format: BIDS-shaped, one file per trial (the trial is the BIDS `run`).

    <root>/
      dataset_description.json        BIDS fields + GeneratedBy (cnsp_datasets, adaptor options) + the dataset.json
      participants.tsv                participant_id, original_label
      stimuli.tsv                     every stimulus/feature file: modality, name, feature, file, fs, n_samples, sha1
      stimuli/<modality>/<name>.wav   stimulus audio (32-bit float wav; .npz if the rate is not an integer)
      derivatives/<modality>/<feature>/<name>.npz | .TextGrid | .txt   other features (envelopes, TextGrids, ...)
      sub-<sub>/ses-<ses>/
        sub-<sub>_ses-<ses>_scans.tsv                              filename, trial, condition, task, factor columns
        sub-<sub>_ses-<ses>[_acq-<acq>]_electrodes.tsv, ..._coordsystem.json   EEG positions (if any)
        <datatype>/sub-<sub>_ses-<ses>_task-<task>[_acq-<acq>]_run-<trial>_<datatype>.vhdr|.fif
                   ..._<datatype>.json     SamplingFrequency, TaskName, ..., Provenance (the trial's provenance)
                   ..._channels.tsv        name, type, units, status (good/bad)
                   ..._events.tsv          one row per stimulus (onset 0 = trial start) + the recording's annotations

EEG and iEEG are BrainVision (float32, via pybv); MEG (with any simultaneous EEG channels, as in BIDS) is .fif.
The datatype and the `acq` (montage) come from TrialRecord.ns_type: "eeg", "meg", "ieeg", or "<montage>-eeg"
(e.g. "ear-eeg" -> eeg, acq-ear; "around-ear-eeg" -> eeg, acq-aroundEar). `task` is the paradigm (TASKS),
written in camelCase because BIDS labels are alphanumeric. Condition factors (TrialRecord.factors) are columns of
scans.tsv. Read it back with cnsp_datasets.reader.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import mne
import numpy as np
import pandas as pd

from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

log = logging.getLogger(__name__)

BIDS_VERSION = "1.9.0"
TASKS = {
    "speech_in_quiet", "speech_in_noise", "foreign_speech", "vocoded_speech", "competing_speakers",
    "aad_neurofeedback", "attention_switch", "audiovisual_speech", "audiotactile_speech", "music_listening",
}
DATATYPES = {"eeg": "vhdr", "ieeg": "vhdr", "meg": "fif"}
# MNE channel type -> BIDS channel type and unit
BIDS_TYPES = {"eeg": "EEG", "eog": "EOG", "ecg": "ECG", "emg": "EMG", "misc": "MISC", "stim": "TRIG",
              "mag": "MEGMAG", "grad": "MEGGRADPLANAR", "ref_meg": "MEGREFMAG", "seeg": "SEEG", "ecog": "ECOG",
              "dbs": "DBS", "resp": "RESP", "gsr": "GSR", "temperature": "TEMP", "bio": "MISC", "syst": "SYSCLOCK"}
UNITS = {"eeg": "V", "eog": "V", "ecg": "V", "emg": "V", "seeg": "V", "ecog": "V", "dbs": "V",
         "mag": "T", "ref_meg": "T", "grad": "T/m"}
NA = "n/a"


# ---------------------------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------------------------

def to_camel(label: str) -> str:
    """'speech_in_noise' -> 'speechInNoise'; 'around-ear' -> 'aroundEar' (BIDS labels are alphanumeric)."""
    parts = [p for p in re.split(r"[^0-9A-Za-z]+", label) if p]
    if not parts:
        raise ValueError(f"empty label {label!r}")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def to_snake(label: str) -> str:
    """'speechInNoise' -> 'speech_in_noise' (inverse of to_camel for snake_case labels)."""
    return re.sub(r"(?<=[a-z0-9])([A-Z])", lambda m: "_" + m.group(1).lower(), label)


def subject_label(subject) -> str:
    """BIDS subject label: an int zero-padded to 3 digits, or an alphanumeric original label."""
    if isinstance(subject, (int, np.integer)):
        return f"{int(subject):03d}"
    label = re.sub(r"[^0-9A-Za-z]", "", str(subject))
    if not label:
        raise ValueError(f"subject {subject!r} has no alphanumeric characters")
    return label


def datatype_and_acq(ns_type: str) -> tuple[str, Optional[str]]:
    """'eeg' -> ('eeg', None); 'ear-eeg' -> ('eeg', 'ear'); 'around-ear-eeg' -> ('eeg', 'aroundEar')."""
    if ns_type in DATATYPES:
        return ns_type, None
    for datatype in DATATYPES:
        if ns_type.endswith("-" + datatype):
            return datatype, to_camel(ns_type[: -len(datatype) - 1])
    raise ValueError(f"ns_type {ns_type!r}: expected one of {sorted(DATATYPES)} or '<montage>-<datatype>'")


def check_task(task: Optional[str]) -> str:
    if not task:
        raise ValueError("the trial has no task: set TrialRecord.task, or a default 'task' in the dataset.json")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", task):
        raise ValueError(f"task {task!r} is not a snake_case label")
    if task not in TASKS:
        log.warning("task %r is not one of the known tasks %s", task, sorted(TASKS))
    return task


def _filename_safe(name: str) -> str:
    """A stimulus name usable as a file name (path separators replaced)."""
    return name.replace(os.sep, "_").replace("/", "_")


# ---------------------------------------------------------------------------------------------------------------
# small file helpers
# ---------------------------------------------------------------------------------------------------------------

def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _write_tsv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False, na_rep=NA)


def _read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", na_values=[NA], keep_default_na=False, dtype=str)


def _upsert_tsv(path: Path, row: Dict[str, Any], key: str) -> None:
    """Add `row` to the tsv at path, replacing a row with the same `key` value (new columns are added)."""
    new = pd.DataFrame([{k: (NA if v is None else v) for k, v in row.items()}]).astype(str)
    if path.exists():
        old = _read_tsv(path)
        old = old[old[key] != str(row[key])]
        new = pd.concat([old, new], ignore_index=True, sort=False)
    _write_tsv(path, new.sort_values(key, kind="stable"))


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_commit() -> Optional[str]:
    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _provenance(raw: mne.io.BaseRaw) -> Dict[str, Any]:
    text = raw.info.get("description") or ""
    if not text:
        return {}
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {"notes": text}
    except ValueError:
        return {"notes": text}


# ---------------------------------------------------------------------------------------------------------------
# the sink
# ---------------------------------------------------------------------------------------------------------------

class DefaultSink:
    """
    Write TrialRecords in the default format (module docstring). A trial whose neural file exists is skipped
    unless overwrite (resumable runs); each stimulus file is written once, the first time a trial uses it.
    Failures are logged with their traceback and counted (format_dataset raises at the end if any failed).
    """

    def __init__(self, save_directory: str | os.PathLike, dataset_name: Optional[str] = None,
                 default_task: Optional[str] = None, adaptor_options: Optional[dict] = None,
                 metadata: Optional[dict] = None, overwrite: bool = False):
        self.root = Path(save_directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dataset_name = dataset_name or self.root.name
        self.default_task = default_task
        self.overwrite = overwrite
        self.n_saved = 0
        self.n_skipped = 0
        self.failed: List[str] = []
        self._stimuli: Dict[tuple, Dict[str, Any]] = {}
        if (self.root / "stimuli.tsv").exists():
            for row in _read_tsv(self.root / "stimuli.tsv").to_dict("records"):
                self._stimuli[(row["modality"], row["name"], row["feature"])] = row
        self._write_description(adaptor_options or {}, metadata or {})

    # -- public ---------------------------------------------------------------------------------------------------

    def save_record(self, record: TrialRecord) -> bool:
        try:
            saved = self._save(record)
        except Exception:
            log.exception("could not save %r", record)
            self.failed.append(repr(record))
            return False
        if saved:
            self.n_saved += 1
        else:
            self.n_skipped += 1
        return True

    def finalize(self) -> None:
        log.info("%s: %d trials written, %d already present", self.root, self.n_saved, self.n_skipped)

    # -- dataset level ---------------------------------------------------------------------------------------------

    def _write_description(self, adaptor_options: dict, metadata: dict) -> None:
        _write_json(self.root / "dataset_description.json", {
            "Name": metadata.get("title") or self.dataset_name,
            "BIDSVersion": BIDS_VERSION,
            "DatasetType": "raw",
            "GeneratedBy": [{"Name": "cnsp_datasets", "CodeURL": "https://github.com/Mike-boop/cnsp_datasets",
                             "Commit": _git_commit(),
                             "Description": f"adaptor {self.dataset_name}, options {adaptor_options}"}],
            "CnspDataset": self.dataset_name,
            "CnspAdaptorOptions": adaptor_options,
            "CnspMetadata": metadata,
        })
        _write_json(self.root / "derivatives" / "dataset_description.json", {
            "Name": f"{self.dataset_name} stimulus features", "BIDSVersion": BIDS_VERSION,
            "DatasetType": "derivative",
            "GeneratedBy": [{"Name": "cnsp_datasets", "Description": "stimulus features (envelopes, TextGrids, ...)"
                             " as shipped or derived by the dataset's adaptor"}],
        })

    # -- one trial -------------------------------------------------------------------------------------------------

    def _save(self, record: TrialRecord) -> bool:
        sub = subject_label(record.subject)
        ses = f"{int(record.session):03d}"
        run = f"{int(record.trial):03d}"
        task = check_task(record.task or self.default_task)
        datatype, acq = datatype_and_acq(record.ns_type)
        stem = f"sub-{sub}_ses-{ses}_task-{to_camel(task)}" + (f"_acq-{acq}" if acq else "") + f"_run-{run}"
        ses_dir = self.root / f"sub-{sub}" / f"ses-{ses}"
        out_dir = ses_dir / datatype
        neural = out_dir / f"{stem}_{datatype}.{DATATYPES[datatype]}"
        if neural.exists() and not self.overwrite:
            return False

        raw = record.neural_data
        stimuli = self._save_stimuli(record)
        out_dir.mkdir(parents=True, exist_ok=True)

        _write_json(out_dir / f"{stem}_{datatype}.json", self._sidecar(raw, record, task, datatype))
        _write_tsv(out_dir / f"{stem}_channels.tsv", self._channels(raw))
        _write_tsv(out_dir / f"{stem}_events.tsv", self._events(raw, stimuli))
        if datatype in ("eeg", "ieeg"):
            self._electrodes(raw, ses_dir, sub, ses, acq, datatype)
        _upsert_tsv(ses_dir / f"sub-{sub}_ses-{ses}_scans.tsv",
                    {"filename": f"{datatype}/{neural.name}", "trial": int(record.trial),
                     "condition": record.condition, "task": task, "ns_type": record.ns_type, **record.factors},
                    key="filename")
        _upsert_tsv(self.root / "participants.tsv",
                    {"participant_id": f"sub-{sub}", "original_label": str(record.subject)}, key="participant_id")
        self._write_neural(raw, neural, datatype)  # last: its existence marks the trial as done
        return True

    def _write_neural(self, raw: mne.io.BaseRaw, path: Path, datatype: str) -> None:
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".tmp-") as tmp:
            tmp_path = Path(tmp) / path.name
            if datatype == "meg":
                raw.save(tmp_path, overwrite=True, verbose="ERROR")
                outputs = [tmp_path]
            else:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*non-voltage units.*")
                    mne.export.export_raw(tmp_path, raw, fmt="brainvision", overwrite=True, verbose="ERROR")
                outputs = [tmp_path.with_suffix(s) for s in (".eeg", ".vmrk", ".vhdr")]  # header last
            for out in outputs:
                os.replace(out, path.parent / out.name)

    def _sidecar(self, raw, record: TrialRecord, task: str, datatype: str) -> Dict[str, Any]:
        provenance = _provenance(raw)
        line = raw.info.get("line_freq")
        sidecar = {
            "TaskName": to_camel(task),
            "CnspTask": task,
            "SamplingFrequency": float(raw.info["sfreq"]),
            "RecordingDuration": raw.n_times / raw.info["sfreq"],
            "PowerLineFrequency": float(line) if line else NA,
            "SoftwareFilters": NA,
            "HardwareFilters": {"HighpassFilter": {"CutoffFrequency": raw.info["highpass"]},
                                "LowpassFilter": {"CutoffFrequency": raw.info["lowpass"]}},
            "CnspCondition": record.condition,
            "CnspMontage": record.ns_type,
            "Provenance": provenance,
        }
        if datatype in ("eeg", "ieeg"):
            sidecar[f"{'EEG' if datatype == 'eeg' else 'iEEG'}Reference"] = provenance.get("reference", NA)
        if datatype == "meg":
            sidecar.update(DewarPosition=NA, DigitizedLandmarks=bool(raw.info.get("dig")),
                           DigitizedHeadPoints=bool(raw.info.get("dig")))
        return sidecar

    @staticmethod
    def _channels(raw) -> pd.DataFrame:
        types = raw.get_channel_types()
        return pd.DataFrame({
            "name": raw.ch_names,
            "type": [("VEOG" if n == "VEOG" else "HEOG" if n == "HEOG" else BIDS_TYPES.get(t, t.upper()))
                     for n, t in zip(raw.ch_names, types)],
            "units": [UNITS.get(t, NA) for t in types],
            "status": ["bad" if n in raw.info["bads"] else "good" for n in raw.ch_names],
            "cnsp_mne_type": types,  # exact MNE type, for the reader
        })

    @staticmethod
    def _events(raw, stimuli: List[Dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for s in stimuli:
            row = {"onset": 0.0, "duration": s["duration"], "trial_type": "stimulus", "stim_name": s["name"],
                   "stim_modality": s["modality"], "role": s["role"], "stim_file": s.get("stim_file", NA)}
            row.update({f"stim_feature_{f}_file": p for f, p in s["features"].items()})
            rows.append(row)
        ann = raw.annotations
        offset = raw.first_time if ann.orig_time is not None else 0.0
        for onset, duration, description in zip(ann.onset, ann.duration, ann.description):
            rows.append({"onset": round(float(onset - offset), 6), "duration": round(float(duration), 6),
                         "trial_type": str(description)})
        cols = ["onset", "duration", "trial_type", "stim_name", "stim_modality", "role", "stim_file"]
        df = pd.DataFrame(rows)
        for c in cols:
            if c not in df:
                df[c] = NA
        feature_cols = sorted(c for c in df.columns if c.startswith("stim_feature_"))
        return df[cols + feature_cols].fillna(NA)

    @staticmethod
    def _electrodes(raw, ses_dir: Path, sub: str, ses: str, acq: Optional[str], datatype: str) -> None:
        stem = f"sub-{sub}_ses-{ses}" + (f"_acq-{acq}" if acq else "")
        path = ses_dir / f"{stem}_electrodes.tsv"
        picks = mne.pick_types(raw.info, eeg=True, seeg=True, ecog=True, dbs=True, exclude=[])
        pos = [raw.info["chs"][i]["loc"][:3] for i in picks]
        if path.exists() or not len(picks) or not np.isfinite(pos).all() or not np.any(pos):
            return
        _write_tsv(path, pd.DataFrame({"name": [raw.ch_names[i] for i in picks], "x": [p[0] for p in pos],
                                       "y": [p[1] for p in pos], "z": [p[2] for p in pos]}))
        key = "EEG" if datatype == "eeg" else "iEEG"
        _write_json(ses_dir / f"{stem}_coordsystem.json", {
            f"{key}CoordinateSystem": "Other", f"{key}CoordinateUnits": "m",
            f"{key}CoordinateSystemDescription": "MNE head coordinates (template positions unless the release "
                                                 "shipped digitised ones; see the dataset's notes)"})

    # -- stimuli ---------------------------------------------------------------------------------------------------

    def _save_stimuli(self, record: TrialRecord) -> List[Dict[str, Any]]:
        """Write each stimulus feature once; return one entry per stimulus (name) with its role and files."""
        any_attended = any(s.is_attended for s in record.stimulus)
        out: Dict[tuple, Dict[str, Any]] = {}
        for stim in record.stimulus:
            key = (stim.modality, stim.name)
            entry = out.setdefault(key, {"name": stim.name, "modality": stim.modality, "features": {},
                                         "role": NA, "duration": NA})
            if stim.is_attended:
                entry["role"] = "attended"
            elif any_attended and entry["role"] == NA:
                entry["role"] = "ignored"
            row = self._stimulus_file(stim)
            if row["file"].startswith("stimuli/"):
                entry["stim_file"] = row["file"][len("stimuli/"):]  # BIDS: relative to /stimuli
            else:
                entry["features"][stim.feature_name] = row["file"]
            if not pd.isna(row.get("fs")) and row.get("fs") != NA and not pd.isna(row.get("n_samples")) \
                    and row.get("n_samples") != NA:
                duration = round(float(row["n_samples"]) / float(row["fs"]), 6)
                entry["duration"] = duration if entry["duration"] == NA else max(entry["duration"], duration)
        return list(out.values())

    def _stimulus_file(self, stim: StimulusRecord) -> Dict[str, Any]:
        key = (stim.modality, stim.name, stim.feature_name)
        if key in self._stimuli:
            return self._stimuli[key]
        data = stim.data_fn()
        name = _filename_safe(stim.name)
        fs = n_samples = n_channels = NA
        if isinstance(data, str):
            ext = ".TextGrid" if stim.feature_name == "textgrid" else ".txt"
            rel = f"derivatives/{stim.modality}/{stim.feature_name}/{name}{ext}"
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data, encoding="utf-8")
        else:
            arr = np.atleast_2d(np.asarray(data["data"]))
            fs = data["fs"]
            n_channels, n_samples = arr.shape
            if stim.feature_name == "audio" and float(fs).is_integer():
                rel = f"stimuli/{stim.modality}/{name}.wav"
                path = self.root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                import soundfile
                soundfile.write(path, arr.T.astype(np.float32), int(fs), subtype="FLOAT")
            else:
                folder = f"stimuli/{stim.modality}" if stim.feature_name == "audio" else \
                    f"derivatives/{stim.modality}/{stim.feature_name}"
                rel = f"{folder}/{name}.npz"
                path = self.root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                extra = {}
                for k, v in data.items():
                    if k in ("data", "fs"):
                        continue
                    v = np.asarray(v)
                    if v.dtype == object:  # not storable without pickle
                        log.warning("stimulus %s: key %r is not an array of numbers/strings; not saved", key, k)
                        continue
                    extra[k] = v
                np.savez_compressed(path, data=arr.astype(np.float32), fs=np.float64(fs), **extra)
        row = {"modality": stim.modality, "name": stim.name, "feature": stim.feature_name, "file": rel,
               "fs": fs, "n_samples": n_samples, "n_channels": n_channels, "sha1": _sha1(path)}
        self._stimuli[key] = row
        _write_tsv(self.root / "stimuli.tsv", pd.DataFrame(list(self._stimuli.values())))
        return row

