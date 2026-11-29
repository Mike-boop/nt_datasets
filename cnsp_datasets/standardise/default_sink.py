"""
The default standardised format: BIDS-shaped, one file per trial (the trial is the BIDS `run`).

    <root>/
      dataset_description.json        BIDS fields + GeneratedBy (cnsp_datasets, adaptor options) + the dataset.json
      participants.tsv                participant_id, original_label
      stimuli.tsv                     every stimulus/feature file: modality, name, feature, file, fs, n_samples, sha1
      stimuli/<modality>/<name>.wav   stimulus audio (32-bit float wav; .npz if the rate is not an integer)
      derivatives/cnsp_features/<modality>/<feature>/<name>.npz | .TextGrid | .txt   other features (envelopes, ...)
      sub-<sub>/ses-<ses>/
        sub-<sub>_ses-<ses>_scans.tsv                              filename, trial, condition, task, factor columns
        <datatype>/sub-<sub>_ses-<ses>[_acq-<acq>]_electrodes.tsv, ..._coordsystem.json   EEG positions (if any)
        meg/sub-<sub>_ses-<ses>[_acq-<acq>]_sensors.tsv, ..._coordsystem.json   MEG layout summary (fif has it all)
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
from mne.io.constants import FIFF
from mne.transforms import _cart_to_sph
import pandas as pd
import soundfile

from cnsp_datasets.standardise.factors import FACTORS, check_factors, check_role  # noqa: F401 (re-exported)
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
STIMULUS = "stimulus"  # trial_type of stimulus rows in events.tsv (identified by stim_name, not by this label)
DERIVATIVES = "cnsp_features"  # the BIDS derivatives pipeline holding stimulus features
DERIVATIVES_DIR = f"derivatives/{DERIVATIVES}"
# scans.tsv columns (and the reader's condition label) that condition factors must not use
# fiducial dig identifiers -> BIDS landmark names (coordsystem.json)
FIDUCIALS = {1: "LPA", 2: "NAS", 3: "RPA"}
RESERVED_FACTORS = {"filename", "trial", "condition", "task", "ns_type", "label"}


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
    """The trial's task: a snake_case label (raises if missing); warns if it is not one of TASKS."""
    if not task:
        raise ValueError("the trial has no task: set TrialRecord.task, or a default 'task' in the dataset.json")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", task):
        raise ValueError(f"task {task!r} is not a snake_case label")
    if task not in TASKS:
        log.warning("task %r is not one of the known tasks %s", task, sorted(TASKS))
    return task


def _filename_safe(name: str) -> str:
    """A stimulus name usable as a file name (path separators percent-encoded, so distinct names stay distinct)."""
    return name.replace("%", "%25").replace("/", "%2F").replace(os.sep, "%2F")


# ---------------------------------------------------------------------------------------------------------------
# small file helpers (writes are atomic: one sink per root, but a crash never leaves a half-written table)
# ---------------------------------------------------------------------------------------------------------------

def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _clip_annotations(raw: mne.io.BaseRaw):
    """
    Annotations made writable to BrainVision: pybv needs every marker's onset sample in [0, n_times) and
    onset + duration <= n_times, in the samples MNE's exporter computes (onset via time_as_index, duration
    int(duration * sfreq)). MNE itself keeps annotations that start exactly at the end of the data (sample
    n_times), which used to make the whole trial fail to save. Those, and any starting outside the data, are
    dropped; durations running past the end are shortened.
    Returns (raw, None) when nothing changes, else (a copy of raw with the clipped annotations, counts).
    """
    ann = raw.annotations
    if not len(ann):
        return raw, None
    fs, n = raw.info["sfreq"], raw.n_times
    rel = ann.onset - raw.first_time  # seconds from sample 0, as _events writes them
    onset = np.array([raw.time_as_index(t)[0] for t in rel]) if len(rel) else np.array([], int)
    keep = (onset >= 0) & (onset < n)
    dur_samples = (ann.duration * fs).astype(int)
    over = keep & (onset + dur_samples > n)
    duration = np.where(over, (n - onset) / fs, ann.duration)
    truncated, dropped = int(over.sum()), int((~keep).sum())
    if not truncated and not dropped:
        return raw, None
    new = mne.Annotations(ann.onset[keep], duration[keep], ann.description[keep], orig_time=ann.orig_time,
                          ch_names=[ann.ch_names[i] for i in np.flatnonzero(keep)])
    raw = raw.copy()
    raw.set_annotations(new, verbose="ERROR")
    return raw, {"truncated": truncated, "dropped": dropped}


def _write_json(path: Path, obj) -> None:
    _atomic_write(path, json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _na(v):
    """None / NaN -> 'n/a' (the BIDS missing value); anything else unchanged."""
    return NA if v is None or (isinstance(v, float) and np.isnan(v)) else v


def _write_tsv(path: Path, df: pd.DataFrame) -> None:
    _atomic_write(path, df.map(_na).to_csv(sep="\t", index=False, na_rep=NA))


def _read_tsv(path: Path) -> pd.DataFrame:
    """A tsv with every value a string (identifiers like '007' or channel '1' stay strings), 'n/a' -> NaN."""
    return pd.read_csv(path, sep="\t", na_values=[NA], keep_default_na=False, dtype=str)


def _upsert_tsv(path: Path, row: Dict[str, Any], key: str) -> None:
    """Add `row` to the tsv at path, replacing a row with the same `key` value (new columns are added)."""
    new = pd.DataFrame([{k: str(_na(v)) for k, v in row.items()}])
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


def _add_coordinates(vhdr: Path, raw: mne.io.BaseRaw) -> None:
    """
    Add a [Coordinates] section (radius in mm, polar and azimuth angles in degrees, as BrainVision and MNE's
    reader use) so the layout travels with the .vhdr; pybv does not write one. Channels without a position get
    0,0,0 (BrainVision's convention; MNE reads them as misc). Nothing is added if no channel has a position.
    """
    lines = []
    for i, ch in enumerate(raw.info["chs"], 1):
        pos = np.asarray(ch["loc"][:3], float)
        if np.isfinite(pos).all() and np.any(pos):
            r, az, pol = _cart_to_sph(pos[None, :] * 1e3)[0]
            lines.append(f"Ch{i}={float(r)!r},{float(np.rad2deg(pol))!r},{float(np.rad2deg(az))!r}")
        else:
            lines.append(f"Ch{i}=0,0,0")
    if any(not line.endswith("=0,0,0") for line in lines):
        # before [Comment]: readers (MNE among them) treat everything after it as free text
        section = ("[Coordinates]\n; Ch<n>=<radius mm>,<theta deg>,<phi deg> (MNE head coordinates)\n"
                   + "\n".join(lines) + "\n\n")
        text = vhdr.read_text(encoding="utf-8")
        i = text.find("[Comment]")
        text = text[:i] + section + text[i:] if i >= 0 else text + "\n" + section
        vhdr.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------
# the sink
# ---------------------------------------------------------------------------------------------------------------

class DefaultSink:
    """
    Write TrialRecords in the default format (module docstring). A trial whose neural file exists is skipped
    unless overwrite (resumable runs); each stimulus file is written once per run, the first time a trial uses it
    (and not again on resume, unless overwrite). Failures are logged with their traceback and counted
    (format_dataset raises at the end if any failed). One sink per root at a time (the tables are not locked).
    """

    def __init__(self, save_directory: str | os.PathLike, dataset_name: Optional[str] = None,
                 default_task: Optional[str] = None, adaptor_options: Optional[dict] = None,
                 metadata: Optional[dict] = None, overwrite: bool = False, preprocessing: Optional[str] = None,
                 description: Optional[dict] = None):
        """description: extra top-level fields of dataset_description.json (e.g. CnspTraining, the configuration
        of preprocess.training)."""
        self.root = Path(save_directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dataset_name = dataset_name or self.root.name
        self.default_task = default_task
        self.overwrite = overwrite
        self.preprocessing = preprocessing
        self.description = dict(description or {})
        self.n_saved = 0
        self._written: Dict[str, str] = {}  # neural file written in this run -> condition (clash check)
        self.n_skipped = 0
        self.failed: List[str] = []
        self._stimuli: Dict[tuple, Dict[str, Any]] = {}
        if (self.root / "stimuli.tsv").exists() and not overwrite:
            for row in _read_tsv(self.root / "stimuli.tsv").to_dict("records"):
                if (self.root / row["file"]).exists():  # a deleted file is written again
                    self._stimuli[(row["modality"], row["name"], row["feature"])] = row
        self._participants: Dict[str, str] = {}
        if (self.root / "participants.tsv").exists():
            for row in _read_tsv(self.root / "participants.tsv").to_dict("records"):
                self._participants[row["participant_id"]] = row["original_label"]
        self._write_description(adaptor_options, metadata or {})

    # -- public ---------------------------------------------------------------------------------------------------

    def save_record(self, record: TrialRecord) -> bool:
        """Save one trial; a failure is logged and counted, not raised. True unless it failed."""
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

    def _write_description(self, adaptor_options: Optional[dict], metadata: dict) -> None:
        """dataset_description.json; adaptor_options None (unknown, e.g. resuming by hand) keeps an existing one."""
        path = self.root / "dataset_description.json"
        if adaptor_options is None:
            if path.exists():
                return
            adaptor_options = {}
        elif path.exists() and not self.overwrite:
            old = json.loads(path.read_text(encoding="utf-8")).get("CnspAdaptorOptions")
            if old is not None and old != json.loads(json.dumps(adaptor_options, default=_json_default)):
                raise ValueError(f"{self.root} was written with adaptor options {old}, not {adaptor_options}: "
                                 "resume with the same options, or use overwrite=True / a new directory")
        _write_json(path, {
            "Name": metadata.get("title") or self.dataset_name,
            "BIDSVersion": BIDS_VERSION,
            "DatasetType": "raw",
            "GeneratedBy": [{"Name": "cnsp_datasets", "CodeURL": "https://github.com/Mike-boop/cnsp_datasets",
                             "Commit": _git_commit(),
                             "Description": f"adaptor {self.dataset_name}, options {adaptor_options}"}],
            "CnspDataset": self.dataset_name,
            "CnspAdaptorOptions": adaptor_options,
            "CnspPreprocessing": self.preprocessing,
            "CnspMetadata": metadata,
            **self.description,
        })
        _write_json(self.root / "derivatives" / DERIVATIVES / "dataset_description.json", {
            "Name": f"{self.dataset_name} stimulus features", "BIDSVersion": BIDS_VERSION,
            "DatasetType": "derivative",
            "GeneratedBy": [{"Name": "cnsp_datasets", "Description": "stimulus features (envelopes, TextGrids, ...)"
                             " as shipped or derived by the dataset's adaptor"}],
        })

    # -- one trial -------------------------------------------------------------------------------------------------

    def neural_path(self, record: TrialRecord) -> Path:
        """The trial's neural file (MEG files over 2 GB are written as _split-01, ... instead)."""
        sub = subject_label(record.subject)
        ses = f"{int(record.session):03d}"
        task = check_task(record.task or self.default_task)
        datatype, acq = datatype_and_acq(record.ns_type)
        stem = f"sub-{sub}_ses-{ses}_task-{to_camel(task)}" + (f"_acq-{acq}" if acq else "") + \
            f"_run-{int(record.trial):03d}"
        return self.root / f"sub-{sub}" / f"ses-{ses}" / datatype / f"{stem}_{datatype}.{DATATYPES[datatype]}"

    def exists(self, record: TrialRecord) -> bool:
        """True if the trial was written already (and overwrite is off): a resumed run skips it."""
        path = self.neural_path(record)
        split = path.with_name(path.name.replace(f"_{path.parent.name}.", f"_split-01_{path.parent.name}."))
        split = split.with_suffix(".fif")
        return not self.overwrite and (path.exists() or split.exists())

    def _save(self, record: TrialRecord) -> bool:
        sub = subject_label(record.subject)
        ses = f"{int(record.session):03d}"
        run = f"{int(record.trial):03d}"
        task = check_task(record.task or self.default_task)
        datatype, acq = datatype_and_acq(record.ns_type)
        clash = RESERVED_FACTORS & set(record.factors)
        if clash:
            raise ValueError(f"factor names {sorted(clash)} are reserved (reader columns)")
        factor_types = check_factors(record.factors)
        original = str(record.subject)
        if self._participants.get(f"sub-{sub}", original) != original:
            raise ValueError(f"subjects {self._participants[f'sub-{sub}']!r} and {original!r} both map to sub-{sub}")
        stem = f"sub-{sub}_ses-{ses}_task-{to_camel(task)}" + (f"_acq-{acq}" if acq else "") + f"_run-{run}"
        ses_dir = self.root / f"sub-{sub}" / f"ses-{ses}"
        out_dir = ses_dir / datatype
        neural = out_dir / f"{stem}_{datatype}.{DATATYPES[datatype]}"
        split = out_dir / f"{stem}_split-01_{datatype}.fif"
        name = f"{datatype}/{neural.name}"
        scans = ses_dir / f"sub-{sub}_ses-{ses}_scans.tsv"
        if name in self._written:
            raise ValueError(f"{name}: two trials map to this file (conditions {self._written[name]!r} and "
                             f"{record.condition!r}); give each a unique (subject, session, task, montage, trial)")
        if (neural.exists() or split.exists()) and not self.overwrite:
            if scans.exists():  # resume: the file must hold this trial, not another one with the same name
                row = _read_tsv(scans).set_index("filename")
                if name in row.index and row.loc[name, "condition"] != str(record.condition):
                    raise ValueError(f"{name} holds condition {row.loc[name, 'condition']!r}, not "
                                     f"{record.condition!r}: two trials map to this file name")
            return False

        raw = record.neural_data
        raw, clipped = _clip_annotations(raw)
        if clipped:
            log.warning("%s: %d annotation(s) clipped to the recording (%d past its end dropped)", stem,
                        clipped["truncated"] + clipped["dropped"], clipped["dropped"])
        stimuli = self._save_stimuli(record)
        out_dir.mkdir(parents=True, exist_ok=True)

        sidecar = self._sidecar(raw, record, task, datatype)
        if clipped:
            sidecar["CnspAnnotationsClipped"] = clipped
        _write_json(out_dir / f"{stem}_{datatype}.json", sidecar)
        _write_tsv(out_dir / f"{stem}_channels.tsv", self._channels(raw))
        _write_tsv(out_dir / f"{stem}_events.tsv", self._events(raw, stimuli))
        if datatype in ("eeg", "ieeg"):
            self._electrodes(raw, out_dir, sub, ses, acq, datatype)
        else:
            self._meg_sensors(raw, out_dir, sub, ses, acq)
        self._scans_json(factor_types)
        self._written[name] = str(record.condition)
        _upsert_tsv(scans,
                    {"filename": name, "trial": int(record.trial),
                     "condition": record.condition, "task": task, "ns_type": record.ns_type, **record.factors},
                    key="filename")
        _upsert_tsv(self.root / "participants.tsv",
                    {"participant_id": f"sub-{sub}", "original_label": original,
                     "label_type": "int" if isinstance(record.subject, (int, np.integer)) else "str"},
                    key="participant_id")
        self._participants[f"sub-{sub}"] = original
        self._write_neural(raw, neural, datatype)  # last: its existence marks the trial as done
        return True

    def _scans_json(self, factor_types: Dict[str, str]) -> None:
        """Root scans.json (inherited by every scans.tsv): description and CnspType of each factor column."""
        path = self.root / "scans.json"
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        changed = False
        for k, t in factor_types.items():
            old = known.get(k, {}).get("CnspType")
            if old == t:
                continue
            if old is not None and {old, t} != {"int", "float"}:
                raise ValueError(f"factor {k!r} is {t} here but {old} in earlier trials")
            known[k] = {"Description": FACTORS[k][1] if k in FACTORS else "dataset-specific factor",
                        "CnspType": "float" if old else t}
            changed = True
        if changed:
            _write_json(path, known)

    @staticmethod
    def _write_neural(raw: mne.io.BaseRaw, path: Path, datatype: str) -> None:
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".tmp-") as tmp:
            tmp_path = Path(tmp) / path.name
            if datatype == "meg":
                # files over 2 GB are split: <stem>_split-01_meg.fif, _split-02_..., as BIDS names them
                raw.save(tmp_path, overwrite=True, split_naming="bids", verbose="ERROR")
            else:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*non-voltage units.*")
                    mne.export.export_raw(tmp_path, raw, fmt="brainvision", overwrite=True, verbose="ERROR")
                _add_coordinates(tmp_path, raw)
            # data files first, the header (.vhdr / first fif part) last
            outputs = sorted(Path(tmp).iterdir(), key=lambda p: (p.suffix in (".vhdr",), p.name))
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
            "HardwareFilters": provenance.get("online_filters", NA),
            # MNE's info filters cover hardware and software filtering (lowpass defaults to Nyquist when unknown)
            "CnspInfoFilters": {"highpass": raw.info["highpass"], "lowpass": raw.info["lowpass"]},
            "CnspCondition": record.condition,
            "CnspMontage": record.ns_type,
            "Provenance": provenance,
        }
        if datatype == "ieeg":
            sidecar["iEEGReference"] = provenance.get("reference", NA)
        elif datatype == "eeg" or "eeg" in raw.get_channel_types():
            sidecar["EEGReference"] = provenance.get("reference", NA)
        if datatype == "meg":
            sidecar.update(DewarPosition=NA, DigitizedLandmarks=bool(raw.info.get("dig")),
                           DigitizedHeadPoints=bool(raw.info.get("dig")))
            if raw.info["dev_head_t"] is not None:  # this run's head position (device -> head, m)
                sidecar["CnspDevHeadT"] = np.round(raw.info["dev_head_t"]["trans"], 9).tolist()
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
        """Stimulus rows (stim_name set) and the recording's annotations (stim_name n/a), onsets from sample 0."""
        rows = []
        for s in stimuli:
            row = {"onset": 0.0, "duration": s["duration"], "trial_type": STIMULUS, "stim_name": s["name"],
                   "stim_modality": s["modality"], "role": s["role"], "stim_file": s.get("stim_file", NA)}
            row.update({f"stim_feature_{f}_file": p for f, p in s["features"].items()})
            rows.append(row)
        ann = raw.annotations
        for onset, duration, description in zip(ann.onset - raw.first_time, ann.duration, ann.description):
            rows.append({"onset": round(float(onset), 6), "duration": round(float(duration), 6),
                         "trial_type": str(description)})
        cols = ["onset", "duration", "trial_type", "stim_name", "stim_modality", "role", "stim_file"]
        df = pd.DataFrame(rows)
        for c in cols:
            if c not in df:
                df[c] = NA
        feature_cols = sorted(c for c in df.columns if c.startswith("stim_feature_"))
        return df[cols + feature_cols]

    @staticmethod
    def _electrodes(raw, out_dir: Path, sub: str, ses: str, acq: Optional[str], datatype: str) -> None:
        """
        EEG positions per session (and montage), in the datatype folder as BIDS has them; written once. A common
        reference position (MNE `loc[3:6]`, set from a montage's `REF` entry) is an extra row with cnsp_role
        `reference`, named after the provenance `reference`. The coordsystem carries the fiducials (if in
        `info["dig"]`) and the position source: the first word of the provenance `positions` (e.g.
        "template (...)"), with the full text as CnspPositionNote; the preprocess SensorPositions classification
        (provenance `sensor_positions`), when present, takes over the source and adds CnspTemplateMontage.
        """
        stem = f"sub-{sub}_ses-{ses}" + (f"_acq-{acq}" if acq else "")
        path = out_dir / f"{stem}_electrodes.tsv"
        picks = mne.pick_types(raw.info, eeg=True, seeg=True, ecog=True, dbs=True, exclude=[])
        pos = np.array([raw.info["chs"][i]["loc"][:3] for i in picks]).reshape(-1, 3)
        known = np.isfinite(pos).all(1) & np.any(pos != 0, 1)
        if path.exists() or not known.any():
            return
        pos[~known] = np.nan  # written as n/a
        rows = pd.DataFrame({"name": [raw.ch_names[i] for i in picks], "x": pos[:, 0], "y": pos[:, 1],
                             "z": pos[:, 2]})
        provenance = _provenance(raw)
        ref = np.array([raw.info["chs"][i]["loc"][3:6] for i in picks]).reshape(-1, 3)
        if len(ref) and np.isfinite(ref).all() and np.any(ref[0] != 0) and (ref == ref[0]).all():
            name = str(provenance.get("reference") or "REF")
            rows["cnsp_role"] = "recording"
            rows.loc[len(rows)] = {"name": name, "x": ref[0, 0], "y": ref[0, 1], "z": ref[0, 2],
                                   "cnsp_role": "reference"}
        _write_tsv(path, rows)
        key = "EEG" if datatype == "eeg" else "iEEG"
        coords = {f"{key}CoordinateSystem": "Other", f"{key}CoordinateUnits": "m",
                  f"{key}CoordinateSystemDescription": "MNE head coordinates (template positions unless the release "
                                                       "shipped digitised ones; see the dataset's notes)"}
        fiducials = {FIDUCIALS[d["ident"]]: [float(v) for v in d["r"]] for d in raw.info.get("dig") or []
                     if d["kind"] == FIFF.FIFFV_POINT_CARDINAL and d["ident"] in FIDUCIALS
                     and d["coord_frame"] == FIFF.FIFFV_COORD_HEAD}
        if fiducials:
            coords.update(AnatomicalLandmarkCoordinates=fiducials, AnatomicalLandmarkCoordinateSystem="Other",
                          AnatomicalLandmarkCoordinateUnits="m")
        source = provenance.get("positions")  # set by the adaptor
        if isinstance(source, str) and source.strip():
            coords["CnspPositionSource"] = source.split()[0].strip(",;:")
            coords["CnspPositionNote"] = source
        sensors = (provenance.get("sensor_positions") or {}).get("eeg")  # preprocess SensorPositions (takes over)
        if sensors:
            coords["CnspPositionSource"] = sensors["source"]
            coords["CnspTemplateMontage"] = sensors.get("montage")
            what = (f"template positions (MNE montage {sensors.get('montage')}), not digitised"
                    if sensors["source"] == "template" else
                    "positions shipped with the release that match no built-in template (digitised, or a "
                    "non-standard template; see the dataset's notes)")
            coords[f"{key}CoordinateSystemDescription"] = f"MNE head coordinates; {what}"
        _write_json(out_dir / f"{stem}_coordsystem.json", coords)

    @staticmethod
    def _meg_sensors(raw, out_dir: Path, sub: str, ses: str, acq: Optional[str]) -> None:
        """
        A summary of the MEG layout per session (the fif keeps everything): _sensors.tsv with every MEG and
        reference sensor (position and coil orientation in the device frame, m) and _coordsystem.json (BIDS MEG
        fields, fiducials and HPI coils in head coordinates, the number of head-shape points, and the first run's
        dev_head_t; every run's own is CnspDevHeadT in its sidecar). Written once.
        """
        stem = f"sub-{sub}_ses-{ses}" + (f"_acq-{acq}" if acq else "")
        path = out_dir / f"{stem}_sensors.tsv"
        picks = mne.pick_types(raw.info, meg=True, ref_meg=True, exclude=[])
        if path.exists() or not len(picks):
            return
        chs = [raw.info["chs"][i] for i in picks]
        loc = np.array([c["loc"] for c in chs])
        types = raw.get_channel_types(picks=picks)
        _write_tsv(path, pd.DataFrame({
            "name": [c["ch_name"] for c in chs], "type": [BIDS_TYPES.get(t, t.upper()) for t in types],
            "coil_type": [int(c["coil_type"]) for c in chs],
            "x": loc[:, 0], "y": loc[:, 1], "z": loc[:, 2], "ex": loc[:, 9], "ey": loc[:, 10], "ez": loc[:, 11],
            "status": ["bad" if c["ch_name"] in raw.info["bads"] else "good" for c in chs]}))
        dig = raw.info["dig"] or []
        names = {FIFF.FIFFV_POINT_NASION: "NAS", FIFF.FIFFV_POINT_LPA: "LPA", FIFF.FIFFV_POINT_RPA: "RPA"}
        landmarks = {names[d["ident"]]: np.round(d["r"], 9).tolist() for d in dig
                     if d["kind"] == FIFF.FIFFV_POINT_CARDINAL and d["ident"] in names}
        hpi = {f"coil{d['ident']}": np.round(d["r"], 9).tolist() for d in dig if d["kind"] == FIFF.FIFFV_POINT_HPI}
        trans = raw.info["dev_head_t"]
        _write_json(out_dir / f"{stem}_coordsystem.json", {
            "MEGCoordinateSystem": "Other", "MEGCoordinateUnits": "m",
            "MEGCoordinateSystemDescription": "MNE device coordinates (sensors.tsv); fiducials, coils and head "
                                              "shape in MNE head coordinates (nasion, LPA, RPA)",
            "AnatomicalLandmarkCoordinates": landmarks, "AnatomicalLandmarkCoordinateSystem": "Other",
            "AnatomicalLandmarkCoordinateUnits": "m", "HeadCoilCoordinates": hpi,
            "HeadCoilCoordinateSystem": "Other", "HeadCoilCoordinateUnits": "m",
            "DigitizedHeadPoints": sum(d["kind"] == FIFF.FIFFV_POINT_EXTRA for d in dig),
            "CnspDigitizedEEGPoints": sum(d["kind"] == FIFF.FIFFV_POINT_EEG for d in dig),
            "CnspDevHeadT": None if trans is None else np.round(trans["trans"], 9).tolist(),
            "CnspDevHeadTNote": "first run of the session; each run's own is CnspDevHeadT in its _meg.json",
            "CnspSensorPositions": (_provenance(raw).get("sensor_positions") or {}).get("meg")})

    # -- stimuli ---------------------------------------------------------------------------------------------------

    def _save_stimuli(self, record: TrialRecord) -> List[Dict[str, Any]]:
        """Write each stimulus feature once; return one entry per stimulus (name) with its role and files."""
        any_attended = any(s.is_attended for s in record.stimulus)
        out: Dict[tuple, Dict[str, Any]] = {}
        for stim in record.stimulus:
            key = (stim.modality, stim.name)
            entry = out.setdefault(key, {"name": stim.name, "modality": stim.modality, "features": {},
                                         "role": NA, "duration": None})
            if stim.role is not None:
                entry["role"] = check_role(stim.role)
            elif stim.is_attended:
                entry["role"] = "attended"
            elif any_attended and entry["role"] == NA:
                entry["role"] = "ignored"
            row = self._stimulus_file(stim)
            if row["file"].startswith("stimuli/"):
                entry["stim_file"] = row["file"][len("stimuli/"):]  # BIDS: relative to /stimuli
            else:
                entry["features"][stim.feature_name] = row["file"]
            if pd.notna(row.get("fs")) and pd.notna(row.get("n_samples")):
                duration = round(float(row["n_samples"]) / float(row["fs"]), 6)
                entry["duration"] = max(entry["duration"] or 0.0, duration)
        return list(out.values())

    def _stimulus_file(self, stim: StimulusRecord) -> Dict[str, Any]:
        key = (stim.modality, stim.name, stim.feature_name)
        if key in self._stimuli:
            return self._stimuli[key]
        data = stim.data_fn()
        name = _filename_safe(stim.name)
        fs = n_samples = n_channels = None
        if isinstance(data, str):
            ext = ".TextGrid" if stim.feature_name == "textgrid" else ".txt"
            rel = f"{DERIVATIVES_DIR}/{stim.modality}/{stim.feature_name}/{name}{ext}"
        else:
            arr = np.atleast_2d(np.asarray(data["data"]))
            fs = data["fs"]
            n_channels, n_samples = arr.shape
            is_wav = stim.feature_name == "audio" and float(fs).is_integer()
            folder = f"stimuli/{stim.modality}" if stim.feature_name == "audio" else \
                f"{DERIVATIVES_DIR}/{stim.modality}/{stim.feature_name}"
            rel = f"{folder}/{name}.{'wav' if is_wav else 'npz'}"
        for other in self._stimuli.values():
            if other["file"] == rel:
                raise ValueError(f"stimuli {other['name']!r} and {stim.name!r} would share the file {rel}")
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        elif rel.endswith(".wav"):
            soundfile.write(path, arr.T.astype(np.float32), int(fs), subtype="FLOAT")
        else:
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
        _write_tsv(self.root / "stimuli.tsv", pd.DataFrame(list(self._stimuli.values()), dtype=object))
        return row
