"""
The continuous layout (docs/FORMAT.md, "Continuous layout"): the default format, but with one neural file per
recording as recorded (gaps, pauses and non-speech stretches included) and the trials as events. It is meant for
datasets with thousands of short trials. Opt in with dataset.json `"layout": "continuous"` or
`format_dataset(..., layout="continuous")`.

Each TrialRecord carries a RecordingRef: which recording it lies in, its onset there (in seconds, sub-sample
precision) and duration, and the recording's drift estimate. The sink never loads the trial itself (no per-trial
resample). Each recording is written once, through RecordingRef.data_fn (the whole recording at the output
rate):

    sub-<sub>/ses-<ses>/<datatype>/sub-<sub>_ses-<ses>_task-<task>[_acq-<acq>]_run-<run>_<datatype>.vhdr|.fif
        ..._<datatype>.json   RecordingType continuous, CnspLayout "continuous", CnspNTrials, CnspRecording (key),
                              CnspDriftPpm (estimate) and CnspDriftApplied false, Provenance (fields every trial shares)
        ..._channels.tsv      status bad if bad in the recording or in any trial (each trial's own: events.tsv)
        ..._events.tsv        cnsp_kind "trial": onset (exact, s), duration, sample (nearest), cnsp_trial, condition,
                              the factors, cnsp_bads, cnsp_provenance (fields that differ from the sidecar's);
                              "stimulus" rows at the trial's onset; "annotation": the recording's pauses and BAD
                              spans (KEEP_ANNOTATIONS; trigger markers are not carried over)
    events.json (root)        descriptions and CnspType of the events.tsv columns (factor types)

The data file's markers are the same annotations plus `trial/<n>` spanning each trial. Trials are
gathered until the next (subject, session) begins; a failed trial fails its whole recording, which is not
written, and resuming works per recording. cnsp_datasets.reader slices the trials back out (reader.ALIGN).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import mne
import numpy as np
import pandas as pd

from cnsp_datasets.standardise.default_sink import (
    DATATYPES, DefaultSink, FACTORS, NA, RESERVED_FACTORS, STIMULUS, _clip_annotations, _json_default, _provenance,
    _upsert_tsv, _write_json, _write_tsv, check_factors, check_task, datatype_and_acq, subject_label, to_camel,
)
from cnsp_datasets.standardise.trial_record import TrialRecord

log = logging.getLogger(__name__)

LAYOUT = "continuous"
# annotations of a recording that are kept: pauses / joins and BAD spans (BAD boundary, EDGE boundary, BAD_...).
# Trigger markers are not carried over: the trial rows replace them (thousands per recording; user, 2026-11-29)
KEEP_ANNOTATIONS = r"(?i)^(bad|edge)"
# events.tsv columns, in order (then the factors, then stim_feature_*); factor names must not reuse them
EVENT_COLUMNS = ("onset", "duration", "sample", "trial_type", "cnsp_kind", "cnsp_trial", "condition", "cnsp_bads",
                 "cnsp_provenance", "stim_name", "stim_modality", "role", "stim_file")
EVENTS_JSON = {
    "onset": {"Description": "seconds from the first sample; for trials the exact (sub-sample) onset", "Units": "s"},
    "sample": {"Description": "the sample nearest to onset"},
    "cnsp_kind": {"Description": "trial, stimulus (of a trial, at its onset) or annotation (of the recording)"},
    "cnsp_trial": {"Description": "trial number (the run of the default per-trial layout)"},
    "condition": {"Description": "the trial's condition label"},
    "cnsp_bads": {"Description": "the trial's bad channels (JSON list)"},
    "cnsp_provenance": {"Description": "the trial's provenance fields that differ from the sidecar's (JSON)"},
}


@dataclass
class _Recording:
    """One recording file being collected."""
    path: Path
    key: str
    datatype: str
    acq: Optional[str]
    task: str
    ns_type: str
    data_fn: Any
    drift: float
    trials: List[Dict[str, Any]] = field(default_factory=list)
    numbers: set = field(default_factory=set)
    broken: bool = False  # a trial failed: the recording is not written


class ContinuousSink(DefaultSink):
    """DefaultSink writing one file per recording, trials as events (module docstring). Single-threaded."""

    def __init__(self, save_directory, dataset_name: Optional[str] = None, default_task: Optional[str] = None,
                 adaptor_options: Optional[dict] = None, metadata: Optional[dict] = None, overwrite: bool = False,
                 preprocessing: Optional[str] = None, description: Optional[dict] = None):
        super().__init__(save_directory, dataset_name, default_task, adaptor_options, metadata, overwrite,
                         preprocessing, {**(description or {}), "CnspLayout": LAYOUT})
        self._open: Dict[Path, _Recording] = {}
        self._flushed: set = set()
        self._events_meta: Optional[dict] = None

    # -- public ---------------------------------------------------------------------------------------------------

    def neural_path(self, record: TrialRecord) -> Path:
        """The recording file the trial lies in."""
        if record.recording is None:
            raise ValueError(f"{record!r} has no RecordingRef: the adaptor does not support the continuous layout")
        sub, ses = subject_label(record.subject), f"{int(record.session):03d}"
        task = check_task(record.task or self.default_task)
        datatype, acq = datatype_and_acq(record.ns_type)
        stem = f"sub-{sub}_ses-{ses}_task-{to_camel(task)}" + (f"_acq-{acq}" if acq else "") + \
            f"_run-{int(record.recording.run):03d}"
        return self.root / f"sub-{sub}" / f"ses-{ses}" / datatype / f"{stem}_{datatype}.{DATATYPES[datatype]}"

    def exists(self, record: TrialRecord) -> bool:
        return not self.overwrite and self.neural_path(record).exists()

    def finalize(self) -> None:
        for path in list(self._open):
            self._flush(path)
        super().finalize()

    # -- one trial -------------------------------------------------------------------------------------------------

    def _save(self, record: TrialRecord) -> bool:
        path = self.neural_path(record)
        ref = record.recording
        if path in self._flushed:
            raise ValueError(f"{path.name}: a trial arrived after its recording was written; the adaptor must yield "
                             "the trials of a (subject, session) together")
        if path not in self._open and self.exists(record):
            return False
        sub, ses = path.parents[2].name, path.parents[1].name
        for other in [p for p in self._open if (p.parents[2].name, p.parents[1].name) != (sub, ses)]:
            self._flush(other)  # a new (subject, session) started
        rec = self._open.get(path)
        if rec is None:
            datatype, acq = datatype_and_acq(record.ns_type)
            rec = _Recording(path, ref.key, datatype, acq, check_task(record.task or self.default_task),
                             record.ns_type, ref.data_fn, float(ref.drift))
            self._open[path] = rec
        original = str(record.subject)
        try:
            if ref.key != rec.key or float(ref.drift) != rec.drift:
                raise ValueError(f"{path.name}: recordings {rec.key!r} and {ref.key!r} (or two drifts) map to one file")
            clash = (RESERVED_FACTORS | set(EVENT_COLUMNS)) & set(record.factors)
            if clash:
                raise ValueError(f"factor names {sorted(clash)} are reserved (reader or events.tsv columns)")
            factor_types = check_factors(record.factors)
            if self._participants.get(sub, original) != original:
                raise ValueError(f"subjects {self._participants[sub]!r} and {original!r} both map to {sub}")
            if int(record.trial) in rec.numbers:
                raise ValueError(f"{path.name}: trial {record.trial} given twice")
            rec.trials.append({"trial": int(record.trial), "onset": float(ref.onset), "duration": float(ref.duration),
                               "condition": record.condition, "factors": dict(record.factors), "bads": ref.bads,
                               "provenance": dict(ref.provenance), "stimuli": self._save_stimuli(record)})
            rec.numbers.add(int(record.trial))
            self._events_json(factor_types)
        except Exception:
            rec.broken = True  # the recording is not written, so a rerun redoes it whole
            raise
        if sub not in self._participants:
            _upsert_tsv(self.root / "participants.tsv",
                        {"participant_id": sub, "original_label": original,
                         "label_type": "int" if isinstance(record.subject, (int, np.integer)) else "str"},
                        key="participant_id")
            self._participants[sub] = original
        return True

    def _events_json(self, factor_types: Dict[str, str]) -> None:
        """Root events.json (inherited by every events.tsv): the columns and each factor's CnspType."""
        path = self.root / "events.json"
        if self._events_meta is None:  # read once per run, not once per trial (slow file system)
            self._events_meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        known = {**EVENTS_JSON, **self._events_meta}
        changed = not path.exists()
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
            self._events_meta = known

    # -- one recording ---------------------------------------------------------------------------------------------

    def _flush(self, path: Path) -> None:
        rec = self._open.pop(path)
        self._flushed.add(path)
        problem = "one of its trials failed (see above)" if rec.broken else None
        if problem is None:
            try:
                self._write_recording(rec)
                return
            except Exception:
                log.exception("could not write recording %s", path)
                problem = "it could not be written"
        log.error("recording %s not written: %s; %d trials dropped", path.name, problem, len(rec.trials))
        self.failed.append(f"recording {path.name} ({problem}; {len(rec.trials)} trials not written)")
        self.n_saved -= len(rec.trials)

    def _write_recording(self, rec: _Recording) -> None:
        raw = rec.data_fn()
        raw.load_data(verbose="ERROR")
        sfreq, length = raw.info["sfreq"], raw.n_times / raw.info["sfreq"]
        late = [t["trial"] for t in rec.trials if t["onset"] < 0 or t["onset"] + t["duration"] > length + 0.5 / sfreq]
        if late:
            raise ValueError(f"{rec.path.name}: trials {late[:5]} lie outside the recording ({length:.3f} s)")
        recording_bads = list(raw.info["bads"])
        for t in rec.trials:
            t["bads"] = sorted(recording_bads if t["bads"] is None else t["bads"])
        common = {**_provenance(raw), **_common([t["provenance"] for t in rec.trials])}
        raw.info["bads"] = sorted(set(recording_bads).union(*(t["bads"] for t in rec.trials)))
        raw.info["description"] = json.dumps(common, default=_json_default) if common else None
        ann = raw.annotations
        keep = np.array([bool(re.match(KEEP_ANNOTATIONS, d)) for d in ann.description], bool)
        if (~keep).any():
            log.info("%s: %d trigger/marker annotations not carried over (trials are events)", rec.path.name,
                     int((~keep).sum()))
            raw.set_annotations(ann[keep] if keep.any() else None, verbose="ERROR")
        raw, clipped = _clip_annotations(raw)
        if clipped:
            log.warning("%s: %d annotation(s) clipped to the recording", rec.path.name,
                        clipped["truncated"] + clipped["dropped"])
        rows = self._recording_events(rec, raw, common)
        trials = rows[rows.cnsp_kind == "trial"]
        ann = raw.annotations
        raw.set_annotations(ann + mne.Annotations(trials.onset.values.astype(float) + raw.first_time,
                                                  trials.duration.values.astype(float),
                                                  [f"trial/{t}" for t in trials.cnsp_trial], orig_time=ann.orig_time),
                            verbose="ERROR")
        out_dir = rec.path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = rec.path.name.rsplit("_", 1)[0]
        record = TrialRecord(0, 0, 0, NA, rec.ns_type, [], lambda: raw, task=rec.task)  # for the inherited sidecar
        sidecar = self._sidecar(raw, record, rec.task, rec.datatype)
        sidecar.pop("CnspCondition")
        sidecar.update(RecordingType="continuous", CnspLayout=LAYOUT, CnspNTrials=len(rec.trials),
                       CnspRecording=rec.key, CnspDriftPpm=round(rec.drift * 1e6, 6), CnspDriftApplied=False)
        _write_json(out_dir / f"{stem}_{rec.datatype}.json", sidecar)
        _write_tsv(out_dir / f"{stem}_channels.tsv", self._channels(raw))
        _write_tsv(out_dir / f"{stem}_events.tsv", rows)
        sub, ses = rec.path.parents[2].name[4:], rec.path.parents[1].name[4:]
        if rec.datatype in ("eeg", "ieeg"):
            self._electrodes(raw, out_dir, sub, ses, rec.acq, rec.datatype)
        else:
            self._meg_sensors(raw, out_dir, sub, ses, rec.acq)
        _upsert_tsv(rec.path.parents[1] / f"sub-{sub}_ses-{ses}_scans.tsv",
                    {"filename": f"{rec.datatype}/{rec.path.name}", "task": rec.task, "ns_type": rec.ns_type,
                     "cnsp_layout": LAYOUT, "cnsp_n_trials": len(rec.trials), "cnsp_recording": rec.key},
                    key="filename")
        self._write_neural(raw, rec.path, rec.datatype)  # last: its existence marks the recording as done
        log.info("%s: %d trials, %.1f s", rec.path.name, len(rec.trials), length)

    @staticmethod
    def _recording_events(rec: _Recording, raw: mne.io.BaseRaw, common: Dict[str, Any]) -> pd.DataFrame:
        sfreq = raw.info["sfreq"]
        rows = []
        for t in rec.trials:
            onset = round(t["onset"], 9)  # ns: sub-sample precision, as the adaptor gave it
            sample = int(round(t["onset"] * sfreq))
            own = {k: v for k, v in t["provenance"].items() if k not in common or common[k] != v}
            rows.append({"onset": onset, "duration": round(t["duration"], 9), "sample": sample, "trial_type": "trial",
                         "cnsp_kind": "trial", "cnsp_trial": t["trial"], "condition": t["condition"],
                         "cnsp_bads": json.dumps(t["bads"]),
                         "cnsp_provenance": json.dumps(own, default=_json_default) if own else NA, **t["factors"]})
            for st in t["stimuli"]:
                row = {"onset": onset, "duration": st["duration"], "sample": sample, "trial_type": STIMULUS,
                       "cnsp_kind": "stimulus", "cnsp_trial": t["trial"], "stim_name": st["name"],
                       "stim_modality": st["modality"], "role": st["role"], "stim_file": st.get("stim_file", NA)}
                row.update({f"stim_feature_{f}_file": p for f, p in st["features"].items()})
                rows.append(row)
        ann = raw.annotations
        for a_onset, a_duration, a_description in zip(ann.onset - raw.first_time, ann.duration, ann.description):
            rows.append({"onset": round(float(a_onset), 9), "duration": round(float(a_duration), 9),
                         "sample": int(round(float(a_onset) * sfreq)), "trial_type": str(a_description),
                         "cnsp_kind": "annotation"})
        df = pd.DataFrame(rows).sort_values("onset", kind="stable")
        df["cnsp_trial"] = df.cnsp_trial.map(lambda v: NA if pd.isna(v) else int(v))  # not 12.0 (NaN in other rows)
        cols = list(EVENT_COLUMNS)
        for c in cols:
            if c not in df:
                df[c] = NA
        features = sorted(c for c in df.columns if c.startswith("stim_feature_"))
        factors = sorted(c for c in df.columns if c not in cols and c not in features)
        return df[cols + factors + features].astype(object)


def _common(provenances: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The provenance fields (and values) every trial shares."""
    if not provenances:
        return {}
    first = provenances[0]
    return {k: v for k, v in first.items() if all(k in p and p[k] == v for p in provenances[1:])}
