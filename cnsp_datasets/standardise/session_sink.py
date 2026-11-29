"""
The session layout (docs/FORMAT.md, "Session layout"): the default format with one neural file per recording
session instead of one per trial, for datasets with thousands of short trials. Opt-in (dataset.json
`"layout": "session"`, or `format_dataset(..., layout="session")`).

The trials are the same TrialRecords the default sink gets (cut, drift-corrected and resampled by the adaptor) and
are concatenated in the order they arrive, one file per (subject, session, task, montage):

    sub-<sub>/ses-<ses>/<datatype>/sub-<sub>_ses-<ses>_task-<task>[_acq-<acq>]_<datatype>.vhdr|.fif
        ..._<datatype>.json   RecordingType epoched (all trials equally long; EpochLength) or discontinuous,
                              CnspLayout "session", CnspNTrials, Provenance (the fields every trial shares)
        ..._channels.tsv      status bad if the channel is bad in any trial (each trial's own: events.tsv)
        ..._events.tsv        cnsp_kind "trial": one row per trial (onset, duration, sample, cnsp_trial, condition,
                              the factors, cnsp_bads, cnsp_provenance: the trial's provenance fields that differ);
                              "stimulus" rows as in the default format, at the trial's onset; "annotation" rows (the
                              trial's own annotations); "boundary" rows (BAD boundary / EDGE boundary at each
                              trial start after the first, as mne.concatenate_raws marks a join)
    events.json (root)        descriptions and CnspType of the events.tsv columns (factor types)

Samples are copied, not resampled: a trial read back from the session file equals the trial written by the
default sink. Trials of one session file must share channels, types, positions, rate and filters (else ValueError);
bad channels and provenance may differ per trial. A session is buffered in memory (float64, as written) until the
next (subject, session) starts or finalize(); a resumed run skips sessions whose file exists (the unit of resuming
is the session). cnsp_datasets.reader reads both layouts and yields the same per-trial records.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mne
import numpy as np
import pandas as pd

from cnsp_datasets.standardise.default_sink import (
    DATATYPES, DefaultSink, FACTORS, NA, RESERVED_FACTORS, STIMULUS, _clip_annotations, _json_default, _provenance,
    _read_tsv, _upsert_tsv, _write_json, _write_tsv, check_factors, check_task, datatype_and_acq, subject_label,
    to_camel,
)
from cnsp_datasets.standardise.trial_record import TrialRecord

log = logging.getLogger(__name__)

LAYOUT = "session"
BOUNDARIES = ("BAD boundary", "EDGE boundary")  # MNE's marks of a join (filters and epochs respect them)
# events.tsv columns of the session layout, in order (then factors, then stim_feature_*); factors must not reuse them
EVENT_COLUMNS = ("onset", "duration", "sample", "trial_type", "cnsp_kind", "cnsp_trial", "condition", "cnsp_bads",
                 "cnsp_provenance", "stim_name", "stim_modality", "role", "stim_file")
EVENTS_JSON = {
    "sample": {"Description": "onset in samples of the file (exact; onset is rounded to 1 us)"},
    "cnsp_kind": {"Description": "trial (one per trial), stimulus, annotation (the trial's own) or boundary",
                  "Levels": {"trial": "a trial", "stimulus": "a stimulus of a trial, at the trial's onset",
                             "annotation": "an annotation of the trial", "boundary": "a join between two trials"}},
    "cnsp_trial": {"Description": "trial number (the run of the default per-trial layout)"},
    "condition": {"Description": "the trial's condition label"},
    "cnsp_bads": {"Description": "the trial's bad channels (JSON list)"},
    "cnsp_provenance": {"Description": "the trial's provenance fields that differ from the sidecar's (JSON)"},
}


@dataclass
class _Session:
    """One session file being collected."""
    path: Path
    datatype: str
    acq: Optional[str]
    task: str
    ns_type: str
    info: Optional[mne.Info] = None
    data: List[np.ndarray] = field(default_factory=list)
    n_times: int = 0
    trials: List[Dict[str, Any]] = field(default_factory=list)     # one per trial: row, stimuli, annotations
    provenance: List[Dict[str, Any]] = field(default_factory=list)
    numbers: set = field(default_factory=set)                       # trial numbers seen
    broken: bool = False                                            # a trial failed: the session is not written


class SessionSink(DefaultSink):
    """DefaultSink writing one neural file per session (module docstring)."""

    def __init__(self, save_directory, dataset_name: Optional[str] = None, default_task: Optional[str] = None,
                 adaptor_options: Optional[dict] = None, metadata: Optional[dict] = None, overwrite: bool = False,
                 preprocessing: Optional[str] = None, description: Optional[dict] = None):
        super().__init__(save_directory, dataset_name, default_task, adaptor_options, metadata, overwrite,
                         preprocessing, {**(description or {}), "CnspLayout": LAYOUT})
        self._open: Dict[Path, _Session] = {}
        self._flushed: set = set()

    # -- public ---------------------------------------------------------------------------------------------------

    def neural_path(self, record: TrialRecord) -> Path:
        """The session file the trial goes into."""
        sub, ses = subject_label(record.subject), f"{int(record.session):03d}"
        task = check_task(record.task or self.default_task)
        datatype, acq = datatype_and_acq(record.ns_type)
        stem = f"sub-{sub}_ses-{ses}_task-{to_camel(task)}" + (f"_acq-{acq}" if acq else "")
        return self.root / f"sub-{sub}" / f"ses-{ses}" / datatype / f"{stem}_{datatype}.{DATATYPES[datatype]}"

    def exists(self, record: TrialRecord) -> bool:
        """True if the trial's session file was written already (and overwrite is off)."""
        return not self.overwrite and self.neural_path(record).exists()

    def finalize(self) -> None:
        for path in list(self._open):
            self._flush(path)
        super().finalize()

    # -- one trial -------------------------------------------------------------------------------------------------

    def _save(self, record: TrialRecord) -> bool:
        path = self.neural_path(record)
        if path in self._flushed:
            raise ValueError(f"{path.name}: a trial arrived after its session was written; the adaptor must yield "
                             "the trials of a (subject, session) together")
        if path not in self._open and self.exists(record):
            return False
        sub, ses = path.parents[2].name, path.parents[1].name
        for other in [p for p in self._open if (p.parents[2].name, p.parents[1].name) != (sub, ses)]:
            self._flush(other)  # a new (subject, session) started
        session = self._open.get(path)
        if session is None:
            datatype, acq = datatype_and_acq(record.ns_type)
            session = _Session(path, datatype, acq, check_task(record.task or self.default_task), record.ns_type)
            self._open[path] = session
        original = str(record.subject)
        try:
            clash = (RESERVED_FACTORS | set(EVENT_COLUMNS)) & set(record.factors)
            if clash:
                raise ValueError(f"factor names {sorted(clash)} are reserved (reader or events.tsv columns)")
            factor_types = check_factors(record.factors)
            if self._participants.get(sub, original) != original:
                raise ValueError(f"subjects {self._participants[sub]!r} and {original!r} both map to {sub}")
            if int(record.trial) in session.numbers:
                raise ValueError(f"{path.name}: trial {record.trial} given twice")
            self._add_trial(session, record, factor_types)
        except Exception:
            session.broken = True  # any failed trial: the session is not written, so a rerun redoes it whole
            raise
        if sub not in self._participants:
            _upsert_tsv(self.root / "participants.tsv",
                        {"participant_id": sub, "original_label": original,
                         "label_type": "int" if isinstance(record.subject, (int, np.integer)) else "str"},
                        key="participant_id")
            self._participants[sub] = original
        return True

    def _add_trial(self, session: _Session, record: TrialRecord, factor_types: Dict[str, str]) -> None:
        path = session.path
        raw, clipped = _clip_annotations(record.neural_data)
        if clipped:
            log.warning("%s trial %s: %d annotation(s) clipped to the recording (%d past its end dropped)",
                        path.name, record.trial, clipped["truncated"] + clipped["dropped"], clipped["dropped"])
        self._check_info(session, raw, record)
        stimuli = self._save_stimuli(record)
        self._events_json(factor_types)
        start = session.n_times
        session.data.append(raw.get_data())
        session.n_times += raw.n_times
        ann = raw.annotations
        session.trials.append({
            "row": {"cnsp_trial": int(record.trial), "start": start, "n_times": raw.n_times,
                    "condition": record.condition, "bads": sorted(raw.info["bads"]), **record.factors},
            "stimuli": stimuli,
            "annotations": list(zip(ann.onset - raw.first_time, ann.duration, ann.description)),
            "clipped": clipped,
        })
        session.provenance.append(_provenance(raw))
        session.numbers.add(int(record.trial))

    @staticmethod
    def _check_info(session: _Session, raw: mne.io.BaseRaw, record: TrialRecord) -> None:
        """The first trial sets the file's info; later trials must match it (bads aside)."""
        if session.info is None:
            session.info = raw.info.copy()
            return
        a, b = session.info, raw.info
        problems = []
        if a.ch_names != b.ch_names:
            problems.append("channel names")
        elif [c["kind"] for c in a["chs"]] != [c["kind"] for c in b["chs"]] or \
                [c["coil_type"] for c in a["chs"]] != [c["coil_type"] for c in b["chs"]]:
            problems.append("channel types")
        elif not np.allclose([c["loc"] for c in a["chs"]], [c["loc"] for c in b["chs"]], equal_nan=True):
            problems.append("positions")
        for key in ("sfreq", "highpass", "lowpass"):
            if a[key] != b[key]:
                problems.append(key)
        ta, tb = a["dev_head_t"], b["dev_head_t"]
        if (ta is None) != (tb is None) or (ta is not None and not np.allclose(ta["trans"], tb["trans"])):
            problems.append("dev_head_t")
        if problems:
            raise ValueError(f"{session.path.name}: trial {record.trial} differs from the session's first trial in "
                             f"{', '.join(problems)}; such trials cannot share a session file (use the default "
                             "layout)")

    def _events_json(self, factor_types: Dict[str, str]) -> None:
        """Root events.json (inherited by every events.tsv): the session columns and each factor's CnspType."""
        path = self.root / "events.json"
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(EVENTS_JSON)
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

    # -- one session -----------------------------------------------------------------------------------------------

    def _flush(self, path: Path) -> None:
        session = self._open.pop(path)
        self._flushed.add(path)
        if session.broken:
            log.error("session %s not written: one of its trials failed (see above); %d trials dropped", path.name,
                      len(session.trials))
            self.failed.append(f"session {path.name} (a trial failed; {len(session.trials)} other trials not written)")
            self.n_saved -= len(session.trials)
            return
        try:
            self._write_session(session)
        except Exception:
            log.exception("could not write session %s", path)
            self.failed.append(f"session {path.name} ({len(session.trials)} trials)")
            self.n_saved -= len(session.trials)

    def _write_session(self, s: _Session) -> None:
        sfreq = s.info["sfreq"]
        common = _common(s.provenance)
        bads = sorted(set().union(*(t["row"]["bads"] for t in s.trials)))
        info = s.info.copy()
        info["bads"] = bads
        with info._unlock():
            info["description"] = json.dumps(common, default=_json_default) if common else None
        raw = mne.io.RawArray(np.concatenate(s.data, axis=1), info, verbose="ERROR")
        s.data.clear()
        rows = self._session_events(s, common)
        ann = rows[rows.cnsp_kind.isin(["annotation", "boundary"])]
        trials = rows[rows.cnsp_kind == "trial"]
        raw.set_annotations(mne.Annotations(
            np.r_[ann.onset.values, trials.onset.values], np.r_[ann.duration.values, trials.duration.values],
            np.r_[ann.trial_type.astype(str).values, [f"trial/{t}" for t in trials.cnsp_trial]]), verbose="ERROR")

        out_dir = s.path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = s.path.name.rsplit("_", 1)[0]
        lengths = {t["row"]["n_times"] for t in s.trials}
        record = TrialRecord(0, 0, 0, NA, s.ns_type, [], lambda: raw, task=s.task)  # for the inherited sidecar
        sidecar = self._sidecar(raw, record, s.task, s.datatype)
        sidecar.pop("CnspCondition")
        sidecar.update(RecordingType="epoched" if len(lengths) == 1 else "discontinuous",
                       CnspLayout=LAYOUT, CnspNTrials=len(s.trials))
        if len(lengths) == 1:
            sidecar["EpochLength"] = lengths.pop() / sfreq
        clipped = [t["row"]["cnsp_trial"] for t in s.trials if t["clipped"]]
        if clipped:
            sidecar["CnspAnnotationsClippedTrials"] = clipped
        _write_json(out_dir / f"{stem}_{s.datatype}.json", sidecar)
        _write_tsv(out_dir / f"{stem}_channels.tsv", self._channels(raw))
        _write_tsv(out_dir / f"{stem}_events.tsv", rows)
        sub, ses = s.path.parents[2].name[4:], s.path.parents[1].name[4:]
        if s.datatype in ("eeg", "ieeg"):
            self._electrodes(raw, out_dir, sub, ses, s.acq, s.datatype)
        else:
            self._meg_sensors(raw, out_dir, sub, ses, s.acq)
        _upsert_tsv(s.path.parents[1] / f"sub-{sub}_ses-{ses}_scans.tsv",
                    {"filename": f"{s.datatype}/{s.path.name}", "task": s.task, "ns_type": s.ns_type,
                     "cnsp_layout": LAYOUT, "cnsp_n_trials": len(s.trials)}, key="filename")
        self._write_neural(raw, s.path, s.datatype)  # last: its existence marks the session as done
        log.info("%s: %d trials, %.1f s", s.path.name, len(s.trials), raw.n_times / sfreq)

    @staticmethod
    def _session_events(s: _Session, common: Dict[str, Any]) -> pd.DataFrame:
        sfreq = s.info["sfreq"]
        rows = []
        for t, prov in zip(s.trials, s.provenance):
            r = t["row"]
            onset = r["start"] / sfreq
            own = {k: v for k, v in prov.items() if k not in common or common[k] != v}
            factors = {k: v for k, v in r.items() if k not in ("cnsp_trial", "start", "n_times", "condition", "bads")}
            rows.append({"onset": round(onset, 6), "duration": round(r["n_times"] / sfreq, 6), "sample": r["start"],
                         "trial_type": "trial", "cnsp_kind": "trial", "cnsp_trial": r["cnsp_trial"],
                         "condition": r["condition"], "cnsp_bads": json.dumps(r["bads"]),
                         "cnsp_provenance": json.dumps(own, default=_json_default) if own else NA, **factors})
            if r["start"] > 0:
                rows += [{"onset": round(onset, 6), "duration": 0.0, "sample": r["start"], "trial_type": b,
                          "cnsp_kind": "boundary", "cnsp_trial": r["cnsp_trial"]} for b in BOUNDARIES]
            for st in t["stimuli"]:
                row = {"onset": round(onset, 6), "duration": st["duration"], "sample": r["start"],
                       "trial_type": STIMULUS, "cnsp_kind": "stimulus", "cnsp_trial": r["cnsp_trial"],
                       "stim_name": st["name"], "stim_modality": st["modality"], "role": st["role"],
                       "stim_file": st.get("stim_file", NA)}
                row.update({f"stim_feature_{f}_file": p for f, p in st["features"].items()})
                rows.append(row)
            for a_onset, a_duration, a_description in t["annotations"]:
                rows.append({"onset": round(onset + float(a_onset), 6), "duration": round(float(a_duration), 6),
                             "sample": r["start"] + int(round(float(a_onset) * sfreq)),
                             "trial_type": str(a_description), "cnsp_kind": "annotation",
                             "cnsp_trial": r["cnsp_trial"]})
        df = pd.DataFrame(rows)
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

