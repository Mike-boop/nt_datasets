"""Validate li2025 (one 25 min trial per subject) on segments of the standardised data.

usage: li2025_validate.py <standardised dir> <out dir> <prep> [n_jobs] [seg_s] [subjects, e.g. 31,32]
The whole recording is high-passed at 0.1 Hz (and HFC/notch applied) once, then cut.
prep: comma-separated, any of raw (nothing else), hfc (homogeneous field correction, order 1, validation only),
      hfc2 (order 2), notch (50 Hz and 125 Hz harmonics).
Each trial is cut into seg_s segments (default 250 s; a last part of >= 100 s is kept), each with its own stimulus
name, so the low tier can cross-validate across segments and its per-segment offsets track drift over the session.
env LI_OFFSET (s, validation only): the audio heard at neural time t is taken from audio time t + LI_OFFSET
(> 0: the sound started before the shipped onset); zeros outside the audio.
"""
import json
import os
import sys
from pathlib import Path
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
import mne
import numpy as np

from cnsp_datasets.standardise.flat_sink import FlatSourceV1
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord
from cnsp_datasets.validate import group_by_subject, report, validate

std, out, prep = sys.argv[1:4]
prep = prep.split(",")
n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 2
SEG = float(sys.argv[5]) if len(sys.argv) > 5 else 250.0
only = {int(s) for s in sys.argv[6].split(",")} if len(sys.argv) > 6 else None
MIN_LAST = 100.0
OFFSET = float(os.environ.get("LI_OFFSET", "0"))
HP = 0.1  # Hz, high-pass of the whole recording before cutting segments
NOTCH = sorted(set(np.arange(50, 500, 50)) | set(np.arange(125, 500, 125)))


@lru_cache(maxsize=1)
def audio(stim):
    return stim.data_fn()


FNS = {}  # subject -> standardised loader


@lru_cache(maxsize=2)  # two validation threads, one subject each
def processed(subject):
    """Whole recording, preprocessed once (filtering per segment gives edge transients that correlate at lag 0)."""
    raw = FNS[subject]()
    raw.load_data(verbose="ERROR")
    if "hfc" in prep or "hfc2" in prep:
        raw.info["bads"] = sorted(set(raw.info["bads"]) | {"MEG062"})  # on the z-axis: undefined HFC basis
        projs = mne.preprocessing.compute_proj_hfc(raw.info, order=2 if "hfc2" in prep else 1, verbose="ERROR")
        raw.add_proj(projs).apply_proj(verbose="ERROR")
    raw.filter(HP, None, picks="mag", verbose="ERROR")  # removes the nT DC offsets of the raw OPMs
    if "notch" in prep:
        raw.notch_filter(NOTCH, picks="mag", verbose="ERROR")
    return raw


def neural(subject, t0, t1):
    def _loader():
        return processed(subject).copy().crop(t0, t1 - 1 / 1000)
    return _loader


def stimulus(stim, k, t0, t1):
    def _loader():
        a = audio(stim)
        i0, i1 = round((t0 + OFFSET) * a["fs"]), round((t1 + OFFSET) * a["fs"])
        seg = np.zeros((a["data"].shape[0], i1 - i0), dtype=a["data"].dtype)
        lo, hi = max(i0, 0), min(i1, a["data"].shape[1])
        seg[:, lo - i0:hi - i0] = a["data"][:, lo:hi]
        return {"fs": a["fs"], "data": seg}
    return StimulusRecord("audio", f"{stim.name}_seg{k}", _loader, True, "audio")


records = []
for r in FlatSourceV1(std, assume_first_attended=True).iter_trials():
    if only and r.subject not in only:
        continue
    stim = next(s for s in r.stimulus if s.feature_name == "audio")
    FNS[r.subject] = r.neural_data_fn
    head = r.neural_data_fn()
    dur = head.n_times / head.info["sfreq"]
    edges = list(np.arange(0, dur - SEG + 1e-9, SEG))
    bounds = [(t, t + SEG) for t in edges]
    if dur - bounds[-1][1] >= MIN_LAST:
        bounds.append((bounds[-1][1], dur))
    for k, (t0, t1) in enumerate(bounds, 1):
        records.append(TrialRecord(r.subject, 1, k, r.condition, "meg", [stimulus(stim, k, t0, t1)],
                                   neural(r.subject, t0, t1)))
print(len(records), "segments", flush=True)
os.makedirs(out, exist_ok=True)
res = validate(group_by_subject(records, None, 0), "mag", None, n_jobs, 0, ["low", "mlr", "brainstem"])
res["config"].update(dataset="li2025", preprocessing=f"{prep} (validation only)", segment_s=SEG,
                     stimulus_offset_s=OFFSET)
report.save(res, f"{out}/validation.json", out)
print(json.dumps(res["summary"], indent=1))
