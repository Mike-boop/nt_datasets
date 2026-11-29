"""
Shared code for the Maddox / Polonenko lab datasets (polonenko2021/2024/2025/2026, stoll2025, shan2024).

All were recorded with the same setup: expyfun with sound-card triggers (sample-locked to the audio), BrainVision
(actiCHamp, EP-PreAmp for the subcortical montage) and ER-2 insert earphones with ~11-inch tubes. Stimuli are
expyfun hdf5 files (`read_hdf5`: datasets under `expyfun/key_<name>`).

Timing used here:
- onset = start marker + acoustic tube delay (sound at the eardrum);
- drift = mean over a recording's trials of (end - start marker) / nominal - 1 (> 0: the EEG counts more samples
  per audio second; same convention as cnsp_datasets.standardise.clock);
- trials are skipped when a recording pause (New Segment) falls inside them or the recording ends before them;
- one resample per trial: zero-phase anti-alias FIR at the native rate, then one quintic-spline evaluation on the
  drift-corrected output grid (plain decimation for integer factors without drift).

Continuous layout (docs/FORMAT.md): `recording_ref` gives a trial its RecordingRef and `recording_loader` the whole
recording (`load_recording`); `trigger_provenance` is the provenance both layouts record.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, List, Sequence, Tuple

import h5py
import mne
import numpy as np

from cnsp_datasets.standardise.clock import resample_on_audio_clock
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import RecordingRef

TUBE_DELAY = 11 * 25.4e-3 / 343.0  # s, 11-inch ER-2 tubes (authors' code: 0.81 ms)
PAD = 0.05  # s of EEG kept on both sides of a trial while filtering (filter edges)


@dataclass
class MarkedTrial:
    start: int                # 0-based sample of the start marker (S 1)
    bits: Tuple[int, ...]     # trial ID stamped after the start marker (S 4 = 0, S 8 = 1)
    end: int | None = None    # the next end marker (S 2), if any before the next start


@dataclass
class Recording:
    trials: List[MarkedTrial]
    boundaries: List[int]     # samples where a new segment starts (recording paused; MNE joins without a gap)
    n_times: int
    sfreq: float

    def usable(self, trial: MarkedTrial, n: int) -> bool:
        """Whether n samples from the trial's start are recorded without a pause and before the end."""
        return trial.start + n + int(PAD * self.sfreq) < self.n_times and not any(
            trial.start < b <= trial.start + n for b in self.boundaries)

    def drift(self, nominal: float) -> float:
        """
        Clock drift from the start/end pairs that span `nominal` EEG samples (+-0.1%) without a pause:
        mean((end - start) / nominal) - 1.
        """
        ratios = [(t.end - t.start) / nominal for t in self.trials
                  if t.end is not None and abs(t.end - t.start - nominal) < 1e-3 * nominal
                  and self.usable(t, t.end - t.start)]
        return float(np.mean(ratios) - 1)


def read_recording(vhdr: str, ids_before_start: bool = False) -> Recording:
    """
    Start/end markers, trial-ID bits and segment boundaries of a BrainVision recording (.vmrk text only).

    ids_before_start: the ID bits are stamped before each start marker (stoll2025 exp2) instead of after it.
    """
    trials, boundaries, pending = [], [], ()
    with open(vhdr[:-5] + ".vmrk", encoding="utf-8") as f:
        markers = [line.split("=", 1)[1].split(",")[:3] for line in f if line.startswith("Mk")]
    for kind, desc, sample in markers:
        sample = int(sample) - 1
        if kind == "New Segment" and sample > 0:
            boundaries.append(sample)
        elif desc == "S  1":
            trials.append(MarkedTrial(sample, pending))
            pending = ()
        elif desc in ("S  4", "S  8"):
            bit = (int(desc == "S  8"),)
            if ids_before_start:
                pending += bit
            elif trials:
                trials[-1].bits += bit
        elif desc == "S  2" and trials and trials[-1].end is None:
            trials[-1].end = sample
    raw = _raw(vhdr)
    return Recording(trials, boundaries, raw.n_times, raw.info["sfreq"])


def bits_to_ints(bits: Sequence[int], widths: Sequence[int]) -> List[int]:
    """Split a bit sequence (most significant first, as expyfun.decimals_to_binary) into integers."""
    out, i = [], 0
    for w in widths:
        out.append(int("".join(map(str, bits[i:i + w])) or "0", 2))
        i += w
    return out


def read_expyfun(path: str, key: str) -> np.ndarray:
    """One entry of an expyfun hdf5 file (written by expyfun.io.write_hdf5)."""
    with h5py.File(path, "r") as f:
        return f[f"expyfun/key_{key}"][()]


@lru_cache(maxsize=4)
def _raw(vhdr: str) -> mne.io.BaseRaw:
    return mne.io.read_raw_brainvision(vhdr, preload=False, verbose="ERROR")


def recording_sfreq(vhdr: str) -> float:
    """Sample rate of a BrainVision recording (header only)."""
    return _raw(vhdr).info["sfreq"]


def load_trial(vhdr: str, onset: float, duration: float, sfreq_out: float | None = None, drift: float = 0.0,
               picks: List[str] | None = None) -> mne.io.RawArray:
    """
    One trial of a BrainVision recording on the audio clock (cnsp_datasets.standardise.clock).

    onset: trial start in EEG samples (may be fractional, e.g. marker + tube delay); duration: seconds.
    sfreq_out: output rate (None keeps the native rate; never upsampled). drift: see module docstring (0 = off).
    Raises if the trial runs outside the recording.
    """
    raw = _raw(vhdr)
    sfreq = raw.info["sfreq"]
    sfreq_out = sfreq if sfreq_out is None else min(sfreq_out, sfreq)
    n_out = int(np.ceil(round(duration * sfreq_out, 6)))
    picks = raw.ch_names if picks is None else picks
    data = resample_on_audio_clock(lambda a, b: raw.get_data(picks=picks, start=a, stop=b), raw.n_times, sfreq,
                                   onset, n_out, drift, sfreq_out, strict=True, label=vhdr)
    info = mne.create_info(picks, sfreq_out, "eeg")
    return mne.io.RawArray(data, info, verbose="ERROR")


CHUNK = 60.0  # s of output per resampling step of a whole recording (bounds memory; the result is the same)


def load_recording(vhdr: str, sfreq_out: float | None = None, boundaries: Sequence[int] = ()) -> mne.io.RawArray:
    """
    A whole BrainVision recording at sfreq_out (None: native; never upsampled), as recorded: no drift correction,
    output sample k at native sample k * sfreq / sfreq_out (the anti-alias FIR of load_trial). With an integer
    rate ratio (10 kHz -> 1 kHz) every output sample is a filtered native sample, so processing in chunks gives
    the same result as one pass; otherwise chunk edges differ at spline precision. The recording's markers are kept as annotations, and every
    pause (`boundaries`, native samples) is marked BAD boundary + EDGE boundary as mne.concatenate_raws marks a join.
    """
    raw = _raw(vhdr)
    sfreq = raw.info["sfreq"]
    sfreq_out = sfreq if sfreq_out is None else min(sfreq_out, sfreq)
    step = sfreq / sfreq_out
    n_out = int(np.floor((raw.n_times - 1) / step)) + 1
    chunk = int(CHUNK * sfreq_out)
    parts = [resample_on_audio_clock(lambda a, b: raw.get_data(start=a, stop=b), raw.n_times, sfreq, k * step,
                                     min(chunk, n_out - k), 0.0, sfreq_out, strict=True, label=vhdr)
             for k in range(0, n_out, chunk)]
    out = mne.io.RawArray(np.concatenate(parts, axis=1), mne.create_info(raw.ch_names, sfreq_out, "eeg"),
                          verbose="ERROR")
    ann = raw.annotations
    b = np.asarray(boundaries, float) / sfreq
    out.set_annotations(mne.Annotations(
        np.r_[ann.onset - raw.first_time, b, b], np.r_[ann.duration, np.zeros(2 * len(b))],
        np.r_[ann.description, ["BAD boundary"] * len(b), ["EDGE boundary"] * len(b)]), verbose="ERROR")
    return out


# raw -> extra provenance fields (or None), applied in place to every trial and recording (gain, positions)
Transform = Callable[[mne.io.BaseRaw], Dict | None]


def trigger_provenance(drift: float, applied: bool, per: str = "run", onset_note: str = "") -> dict:
    """
    Provenance of a trial (docs/FORMAT.md): sound-card triggers, the recording's drift (per `per`, e.g. "run") and
    whether it is applied. onset_note: appended to the onset note (e.g. how the tube delay was checked).
    """
    onset_note = f" ({onset_note})" if onset_note else ""
    return json.loads(provenance(
        "hw_trigger", "hardware (expyfun sound-card triggers; paper and authors' code)",
        f"onset = S 1 marker + 0.81 ms ER-2 tube delay{onset_note}; drift per {per} from S 2 - S 1 "
        + ("(applied)" if applied else "(not applied)"), drift_ppm=round(drift * 1e6, 3), jitter_ms=0.0))


def run_drift(rec: Recording, nominal: float, apply: bool, per: str = "run", onset_note: str = ""):
    """
    (measured drift, drift to apply: measured or 0, the trials' provenance) of one recording, from the start/end
    pairs spanning `nominal` samples (Recording.drift).
    """
    measured = rec.drift(nominal)
    return measured, measured if apply else 0.0, trigger_provenance(measured, apply, per, onset_note)


def _transformed(raw: mne.io.BaseRaw, prov: dict, transform: Transform | None) -> mne.io.BaseRaw:
    """raw with the transform applied; info['description'] = prov plus the fields the transform returns."""
    extra = transform(raw) if transform is not None else None
    prov = {**prov, **(extra or {})}
    raw.info["description"] = json.dumps(prov) if prov else None
    return raw


def trial_loader(vhdr: str, onset: float, duration: float, sfreq_out: float | None, drift: float, prov: dict,
                 transform: Transform | None = None):
    """neural_data_fn of one trial (load_trial), its provenance (plus the transform's fields) in info['description']."""

    def _loader():
        return _transformed(load_trial(vhdr, onset, duration, sfreq_out, drift), prov, transform)

    return _loader


def recording_loader(vhdr: str, sfreq_out: float | None, boundaries: Sequence[int] = (),
                     transform: Transform | None = None):
    """RecordingRef.data_fn: the whole recording (load_recording), the transform's fields in info['description']."""

    def _loader():
        return _transformed(load_recording(vhdr, sfreq_out, boundaries), {}, transform)

    return _loader


def bids_run(vhdr: str) -> int:
    """The BIDS run of a recording's file name (1 if it has none)."""
    found = re.search(r"_run-(\d+)_", os.path.basename(vhdr))
    return int(found.group(1)) if found else 1


def recording_ref(vhdr: str, start: float, duration: float, drift: float, data_fn: Callable[[], mne.io.BaseRaw],
                  sfreq: float, per: str = "run", onset_note: str = "") -> RecordingRef:
    """
    RecordingRef of the trial whose S 1 marker is native sample `start` (continuous layout): onset = start + tube
    delay in s, the recording's drift estimate (recorded, not applied). per, onset_note: as trigger_provenance.
    """
    return RecordingRef(key=os.path.basename(vhdr), run=bids_run(vhdr), data_fn=data_fn,
                        onset=(start + TUBE_DELAY * sfreq) / sfreq, duration=duration, drift=drift,
                        provenance=trigger_provenance(drift, False, per, onset_note))


def expyfun_loader(path: str, key: str, fs_key: str | None = "fs", fs: int | None = None, invert: bool = False):
    """
    data_fn returning {'fs', 'data' (n_channels, n_times) float32} for one hdf5 entry. invert: the stimulus was
    played with inverted polarity (audio negated; for 'anm', whose rows are the two polarities, rows swapped).
    """

    def _loader() -> Dict:
        data = np.atleast_2d(read_expyfun(path, key)).astype(np.float32)
        if invert:
            data = data[::-1].copy() if key == "anm" else -data
        rate = fs if fs is not None else int(np.ravel(read_expyfun(path, fs_key))[0])
        return {"fs": rate, "data": data}

    return _loader


def pulse_loader(path: str, n_times: int, fs: int, key: str = "pinds"):
    """data_fn for a pulse train (uint8: 1 at each pulse index, else 0) at the audio rate."""

    def _loader() -> Dict:
        train = np.zeros((1, n_times), np.uint8)  # 0/1: 4x smaller than float32
        train[0, np.ravel(read_expyfun(path, key)).astype(int)] = 1
        return {"fs": fs, "data": train}

    return _loader
