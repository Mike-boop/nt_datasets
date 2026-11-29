"""
Base adaptor of the Stanford NMED datasets (Kaneshiro lab, EGI GES 300 with 128-channel HydroCel nets): raw
continuous recordings (X electrodes x time in uV, row 129 the all-zero vertex reference; fs; DIN_1 triggers), no
stimulus audio (commercial music, not published).

Trial = one stimulus presentation, cut from the audio onset for the stimulus' documented length. Onset and drift
come from the click triggers (clicks.py): onset = first click after the trial trigger - 1 s; the recording's
audio-vs-EEG drift (common slope of all its clicks) is corrected by default in the single resample
(clock.crop_on_audio_clock; at the native rate). Subclasses give the recordings, the trial codes and their
stimuli. Bad channels: 1-40 Hz SD (median over 10 s windows of each whole recording) > BAD_RATIO x or
< 1/BAD_RATIO of the median channel's, listed in info["bads"] (kept in the data); peripheral channels (physio hook)
flat below PERIPHERAL_FLAT_V.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from abc import abstractmethod
from typing import Callable, Iterator

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from cnsp_datasets.datasets.nmed_base.clicks import (DIN_FS, Presentation, pooled_drift, presentations, read_din,
                                                     read_vars, var_shape)
from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.clock import crop_on_audio_clock
from cnsp_datasets.standardise.iohelpers import mark_bads
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

log = logging.getLogger(__name__)

N_EEG = 128
REF = "VREF"  # electrode 129 (Cz position), the recording reference: an all-zero row in X
UV = 1e-6
BAD_RATIO = 5.0
BAD_WINDOW_S = 10.0
PERIPHERAL_FLAT_V = 10e-6  # 0.1-40 Hz SD below this: a disconnected peripheral channel
DRIFT = ("clicks", "none")
GAPS = ("cut", "keep")
TRIGGER = ("hardware (README: a click on the second audio channel, not played, wired to the EGI digital input, 1 s "
           "into the audio and every 60 s after; the trial codes from the presentation software are not used for "
           "timing)")
REFERENCE = "Cz (EGI vertex reference VREF, electrode 129; kept as the all-zero channel VREF)"
POSITIONS = "GSN-HydroCel-129 template (MNE), Cz renamed VREF"
STIMULUS_UNAVAILABLE = ("not published: commercial music (see README.md for how to obtain the recordings); trials "
                        "carry no stimulus")


@dataclass(frozen=True)
class Stimulus:
    """What a trial code played: name, length (s, audio clock), condition label, factors, length source."""
    name: str
    duration_s: float
    condition: str
    factors: dict = field(default_factory=dict)
    duration_source: str = ""


@dataclass(frozen=True)
class Recording:
    """One raw file: subject (original label), recording label (from the file name), path."""
    subject: str
    label: str
    path: str


class NmedAdaptor(BaseAdaptor):
    """
    Shared parse/load of the NMED raw files. Subclasses set FS, NOTES, STIMULI (trial code -> Stimulus), optionally
    KNOWN_INCOMPLETE ((subject, recording label, code) of presentations cut short by the end of a recording), and
    implement recordings(). Options: drift "clicks" (default: correct the recording's click-measured drift) or
    "none"; playback_gaps "cut" (default: a trial whose clicks show the audio stalling ends at the last click before
    the stall) or "keep" (whole trial; the part after the stall lags the audio); audio_dir: hook for a local copy
    of the stimulus audio (not implemented: must stay None).
    """
    FS: float = 1000.0
    NOTES: str = ""
    STIMULI: dict[int, Stimulus] = {}
    KNOWN_INCOMPLETE: set = set()
    # (subject, recording label) -> reference note, for recordings shipped re-referenced (row 129 not zero)
    REREFERENCED: dict = {}

    def __init__(self, download_dir: str, drift: str = "clicks", playback_gaps: str = "cut",
                 audio_dir: str | None = None):
        super().__init__(download_dir)
        self.drift = self.choice("drift", drift, DRIFT)
        self.playback_gaps = self.choice("playback_gaps", playback_gaps, GAPS)
        # Hook for later: stimuli read from a local copy of the (purchased) audio, e.g. <audio_dir>/<name>.wav,
        # as StimulusRecords of each trial. Not implemented (notes.md, README.md).
        self.require(audio_dir is None, "audio_dir: reading local stimulus audio is not implemented yet (notes.md)")
        self.audio_dir = audio_dir

    @abstractmethod
    def recordings(self) -> list[Recording]:
        """The raw files, in recording order within each subject."""

    def trial_factors(self, rec: Recording, sid: int) -> dict:
        """Factors of a trial beyond the stimulus' own (e.g. the listen); default none."""
        return {}

    def stimuli(self, sid: int) -> list[StimulusRecord]:
        """Stimuli of a trial (default none: the audio is not published)."""
        return []

    def physio(self, rec: Recording) -> tuple | None:
        """Peripheral channels recorded alongside: (path, ((variable, channel name, MNE type), ...)); default None."""
        return None

    @property
    def trial_codes(self) -> set[int]:
        """Trigger codes that start a trial (default: the STIMULI keys)."""
        return set(self.STIMULI)

    def stimulus_id(self, pres: list[Presentation], i: int) -> int:
        """STIMULI key of presentation i of a recording (default: its trigger code)."""
        return pres[i].code

    def check_presentations(self, rec: Recording, pres: list[Presentation]) -> None:
        """Dataset-specific checks of a recording's trials (e.g. against an assignment table); default none."""

    def parse(self) -> Iterator[TrialRecord]:
        trial_no: dict[str, int] = {}
        for rec in self.recordings():
            pres = presentations(read_din(rec.path), self.trial_codes, label=rec.path)
            self.require(pres, f"{rec.path}: no trial triggers")
            self.check_presentations(rec, pres)
            drift_rec = pooled_drift(pres)
            applied = drift_rec if self.drift == "clicks" and drift_rec is not None else 0.0
            n_times = _n_times(rec.path)
            physio = self.physio(rec)
            for i, p in enumerate(pres):
                sid = self.stimulus_id(pres, i)
                stim = self.STIMULI[sid]
                onset = p.onset_ms(applied * 1e-6) * self.FS / DIN_FS
                n_out = int(round(stim.duration_s * self.FS))
                if p.gaps:
                    log.warning("%s: trial %s: audio stalled by %s ms after %s s (clicks); %s", rec.path, p.code,
                                p.gaps[0][1], p.gaps[0][0], self.playback_gaps)
                    if self.playback_gaps == "cut":  # keep the part up to the last click before the gap
                        n_out = min(n_out, int(round(p.gaps[0][0] * self.FS)))
                end = onset + n_out * (1 + applied * 1e-6)
                if end > n_times:
                    self.require((rec.subject, rec.label, sid) in self.KNOWN_INCOMPLETE,
                                 f"{rec.path}: trial {p.code} ends {(end - n_times) / self.FS:.1f} s after the "
                                 "recording")
                    log.warning("%s: trial %s is incomplete (known; skipped)", rec.path, p.code)
                    continue
                trial_no[rec.subject] = trial_no.get(rec.subject, 0) + 1
                yield self._record(rec, p, sid, stim, trial_no[rec.subject], onset, n_out, drift_rec, applied,
                                   physio)

    def _record(self, rec: Recording, p: Presentation, sid: int, stim: Stimulus, trial: int, onset: float,
                n_out: int, drift_rec: float | None, applied: float, physio: tuple | None) -> TrialRecord:
        drift_trial, _, resid_sd = p.fit()
        stimuli = self.stimuli(sid)
        reference = self.REREFERENCED.get((rec.subject, rec.label), REFERENCE)
        description = provenance(
            "hw_trigger", TRIGGER, self.NOTES,
            drift_ppm=_r(drift_trial if drift_trial is not None else drift_rec),
            jitter_ms=_r(resid_sd), validation_tier="none", drift_corrected_ppm=_r(applied),
            drift_recording_ppm=_r(drift_rec), drift_trial_ppm=_r(drift_trial), click_residual_sd_ms=_r(resid_sd),
            onset_method="first 128 click after the trial trigger - 1 s (audio clock)",
            onset_ms=_r(p.onset_ms(applied * 1e-6)), onset_sample=_r(onset), trigger_code=p.code,
            trigger_ms=p.trigger_ms, trigger_lead_ms=_r(p.trigger_lead_ms), clicks_ms=list(p.clicks_ms),
            playback_gaps=[list(g) for g in p.gaps], playback_gap_handling=self.playback_gaps if p.gaps else None,
            n_clicks=len(p.clicks_ms), dropped_clicks_ms=list(p.dropped_ms), stimulus_name=stim.name,
            stimulus_duration_s=stim.duration_s,
            stimulus_duration_source=stim.duration_source,
            stimulus_unavailable=None if stimuli else STIMULUS_UNAVAILABLE,
            participant=rec.subject, recording=rec.label, file=os.path.basename(rec.path), reference=reference,
            units_as_shipped="uV (float, Net Station export), read into V", positions=POSITIONS)
        return TrialRecord(
            subject=rec.subject, session=1, trial=trial, condition=stim.condition, ns_type="eeg", stimulus=stimuli,
            factors={"stimulus_id": sid, **stim.factors, **self.trial_factors(rec, sid)},
            neural_data_fn=_eeg_loader(rec.path, self.FS, onset, n_out, applied * 1e-6, description, physio,
                                       reference == REFERENCE))


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(float(x), nd)


@lru_cache(maxsize=None)
def _n_times(path: str) -> int:
    """Samples of a raw file (from the header, without reading X)."""
    return int(var_shape(path, "X")[1])


@lru_cache(maxsize=1)
def _read(path: str, fs: float, physio: tuple | None = None, vref_zero: bool = True
          ) -> tuple[mne.io.RawArray, tuple[str, ...]]:
    """
    The whole recording in V (E1..E128 + VREF, HydroCel positions) and its bad channels. physio: (path of a .mat
    recorded alongside, with the same DIN_1 and length, ((variable, channel name, MNE type), ...)), values in uV;
    a peripheral channel whose 0.1-40 Hz SD is below PERIPHERAL_FLAT_V is bad. vref_zero: row 129 must be all zero
    (False for a recording shipped re-referenced).
    """
    mat = read_vars(path, ["X", "fs"])
    if float(np.squeeze(mat["fs"])) != fs:
        raise ValueError(f"{path}: fs {np.squeeze(mat['fs'])}, expected {fs}")
    x = mat.pop("X")
    if x.shape[0] != N_EEG + 1 or (vref_zero and np.any(x[N_EEG])):
        raise ValueError(f"{path}: expected {N_EEG + 1} rows with an all-zero row {N_EEG + 1}, got {x.shape}")
    names = [f"E{i}" for i in range(1, N_EEG + 1)] + [REF]
    bads = _bads(x[:N_EEG], names[:N_EEG], fs)  # scale-free: before the copy to V (memory)
    x *= UV
    raw = mne.io.RawArray(x, mne.create_info(names, fs, "eeg"), verbose="ERROR")
    del x
    raw.set_montage(_montage(), verbose="ERROR")
    if physio is not None:
        bads += _add_physio(raw, path, *physio)
    return raw, tuple(bads)


def _add_physio(raw: mne.io.RawArray, eeg_path: str, path: str, channels: tuple) -> list[str]:
    """Append the peripheral channels of `path` to raw (in place); returns the flat ones."""
    mat = read_vars(path, [v for v, _, _ in channels] + ["fs"])
    if float(np.squeeze(mat["fs"])) != raw.info["sfreq"] or read_din(path) != read_din(eeg_path):
        raise ValueError(f"{path}: rate or triggers differ from the EEG recording")
    x = np.vstack([mat[v] for v, _, _ in channels]) * UV
    if x.shape[1] != raw.n_times:
        raise ValueError(f"{path}: {x.shape[1]} samples, EEG {raw.n_times}")
    info = mne.create_info([n for _, n, _ in channels], raw.info["sfreq"], [t for _, _, t in channels])
    raw.add_channels([mne.io.RawArray(x, info, verbose="ERROR")], force_update_info=True)
    sos = butter(2, [0.1, 40], "bandpass", fs=raw.info["sfreq"], output="sos")
    return [n for (_, n, _), ch in zip(channels, x) if sosfiltfilt(sos, ch).std() < PERIPHERAL_FLAT_V]


def _bads(data: np.ndarray, names: list[str], fs: float) -> list[str]:
    """
    Channels whose typical 1-40 Hz SD (median over BAD_WINDOW_S windows, so that a channel flat for most of the
    recording is caught even if it carries a burst) is > BAD_RATIO x or < 1/BAD_RATIO of the median channel's.
    """
    sos = butter(4, [1, 40], "bandpass", fs=fs, output="sos")
    w = int(BAD_WINDOW_S * fs)
    sd = np.array([np.median(sosfiltfilt(sos, ch)[:len(ch) // w * w].reshape(-1, w).std(1)) for ch in data])
    ratio = sd / np.median(sd)
    return [n for n, q in zip(names, ratio) if q > BAD_RATIO or q < 1 / BAD_RATIO]


@lru_cache(maxsize=1)
def _montage() -> mne.channels.DigMontage:
    montage = mne.channels.make_standard_montage("GSN-HydroCel-129")
    montage.rename_channels({"Cz": REF})
    return montage


def _eeg_loader(path: str, fs: float, onset: float, n_out: int, drift: float, description: str,
                physio: tuple | None = None, vref_zero: bool = True) -> Callable[[], mne.io.BaseRaw]:
    def _loader() -> mne.io.BaseRaw:
        raw, bads = _read(path, fs, physio, vref_zero)
        out = crop_on_audio_clock(raw, onset, n_out, drift, strict=True)
        out.set_meas_date(None)
        mark_bads(out, bads)
        out.info["description"] = description
        return out

    return _loader


def recordings_matching(root: str, pattern: str, parse_name: Callable[[str], tuple[str, str] | None]
                        ) -> list[Recording]:
    """Recordings among the files under root matching a glob pattern; parse_name(basename) -> (subject, label)."""
    out = []
    for path in BaseAdaptor.sorted_glob(root, pattern):
        parsed = parse_name(os.path.basename(path))
        if parsed is not None:
            out.append(Recording(*parsed, path))
    return out

