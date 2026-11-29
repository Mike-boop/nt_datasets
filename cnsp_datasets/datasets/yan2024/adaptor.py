from __future__ import annotations

import os
import struct
from functools import lru_cache
from typing import Callable, Iterable

import mne
import numpy as np
from pymatreader import read_mat

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.iohelpers import mark_bads
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

ENV_FS = 64  # shipped envelopes: 60 s at 64 Hz
TRIAL_S = 60.0
PAIR_S = (59.9, 60.1)  # start and end trigger of one complete presentation (measured 60.004-60.022 s)
# trial -> attended loudspeaker azimuth (code_space/sb_dir/1.mat `dire`: trials 1-10 -> LS1, 11-20 -> LS2, ...;
# paper: LS1 +30, LS2 -30, LS3 +90, LS4 -90 deg; Fig. 1 puts LS1/LS3 on the listener's right)
AZIMUTH = {1: 30, 2: -30, 3: 90, 4: -90}
SCALP_FS, EAR_FS = 1000, 500
EOG = {"HEOR": "HEOG_right", "HEOL": "HEOG_left", "VEOU": "VEOG_upper", "VEOL": "VEOG_lower"}  # unipolar
NOSE = "ECG"  # labelled ECG, but no cardiac rhythm and most correlated with VEOL: the nose-tip electrode (notes 5)
EAR = [f"UNI {k:02d}" for k in range(1, 21)]  # the two cEEGrids; UNI 21-32, BIP, AUX unused (all zero)
MONTAGES = ("eeg", "around-ear-eeg")
# subject -> bads per montage (notes 5: flat < 1 uV / 0.5 uV (ear) in 1-40 Hz, or > 5x the montage median SD in
# 45-200 Hz, or in 1-40 Hz outside the blink-dominated Fp/AF row; medians over the 40 trial windows)
BADS = {
    1: {"eeg": ["FCz", "Cz", "Pz", "P3"]}, 2: {"eeg": ["AF8", "CP2"]}, 3: {"eeg": ["T8"]},
    8: {"eeg": ["CP2"], "around-ear-eeg": ["UNI 10"]}, 9: {"eeg": ["PO4", "PO6", "PO8", "O1", "O2"]},
    10: {"eeg": ["AF8"]}, 13: {"eeg": ["AF3", "Pz"]}, 14: {"eeg": ["CP1", "Pz", "P5"]},
    15: {"eeg": ["PO6"], "around-ear-eeg": ["UNI 01", "UNI 02"]}, 16: {"eeg": ["Pz", "POz"]},
}
# validation per montage (notes 9); None until validated
VALIDATION_TIER = {"eeg": "low", "around-ear-eeg": "low"}  # notes 10
TRIGGER_TYPE = ("software (paradigm PC -> Neuracle trigger box and synchroniser, paper Fig. 1; the same codes reach "
                "the TMSi SAGA trigger input)")
JITTER_MS = 3.1  # SD of the start-end interval over 642 presentations is 4.4 ms (uniform 4-22 ms over 60 s)
NOTES = ("Trial = start trigger (code = trial 1-40) for 60 s, the length of the shipped envelopes; each trial has an "
         "end trigger 60.004-60.022 s later (mean +12.7 ms, the same for every trial and subject: a constant end "
         "delay or ~210 ppm sound-card drift, not separable from triggers; not corrected). No audio is released: "
         "stimuli are the authors' envelopes (8 ERB bands 150-8000 Hz, Hilbert, ^0.3, 8 Hz low-pass, averaged; "
         "64 Hz; github xuxiran/AAD_4direction_code). Four talkers from loudspeakers at +-30 and +-90 deg in an "
         "anechoic room (free field); only the attended talker's direction is documented. Scalp (Neuracle NeuSen W "
         "64, 1 kHz) and around-ear EEG (two cEEGrids, TMSi SAGA, 500 Hz) were recorded simultaneously from the "
         "same trigger pulses: ns_type 'eeg' and 'around-ear-eeg', each cut at its own trigger.")


class Yan2024Adaptor(BaseAdaptor):
    """
    Yan et al. 2024 (Interspeech; Zenodo 10803229) four-talker spatial auditory attention, with the simultaneous
    around-ear EEG of Zhu et al. 2025 (ICASSP; Zenodo 10803261). 16 Mandarin listeners x 40 trials of 60 s, block
    design (10 trials per attended loudspeaker). Scalp: Neuracle 64 (59 EEG + 4 EOG + nose) at 1 kHz; ear: 20
    cEEGrid channels (TMSi SAGA) at 500 Hz. Stimuli: the four talkers' 64 Hz envelopes (no audio released).

    montages: which files to yield ("eeg" scalp, "around-ear-eeg" cEEGrid). subjects: participant numbers (all if
    None). Subclasses (yan2025) change the class attributes below.
    """
    SCALP_GLOB = "**/EEG_raw/sub*/data.bdf"
    EAR_GLOB = "**/sub*/sub*.Poly5"
    BADS = BADS
    VALIDATION_TIER = VALIDATION_TIER
    NOTES = NOTES
    COPIED: dict = {}  # subject -> trial -> scalp channels copying the common signal (marked bad per trial)

    def __init__(self, download_dir: str, montages: tuple | list = MONTAGES, subjects: list | None = None):
        super().__init__(download_dir)
        for m in montages:
            self.choice("montages", m, MONTAGES)
        self.require(bool(montages), "montages: give at least one")
        self.montages, self.subjects = tuple(montages), subjects
        self.scalp = {_subject(p): p for p in self.sorted_glob(download_dir, self.SCALP_GLOB)}
        self.ear = {_subject(p): p for p in self.sorted_glob(download_dir, self.EAR_GLOB)}
        env = self.sorted_glob(download_dir, "**/code_env/space_envall.mat")
        self.require(bool(self.scalp), f"no {self.SCALP_GLOB} under {download_dir}")
        self.require(subjects is None or set(subjects) <= set(self.scalp),
                     f"subjects {subjects}: not all in {sorted(self.scalp)}")
        self.require(bool(env), f"no code_env/space_envall.mat (github AAD_4direction_code) under {download_dir}")
        self.require("around-ear-eeg" not in self.montages or set(self.ear) == set(self.scalp),
                     f"ear-EEG files ({sorted(self.ear)}) do not match the scalp subjects ({sorted(self.scalp)}); "
                     "download the ear-EEG release or pass montages=['eeg']")
        self.envelopes = env[0]
        self.space_num = read_mat(os.path.join(os.path.dirname(env[0]), "space_num.mat"))["space_num"].astype(int)

    def parse(self) -> Iterable[TrialRecord]:
        for subject in sorted(self.scalp):
            if self.subjects is not None and subject not in self.subjects:
                continue
            bdf = self.scalp[subject]
            ann = mne.read_annotations(os.path.join(os.path.dirname(bdf), "evt.bdf"))
            onsets, codes = np.asarray(ann.onset), [int(c) for c in ann.description]
            done, aborted = presentations(onsets, codes)
            ear = _ear_onsets(self.ear[subject], onsets, codes) if "around-ear-eeg" in self.montages else None
            for code, start, end, repeat in done:
                trial = code + 100 * repeat
                streams = self.space_num[code - 1]  # attended first, then the three ignored talkers
                azimuth = AZIMUTH[(code - 1) // 10 + 1]
                stimuli = [StimulusRecord("audio", _name(k), _envelope(self.envelopes, k), feature_name="envelope",
                                          role="attended" if i == 0 else "ignored") for i, k in enumerate(streams)]
                factors = dict(attend_side="right" if azimuth > 0 else "left", attend_azimuth_deg=float(azimuth),
                               attend_talker=_name(streams[0]).split("_")[0], n_talkers=4,
                               spatialisation="free_field")
                extra = dict(participant=os.path.basename(os.path.dirname(bdf)), trigger_code=code,
                             attended=_name(streams[0]),
                             ignored=[_name(k) for k in streams[1:]], attended_azimuth_deg=azimuth,
                             ignored_azimuth_deg_inferred=_ignored_azimuths(code),
                             trigger_interval_s=round(end - start, 4), aborted_presentations=aborted,
                             repeat_of=code if repeat else None)
                for ns_type in self.montages:
                    bads = self.BADS.get(subject, {}).get(ns_type, [])
                    if ns_type == "eeg":
                        bads = bads + [c for c in self.COPIED.get(subject, {}).get(trial, []) if c not in bads]
                    meta = dict(extra, notes=self.NOTES, validation_tier=self.VALIDATION_TIER[ns_type])
                    if ns_type == "eeg":
                        fn = _scalp_loader(bdf, round(start * SCALP_FS), bads, dict(meta, onset_s=start))
                    else:
                        fn = _ear_loader(self.ear[subject], ear[start], bads, dict(meta, onset_s=ear[start] / EAR_FS))
                    yield TrialRecord(subject=subject, session=1, trial=trial, condition=f"attend{azimuth:+d}",
                                      ns_type=ns_type, stimulus=stimuli, neural_data_fn=fn,
                                      task="competing_speakers", factors=factors)


def _subject(path: str) -> int:
    """Participant number from .../sub<k>/..."""
    return int(os.path.basename(os.path.dirname(path))[3:])


def _name(k: int) -> str:
    """Envelope k (1-80, space_envall row) as talker<group 1-4>_seg<1-20>: rows come in four blocks of 20."""
    return f"talker{(k - 1) // 20 + 1}_seg{(k - 1) % 20 + 1:02d}"


def _ignored_azimuths(code: int) -> list[int]:
    """
    Azimuths of the three ignored talkers (space_num columns 2-4), inferred: the remaining loudspeakers in
    ascending LS order. This is the only order under which each talker keeps its loudspeaker in both trials that
    share a combination (trials t and t + 20, all 20 pairs; notes 4); not documented by the authors.
    """
    attended = (code - 1) // 10 + 1
    return [AZIMUTH[ls] for ls in (1, 2, 3, 4) if ls != attended]


def presentations(onsets: np.ndarray, codes: list) -> tuple[list, list]:
    """
    Complete presentations (code, start s, end s, repeat index) from the start/end trigger pairs (same code,
    60 s apart), and the start times of aborted ones (a start with no end). A code presented completely twice
    (sub14 trial 12) gives repeat 1 for the earlier and 0 for the last one (the one the authors' cuteeg.m uses).
    """
    by_code: dict = {}
    for t, c in sorted(zip(onsets, codes)):
        by_code.setdefault(c, []).append(float(t))
    done, aborted = [], []
    for code, times in by_code.items():
        pairs, i = [], 0
        while i < len(times):
            if i + 1 < len(times) and PAIR_S[0] < times[i + 1] - times[i] < PAIR_S[1]:
                pairs.append((times[i], times[i + 1]))
                i += 2
            else:
                aborted.append((code, round(times[i], 3)))
                i += 1
        done += [(code, s, e, len(pairs) - 1 - j) for j, (s, e) in enumerate(pairs)]
    return sorted(done, key=lambda d: d[1]), aborted


@lru_cache(maxsize=1)
def _read_envelopes(path: str) -> np.ndarray:
    """The 80 x 3840 envelope table (cached)."""
    env = read_mat(path)["space_env"].astype(np.float32)
    if env.shape != (80, round(TRIAL_S * ENV_FS)):
        raise ValueError(f"{path}: envelopes of shape {env.shape}")
    return env


def _envelope(path: str, k: int) -> Callable[[], dict]:
    """Loader of envelope k (1-80) at 64 Hz."""
    return lambda: {"fs": ENV_FS, "data": _read_envelopes(path)[k - 1][None]}


def _scalp_loader(bdf: str, onset: int, bads: list, meta: dict) -> Callable[[], mne.io.BaseRaw]:
    """60 s of the Neuracle recording from the onset sample, in volts (the BDF stores uV labelled '?V')."""
    def _loader() -> mne.io.BaseRaw:
        raw = mne.io.read_raw_bdf(bdf, preload=False, verbose="ERROR")
        n = round(TRIAL_S * SCALP_FS)
        if raw.info["sfreq"] != SCALP_FS or onset + n > raw.n_times:
            raise ValueError(f"{bdf}: not {SCALP_FS} Hz, or the trial at sample {onset} runs past the end")
        raw.crop(onset / SCALP_FS, (onset + n) / SCALP_FS, include_tmax=False).load_data(verbose="ERROR")
        raw.set_annotations(None)
        raw.apply_function(lambda x: x * 1e-6, picks="all", channel_wise=False)
        raw.rename_channels(EOG)
        raw.set_channel_types({**{c: "eog" for c in EOG.values()}, NOSE: "misc"}, verbose="ERROR")
        raw.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
        mark_bads(raw, bads)
        raw.info["description"] = provenance(
            "sw_trigger", TRIGGER_TYPE, jitter_ms=JITTER_MS, bad_channels=bads,
            system="Neuracle NeuSen W 64 (NeuSen Recorder), 1000 Hz",
            reference="recording reference, not a channel (inferred near CPz: smallest amplitudes at Cz/CP1/CP2/Pz; "
                      "the paper re-references to the nose tip)",
            external_sensors={NOSE: "nose tip (inferred; shipped label ECG)",
                              **{c: f"EOG (shipped {k})" for k, c in EOG.items()}},
            units_as_shipped="uV (BDF unit field '?V'), scaled to V", positions="template (standard_1005)", **meta)
        return raw

    return _loader


# -- ear-EEG (TMSi Poly5) ------------------------------------------------------------------------------------------

def poly5_header(path: str) -> dict:
    """Header of a TMSi Poly5 file (v2.03): rate, channel names and units, block layout (port of TMSi Poly5.m)."""
    with open(path, "rb") as f:
        h = f.read(217)
        if not h.startswith(b"POLY SAMPLE FILEversion 2.03") or struct.unpack("<H", h[31:33])[0] != 203:
            raise ValueError(f"{path}: not a Poly5 v2.03 file")
        fs, = struct.unpack("<H", h[114:116])
        n_desc, = struct.unpack("<H", h[119:121])  # two descriptions (Lo/Hi 16-bit words) per channel
        n_samples, = struct.unpack("<I", h[121:125])
        n_blocks, per_block = struct.unpack("<IH", h[143:149])
        names, units = [], []
        for i in range(n_desc):
            d = f.read(136)
            if i % 2 == 0:
                names.append(d[1:1 + d[0]].decode("latin-1")[5:])  # "(Lo) UNI 01" -> "UNI 01"
                units.append(d[46:46 + d[45]].decode("utf-8"))  # length byte, then UTF-8 ("µVolt")
    return dict(fs=fs, names=names, units=units, n_samples=n_samples, n_blocks=n_blocks, per_block=per_block,
                offset=217 + 136 * n_desc)


def read_poly5(path: str, start: int = 0, stop: int | None = None, channels: list | None = None
               ) -> tuple[dict, np.ndarray]:
    """Samples [start, stop) of the named channels (all if None) as float32 (n_channels, n), as stored."""
    h = poly5_header(path)
    n_ch, per = len(h["names"]), h["per_block"]
    stop = h["n_samples"] if stop is None else stop
    if not 0 <= start < stop <= h["n_samples"]:
        raise ValueError(f"{path}: samples [{start}, {stop}) outside 0-{h['n_samples']}")
    block = 86 + 4 * n_ch * per  # 86-byte block header, then float32 samples, channel fastest
    b0, b1 = start // per, (stop - 1) // per + 1
    mm = np.memmap(path, np.uint8, "r", offset=h["offset"] + b0 * block, shape=(b1 - b0, block))
    idx = list(range(n_ch)) if channels is None else [h["names"].index(c) for c in channels]
    x = mm[:, 86:].view("<f4").reshape(b1 - b0, per, n_ch)[:, :, idx]  # copies only the channels asked for
    return h, np.ascontiguousarray(x.reshape(-1, len(idx))[start - b0 * per:stop - b0 * per].T)


def trigger_events(trig: np.ndarray, gap: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    (sample, code) of the SAGA TRIGGERS channel: idle 255, a pulse (1-2 samples) reads 255 - code. Non-idle samples
    closer than `gap` samples form one event, coded by its first sample (as the authors' cuteeg.m); samples
    reading 0 (end of recording) are ignored.
    """
    v = np.rint(trig).astype(int)
    hot = np.flatnonzero((v != 255) & (v != 0))
    if not len(hot):
        return np.zeros(0, int), np.zeros(0, int)
    first = hot[np.r_[True, np.diff(hot) >= gap]]
    return first, 255 - v[first]


def _ear_onsets(poly5: str, onsets: np.ndarray, codes: list) -> dict:
    """
    Scalp trigger time -> ear onset sample: the SAGA trigger edge of the same pulse. The clock offset (seconds) is
    the most common ear - scalp time difference over same-code event pairs; a linear fit (~19 ppm) over the events
    within 0.5 s of it relates the clocks, and each scalp event is snapped to the ear edge within 10 ms of its
    prediction, whatever its code (some ear codes are corrupted, e.g. yan2024 sub5, yan2025 sub002/8/9/13/15).
    """
    h, trig = read_poly5(poly5, channels=["TRIGGERS"])
    samples, ecodes = trigger_events(trig[0])
    t_ear = samples / h["fs"]
    diffs = np.concatenate([t_ear[ecodes == c] - t for t, c in zip(onsets, codes)])
    if not len(diffs):
        raise ValueError(f"{poly5}: no trigger code in common with the scalp recording")
    values, counts = np.unique(np.round(diffs, 2), return_counts=True)
    offset0 = values[np.argmax(counts)]
    near = [(t, t_ear[np.argmin(np.abs(t_ear - t - offset0))]) for t in onsets]
    p = np.array([(t, e) for t, e in near if abs(e - t - offset0) < 0.5])
    if len(p) < 0.9 * len(onsets):
        raise ValueError(f"{poly5}: only {len(p)} of {len(onsets)} scalp triggers found in the ear triggers")
    slope, offset = np.polyfit(p[:, 0], p[:, 1], 1)
    out = {}
    for t in onsets:
        k = np.argmin(np.abs(t_ear - (offset + slope * t)))
        if abs(t_ear[k] - (offset + slope * t)) > 0.01:
            raise ValueError(f"{poly5}: no ear trigger within 10 ms of the scalp trigger at {t:.3f} s")
        out[float(t)] = int(round(t_ear[k] * h["fs"]))
    return out


def _ear_loader(poly5: str, onset: int, bads: list, meta: dict) -> Callable[[], mne.io.BaseRaw]:
    """60 s of the 20 cEEGrid channels from the onset sample, in volts (Poly5 stores uV)."""
    def _loader() -> mne.io.BaseRaw:
        h = poly5_header(poly5)
        units = {h["units"][h["names"].index(c)] for c in EAR}
        if h["fs"] != EAR_FS or units != {"\xb5Volt"}:
            raise ValueError(f"{poly5}: {h['fs']} Hz, units {units}")
        _, x = read_poly5(poly5, onset, onset + round(TRIAL_S * EAR_FS), EAR)
        raw = mne.io.RawArray(x * 1e-6, mne.create_info(EAR, EAR_FS, "eeg"), verbose="ERROR")
        mark_bads(raw, bads)
        raw.info["description"] = provenance(
            "sw_trigger", TRIGGER_TYPE, jitter_ms=JITTER_MS, bad_channels=bads,
            system="TMSi SAGA 32+/64+ (Polybench), 500 Hz; two cEEGrids (10 electrodes each), "
            "ground on the wrist",
            reference="common average of UNI 01-20 as stored (the 20 channels sum to zero in every sample); bad "
                      "channels leak into all channels through it: re-reference without them",
            units_as_shipped="uV (Poly5 float32), scaled to V",
            positions="none (cEEGrid; UNI channel -> grid electrode mapping not documented)", **meta)
        return raw

    return _loader


ADAPTOR = Yan2024Adaptor
