from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Iterable

import numpy as np
from mne import create_info
from mne.channels import make_standard_montage
from mne.io import BaseRaw, RawArray
from pymatreader import read_mat
from scipy.signal import butter, sosfilt

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.iohelpers import array_loader
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

EEG_FS = 512  # Preprocessed EEG (authors downsampled the 2400 Hz g.HIamp recording), kept
ENV_FS = 128  # Processed envelopes
TRIAL_S = 70
START_S = 5  # the Processed envelope covers 5..65 s of the 70 s trial (authors' script; notes section 3)
N_ENV = 60 * ENV_FS
UNIT = 1e-6  # shipped values are µV (notes section 5)
# channel_list.mat of the release, in the order of the EEG rows, with standard 10-05 capitalisation (Af7 -> AF7)
CHANNELS = [
    "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "P9", "P7", "P5", "P3", "P1", "Pz", "P2",
    "P4", "P6", "P8", "P10", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz",
]
MONTAGE = make_standard_montage("standard_1005")  # template positions (no digitisation shipped)
# category code -> (Processed file stem, task, factors)
CATEGORIES = {
    "MC": ("Music_Cello", "music_listening", {"category": "music", "language": None, "lyrics": False}),
    "MD": ("Music_Danish", "music_listening", {"category": "music", "language": "native", "lyrics": True}),
    "MF": ("Music_Finnish", "music_listening", {"category": "music", "language": "foreign", "lyrics": True}),
    "SD": ("Speech_Danish", "speech_in_quiet", {"category": "speech", "language": "native", "lyrics": None}),
    "SF": ("Speech_Finnish", "foreign_speech", {"category": "speech", "language": "foreign", "lyrics": None}),
}
NAME = re.compile(r"^([1-5])_(MC|MD|MF|SD|SF)\.$")  # shipped Audio_Name / TargetType, e.g. "5_MD."
TRIGGER = "unknown (not documented; trials cut by the authors)"
NOTES = ("Zenodo 7500806 'Preprocessed': g.HIamp 64-channel EEG recorded at 2400 Hz, preprocessed by the authors "
         "(EEGLAB: 0.5-45 Hz FIR band-pass, average reference, noisy channels interpolated, SOBI ICA with eye and "
         "noise components removed, downsampled to 512 Hz, trials with large artefacts removed), in µV, scaled to "
         "V. The trial starts at 5 s of the authors' 70 s epoch, where their shipped 60 s envelope starts (verified: "
         "their 128 Hz EEG equals this EEG causally filtered from sample 2560, r = 0.99); the last 5 s of EEG are "
         "kept. Stimulus = the authors' 128 Hz envelope (32 gammatone bands 50 Hz-20 kHz, |Hilbert|, averaged, "
         "causal 0.5-8 Hz Butterworth (order 10), resampled); no audio was published. Drift not measurable.")
PHASE_NOTES = {
    "shipped": "Envelope as shipped: its causal filter delays it by ~90-140 ms at 2-4 Hz relative to the sound "
               "(notes section 6), so TRF latencies read off it are that much too short.",
    "zero_phase": "Envelope made zero-phase: the authors' 0.5-8 Hz Butterworth was applied again backwards at "
                  "128 Hz (net response |H|^2 with zero phase, as filtfilt; notes section 6).",
}


class Simon2024Adaptor(BaseAdaptor):
    """
    Simon, Bech, Loquet & Østergaard 2024 (EJN; Zenodo 7500806): 18 Danish listeners, up to 25 trials of 70 s from
    one loudspeaker: Disney song excerpts with a synthetic cello melody (MC), Danish (MD) or Finnish (MF) lyrics,
    and Danish (SD) or Finnish (SF) audiobook speech, 5 excerpts each (430 trials kept by the authors). Authors'
    preprocessed 64-channel EEG at 512 Hz from 5 s into the trial; stimulus = the authors' 128 Hz envelope, named
    e.g. `MD_5`. envelope_phase: "zero_phase" (default since 2026-11-29: undo the causal filter's delay) or
    "shipped" (the envelope as published). See notes.md.
    """

    def __init__(self, download_dir: str, envelope_phase: str = "zero_phase"):
        super().__init__(download_dir)
        self.envelope_phase = self.choice("envelope_phase", envelope_phase, PHASE_NOTES)
        files = self.sorted_glob(download_dir, "**/Preprocessed/S*_preprocessed.mat")
        self.eeg_files = {int(re.search(r"S(\d+)_preprocessed", f).group(1)): f for f in files}
        self.require(bool(files), f"no Preprocessed/S*_preprocessed.mat under {download_dir} (extract "
                                  "Preprocessed.zip)")
        self.require(len(self.eeg_files) == len(files), f"one subject's Preprocessed file found twice: {files}")
        self.processed = {code: self._one(f"**/Processed/Data_{stem}.mat") for code, (stem, _, _) in CATEGORIES.items()}

    def _one(self, pattern: str) -> str:
        """The single file under the download matching `pattern`."""
        found = self.sorted_glob(self.download_dir, pattern)
        self.require(len(found) == 1, f"expected one {pattern} under {self.download_dir}, found {found}")
        return found[0]

    def parse(self) -> Iterable[TrialRecord]:
        presented, envelopes = _processed_index(tuple(self.processed.values()))
        for sub in sorted(self.eeg_files):
            names = _trial_names(self.eeg_files[sub])
            for idx, shipped in enumerate(names):
                item, code = NAME.match(shipped).groups()
                _, task, factors = CATEGORIES[code]
                name = f"{code}_{item}"
                self.require((sub, shipped) in presented, f"S{sub} {shipped}: no Processed entry (presentation "
                                                          "number unknown)")
                trial = presented[(sub, shipped)]
                description = provenance(
                    "onset_only", TRIGGER, f"{NOTES} {PHASE_NOTES[self.envelope_phase]}", validation_tier="low",
                    category=code, item=int(item), shipped_trial_index=idx, presentation_number=trial,
                    envelope_phase=self.envelope_phase, montage="standard_1005 template (no digitisation)",
                    reference="average (authors' preprocessing; original reference not recoverable)",
                    bad_channels=[])
                env = envelopes[shipped] if self.envelope_phase == "shipped" else zero_phase(envelopes[shipped])
                yield TrialRecord(
                    subject=sub, session=1, trial=trial, condition=code, ns_type="eeg", task=task,
                    factors={**factors, "item": int(item)},
                    stimulus=StimulusRecord("audio", name, array_loader(env, ENV_FS), is_attended=True,
                                            feature_name="envelope"),
                    neural_data_fn=self._eeg_loader(sub, idx, description))

    def _eeg_loader(self, sub: int, idx: int, description: str) -> Callable[[], BaseRaw]:
        """One trial from 5 s to the end of the 70 s epoch: 64 EEG channels in V, average reference, 512 Hz."""
        path = self.eeg_files[sub]

        def _loader() -> BaseRaw:
            d = _read(path)
            if d["info"]["EEG_fs"] != EEG_FS:
                raise ValueError(f"S{sub}: EEG at {d['info']['EEG_fs']} Hz, expected {EEG_FS}")
            data = d["data"]["EEG"][idx]
            if data.shape != (64, TRIAL_S * EEG_FS):
                raise ValueError(f"S{sub}, trial {idx}: shape {data.shape}")
            info = create_info(CHANNELS, float(EEG_FS), "eeg")
            raw = RawArray(UNIT * data[:, START_S * EEG_FS:].astype(np.float64), info, verbose="ERROR")
            raw.set_montage(MONTAGE)
            with raw.info._unlock():
                raw.info["highpass"], raw.info["lowpass"] = 0.5, 45.0
            raw.info["description"] = description
            return raw
        return _loader


@lru_cache(maxsize=1)
def _read(path: str) -> dict:
    """One subject's Preprocessed `Data` struct (~200 MB); cached because its trials are loaded one after another."""
    return read_mat(path)["Data"]


def _trial_names(path: str) -> list:
    """Shipped trial names (`TargetType`) in presentation order, checked well-formed and unique."""
    names = _read(path)["data"]["TargetType"]
    names = [names] if isinstance(names, str) else list(names)
    bad = [n for n in names if not NAME.match(n)]
    if bad or len(set(names)) != len(names):
        raise ValueError(f"{path}: unexpected or repeated trial names {bad or names}")
    return names


@lru_cache(maxsize=1)
def _processed_index(files: tuple) -> tuple[dict[tuple[int, str], int], dict[str, np.ndarray]]:
    """
    From the five Processed files (~330 MB each, read one at a time): (participant, shipped name) -> presentation
    number (`Trial`, 1-30), and shipped name -> its 60 s envelope (identical across participants up to ~1e-10;
    the lowest participant's copy is kept).
    """
    numbers, envelopes = {}, {}
    for f in files:
        m = read_mat(f)
        x = m[next(k for k in m if k.startswith("Data_"))]
        for p, t, n, e in sorted(zip(x["Participant"], x["Trial"], x["Audio_Name"], x["Audio_Envelope"]),
                                 key=lambda r: r[0]):
            numbers[(int(p), n)] = int(t)
            envelopes.setdefault(n, np.asarray(e, dtype=np.float64))
    bad = {n: e.shape for n, e in envelopes.items() if e.shape != (N_ENV,)}
    if bad:
        raise ValueError(f"envelopes of unexpected length: {bad}")
    return numbers, envelopes


def zero_phase(env: np.ndarray) -> np.ndarray:
    """
    The authors' causal 0.5-8 Hz Butterworth (MATLAB designfilt bandpassiir, order 10) applied backwards at 128 Hz:
    with the forward pass already in the shipped envelope, the net response is |H|^2 with zero phase.
    """
    sos = butter(5, [0.5, 8], "bandpass", fs=ENV_FS, output="sos")
    return sosfilt(sos, env[::-1])[::-1]


ADAPTOR = Simon2024Adaptor
