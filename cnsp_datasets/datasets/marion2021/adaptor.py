from __future__ import annotations

import os
from functools import lru_cache
from typing import Callable, Iterable

import numpy as np
from mne import create_info
from mne.channels import make_standard_montage
from mne.io import BaseRaw, RawArray
from scipy.io import loadmat

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.iohelpers import array_loader, read_wav
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

MAT = "ImageryData.mat"
WAV = os.path.join("original_stim", "audio", "{}.wav")  # inside original_stim.zip
FS = 64
N_SAMPLES = 1803  # every shipped trial (28.17 s)
N_SUBJECTS, N_TRIALS = 21, 44
LISTENING = 0  # condition index in the shipped cell array (listening, imagery)
LSB = 31.25e-9  # shipped values are BioSemi ADC counts (notes section 5)
AUDIO_FS = 44100
TRIAL_START_S = 4.8  # wav time of the first downbeat of the melody = MIDI time 0 = trial sample 0 (notes section 6)
MUSIC, METRONOME = 1, 0  # wav channels: right = music (loudspeaker), left = metronome (vibrotactile clip)
# number of note onsets in the shipped expectation vector -> melody (matched to the MIDI files, notes section 3)
MELODY_BY_ONSETS = {27: "chor-019", 28: "chor-038", 29: "chor-096", 38: "chor-101"}
TRIGGER = "unknown (Python presentation; triggers not shared, trials cut by the authors)"
NOTES = ("Dryad release: authors' preprocessed EEG (0.1-30 Hz zero-phase Butterworth, downsampled from 2048 to 64 Hz, "
         "re-referenced to the 64-channel average, noisy channels spline-interpolated), BioSemi ADC counts scaled by "
         "31.25 nV to V. Trials cut by the authors; trial sample 0 = MIDI time 0 = the melody's first downbeat, "
         "taken as 4.8 s into the played wav (after a cue tone and a 4-beat tactile count-in); the music channel "
         "sounds 38-40 ms after each metronome pulse in chor-038/096/101 (authors' 35-ms tactile-auditory "
         "compensation) but ~5 ms in chor-019 (shipped wav dated later; whether it is the file played is unknown), "
         "so notes start that much after the shipped expectation-vector onsets. Listening trials only (imagery trials not included). "
         "Trial = shipped index within the listening condition; presentation order not shipped. Drift not "
         "measurable.")


class Marion2021Adaptor(BaseAdaptor):
    """
    Marion, Di Liberto & Shamma 2021 (Dryad dbrv15f0j): 21 musicians listening to 4 monophonic Bach chorale melodies,
    11 times each (44 listening trials of 28.2 s; the 44 imagery trials are not included). Authors' preprocessed
    BioSemi 64-channel EEG at 64 Hz. Stimuli: the played wav from the melody's first downbeat, as `audio` (music
    channel) and `tactile` (the metronome channel that drove the vibrotactile clip); `expectation=True` adds the
    authors' IDyOM expectation vector (64 Hz, model-derived). See notes.md.
    """

    def __init__(self, download_dir: str, expectation: bool = False):
        super().__init__(download_dir)
        self.expectation = self.choice("expectation", expectation, (True, False))
        self.mat = self.path(MAT)
        self.wav = self.path(WAV, must_exist=False)
        self.path(WAV.format("chor-019"))  # FileNotFoundError if original_stim.zip was not extracted

    def parse(self) -> Iterable[TrialRecord]:
        reference = {}  # melody -> its expectation vector (identical in every trial, checked)
        for sub in range(1, N_SUBJECTS + 1):
            reps = {}
            for idx in range(N_TRIALS):
                vector = _stim(self.mat, sub - 1, idx)
                melody = MELODY_BY_ONSETS.get(np.count_nonzero(vector))
                if melody is None or not np.array_equal(reference.setdefault(melody, vector), vector):
                    raise ValueError(f"subject {sub}, listening trial {idx}: expectation vector matches no melody")
                reps[melody] = reps.get(melody, 0) + 1
                description = provenance("onset_only", TRIGGER, NOTES, validation_tier="low", melody=melody,
                                         repetition=reps[melody], shipped_trial_index=idx)
                stimuli = [
                    StimulusRecord("audio", melody, _wav_loader(self.wav.format(melody), MUSIC), is_attended=True,
                                   feature_name="audio"),
                    StimulusRecord("tactile", f"{melody}_metronome", _wav_loader(self.wav.format(melody), METRONOME),
                                   is_attended=True, feature_name="audio"),
                ]
                if self.expectation:
                    stimuli.append(StimulusRecord("audio", melody, array_loader(vector, FS), is_attended=True,
                                                  feature_name="expectation"))
                yield TrialRecord(subject=sub, session=1, trial=idx + 1, condition="listening", ns_type="eeg",
                                  stimulus=stimuli,
                                  neural_data_fn=self._eeg_loader(sub - 1, idx, description))

    def _eeg_loader(self, sub: int, idx: int, description: str) -> Callable[[], BaseRaw]:
        """One listening trial: 64 EEG channels (biosemi64 order, verified in notes section 5) in V, 64 Hz."""
        def _loader() -> BaseRaw:
            montage = make_standard_montage("biosemi64")
            data = _load(self.mat)["eeg"][0, sub][0, LISTENING][0, idx]
            if data.shape != (N_SAMPLES, len(montage.ch_names)):
                raise ValueError(f"subject {sub + 1}, trial {idx}: shape {data.shape}")
            raw = RawArray(LSB * data.T, create_info(montage.ch_names, float(FS), "eeg"), verbose="ERROR")
            raw.set_montage(montage)  # template positions
            with raw.info._unlock():
                raw.info["highpass"], raw.info["lowpass"] = 0.1, 30.0
            raw.info["description"] = description
            return raw
        return _loader


def _stim(mat: str, sub: int, idx: int) -> np.ndarray:
    """Shipped expectation vector of one listening trial (1-D, 64 Hz)."""
    return _load(mat)["stim"][0, sub][0, LISTENING][0, idx].ravel()


@lru_cache(maxsize=1)
def _load(mat: str) -> dict:
    """The whole release (1.5 GB as float64), loaded once and kept for the life of the process."""
    m = loadmat(mat)
    if int(m["downFs"].squeeze()) != FS:
        raise ValueError(f"{mat}: downFs {m['downFs']}, expected {FS}")
    return m


def _wav_loader(path: str, channel: int) -> Callable[[], dict]:
    """One wav channel from the melody's first downbeat (TRIAL_START_S) to the end of the file."""
    return lambda: {"fs": AUDIO_FS, "data": _read_wav(path)[channel:channel + 1]}


@lru_cache(maxsize=2)
def _read_wav(path: str) -> np.ndarray:
    """The stereo wav from TRIAL_START_S, cached (audio and metronome stimuli read the same file)."""
    x, fs = read_wav(path, expect_fs=AUDIO_FS, expect_channels=2)
    return x[:, round(TRIAL_START_S * fs):]


ADAPTOR = Marion2021Adaptor
