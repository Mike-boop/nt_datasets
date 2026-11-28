from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import yaml
from mne import create_info
from mne.channels import make_standard_montage
from mne.io import BaseRaw, RawArray

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.clock import resample_on_audio_clock
from cnsp_datasets.standardise.iohelpers import audio_loader, mark_bads, read_wav
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

FS = 256  # B-Alert X24, kept
AUDIO_FS = 44100
STEMS = os.path.join(os.path.dirname(__file__), "alignment", "stems.csv")
MAX_RESID = 0.1  # stems are left out of mixtures they explain worse than this (notes.md 4)
MIN_GAIN = 0.02  # a stem this faint in the shipped channel has a lag fitted to noise: the other stems' lag is used
# kept peripheral channel -> type; ESU/system timestamp counters and the all-zero STI 014 are dropped
PERIPHERALS = {"ECG": "ecg", "AUX1": "misc", "AUX2": "misc", "AUX3": "misc", "Tilt X": "misc", "Tilt Y": "misc",
               "Tilt Z": "misc"}
BADS = {"0001": ["O1"], "0003": ["C4"]}  # 45-120 Hz SD > 10x the subject's median channel (notes.md 5)
INSTRUMENTS = {"Bo": "bassoon", "Co": "cello", "Fh": "french_horn", "Fl": "flute", "Ob": "oboe",
               "Bs": "bass", "Dr": "drums", "Gt": "guitar", "Vx": "voice"}
SEQUENCE = re.compile(r"(?P<genre>[a-z]+)_(?P<song>[a-z0-9]+)_(?P<ensemble>solo|duo|trio)_(?P<ins>[A-Za-z]+)_"
                      r"(?P<theme>theme\d)_(?P<rendering>mono|stereo_lcr)(?:_(?P<target>[A-Z][a-z]))?$")
TRIGGER = ("software (paper: a Python script detects playback on the sound-card output and sends a serial marker to "
           "the B-Alert External Sync Unit, within a 10 ms tolerance; shipped as EEG sample numbers)")
NOTES = ("Raw B-Alert X24 EEG at 256 Hz (V, reference left mastoid, not recorded; no filter), cut at the shipped "
         "onset sample (madeeg_sequences_raw.yaml n_ech) for the length of the played wav. Trial = one repetition "
         "(4 per sequence, ~6-7 s; trial number = presentation order). Loudspeakers at +-45 deg, 2.8 m. "
         "'stereo_lcr' wavs hold one loudspeaker channel only (the release does not ship the other). Instrument tracks "
         "(attended/ignored) are the shipped solo recordings shifted by the lag fitted in the mixture "
         "(alignment/stems.csv, |lag| <= 128 samples = 2.9 ms), left out where they explain the mixture poorly.")
JITTER_MS = 10.0  # the paper's stated tolerance of the onset detection (a bound, not an estimate)


class Cantisani2019Adaptor(BaseAdaptor):
    """
    MAD-EEG (Cantisani et al. 2019, Zenodo 4537751): 8 listeners attend to one instrument in solo, duet and trio
    excerpts of classical and pop music played over loudspeakers (mono or stereo rendering), each excerpt 4 times in
    a row. 20-channel B-Alert X24 EEG + ECG, AUX, accelerometer at 256 Hz. One trial per repetition; stimuli: the
    played wav (solo: attended; ensembles: role mixture) and, for ensembles, every instrument's track
    (attended = the target, the others ignored). See notes.md.
    """

    def __init__(self, download_dir: str, subjects: list | None = None):
        super().__init__(download_dir)
        found = self.sorted_glob(download_dir, "**/madeeg_raw.hdf5")
        self.require(bool(found), f"madeeg_raw.hdf5 not found under {download_dir}")
        self.root = os.path.dirname(found[0])
        dirs = [os.path.dirname(p) for p in self.sorted_glob(download_dir, "**/stimuli/*_1.wav")]
        self.require(bool(dirs), f"stimuli/*.wav not found under {download_dir} (extract stimuli.zip)")
        self.stim_dir = dirs[0]
        self.subjects = None if subjects is None else {str(s) for s in subjects}
        stems = pd.read_csv(STEMS)
        self.stems = {m: g for m, g in stems.groupby("mixture") if g.resid.iloc[0] <= MAX_RESID}

    def parse(self) -> Iterable[TrialRecord]:
        sequences = _read_yaml(os.path.join(self.root, "madeeg_sequences_raw.yaml"))
        meta = _read_yaml(os.path.join(self.root, "madeeg_raw.yaml"))
        self.require(self.subjects is None or self.subjects <= set(sequences), f"unknown subjects in {self.subjects}")
        for subject in sorted(sequences):
            if self.subjects is not None and subject not in self.subjects:
                continue
            self.require(meta[subject]["sfreq"] == FS, f"{subject}: {meta[subject]['sfreq']} Hz, expected {FS}")
            events = sorted((n, seq, rep, wav) for seq, s in sequences[subject].items()
                            for rep, (n, wav) in enumerate(zip(s["n_ech"], s["wav_files"]), 1))
            for trial, (n_ech, seq, rep, wav) in enumerate(events, 1):
                m = SEQUENCE.match(seq)
                self.require(m is not None, f"unexpected sequence name {seq}")
                ens, ins = m["ensemble"], re.findall(r"[A-Z][a-z]", m["ins"])
                target = m["target"] or ins[0]
                wav_path = os.path.join(self.stim_dir, wav)
                n_audio = _n_samples(wav_path)
                stimuli = self._stimuli(wav[:-4], wav_path, ens, target)
                rendering = "mono" if m["rendering"] == "mono" else "stereo"
                factors = dict(attend_instrument=INSTRUMENTS[target], ensemble=ens,
                               rendering=rendering, genre=m["genre"], piece=m["song"], theme=m["theme"],
                               presentation="audio", spatialisation="free_field")
                description = provenance(
                    "sw_trigger", TRIGGER, NOTES, jitter_ms=JITTER_MS, onset_sample=int(n_ech), sequence=seq,
                    repetition=rep, stimulus_file=wav, instruments=[INSTRUMENTS[i] for i in ins],
                    stems=[s.name for s in stimuli[1:]],
                    reference="left mastoid (not recorded)", units_as_shipped="V")
                yield TrialRecord(
                    subject=subject, session=1, trial=trial, condition=f"{ens}_{rendering}", ns_type="eeg",
                    stimulus=stimuli, task="music_listening", factors=factors,
                    neural_data_fn=self._eeg_loader(subject, meta[subject], int(n_ech),
                                                    int(np.ceil(n_audio * FS / AUDIO_FS)), description))

    def _stimuli(self, name: str, path: str, ensemble: str, target: str) -> list[StimulusRecord]:
        """The played wav, plus each instrument's track for ensembles (if the stems explain the mixture)."""
        stims = [StimulusRecord("audio", name, audio_loader(path, expect_fs=AUDIO_FS, expect_channels=1),
                                feature_name="audio", role="attended" if ensemble == "solo" else "mixture")]
        if ensemble == "solo" or name not in self.stems:
            return stims
        stems = self.stems[name]
        audible = stems.lag[stems.gain.abs() >= MIN_GAIN]
        for row in stems.itertuples():
            lag = int(row.lag) if abs(row.gain) >= MIN_GAIN else int(audible.median())
            stims.append(StimulusRecord("audio", row.solo[:-4] + (f"_lag{lag}" if lag else ""),
                                        _stem_loader(os.path.join(self.stim_dir, row.solo), lag), feature_name="audio",
                                        role="attended" if row.instrument == target else "ignored"))
        return stims

    def _eeg_loader(self, subject: str, meta: dict, onset: int, n: int, description: str) -> Callable[[], BaseRaw]:
        h5 = os.path.join(self.root, "madeeg_raw.hdf5")

        def _loader() -> BaseRaw:
            data = _subject_data(h5, subject)
            names = meta["ch_names"]
            eeg = [c for c, t in zip(names, meta["ch_types"]) if t == "eeg"]
            keep = eeg + [c for c in names if c in PERIPHERALS]
            types = ["eeg"] * len(eeg) + [PERIPHERALS[c] for c in keep[len(eeg):]]
            idx = [names.index(c) for c in keep]
            x = resample_on_audio_clock(lambda a, b: data[idx, a:b], data.shape[1], FS, onset, n, label=subject)
            raw = RawArray(x, create_info(keep, float(FS), types), verbose="ERROR")
            raw.set_montage(make_standard_montage("standard_1005"))  # template positions
            mark_bads(raw, BADS.get(subject, []))
            raw.info["description"] = description
            return raw

        return _loader


def _stem_loader(path: str, lag: int) -> Callable[[], dict]:
    """The solo track delayed by `lag` samples (zero-padded, or cropped at the start if lag < 0)."""
    def _load() -> dict:
        x, fs = read_wav(path, expect_fs=AUDIO_FS, expect_channels=1)
        x = np.concatenate([np.zeros((1, lag), np.float32), x], axis=1) if lag >= 0 else x[:, -lag:]
        return {"fs": fs, "data": x}

    return _load


def _n_samples(path: str) -> int:
    import soundfile
    return soundfile.info(path).frames


def _read_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _subject_data(h5: str, subject: str) -> np.ndarray:
    """One subject's continuous recording (channels x samples, V); cached: its trials come one after another."""
    import h5py
    with h5py.File(h5, "r") as f:
        return f[subject][()]


ADAPTOR = Cantisani2019Adaptor
