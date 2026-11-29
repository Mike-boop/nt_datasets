from __future__ import annotations

import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from mne.io import BaseRaw, read_raw_eeglab
from pymatreader import read_mat

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.clock import crop_on_audio_clock
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

FS, FS_OUT, AUDIO_FS = 5000, 1000, 44100
STIMTRACK = os.path.join(os.path.dirname(__file__), "alignment", "stimtrack.csv")
TRIGGER_TO_SOUND_MS = 0.094  # median Sound onset - S 1 trigger over the 377 files with a stimtrack (sd 0.14 ms)
TUBE_DELAY_MS = 1.0  # ER-3C tubes; the authors' stimBegin = sound onset + 1 ms
FILE = re.compile(r"(EBIP\d+)_(f[GP][sc])_(\d)\.set$")  # subject, condition code, part
CONDITIONS = {  # file code -> (condition, attended instrument, competing, trial offset)
    "fGs": ("single_guitar", "guitar", False, 10), "fPs": ("single_piano", "piano", False, 20),
    "fGc": ("competing_attend_guitar", "guitar", True, 30), "fPc": ("competing_attend_piano", "piano", True, 40)}
TRIGGER = ("hardware (LPT trigger S 1 at stimulus start, 0.09 +- 0.14 ms before the sound on the StimTrak channel in "
           "377/408 files)")
NOTES = ("EEGLAB 'noProc' files (the release's raw folder is empty): two bipolar channels (vertex - left mastoid and "
         "vertex - right mastoid, which is which not documented) at 5 kHz, resampled to 1 kHz, plus the StimTrak "
         "'Sound' channel (misc). Trial = from the sound onset measured on the Sound channel (alignment/stimtrack.csv; "
         "files without a stimtrack: the S 1 trigger + 0.09 ms) for the stimulus length, drift from the same fit "
         "folded into the resample. Onsets are at the earphone input (the 1 ms ER-3C tube delay, which the authors "
         "add, is not included unless acoustic_onset=True). Stimuli are the authors' tracks with the 10 vibrato notes "
         "per instrument and invention zeroed (the played versions with vibratos are not shipped); SI = first half of "
         "one instrument; CI mixture = guitar + piano (piano at 1.25 x the guitar RMS), as played.")


class Etard2022Adaptor(BaseAdaptor):
    """
    Etard et al. 2022 (Zenodo 4470135, J Cogn Neurosci 34:411): 17 listeners hear Bach Two-Part Inventions 2-7,
    one melodic line on guitar or piano alone (SI, first half) or both together (CI) attending to one of them
    (vibrato detection); 2-channel bipolar EEG + StimTrak at 5 kHz (actiCHamp + EP-PreAmp), ER-3C insert earphones.
    One trial per file; onsets and drift from the StimTrak (alignment/stimtrack.csv). acoustic_onset: start trials 1 ms
    later (the authors' onsets, at the eardrum). See notes.md.
    """

    def __init__(self, download_dir: str, acoustic_onset: bool = False, subjects: list | None = None):
        super().__init__(download_dir)
        self.acoustic_onset = self.choice("acoustic_onset", acoustic_onset, (False, True))
        sets = self.sorted_glob(download_dir, "**/noProc/EBIP*/*.set")
        self.require(bool(sets), f"no EEGdata/processed/Fs-5000/noProc/EBIP*/*.set under {download_dir}")
        self.sets = sets
        self.root = str(Path(sets[0]).parents[5])  # above EEGdata/processed/Fs-5000/noProc/EBIPxx
        self.subjects = subjects
        self.track = pd.read_csv(STIMTRACK).set_index(["sub", "cond", "part"])

    def parse(self) -> Iterable[TrialRecord]:
        for path in self.sets:
            m = FILE.search(path)
            self.require(m is not None, f"unexpected file name {path}")
            sub, code, part = m.groups()
            if self.subjects is not None and sub not in self.subjects:
                continue
            part = int(part)
            condition, attended, competing, offset = CONDITIONS[code]
            other = "piano" if attended == "guitar" else "guitar"
            mat = os.path.join(self.root, "stimuli", "processedInventions", f"invent_zv_1.25_PG_{part}.mat")
            if competing:
                mixture = _track_loader(mat, ("guitar", "piano"))
                stimuli = [StimulusRecord("audio", f"invention{part}_mixture_zv", mixture, feature_name="audio",
                                          role="mixture"),
                           StimulusRecord("audio", f"invention{part}_{attended}_zv", _track_loader(mat, (attended,)),
                                          feature_name="audio", role="attended"),
                           StimulusRecord("audio", f"invention{part}_{other}_zv", _track_loader(mat, (other,)),
                                          feature_name="audio", role="ignored")]
            else:
                stimuli = [StimulusRecord("audio", f"invention{part}_{attended}_zv_first_half",
                                          _track_loader(mat, (attended,), half=True), feature_name="audio",
                                          role="attended")]
            row = self.track.loc[(sub, code, part)]
            measured = bool(pd.notna(row.onset_ms))
            yield TrialRecord(
                subject=sub, session=1, trial=offset + part, condition=condition, ns_type="eeg", stimulus=stimuli,
                task="music_listening",
                factors=dict(attend_instrument=attended, ensemble="duo" if competing else "solo",
                             piece=f"invention{part}", presentation="audio", spatialisation="diotic"),
                neural_data_fn=self._eeg_loader(path, row, measured, half=not competing),
            )

    def _eeg_loader(self, path: str, row: pd.Series, measured: bool, half: bool) -> Callable[[], BaseRaw]:
        delay = TUBE_DELAY_MS if self.acoustic_onset else 0.0

        def _loader() -> BaseRaw:
            raw = read_raw_eeglab(path, preload=True, verbose="ERROR")
            ann = {a["description"]: a["onset"] for a in raw.annotations}
            begin = ann["stimBegin"] * FS
            if measured:
                onset, drift = begin + (row.onset_ms + delay) * FS / 1e3, row.drift_ppm * 1e-6
            else:
                onset, drift = ann["S  1"] * FS + (TRIGGER_TO_SOUND_MS + delay) * FS / 1e3, 0.0
            n_stim = round((ann["stimEnd"] - ann["stimBegin"]) * FS)
            raw.set_channel_types({"Sound": "misc"}, verbose="ERROR")
            raw.set_montage(None)
            out = crop_on_audio_clock(raw, onset, math.ceil(n_stim * FS_OUT / FS), drift=drift, sfreq_out=FS_OUT)
            out.info["description"] = provenance(
                "stimtrack_xcorr" if measured else "hw_trigger", TRIGGER, NOTES,
                drift_ppm=float(row.drift_ppm) if measured else None,
                jitter_ms=float(row.lag_sd_ms) if measured else 0.14,
                onset_source="StimTrak Sound channel" if measured else "S 1 trigger (no stimulus on the Sound channel)",
                onset_ms_from_stimBegin=round((onset - begin) * 1e3 / FS, 4), acoustic_onset=self.acoustic_onset,
                file=os.path.relpath(path, self.root), reference="bipolar (vertex - mastoid), as recorded",
                units_as_shipped="V (EEGLAB)", first_half_of_invention=half)
            return out

        return _loader


def _track_loader(mat: str, instruments: tuple, half: bool = False) -> Callable[[], dict]:
    """Sum of the given normalised tracks (vibratos zeroed) at 44.1 kHz; half: the first ceil(n / 2) samples."""
    def _load() -> dict:
        d = _read_mat(mat)
        x = sum(np.asarray(d[k], np.float64) for k in instruments)
        if half:
            x = x[:math.ceil(len(x) / 2)]
        return {"fs": AUDIO_FS, "data": x[None, :].astype(np.float32)}

    return _load


@lru_cache(maxsize=1)
def _read_mat(path: str) -> dict:
    d = read_mat(path)
    if float(d["Fs"]) != AUDIO_FS:
        raise ValueError(f"{path}: {d['Fs']} Hz, expected {AUDIO_FS}")
    return d


ADAPTOR = Etard2022Adaptor
