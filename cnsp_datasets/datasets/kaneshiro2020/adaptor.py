from __future__ import annotations

import os
import re

import numpy as np
from scipy.io import loadmat

from cnsp_datasets.datasets.nmed_base.adaptor import NmedAdaptor, Recording, Stimulus, recordings_matching
from cnsp_datasets.datasets.nmed_base.clicks import Presentation

AUDIO_FS = 44100
# README "Stimulus information": song title and the trimmed length of the intact version (samples at 44.1 kHz);
# the reversed, phase-scrambled and measure-shuffled versions are derived from it (same length: notes.md 3)
SONGS = {1: ("Ainvayi Ainvayi", 11737729), 2: ("Daaru Desi", 11710898), 3: ("Haule Haule", 11599183),
         4: ("Malang", 11988658)}
VERSIONS = ("intact", "reversed", "phase_scrambled", "measure_shuffled")  # trigger blocks 21-24, 25-28, ...
LISTENS = {"1": "a", "2": "b", "2a": "b", "2b": "b"}
NOTES = ("NMED-H raw files as shipped: already filtered 0.3-50 Hz (Net Station, zero-phase) and downsampled to "
         "125 Hz by the authors (kept at 125 Hz); DIN onsets are in ms of the 1 kHz acquisition. Trial = one "
         "presentation (listen a = recording 1, b = recording 2), from the audio onset (first 128 click - 1 s) for "
         "the README's trimmed length of the song; drift from the recording's clicks (5 per trial), corrected by "
         "default. S15's second recording is split in 2a (first trial complete, second cut: skipped) and 2b. "
         "No stimulus audio (commercial songs; README gives iTunes ids and trim points). See notes.md.")


def _stimuli() -> dict[int, Stimulus]:
    out = {}
    for v, version in enumerate(VERSIONS):
        for song, (title, n) in SONGS.items():
            out[21 + 4 * v + song - 1] = Stimulus(
                f"song{song}_{version}", n / AUDIO_FS, version, {"song": song, "song_title": title, "version": version},
                "README trimmed length of the intact song (samples at 44.1 kHz); derived versions assumed equal")
    return out


def _parse_name(name: str) -> tuple[str, str] | None:
    m = re.fullmatch(r"(S\d+)_(1|2|2a|2b)_raw\.mat", name)
    return (m.group(1), m.group(2)) if m else None


class Kaneshiro2020Adaptor(NmedAdaptor):
    """
    Kaneshiro et al. 2020 NMED-H (Stanford Digital Repository sd922db3535): 48 listeners (S1..S58 with gaps), each
    heard 4 of 16 stimuli (4 Hindi pop songs x intact / reversed / phase-scrambled / measure-shuffled) twice (listens
    a, b; one recording each). EGI 128-channel HydroCel, shipped filtered 0.3-50 Hz at 125 Hz. 384 trials.

    Condition = version; factors stimulus_id (trigger 21-36), song, song_title, version, listen. No stimulus (audio
    not published). The raw files are searched recursively (the four RawEEG_individualRecordings zips extracted
    anywhere under download_dir). See nmed_base.adaptor for onset, drift and bads.
    """
    FS = 125.0
    NOTES = NOTES
    STIMULI = _stimuli()
    KNOWN_INCOMPLETE = {("S15", "2a", 25)}  # README: 2a holds trial 1 and an incomplete trial 2

    def __init__(self, download_dir: str, drift: str = "clicks", playback_gaps: str = "cut",
                 audio_dir: str | None = None):
        super().__init__(download_dir, drift, playback_gaps, audio_dir)
        sa = loadmat(self.path("stimAssignment.mat"))["stimAssignment"]
        self.assigned: dict[str, set[int]] = {}
        for row, code in zip(sa, sorted(self.STIMULI), strict=True):  # README: row 1 = stimulus 21, ...
            for cell in row:
                self.assigned.setdefault(str(np.squeeze(cell)), set()).add(code)

    def recordings(self) -> list[Recording]:
        recs = recordings_matching(self.download_dir, "**/S*_raw.mat", _parse_name)
        names = [os.path.basename(r.path) for r in recs]
        self.require(len(set(names)) == len(names), f"{self.download_dir}: raw files found twice")
        return sorted(recs, key=lambda r: (int(r.subject[1:]), r.label))

    def check_presentations(self, rec: Recording, pres: list[Presentation]) -> None:
        codes = {p.code for p in pres}
        self.require(codes <= self.assigned.get(rec.subject, set()),
                     f"{rec.path}: stimuli {sorted(codes)} not all assigned to {rec.subject} (stimAssignment.mat)")

    def trial_factors(self, rec: Recording, sid: int) -> dict:
        return {"listen": LISTENS[rec.label]}


ADAPTOR = Kaneshiro2020Adaptor
