from __future__ import annotations

import re

from cnsp_datasets.datasets.nmed_base.adaptor import NmedAdaptor, Recording, Stimulus, recordings_matching

CLEAN_FS = 125
# trigger: (song, title, artist, samples of the authors' cleaned epoch at 125 Hz: song<code>_Imputed.mat, read from
# its header; matches the README's m:ss lengths)
SONGS = {
    21: (1, "First Fires", "Bonobo", 34795),
    22: (2, "Oino", "LA Priest", 33891),
    23: (3, "Tiptoes", "Daedelus", 34469),
    24: (4, "Careless Love", "Croquet Club", 36797),
    25: (5, "Lebanese Blonde", "Thievery Corporation", 36114),
    26: (6, "Canopée", "Polo & Pan", 34478),
    27: (7, "Doing Yoga", "Kazy Lambist", 36454),
    28: (8, "Until the Sun Needs to Rise", "Rüfüs du Sol", 36513),
    29: (9, "Silent Shout", "The Knife", 36712),
    30: (10, "The Last Thing You Should Do", "David Bowie", 37221),
}
SOURCE = ("length of the authors' cleaned epoch (song<trigger>_Imputed.mat, 125 Hz samples, +-4 ms); README m:ss "
          "agrees")
NOTES = ("NMED-T raw 1 kHz recordings (unfiltered, vertex reference), two per participant (5 songs each). Trial = "
         "one song, from the audio onset (first 128 click - 1 s) for the length of the authors' cleaned epoch "
         "(+-4 ms; the exact audio length is not published). Drift from the recording's clicks (5 per song), "
         "corrected by default. No stimulus audio (commercial songs; README/paper give titles and Amazon ASINs). "
         "See notes.md.")


def _stimuli() -> dict[int, Stimulus]:
    return {code: Stimulus(f"song{song:02d}", n / CLEAN_FS, "listening",
                           {"song": song, "song_title": title, "artist": artist}, SOURCE)
            for code, (song, title, artist, n) in SONGS.items()}


def _parse_name(name: str) -> tuple[str, str] | None:
    m = re.fullmatch(r"(\d\d)_([12])_raw\.mat", name)
    return (f"S{m.group(1)}", m.group(2)) if m else None  # participantInfo.mat labels: S02 for 02_*_raw.mat


class Losorelli2017Adaptor(NmedAdaptor):
    """
    Losorelli et al. 2017 NMED-T (Stanford Digital Repository jn859kj8079): 20 listeners (S02..S23 without S18 and
    S22; files 02_1_raw.mat ...), 10 full-length electronic songs with steady beats heard once each, over two
    recordings of 5 songs. EGI 128-channel HydroCel at 1 kHz (MATLAB v7.3 files). 200 trials.

    Condition "listening"; factors stimulus_id (trigger 21-30), song (1-10), song_title, artist. No stimulus (audio
    not published). See nmed_base.adaptor for onset, drift and bads.
    """
    FS = 1000.0
    NOTES = NOTES
    STIMULI = _stimuli()

    def recordings(self) -> list[Recording]:
        return recordings_matching(self.download_dir, "*_raw.mat", _parse_name)


ADAPTOR = Losorelli2017Adaptor
