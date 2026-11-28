from __future__ import annotations

import os
from typing import Callable, Iterable

import mne
from mne.io import BaseRaw

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.iohelpers import audio_loader, mark_bads, rename_channels
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

SET = os.path.join("sourcedata", "{sub}", "eeg", "{sub}_task-ListeningandResponse_eeg.set")
WAV = os.path.join("Code", "ESongs", "{}.esh.wav")
RATINGS = os.path.join("stimuli", "Behavioural_data")
N_SONGS = 12
# song durations (s) of the wavs; a song is identified by its stm+ -> fxnd interval, which exceeds the wav by
# 31-62 ms in every subject (notes section 3)
SONG_S = {1: 125.993, 2: 114.878, 3: 132.746, 4: 111.421, 5: 124.543, 6: 100.030, 7: 116.469, 8: 121.757,
          9: 126.466, 10: 129.441, 11: 113.103, 12: 117.776}
MAX_RESIDUAL_S = 0.1
# Song_Description: title - artist, genre, language of the lyrics (None: instrumental)
SONGS = {
    1: ("Trip to the lonely planet - Mark Alow", "Deep House", None),
    2: ("Sail - Awolnation", "Indie", "English"),
    3: ("Concept 15 - Kodomo", "Electronics", None),
    4: ("Aurore - Claire David", "New Age", None),
    5: ("Proof - Idiotape", "Electronic Dance", None),
    6: ("Glider - Tycho", "Ambient", None),
    7: ("Raag Bihag - B. Sivaramakrishna Rao", "Hindustani Classical", None),
    8: ("Albela sajan - Ismail Darbar", "Indian Semi-Classical", "Hindi"),
    9: ("Mor Bani Thanghat Kare - Sanjay Leela Bhansali", "Indian Folk", "Gujarati"),
    10: ("Fallin - Dr. SaxLove", "Soft Jazz", None),
    11: ("Master of Running - Rickeyabo", "Goth Rock", None),
    12: ("JB - Nobody.one", "Progressive Instrumental Rock", None),
}
REFERENCE = "Cz"  # E129, the recording reference (all zeros)
# flat, disconnected or noise-only channels per subject (screen in notes section 5); the flat reference Cz is added
BADS = {
    "sub-001": ["E114", "E119"], "sub-003": ["E49", "E55"], "sub-005": ["E44"], "sub-007": ["E56", "E120"],
    "sub-008": ["E56", "E99", "E107"], "sub-011": ["E114"], "sub-012": ["E13"], "sub-013": ["E78"],
    "sub-014": ["E66"], "sub-016": ["E48", "E57", "E119"], "sub-017": ["E44", "E52", "E56"], "sub-018": ["E48"],
    "sub-019": ["E42", "E47", "E48"], "sub-020": ["E45", "E46", "E113", "E114", "E125"],
}
TRIGGER = "software (E-Prime 2 NetStation extension 'stm+' marker; no DIN; Bluetooth-capable speakers, latency unknown)"
NOTES = ("Raw NetStation recording (sourcedata, continuous; 1000 Hz for 11 subjects, 250 Hz for 9, kept), "
         "reference Cz (E129, flat, marked bad). Trial = one song, from its E-Prime 'stm+' marker to 'fxnd' "
         "(marker sent at sound-object onset; sound latency of the speakers unknown, no hardware trigger). "
         "Song identified by the marker interval vs the wav durations (checked against the BIDS per-song runs). "
         "Drift not measurable (marker intervals exceed the wavs by a song-specific 31-62 ms, constant across "
         "subjects).")


class Miyapuram2022Adaptor(BaseAdaptor):
    """
    MUSIN-G (Miyapuram et al. 2022, OpenNeuro ds003774): 20 listeners, EGI HydroCel 128 + Cz reference, 12 songs of
    different genres heard once each (eyes closed), with familiarity and enjoyment ratings. Read from the continuous
    raw recordings in `sourcedata/` at their native rate; trial = song in presentation order, stimulus `songNN` =
    the played wav (8 kHz stereo). See notes.md.
    """

    def __init__(self, download_dir: str):
        super().__init__(download_dir)
        self.subjects = [os.path.basename(p) for p in self.sorted_glob(self.path("sourcedata"), "sub-*")]
        self.ratings = _ratings(self.path(RATINGS))

    def parse(self) -> Iterable[TrialRecord]:
        for sub in self.subjects:
            subject, path = int(sub[4:]), self.path(SET.format(sub=sub))
            bads = [REFERENCE, *BADS.get(sub, [])]
            for trial, (song, onset, stop) in enumerate(_songs(path), 1):
                title, genre, lyrics = SONGS[song]
                enjoyment, familiarity = self.ratings[(subject, song)]
                description = provenance(
                    "sw_trigger", TRIGGER, NOTES, song=song, title=title, genre=genre, lyrics=lyrics,
                    stm_marker_s=onset, fxnd_marker_s=stop, enjoyment_rating=enjoyment,
                    familiarity_rating=familiarity, ratings_scale="1-5, 1 = most enjoyable / most familiar",
                    positions="template (MNE GSN-HydroCel-129; the shipped electrodes.tsv is a template too)",
                )
                name = f"song{song:02d}"
                stim = StimulusRecord("audio", name, audio_loader(self.path(WAV.format(song))), is_attended=True)
                yield TrialRecord(subject=subject, session=1, trial=trial, condition=name, ns_type="eeg",
                                  stimulus=stim, factors={"song": song, "genre": genre, "language": lyrics},
                                  neural_data_fn=_eeg_loader(path, onset, stop, bads, description))


def _songs(path: str) -> list[tuple[int, float, float]]:
    """(song, stm+ onset s, fxnd onset s) in presentation order; each song identified by the marker interval."""
    ann = mne.read_annotations(path)
    onsets = [float(o) for o, d in zip(ann.onset, ann.description) if d == "stm+"]
    stops = [float(o) for o, d in zip(ann.onset, ann.description) if d == "fxnd"]
    if len(onsets) != N_SONGS or len(stops) != N_SONGS:
        raise ValueError(f"{path}: {len(onsets)} stm+ and {len(stops)} fxnd markers, expected {N_SONGS}")
    out = []
    for onset, stop in zip(onsets, stops):
        song = min(SONG_S, key=lambda s: abs(stop - onset - SONG_S[s]))
        if not 0 <= stop - onset - SONG_S[song] <= MAX_RESIDUAL_S:
            raise ValueError(f"{path}: marker interval {stop - onset:.3f} s matches no song")
        out.append((song, onset, stop))
    if sorted(s for s, _, _ in out) != list(range(1, N_SONGS + 1)):
        raise ValueError(f"{path}: songs {[s for s, _, _ in out]} are not 1..{N_SONGS}")
    return out


def _ratings(path: str) -> dict:
    """{(subject, song): (enjoyment, familiarity)} from the whitespace-separated Behavioural_data table."""
    with open(path) as f:
        rows = [line.split() for line in f.read().splitlines()[1:] if line.strip()]
    return {(int(s), int(song)): (int(e), int(fam)) for s, song, e, fam in rows}


def _eeg_loader(path: str, onset: float, stop: float, bads: list[str], description: str) -> Callable[[], BaseRaw]:
    """The song's EEG from its stm+ marker (nearest sample) to fxnd, in V, original reference."""
    def _loader() -> BaseRaw:
        raw = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")  # uV -> V by MNE
        sfreq = raw.info["sfreq"]
        raw.crop(round(onset * sfreq) / sfreq, round(stop * sfreq) / sfreq, include_tmax=False)
        raw.load_data(verbose="ERROR").set_annotations(None)
        rename_channels(raw, {"E129": REFERENCE}, types={REFERENCE: "eeg"})
        raw.set_montage("GSN-HydroCel-129", verbose="ERROR")  # template positions
        mark_bads(raw, bads)
        raw.info["description"] = description
        return raw
    return _loader


ADAPTOR = Miyapuram2022Adaptor
