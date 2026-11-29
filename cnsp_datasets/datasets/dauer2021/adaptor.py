from __future__ import annotations

import re

from cnsp_datasets.datasets.nmed_base.adaptor import NmedAdaptor, Recording, Stimulus, recordings_matching
from cnsp_datasets.standardise.iohelpers import audio_loader
from cnsp_datasets.standardise.trial_record import StimulusRecord

DURATION_S = 305.0  # README: "All stimuli were 5:05 in length" (the authors' EEG epochs are 5 min)
SOURCE = "README (all stimuli 5:05)"
TREMOLO = "TremoloStimulus.wav"
STIMULI = {
    21: Stimulus("piano_phase_original", DURATION_S, "original", {"version": "original"}, SOURCE),
    22: Stimulus("piano_phase_abrupt_change", DURATION_S, "abrupt_change", {"version": "abrupt_change"}, SOURCE),
    23: Stimulus("piano_phase_segment_shuffle", DURATION_S, "segment_shuffle", {"version": "segment_shuffle"},
                 SOURCE),
    24: Stimulus("piano_phase_remix", DURATION_S, "remix", {"version": "remix"}, SOURCE),
    25: Stimulus("piano_phase_tremolo", DURATION_S, "tremolo", {"version": "tremolo"}, SOURCE),
}
NOTES = ("NMED-M raw 1 kHz recordings (unfiltered, vertex reference), one per participant. Trial = one stimulus, "
         "from the audio onset (first 128 click - 1 s) for 305 s (README: all stimuli 5:05; the authors' epochs "
         "are 5 min). Drift from the recording's clicks (6 per stimulus), corrected by default. Stimulus audio: "
         "only the Tremolo stimulus (25) is published (TremoloStimulus.wav, attached to its trials); 21-24 are "
         "commercial or derived from commercial recordings (not published). S08's stimulus 25 was excluded by the "
         "authors (> 30 bad electrodes) but is kept here; S11's recording was corrected by hand by the authors "
         "(failed trials at the start removed; its first trial lacks the 1 s click: onset from the 61 s click). "
         "See notes.md.")


def _parse_name(name: str) -> tuple[str, str] | None:
    m = re.fullmatch(r"RawEEG_(S\d\d)\.mat", name)
    return (m.group(1), "1") if m else None


class Dauer2021Adaptor(NmedAdaptor):
    """
    Dauer et al. 2021 NMED-M (Stanford Digital Repository kt396gb0630): 30 listeners (S01..S30), one recording each
    with five 5:05 stimuli around Steve Reich's Piano Phase (21 original, 22 abrupt change, 23 segment shuffle, 24
    remix, 25 tremolo), heard once each. EGI 128-channel HydroCel at 1 kHz. 150 trials.

    Condition = version; factors stimulus_id (21-25), version. Stimulus: only the published TremoloStimulus.wav,
    on the trials of stimulus 25 (`tremolo_audio=False` leaves it out); the others carry none. See
    nmed_base.adaptor for onset, drift and bads.
    """
    FS = 1000.0
    NOTES = NOTES
    STIMULI = STIMULI
    REREFERENCED = {("S11", "1"): (
        "unknown: S11 was 'manually corrected' by the authors (README) and is not raw: high-passed (no DC), row 129 "
        "(VREF) is not zero but a Cz-like signal (r 0.8-0.9 with its neighbours), so it was re-referenced to an "
        "undocumented reference")}

    def __init__(self, download_dir: str, drift: str = "clicks", playback_gaps: str = "cut",
                 tremolo_audio: bool = True, audio_dir: str | None = None):
        super().__init__(download_dir, drift, playback_gaps, audio_dir)
        self.tremolo_audio = self.choice("tremolo_audio", tremolo_audio, (True, False))

    def recordings(self) -> list[Recording]:
        return recordings_matching(self.download_dir, "RawEEG_S*.mat", _parse_name)

    def stimuli(self, sid: int) -> list[StimulusRecord]:
        if not (self.tremolo_audio and sid == 25):
            return []
        return [StimulusRecord("audio", self.STIMULI[sid].name, audio_loader(self.path(TREMOLO)), True, "audio")]


ADAPTOR = Dauer2021Adaptor
