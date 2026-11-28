from __future__ import annotations

import re

from cnsp_datasets.datasets.nmed_base.adaptor import NmedAdaptor, Recording, Stimulus, recordings_matching
from cnsp_datasets.datasets.nmed_base.clicks import Presentation

BASELINE = 21  # raw trigger of both pink-noise baselines (README: renumbered 122 / 123 in the clean files)
SOURCE = "README table 'Adjusted stimulus triggers' (480 s stimuli, 60 s baselines)"
STIMULI = {
    22: Stimulus("elgar_cello_concerto_mvt1", 480.0, "intact",
                 {"version": "intact", "baseline": False}, SOURCE),
    23: Stimulus("elgar_cello_concerto_mvt1_phase_scrambled", 480.0, "phase_scrambled",
                 {"version": "phase_scrambled", "baseline": False}, SOURCE),
    122: Stimulus("pink_noise_baseline_22", 60.0, "baseline", {"version": "baseline", "baseline": True}, SOURCE),
    123: Stimulus("pink_noise_baseline_23", 60.0, "baseline", {"version": "baseline", "baseline": True}, SOURCE),
}
# RawPhysio.zip (README: "under preparation"): ECG and two respiratory-effort belts from the same recording (same
# DIN_1 and length as the EEG file); values in uV (ECG QRS ~2 mV peak to peak)
PHYSIO = (("ECG", "ECG", "ecg"), ("Respiratory_Effort_Abdomen", "RESP_abdomen", "resp"),
          ("Respiratory_Effort_Chest", "RESP_chest", "resp"))
NOTES = ("NMED-E raw 1 kHz recordings (unfiltered, vertex reference). Trial = one presentation, from the audio "
         "onset (first 128 click - 1 s) for the README length: the 480 s Elgar excerpt (22) or its phase-scrambled "
         "control (23), each preceded by a 60 s low-level pink-noise baseline (raw trigger 21, one click; "
         "stimulus_id 122 / 123 as in the clean files). Drift from the recording's clicks (8 per stimulus), "
         "corrected by default. The end trigger (12 / 13) comes ~479.54 s after the audio onset. S14 was excluded "
         "by the authors (gross artefacts) but is kept here. Peripherals from RawPhysio.zip: ECG and abdomen/chest "
         "respiratory effort (assumed uV as shipped, read into V; flat ones marked bad). No stimulus audio "
         "(commercial recording; ask the authors). See notes.md.")


def _parse_name(name: str) -> tuple[str, str] | None:
    m = re.fullmatch(r"RawEEG_(S\d\d)\.mat", name)
    return (m.group(1), "1") if m else None


class Kaneshiro2024Adaptor(NmedAdaptor):
    """
    Kaneshiro et al. 2024 NMED-E (Stanford Digital Repository pp371jh5722): 24 listeners (S01..S24), one recording
    each: pink-noise baseline (60 s) + Elgar's Cello Concerto 1st movement (du Pre 1965, 480 s excerpt), and a
    baseline + its phase-scrambled control, in either order. EGI 128-channel HydroCel at 1 kHz. 96 trials.

    Condition intact / phase_scrambled / baseline; factors stimulus_id (22, 23, 122, 123), version, baseline. No
    stimulus (audio not published). Peripherals ECG, RESP_abdomen, RESP_chest from RawPhysio.zip (extracted
    anywhere under download_dir). See nmed_base.adaptor for onset, drift and bads.
    """
    FS = 1000.0
    NOTES = NOTES
    STIMULI = STIMULI

    @property
    def trial_codes(self) -> set[int]:
        return {BASELINE, 22, 23}

    def recordings(self) -> list[Recording]:
        return recordings_matching(self.download_dir, "RawEEG_S*.mat", _parse_name)

    def physio(self, rec: Recording) -> tuple | None:
        hits = self.sorted_glob(self.download_dir, f"**/RawPhysio_{rec.subject}.mat")
        self.require(len(hits) == 1, f"RawPhysio_{rec.subject}.mat found {len(hits)} times (extract RawPhysio.zip)")
        return hits[0], PHYSIO

    def stimulus_id(self, pres: list[Presentation], i: int) -> int:
        if pres[i].code != BASELINE:
            return pres[i].code
        nxt = pres[i + 1].code if i + 1 < len(pres) else None
        self.require(nxt in (22, 23), f"baseline trigger {BASELINE} at {pres[i].trigger_ms} ms not followed by 22/23")
        return 100 + nxt

    def check_presentations(self, rec: Recording, pres: list[Presentation]) -> None:
        sids = sorted(self.stimulus_id(pres, i) for i in range(len(pres)))
        self.require(sids == [22, 23, 122, 123], f"{rec.path}: stimuli {sids}, expected 22, 23 and their baselines")


ADAPTOR = Kaneshiro2024Adaptor
