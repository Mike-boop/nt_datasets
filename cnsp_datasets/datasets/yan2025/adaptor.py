from __future__ import annotations

import json
import os

from cnsp_datasets.datasets.yan2024.adaptor import Yan2024Adaptor

# subject -> bads per montage (notes 5; same rule as yan2024; R/yan2025/bads.json, bads.png)
BADS = {1: {"eeg": ["T8"]}, 10: {"eeg": ["CP1", "Pz"]}, 11: {"eeg": ["Fp1", "AF7"]}}
with open(os.path.join(os.path.dirname(__file__), "copied_channels.json")) as f:
    COPIED = {int(s): {int(t): c for t, c in v.items()} for s, v in json.load(f).items() if not s.startswith("_")}
VALIDATION_TIER = {"eeg": "low", "around-ear-eeg": "low"}  # notes 10
NOTES = ("Non-block design: the 40 trials (attended loudspeaker by trial code, as in yan2024) in a random order per "
         "participant (the recording order matches the authors' real_tail.mat play-order table in all 16). Same "
         "stimuli, room, loudspeakers, amplifiers and trigger path as yan2024. Trial = start trigger (code = trial "
         "1-40) for 60 s, the length of the shipped envelopes; end trigger 60.005-60.024 s later (software timing, "
         "not corrected). No audio is released: stimuli are the authors' envelopes (8 ERB bands 150-8000 Hz, "
         "Hilbert, ^0.3, 8 Hz low-pass, averaged; 64 Hz; identical to yan2024's). Scalp (Neuracle NeuSen W 64, "
         "1 kHz) and around-ear EEG (two cEEGrids, TMSi SAGA, 500 Hz) recorded simultaneously from the same trigger "
         "pulses: ns_type 'eeg' and 'around-ear-eeg', each cut at its own trigger. sub013 scalp: in 30 trials 27-42 "
         "channels carry one identical signal (no electrode of their own); they are marked bad per trial.")


class Yan2025Adaptor(Yan2024Adaptor):
    """
    Yan et al. 2025 (Interspeech; Zenodo 14887886): the yan2024 four-talker paradigm in a non-block design, 16 Mandarin
    listeners x 40 trials of 60 s, simultaneous scalp (Neuracle 64, 1 kHz) and around-ear EEG (two cEEGrids, TMSi
    SAGA, 500 Hz). Stimuli: the four talkers' 64 Hz envelopes (no audio released). Options as yan2024.
    """
    SCALP_GLOB = "**/scalpeeg/sub*/data.bdf"
    EAR_GLOB = "**/eareeg/sub*/sub*.DATA.Poly5"
    BADS = BADS
    VALIDATION_TIER = VALIDATION_TIER
    NOTES = NOTES
    COPIED = COPIED


ADAPTOR = Yan2025Adaptor
