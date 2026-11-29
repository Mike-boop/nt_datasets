"""peng2026 DNN timing check (accou2023 match-mismatch classifier, as data_campaign/scripts/dnn_offsets.py) per trial.

Stimulus: the binaural mixture (mean of the ear envelopes). Per trial: lag scan +-500 ms, 5 s windows, 1 s hop; cache
per trial. Then: pooled offset per group (sub-01..08 log onsets, sub-09 and sub-10..30 ECI markers), and the
per-trial peak against the trial's onset time in its run (within-run drift). The shipped (authors') onsets are
evaluated by shifting each trial's curve by onset_minus_authors_ms (lag = +(ours - authors) shifts the scan).
Sign as dnn_offsets.py: negative = neural data late relative to accou2023.
Usage: peng2026_dnn.py <standardised> <out>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # data_campaign/scripts (dnn_offsets)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
import dnn_offsets as D  # noqa: E402
from cnsp_datasets.standardise.flat_sink import FlatSourceV1  # noqa: E402

std, out = sys.argv[1:3]
os.makedirs(f"{out}/cache", exist_ok=True)
recs = sorted(FlatSourceV1(std, assume_first_attended=True).iter_trials(), key=lambda r: (r.subject, r.trial))
for i, r in enumerate(recs):
    path = f"{out}/cache/sub-{r.subject:02d}_trial-{r.trial:02d}.npz"
    if os.path.exists(path):
        continue
    raw = r.neural_data_fn()
    desc = json.loads(raw.info["description"])
    eeg, story = D.prepare(r)
    scores, starts = D.lag_scores(D.model, eeg, story, D.LAGS, D.SEG, round(D.HOP_S * D.FS), device=D.device)
    np.savez(path, n=len(starts), curve=scores.mean(1), onset_s=desc["onset_s"], shift_ms=desc["onset_minus_authors_ms"],
             source=desc["onset_source"], scene=r.condition, cue=desc["cue_direction"])
    peak = 1e3 * (D.LAGS[0] + D.peak_offset(scores.mean(1))) / D.FS
    print(f"{i + 1}/{len(recs)} sub {r.subject} trial {r.trial} peak {peak:+.0f} ms", flush=True)
print("=== done", flush=True)
