"""chen2023: drift scan in the validation only (the standardised data are not changed).

Each standardised trial (magnetometers) is resampled onto a clock running d ppm fast (crop_on_audio_clock, onset 0:
MEG sample position = k (1 + d)), then the repo validator (checks.validate_subject) runs on all trials of a subject:
low tier for every d in DRIFTS, mlr + brainstem for d in HF_DRIFTS. Subjects: those with 24 trials, up to N_SUB.
Cache: <out>/S0XX.json (resumable). Usage: chen2023_drift_scan.py <standardised> <out>
"""
import copy
import json
import os
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.standardise.clock import crop_on_audio_clock  # noqa: E402
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate import checks, group_by_subject  # noqa: E402

std, out = sys.argv[1:3]
DRIFTS = [-500.0, 0.0, 250.0, 485.0, 750.0, 1000.0]
HF_DRIFTS = [0.0, 485.0]
N_SUB = int(os.environ.get("N_SUB", 12))
KEEP = ("r", "p_circ", "p_mismatch", "lags_s", "gfp", "null_gfp_50", "null_circ", "null_mismatch",
        "trial_offsets_s", "drift_ppm", "snr", "null_snr", "p", "null_gfp_95")

os.makedirs(out, exist_ok=True)
subjects = {s: r for s, r in group_by_subject(open_source(std).iter_trials()).items() if len(r) == 24}
cache = {}
for sub in sorted(subjects)[:N_SUB]:
    path = f"{out}/S{sub:03d}.json"
    if os.path.exists(path):
        continue
    t0 = time.time()
    raws = []
    for r in subjects[sub]:
        raw = r.neural_data_fn()
        raw.load_data(verbose="ERROR")
        raws.append(raw.pick("mag", exclude="bads"))
    res = dict(subject=sub, drifts={})
    for d in DRIFTS:
        recs = []
        for r, raw in zip(subjects[sub], raws):
            h = copy.copy(r)
            h.neural_data_fn = (lambda x, b: (lambda: crop_on_audio_clock(x, 0.0, x.n_times, b * 1e-6)))(raw, d)
            recs.append(h)
        tiers = checks.ALL_TIERS if d in HF_DRIFTS else ("low",)
        v = checks.validate_subject(recs, None, None, cache, 0, tiers)
        res["drifts"][str(d)] = {t: {k: x for k, x in v[t].items() if k in KEEP} for t in tiers if t in v}
    json.dump(res, open(path, "w"))
    print(f"S{sub:03d} {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
