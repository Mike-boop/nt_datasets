"""chen2023 fine drift scan (validation only; the standardised data are not changed).

Drift d (MEG samples per audio sample - 1) is applied to the stimulus instead of the MEG: the neural sample t pairs
with stimulus time t / (1 + d), so the stimulus feature is stretched by (1 + d) (linear interpolation). To first
order this equals resampling the MEG as the adaptor would, and is ~100x cheaper (one channel). Scores per subject
and d, with the repo validator's own functions and settings (checks.LOW, checks.HF, checks.TIERS):
  low: checks.low_tier r (0.5-8 Hz envelope, 64 Hz, cross-validated);
  mlr: 30-60 Hz forward TRF SNR (window 18-45 ms vs negative lags) and its circular-shift p.
Subjects: those with 24 trials, up to N_SUB. Cache <out>/S0XX.json. Usage: chen2023_drift_fine.py <standardised> <out>
"""
import json
import os
import sys
from pathlib import Path
import time

import numpy as np
from scipy.stats import zscore

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate import checks, group_by_subject  # noqa: E402
from cnsp_datasets.validate.load import bandpass, pick_stimulus, resampled, stimulus_feature  # noqa: E402
from cnsp_datasets.validate.models import autocorr, forward_trf, xcorr  # noqa: E402

std, out = sys.argv[1:3]
DRIFTS = np.arange(350.0, 651.0, 25.0)
N_SUB = int(os.environ.get("N_SUB", 12))
TIER = checks.TIERS["mlr"]
checks.LOW.update(n_circ=1, n_mismatch=0)  # only the cross-validated r is used here; nulls do not change it


def stretch(s, n, d):
    """Stimulus resampled onto the MEG clock: value at MEG sample t is s(t / (1 + d)), t < n."""
    return np.interp(np.arange(n) / (1 + d * 1e-6), np.arange(len(s)), s)


os.makedirs(out, exist_ok=True)
subjects = {s: r for s, r in group_by_subject(open_source(std).iter_trials()).items() if len(r) == 24}
cache = {}
lags = checks._lag_samples(checks.HF["lags"], checks.HF["fs"])
lags_s = lags / checks.HF["fs"]
keep = checks._valid(lags_s, checks.HF["valid"])
for sub in sorted(subjects)[:N_SUB]:
    path = f"{out}/S{sub:03d}.json"
    if os.path.exists(path):
        continue
    t0 = time.time()
    rng = np.random.default_rng(0)
    low_x, low_s, names = [], [], []
    acc = {d: [0, 0] for d in DRIFTS}  # summed autocorr, xcorr (1 + nulls, C, L)
    for r in subjects[sub]:
        raw = r.neural_data_fn()
        raw.load_data(verbose="ERROR")
        raw.pick("mag", exclude="bads")
        stim = pick_stimulus(r)
        x, fs = resampled(raw, checks.LOW["fs"])
        low_x.append(x)
        low_s.append(stimulus_feature(stim, "low", fs, cache))
        names.append(stim.name)
        x, fs_hf = resampled(raw, checks.HF["fs"])
        del raw
        s = stimulus_feature(stim, "hf", fs_hf, cache)
        n = min(x.shape[1], len(s))
        xb = bandpass(x[:, :n], TIER["band"], fs_hf)
        del x
        m = round(checks.HF["min_shift"] * fs_hf)
        shifts = np.concatenate([[0], rng.integers(m, n - m, checks.HF["n_null"])])
        for d in DRIFTS:
            sb = zscore(bandpass(stretch(s, n, d), TIER["band"], fs_hf))
            acc[d][0] = acc[d][0] + autocorr(sb, len(lags))
            acc[d][1] = acc[d][1] + xcorr(xb, sb, lags, shifts)
        del xb
    res = dict(subject=sub, drifts_ppm=DRIFTS.tolist(), low_r=[], mlr_snr=[], mlr_p=[])
    for d in DRIFTS:
        neural, stims = [], []
        for x, s in zip(low_x, low_s):
            n = min(x.shape[1], len(s))
            neural.append(zscore(bandpass(x[:, :n], checks.LOW["band"], checks.LOW["fs"]), axis=-1))
            stims.append(zscore(bandpass(stretch(s, n, d), checks.LOW["band"], checks.LOW["fs"])))
        res["low_r"].append(float(checks.low_tier(neural, stims, names, checks.LOW["fs"],
                                                  np.random.default_rng(0))["r"]))
        trf = forward_trf(acc[d][0], acc[d][1], checks.HF["alpha"])[..., keep]
        ratio = checks.snr(trf, lags_s[keep], TIER["window"]["meg"], checks.HF["noise"])
        res["mlr_snr"].append(float(ratio[0]))
        res["mlr_p"].append(checks.p_value(ratio[0], ratio[1:]))
    json.dump(res, open(path, "w"))
    print(f"S{sub:03d} {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
