"""wang2022 (MEG, Elekta TRIUX, shipped already tSSS'd by the authors, MaxFilter 2.2.15): adapted from
yang2026_validate.py / habersetzer2025_validate.py. Differences:
- one variant only ("asis"): the standardised data as stored, NO Maxwell filtering in the validation (already tSSS);
  magnetometers (102, picks 'mag', info bads excluded by the repo load_neural; none are marked), no re-referencing.
- unit = subject (all 60 stories over the 6 visits/sessions together; sessions are not separate units).
- memory (a subject is ~5 h of 306-channel MEG): every pass loads one trial at a time. Pass 1 loads a trial with all
  307 channels once (repo checks.sanity), then keeps only 64 Hz / 128 Hz magnetometer features. Pass 2 is the repo
  checks.validate_subject on all 60 trials, with each record's loader picking 'mag' BEFORE load_data (only the
  magnetometers are read from disk); the validator itself keeps only 64 Hz data and summed HF cross-correlations.
- backward model: same method and parameters as habersetzer2025 (64 Hz, 0.5-8 Hz, lags 0-250 ms, LOTO ridge, lambda
  0.1 x mean eigenvalue, 50 circular + mismatched nulls, lag sweep +-1 s), but the lagged design matrices (~16 GB per
  subject) are not stored: per-trial X'X and X'y are accumulated and the LOTO fit uses (sum - held-out trial), which
  is the same normal equations; the held-out trial's design matrix is rebuilt from its 64 Hz data for prediction.
- latency TRF as before (128 Hz, 1-15 Hz, lags -200..600 ms, GFP), condition 'story'.
Cache: <out>/cache/asis/S0XX.json (resumable, one subject per file).
Usage: wang2022_validate.py <standardised> <out> [subjects, comma-separated]
"""
import copy
import json
import os
import sys
from pathlib import Path
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import zscore

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate import checks, group_by_subject  # noqa: E402
from cnsp_datasets.validate.load import pick_stimulus, resampled, stimulus_feature  # noqa: E402
from cnsp_datasets.validate.models import autocorr, forward_trf, xcorr  # noqa: E402

std, out = sys.argv[1:3]
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
V = "asis"
LIMIT = int(os.environ.get("WV_LIMIT", 0))  # smoke test only: first LIMIT trials per subject
FS, FS_T = 64, 128
LAGS = np.arange(0, 17)
SHIFTS = np.arange(-64, 65)
TLAGS = np.arange(round(-0.2 * FS_T), round(0.6 * FS_T) + 1)
sos = butter(4, [0.5, 8], "bandpass", fs=FS, output="sos")
sos_t = butter(4, [1, 15], "bandpass", fs=FS_T, output="sos")


def lagged(x, lags):
    n, c = x.shape
    X = np.zeros((n, c * len(lags)))
    for i, lag in enumerate(lags):
        X[: n - lag, i * c:(i + 1) * c] = x[lag:]
    return X


def solve(XtX, Xty, lam):
    return np.linalg.solve(XtX + lam * np.trace(XtX) / XtX.shape[0] * np.eye(XtX.shape[0]), Xty)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def decode(xs, ys, XtXs, Xtys, names, rng):
    """LOTO as habersetzer2025 decode(), from per-trial normal equations."""
    idx = np.arange(len(xs))
    res = dict(trial_index=list(map(int, idx)), r=[], null_circ=[], null_mismatch=[], sweep=[])
    A, b = sum(XtXs), sum(Xtys)
    for k in idx:
        w = solve(A - XtXs[k], b - Xtys[k], 1e-1)
        p, y = lagged(xs[k], LAGS) @ w, ys[k]
        n = len(y)
        res["r"].append(corr(p, y))
        res["null_circ"].append([corr(p, np.roll(y, s)) for s in rng.integers(5 * FS, n - 5 * FS, 50)])
        others = [i for i in idx if names[i] != names[k]]
        res["null_mismatch"].append([corr(p, np.resize(ys[i], n)) for i in others])
        res["sweep"].append([corr(p[100:-100], np.roll(y, s)[100:-100]) for s in SHIFTS])
    return res


def mag_loader(fn0):
    def _load():
        return fn0().pick("mag")  # unloaded raw: load_data then reads the magnetometers only
    return _load


os.makedirs(f"{out}/cache/{V}", exist_ok=True)
stim_cache = {}
for sub, recs in group_by_subject(open_source(std).iter_trials()).items():
    unit = f"S{sub:03d}"
    if only and f"{sub}" not in only:
        continue
    cf = f"{out}/cache/{V}/{unit}.json"
    if os.path.exists(cf):
        continue
    if LIMIT:
        recs = recs[:LIMIT]
    t0 = time.time()
    rng = np.random.default_rng(sub)
    sanity, extra = [], []
    xs, ys, XtXs, Xtys, names, conds = [], [], [], [], [], []
    tacc, txc = {}, {}
    for r in recs:
        raw = r.neural_data_fn()
        raw.load_data(verbose="ERROR")
        stim = pick_stimulus(r)
        x, fs = resampled(raw, FS)
        s = stimulus_feature(stim, "low", fs, stim_cache)
        info = checks.sanity(raw, x, fs, len(s))
        info.update(trial=r.trial, session=r.session, condition=r.condition, stimulus=stim.name,
                    flags=checks.sanity_flags(info))
        sanity.append(info)
        extra.append(dict(trial=r.trial, bads=list(raw.info["bads"])))
        del x
        raw.pick("mag")
        # backward model features
        x, _ = resampled(raw, FS)
        x = zscore(sosfiltfilt(sos, x, axis=-1), axis=-1).T
        e = stimulus_feature(stim, "low", FS, stim_cache)
        n = min(len(x), len(e))
        x, y = x[:n], zscore(sosfiltfilt(sos, e)[:n])
        X = lagged(x, LAGS)
        XtXs.append(X.T @ X); Xtys.append(X.T @ y)
        del X
        xs.append(x); ys.append(y); names.append(stim.name); conds.append(r.condition)
        # latency TRF
        xt, _ = resampled(raw, FS_T)
        st = stimulus_feature(stim, "low", FS_T, stim_cache)
        nt = min(xt.shape[1], len(st))
        xt = zscore(sosfiltfilt(sos_t, xt[:, :nt], axis=-1), axis=-1)
        st = zscore(sosfiltfilt(sos_t, st)[:nt])
        c = r.condition
        tacc[c] = tacc.get(c, 0) + autocorr(st, len(TLAGS))
        txc[c] = txc.get(c, 0) + xcorr(xt, st, TLAGS, [0])[0]
        del raw, xt
    t1 = time.time()
    print(f"{unit}: pass 1 ({len(recs)} trials) {t1 - t0:.0f} s", flush=True)
    res = dict(subject=sub, unit=unit, variant=V, n_trials=len(recs), sanity=sanity, trial_info=extra, subsets={})
    res["backward"] = dict(conditions=conds, sessions=[r.session for r in recs], trials=[r.trial for r in recs],
                           shifts_s=(SHIFTS / FS).tolist(), **decode(xs, ys, XtXs, Xtys, names, rng))
    del xs, ys, XtXs, Xtys
    trf = {c: forward_trf(tacc[c], txc[c], 1.0) for c in tacc}
    res["latency_trf"] = dict(lags_s=(TLAGS / FS_T).tolist(),
                              gfp={c: np.sqrt((w ** 2).mean(0)).tolist() for c, w in trf.items()},
                              n_trials={c: conds.count(c) for c in tacc})
    t2 = time.time()
    print(f"{unit}: backward {t2 - t1:.0f} s, r {np.mean(res['backward']['r']):.4f}", flush=True)
    rs = []
    for r in recs:
        r = copy.copy(r)
        r.neural_data_fn = mag_loader(r.neural_data_fn)
        rs.append(r)
    res["subsets"]["all"] = checks.validate_subject(rs, "mag", None, stim_cache, sub, checks.ALL_TIERS)
    json.dump(res, open(cf + ".tmp", "w"))
    os.replace(cf + ".tmp", cf)
    a = res["subsets"]["all"]
    print(f"{unit}: low r {a.get('low', {}).get('r', np.nan):.4f} p {a.get('low', {}).get('p_circ')} "
          f"pmm {a.get('low', {}).get('p_mismatch')}, mlr {a.get('mlr', {}).get('snr', np.nan):.2f} "
          f"p {a.get('mlr', {}).get('p')}, bs {a.get('brainstem', {}).get('snr', np.nan):.2f} "
          f"p {a.get('brainstem', {}).get('p')}; repo validator {time.time() - t2:.0f} s", flush=True)
    print(f"{unit} done in {time.time() - t0:.0f} s", flush=True)
print("=== done", flush=True)
