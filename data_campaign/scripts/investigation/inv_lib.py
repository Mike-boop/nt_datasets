"""
Shared helpers for the 2026-11-28 BAD-FIT investigations (peng2026, wang2025, diliberto2023), on the caches of
extract_multi.py. Rate-agnostic versions of analyse.py / hf_trf.py pieces, plus a position-based channel mapping so
datasets without 10-20 names (EGI) can be matched against the hardware-triggered reference (fuglsang2018).

Sign convention (as before): + = the EEG response is later than the reference / than expected (onsets late).
"""
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402  (also puts the repository on sys.path)

import numpy as np  # noqa: E402
from scipy.linalg import toeplitz  # noqa: E402
from scipy.stats import zscore  # noqa: E402

from cnsp_datasets.validate.load import bandpass  # noqa: E402
from cnsp_datasets.validate.models import autocorr, forward_trf, score, xcorr  # noqa: E402

REF = "fuglsang2018"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7b4fd6"]


def load_cache(dataset, cache="cache"):
    files = sorted((R / dataset / "investigation" / cache).glob("sub-*.pkl"),
                   key=lambda p: int(p.stem[4:]) if p.stem[4:].isdigit() else p.stem)
    only = os.environ.get("INV_ONLY") if dataset != REF else None  # comma-separated subjects (quick tests)
    for f in files:
        if only and f.stem[4:] not in only.split(","):
            continue
        with open(f, "rb") as fh:
            yield pickle.load(fh)


def electrodes(dataset):
    """name -> unit vector from a sphere fit of the first electrodes.tsv of the standardised data."""
    f = sorted((R / dataset / "run2" / "standardised").glob("sub-*/ses-*/*/*_electrodes.tsv"))[0]
    rows = [ln.split("\t") for ln in f.read_text().splitlines()[1:]]
    names = [r[0] for r in rows]
    P = np.array([[float(v) for v in r[1:4]] for r in rows])
    ok = np.isfinite(P).all(1) & (np.abs(P).sum(1) > 0)
    names, P = [n for n, k in zip(names, ok) if k], P[ok]
    A = np.c_[2 * P, np.ones(len(P))]
    sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    U = P - sol[:3]
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return dict(zip(names, U))


def channel_pairs(target_chs, target_pos, ref_chs, ref_pos, max_deg=15.0):
    """[(i_target, i_ref)]: each reference channel paired with the nearest target channel within max_deg."""
    if set(ref_chs) <= set(target_chs):
        return [(target_chs.index(c), i) for i, c in enumerate(ref_chs)]
    tn = [c for c in target_chs if c in target_pos]
    T = np.array([target_pos[c] for c in tn])
    out = []
    for i, c in enumerate(ref_chs):
        if c not in ref_pos:
            continue
        ang = np.degrees(np.arccos(np.clip(T @ ref_pos[c], -1, 1)))
        j = int(np.argmin(ang))
        if ang[j] <= max_deg:
            out.append((target_chs.index(tn[j]), i))
    return out


def prep(trial, k, band, delta_s=0.0):
    """
    z-scored neural (C, m) and stimulus k (m,) band-passed; delta_s re-pairs them as if the onset were delta_s later
    (EEG sample i + delta paired with stimulus sample i); cut to the shorter.
    """
    fs = trial["fs"]
    x = trial["x"].astype(float)
    s = zscore(bandpass(trial["env_raw"][k].astype(float), band, fs))
    d = int(round(delta_s * fs))
    if d > 0:
        x = x[:, d:]
    elif d < 0:
        s = s[-d:]
    n = min(x.shape[1], len(s))
    return x[:, :n], zscore(s[:n])


def lag_idx(lags_s, fs):
    return np.arange(round(lags_s[0] * fs), round(lags_s[1] * fs) + 1)


def stats(x, s, lags):
    return autocorr(s, len(lags)), xcorr(x, s, lags, [0])[0]


def solve(st, idx=None, alpha=1.0):
    idx = range(len(st)) if idx is None else idx
    A = sum(st[i][0] for i in idx)
    X = sum(st[i][1] for i in idx)
    return X @ np.linalg.inv(toeplitz(A) + alpha * A[0] * np.eye(len(A)))


def match(trf, lags, pairs, ref_trf, ref_lags, win, max_shift, fs):
    """corr(d) between ref_trf[ref ch, ref lags in win] and trf[target ch, same lags + d]; d in +-max_shift."""
    ti = [p[0] for p in pairs]
    ri = [p[1] for p in pairs]
    w = (ref_lags >= round(win[0] * fs)) & (ref_lags <= round(win[1] * fs))
    Rv = ref_trf[ri][:, w]
    Rv = (Rv - Rv.mean()).ravel()
    pos = {int(v): i for i, v in enumerate(lags)}
    d = np.arange(-round(max_shift * fs), round(max_shift * fs) + 1)
    out = np.full(len(d), np.nan)
    for j, dd in enumerate(d):
        idx = [pos.get(int(v) + dd) for v in ref_lags[w]]
        if None in idx:
            continue
        v = trf[ti][:, idx]
        v = (v - v.mean()).ravel()
        out[j] = v @ Rv / np.sqrt((v @ v) * (Rv @ Rv))
    return d / fs, out


def peak(d, y):
    if not np.isfinite(y).any():
        return np.nan
    return float(d[int(np.nanargmax(y))])


def peak_interp(d, y):
    if not np.isfinite(y).any():
        return np.nan
    i = int(np.nanargmax(y))
    if i in (0, len(y) - 1):
        return np.nan
    a, b, c = y[i - 1:i + 2]
    den = a - 2 * b + c
    return float(d[i] + (0.5 * (a - c) / den if den < 0 else 0) * (d[1] - d[0]))


def boot_match(st, lags, pairs, ref_trf, ref_lags, win, max_shift, fs, rng, n_boot=200):
    """Peak of the full-data match curve and its bootstrap (over trials) CI; also the curve."""
    d, c = match(solve(st), lags, pairs, ref_trf, ref_lags, win, max_shift, fs)
    bs = [peak(d, match(solve(st, rng.integers(0, len(st), len(st))), lags, pairs, ref_trf, ref_lags, win,
                        max_shift, fs)[1]) for _ in range(n_boot)] if len(st) > 1 else [np.nan]
    bs = np.array(bs, float)
    ci = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))] if np.isfinite(bs).sum() > 10 else None
    return dict(peak_s=peak(d, c), peak_r=float(np.nanmax(c)), r_at0=float(c[np.argmin(abs(d))]), ci=ci,
                frac_boot_within_30ms=float(np.mean(np.abs(bs - peak(d, c)) <= 0.03))), d, c


def reference(fs_cache, band, lags_s, feature=0, fs_out=None):
    """
    Reference subject TRFs (fuglsang2018 cache 'cache' (64 Hz) or 'cache128'), feature 0 = attended, -1 = mixture.
    fs_out: interpolate the TRFs onto another rate's lag grid (e.g. 50 Hz). Returns chs, lags, {subject: trf}.
    """
    subs = load_cache(REF, fs_cache)
    out = {}
    for sub in subs:
        trials = sub["trials"]
        chs = trials[0]["ch_names"]
        fs = trials[0]["fs"]
        lags = lag_idx(lags_s, fs)
        sel = [t for t in trials if t["ch_names"] == chs and (feature != -1 or t["mixture"])]
        st = [stats(*prep(t, feature, band), lags) for t in sel]
        out[sub["subject"]] = solve(st)
    if fs_out and fs_out != fs:
        lo = lag_idx(lags_s, fs_out)
        out = {k: np.array([np.interp(lo / fs_out, lags / fs, ch) for ch in v]) for k, v in out.items()}
        lags = lo
    return chs, lags, out


def loso_calibration(chs, lags, trfs, win, max_shift, fs):
    pairs = [(i, i) for i in range(len(chs))]
    cal = {}
    for s in trfs:
        g = np.mean([v for k, v in trfs.items() if k != s], 0)
        d, c = match(trfs[s], lags, pairs, g, lags, win, max_shift, fs)
        cal[str(s)] = peak(d, c)
    return cal


def cv_shift_curve(xs, ss, fs, max_shift, lags_win=(0.0, 0.4), n_folds=5, step=1):
    """Held-out r (channel mean) per trial for a global stimulus shift d (+ = stimulus delayed)."""
    lags = lag_idx(lags_win, fs)
    d = np.arange(-round(max_shift * fs), round(max_shift * fs) + 1, step)
    ac = [autocorr(s, len(lags)) for s in ss]
    xc = [xcorr(x, s, lags, d) for x, s in zip(xs, ss)]
    sums = [(s.sum(), x.sum(1), (x ** 2).sum(1), x.shape[1]) for x, s in zip(xs, ss)]
    r = np.full((len(xs), len(d)), np.nan)
    for idx in np.array_split(np.arange(len(xs)), min(n_folds, len(xs))):
        train = [i for i in range(len(xs)) if i not in set(idx)]
        if not train:
            continue
        W = forward_trf(sum(ac[i] for i in train), sum(xc[i] for i in train), 1.0)
        for i in idx:
            r[i] = score(W, xc[i], ac[i], *sums[i]).mean(-1)
    return d / fs, r


def gfp(trf):
    return np.sqrt((trf ** 2).mean(-2))


def gfp_null(xs, ss, lags, fs, rng, n_null=30):
    """TRF GFP for the true alignment and circular-shift nulls (shifts >= 5 s)."""
    ac = [autocorr(s, len(lags)) for s in ss]
    out = []
    for k in range(n_null + 1):
        X = 0
        for x, s in zip(xs, ss):
            sh = 0 if k == 0 else int(rng.integers(5 * fs, max(5 * fs + 1, len(s) - 5 * fs)))
            X = X + xcorr(x, s, lags, [sh])[0]
        out.append(gfp(X @ np.linalg.inv(toeplitz(sum(ac)) + sum(ac)[0] * np.eye(len(lags)))))
    return out[0], np.median(out[1:], 0), np.percentile(out[1:], 95, 0)
