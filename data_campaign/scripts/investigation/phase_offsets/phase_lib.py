"""
Phase-only (spectrally whitened) envelope regressors vs the envelope, for TRF offset templates (2026-11-29).

Regressor kinds (per trial, after cutting envelope and EEG to the shorter):
- 'env':   zscore(bandpass(envelope)), as the validator;
- 'phase': X = rfft(envelope - mean); Y = G(f) X / |X| (every bin's magnitude set to one, |X| floored at 1e-3 of
           its in-band median); G = |H(f)|^2 of the zero-phase Butterworth band-pass used for the EEG, so the band
           edges are tapered exactly as the EEG's; irfft, zscore;
- 'psd':   as 'phase' but divided by sqrt of a smoothed periodogram (moving average over PSD_SMOOTH_HZ), so the
           regressor's spectrum is flat on average but keeps local magnitude fluctuations.
EEG: zscore(bandpass(x)) with the same filter. TRFs: ridge, lambda = alpha * acorr[0] (alpha 1, as the validator),
from per-trial circular statistics (validate.models). Channels are mapped onto the 64 BioSemi 10-20 names
(by name, else nearest electrode within 15 deg after a sphere fit) so templates from different datasets compare.

Sign: + = the response is later than the template's (onsets early: the stimulus starts later than stated).
"""
import pickle
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repository (study ran on branch phase-offsets)

import mne  # noqa: E402
import numpy as np  # noqa: E402
from scipy.fft import irfft, rfft, rfftfreq  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402
from scipy.signal import butter, sosfiltfilt, sosfreqz  # noqa: E402
from scipy.linalg import toeplitz  # noqa: E402

from cnsp_datasets.validate.models import autocorr, xcorr  # noqa: E402

R = Path(os.environ.get("CNSP_REVIEW", "/data_storage/gu08wuvu/datasets/tmp/review")) / "phase_offsets"
FS = 128
FIT_LAGS = (-0.5, 0.9)
WINDOW = (-0.05, 0.35)
MAX_SHIFT = 0.3
STEP = 0.002  # matching grid (s), cubic spline of the TRFs
ALPHA = 1.0
PSD_SMOOTH_HZ = 0.5
KINDS = ("env", "phase", "psd")
BANDS = {"1-15": (1.0, 15.0), "0.5-8": (0.5, 8.0)}
_mont = mne.channels.make_standard_montage("biosemi64")
CANON = list(_mont.ch_names)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7b4fd6", "#8a8a8a"]


def lag_idx(fs=FS, lags=FIT_LAGS):
    return np.arange(round(lags[0] * fs), round(lags[1] * fs) + 1)


def _unit(pos):
    names = [n for n, p in pos.items() if np.isfinite(p).all() and np.abs(p).sum() > 0]
    P = np.array([pos[n] for n in names])
    A = np.c_[2 * P, np.ones(len(P))]
    c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:3]
    U = P - c
    return names, U / np.linalg.norm(U, axis=1, keepdims=True)


_CN, _CU = _unit(_mont.get_positions()["ch_pos"])


def canon_map(ch_names, pos, max_deg=15.0):
    """index into ch_names for each CANON name (or -1): by name, else nearest electrode within max_deg."""
    out = np.full(len(CANON), -1)
    have = {c.lower(): i for i, c in enumerate(ch_names)}
    try:
        names, U = _unit({n: pos[n] for n in ch_names if n in pos})
    except Exception:  # noqa: BLE001
        names, U = [], np.zeros((0, 3))
    for k, c in enumerate(CANON):
        if c.lower() in have:
            out[k] = have[c.lower()]
        elif len(names) >= 8:
            ang = np.degrees(np.arccos(np.clip(U @ _CU[_CN.index(c)], -1, 1)))
            j = int(np.argmin(ang))
            if ang[j] <= max_deg:
                out[k] = ch_names.index(names[j])
    return out


def _sos(band, fs=FS):
    return butter(4, [band[0], min(band[1], 0.45 * fs)], btype="bandpass", fs=fs, output="sos")


def zs(v):
    v = v - v.mean(-1, keepdims=True)
    return v / v.std(-1, keepdims=True)


def regressor(env, band, kind, fs=FS):
    sos = _sos(band, fs)
    if kind == "env":
        return zs(sosfiltfilt(sos, env))
    n = len(env)
    X = rfft(env - env.mean())
    f = rfftfreq(n, 1 / fs)
    G = np.abs(sosfreqz(sos, worN=f, fs=fs)[1]) ** 2
    inb = (f >= band[0]) & (f <= band[1])
    if kind == "phase":
        mag = np.abs(X)
    elif kind == "psd":
        w = max(1, int(round(PSD_SMOOTH_HZ / (fs / n))))
        mag = np.sqrt(uniform_filter1d(np.abs(X) ** 2, w, mode="nearest"))
    else:
        raise ValueError(kind)
    mag = np.maximum(mag, 1e-3 * np.median(mag[inb]))
    return zs(irfft(G * X / mag, n))


def frac_shift(env, delta_s, fs=FS):
    """env delayed by delta_s (s; fractional, linear interpolation, edge values held): s'(t) = s(t - delta)."""
    t = np.arange(len(env))
    return np.interp(t - delta_s * fs, t, env)


def load_subjects(dataset):
    files = sorted((R / "cache" / dataset).glob("sub-*.pkl"),
                   key=lambda p: (0, int(p.stem[4:])) if p.stem[4:].isdigit() else (1, p.stem))
    for f in files:
        with open(f, "rb") as fh:
            yield pickle.load(fh)


def subject_stats(sub, band, kinds=KINDS, shifts=(0.0,), n_null=20, seed=0):
    """
    Per trial and kind (and stimulus delay in s): autocorrelation (L,) and cross-correlation on CANON channels
    (64, L; NaN for unmapped), plus the summed circular-shift null cross-correlations (n_null, 64, L) at delay 0.
    """
    lags = lag_idx()
    rng = np.random.default_rng(seed)
    trials = [t for t in sub["trials"] if t["ch_names"] == sub["trials"][0]["ch_names"]]
    cmap = canon_map(trials[0]["ch_names"], trials[0]["pos"])
    ok = cmap >= 0
    sos = _sos(band)
    out = {k: {d: dict(A=[], X=[]) for d in shifts} for k in kinds}
    null = {k: 0 for k in kinds}
    for t in trials:
        n = min(t["x"].shape[1], len(t["env"]))
        if n < 20 * FS:
            continue
        x = zs(sosfiltfilt(sos, t["x"][:, :n].astype(float), axis=-1))[cmap[ok]]
        env = t["env"][:n].astype(float)
        m = 5 * FS
        sh = rng.integers(m, n - m, n_null) if n > 2 * m + 1 else rng.integers(n // 4, 3 * n // 4, n_null)
        for d in shifts:
            e = env if d == 0 else frac_shift(env, d)
            for k in kinds:
                s = regressor(e, band, k)
                g = xcorr(x, s, lags, np.concatenate([[0], sh]) if d == 0 else [0])
                X = np.full((len(CANON), len(lags)), np.nan)
                X[ok] = g[0]
                out[k][d]["A"].append(autocorr(s, len(lags)))
                out[k][d]["X"].append(X)
                if d == 0:
                    N = np.full((n_null, len(CANON), len(lags)), np.nan)
                    N[:, ok] = g[1:]
                    null[k] = null[k] + N
    for k in kinds:
        for d in shifts:
            out[k][d] = {q: np.array(v, np.float32) for q, v in out[k][d].items()}
    return out, {k: np.asarray(v, np.float32) for k, v in null.items()}


def solve(A, X, alpha=ALPHA):
    """TRF (..., 64, L) from summed A (L,) and X (..., 64, L)."""
    return X @ np.linalg.inv(toeplitz(A) + alpha * A[0] * np.eye(len(A)))


def trf_of(st, idx=None):
    idx = slice(None) if idx is None else idx
    return solve(st["A"][idx].astype(float).sum(0), st["X"][idx].astype(float).sum(0))


def _grid():
    t = np.arange(WINDOW[0], WINDOW[1] + 1e-9, STEP)
    d = np.arange(-MAX_SHIFT, MAX_SHIFT + 1e-9, STEP)
    return t, d


_G = np.round(np.arange(FIT_LAGS[0], FIT_LAGS[1] + 1e-9, STEP) / STEP).astype(int)  # fine lag grid (steps)


def fine(curve):
    """Cubic spline of (..., L) on lag_idx() onto the fine STEP grid _G."""
    curve = np.asarray(curve, float)
    if curve.ndim == 1:
        return CubicSpline(lag_idx() / FS, curve)(_G * STEP)
    out = np.full((len(curve), len(_G)), np.nan)
    ok = np.isfinite(curve).all(1)
    if ok.any():
        out[ok] = CubicSpline(lag_idx() / FS, curve[ok], axis=-1)(_G * STEP)
    return out


def match_curve(trf, template, mode="multi", fine_in=False):
    """
    corr(d) between template over WINDOW and trf read at WINDOW + d (cubic spline onto a STEP grid), on the
    channels both have. mode 'multi': (64, L) TRFs, vectorised over channels x lags; 'gfp': 1-D curves (gfp_rel;
    the validator's statistic). fine_in: inputs already on the fine grid (fine()).
    """
    t, d = _grid()
    i0 = int(np.searchsorted(_G, round(WINDOW[0] / STEP)))
    j0 = int(np.searchsorted(_G, round((WINDOW[0] - MAX_SHIFT) / STEP)))
    nt = len(t)
    if mode == "gfp":
        trf, template = trf[None], template[None]
    ch = np.isfinite(trf).all(-1) & np.isfinite(template).all(-1)
    if ch.sum() < (1 if mode == "gfp" else 8):
        return d, np.full(len(d), np.nan)
    F = trf[ch] if fine_in else fine(trf[ch])
    Tm = (template[ch] if fine_in else fine(template[ch]))[:, i0:i0 + nt]
    Tm = Tm - Tm.mean()
    W = np.lib.stride_tricks.sliding_window_view(F, nt, axis=1)[:, j0:j0 + len(d)]  # (ch, D, nt)
    n = Tm.size
    sy = W.sum((0, 2))
    syy = np.einsum("cdt,cdt->d", W, W)
    sxy = np.einsum("cdt,ct->d", W, Tm)
    vy = syy - sy ** 2 / n
    return d, sxy / np.sqrt(np.clip(vy, 1e-300, None)) / np.linalg.norm(Tm)


def peak(d, r):
    """Parabolic-refined argmax; NaN at the search edge or if all NaN."""
    if not np.isfinite(r).any():
        return np.nan
    i = int(np.nanargmax(r))
    if i in (0, len(r) - 1):
        return np.nan
    a, b, c = r[i - 1:i + 2]
    den = a - 2 * b + c
    return float(d[i] + (0.5 * (a - c) / den if den < 0 else 0.0) * (d[1] - d[0]))


def secondary(d, r, min_sep=0.06):
    """(height ratio, lag) of the highest local maximum >= min_sep s away from the main peak."""
    if not np.isfinite(r).any():
        return np.nan, np.nan
    i = int(np.nanargmax(r))
    loc = [j for j in range(1, len(r) - 1) if r[j] >= r[j - 1] and r[j] >= r[j + 1] and abs(d[j] - d[i]) >= min_sep]
    if not loc or r[i] <= 0:
        return np.nan, np.nan
    j = max(loc, key=lambda j: r[j])
    return float(r[j] / r[i]), float(d[j])


def gfp_rel(trf, null_trf):
    """GFP of the TRF / median null GFP (the validator's 'low' curve), as a (1, L) 'template' for mode 'gfp'."""
    ch = np.isfinite(trf).all(1)
    g = np.sqrt((trf[ch] ** 2).mean(0))
    gn = np.median(np.sqrt((null_trf[:, ch] ** 2).mean(1)), 0)
    return g / gn
