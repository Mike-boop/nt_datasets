"""
Drift estimates from the run.py caches (one applied drift at a time), per story, subject x day, subject and system.

Lag of a block = sub-sample peak of the block's mean curve, searched within +-SEARCH_MS of the subject-day's
whole-day peak (keeps the few flat/noisy blocks from jumping to the edge of the scan); the whole-day peak itself is
searched within +-100 ms of the system's expected lag (DNN -77 ms NeuroScan / -42 ms Neuracle, notes 13; decoder 0).
  B (DNN):     5 s windows averaged into BLOCK_S blocks; lag in ms (positive = neural early); drift = -slope.
  C (decoder): 30 s / 60 s windows of the held-out decoder; best shift in ms (positive = stimulus delayed);
               drift = +slope.
Estimators (Theil-Sen slopes, ppm = 1e3 x ms/s):
  story   per story, then the median over stories (subject-day) - noisy, reported for completeness
  pooled  block curves averaged over the stories at the same time-in-story, one Theil-Sen line (subject-day);
          CI by bootstrapping stories
  joint   (B only) cnsp_datasets.align.scan.joint_fit per story + pooled_drift per subject-day (jackknife SE)
Per system: block curves averaged over subjects (days 1+2 pooled per subject for NeuroScan), one line; CI by
bootstrapping subjects; plus the median of the per-subject pooled estimates (bootstrap CI).
"""
import glob
import os
import re
import sys

import numpy as np
from scipy.stats import theilslopes

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import paths  # noqa: E402  (puts the repository on sys.path)
from cnsp_datasets.align.scan import joint_fit, peak_offset, pooled_drift  # noqa: E402

OUT = str(paths.R / "pkueeg2025/drift_reestimate")
FS_DNN, SEG = 128, 640
BLOCK_S = 30
SEARCH_MS = 150
SKIP = {(1, 3), (11, 3)}  # day 3 of sub-01 and sub-11: backward r ~ 0 (do not track)
SYSTEM = {1: "NeuroScan", 2: "NeuroScan", 3: "Neuracle"}
EXPECTED_MS = {("B", "NeuroScan"): -77.0, ("B", "Neuracle"): -42.0}
N_BOOT = 1000
# joint_fit + pooled_drift (repo) collapses to ~0 ppm here: at drift 0 every window is read at an integer lag, any
# other drift reads linearly interpolated (lower) scores, and that bias beats the weak drift signal. Off by default.
JOINT = False


def load(sub, day, drift):
    return np.load(f"{OUT}/cache/sub-{sub:02d}_day-{day}_drift-{drift:g}.npz")


def available(drift):
    out = []
    for f in glob.glob(f"{OUT}/cache/sub-*_day-*_drift-{drift:g}.npz"):
        s, d = map(int, re.findall(r"sub-(\d+)_day-(\d)", f)[0])
        if (s, d) not in SKIP:
            out.append((s, d))
    return sorted(out)


def peak(curve, axis_ms, centre_ms):
    """Sub-sample peak (ms) of curve within +-SEARCH_MS of centre_ms."""
    sel = np.flatnonzero(np.abs(axis_ms - centre_ms) <= SEARCH_MS)
    k = peak_offset(curve[sel])
    return float(np.interp(k, np.arange(len(sel)), axis_ms[sel]))


def blocks(z, method):
    """Per story: (block centres s, block curves (n_blocks, n_axis)) and the lag axis (ms)."""
    out = {}
    for story in z["stories"]:
        if method == "B":
            sc, st = z[f"dnn_scores_{story}"], z[f"dnn_starts_{story}"]
            t = (st + SEG / 2) / FS_DNN
            idx = (t // BLOCK_S).astype(int)
            cur = np.array([sc[:, idx == b].mean(1) for b in np.unique(idx) if (idx == b).sum() >= BLOCK_S // 2])
            tc = np.array([t[idx == b].mean() for b in np.unique(idx) if (idx == b).sum() >= BLOCK_S // 2])
            axis = 1e3 * z["dnn_lags"] / FS_DNN
        else:
            cur, tc = z[f"dec{method[1:]}_curves_{story}"], z[f"dec{method[1:]}_t_{story}"]
            axis = z["shifts_ms"]
        out[int(story)] = (tc, cur)
    return out, axis


def sign(method):
    return -1.0 if method == "B" else 1.0


def line(tc, lags, method):
    """Theil-Sen drift (ppm) and intercept (ms) of lag vs time."""
    if len(tc) < 3:
        return np.nan, np.nan
    sl, ic, *_ = theilslopes(lags, tc)
    return sign(method) * 1e3 * sl, ic


def pooled_curves(bl):
    """Mean curve per block index over stories: block centres (s), curves, story counts."""
    n = max(len(t) for t, _ in bl.values())
    curves, tcs, counts = [], [], []
    for b in range(n):
        c = [cur[b] for t, cur in bl.values() if len(t) > b]
        tt = [t[b] for t, cur in bl.values() if len(t) > b]
        if len(c) >= 3:
            curves.append(np.mean(c, 0)); tcs.append(np.mean(tt)); counts.append(len(c))
    return np.array(tcs), np.array(curves), np.array(counts)


def pooled_fit(bl, axis, method, centre):
    tc, cur, _ = pooled_curves(bl)
    lags = np.array([peak(c, axis, centre) for c in cur])
    return line(tc, lags, method), tc, lags


def day_centre(bl, axis, method, day):
    """Whole-day peak of the mean block curve within +-100 ms of the expected lag."""
    allc = np.mean([cur.mean(0) for _, cur in bl.values()], 0)
    exp = EXPECTED_MS.get((method if method == "B" else "C", SYSTEM[day]), 0.0)
    sel = np.abs(axis - exp) <= 100
    return float(axis[sel][np.argmax(allc[sel])])


def subject_day(sub, day, drift, method, rng):
    z = load(sub, day, drift)
    bl, axis = blocks(z, method)
    centre = day_centre(bl, axis, method, day)
    (ppm, ic), tc, lags = pooled_fit(bl, axis, method, centre)
    keys = list(bl)
    boot = []
    for _ in range(N_BOOT):
        pick = rng.choice(keys, len(keys))
        bb = {i: bl[k] for i, k in enumerate(pick)}
        boot.append(pooled_fit(bb, axis, method, centre)[0][0])
    story = [line(t, np.array([peak(c, axis, centre) for c in cur]), method)[0] for t, cur in bl.values()]
    res = dict(sub=sub, day=day, method=method, ppm=ppm, ci=np.nanpercentile(boot, [2.5, 97.5]),
               story_median=float(np.nanmedian(story)), story_ppm=np.array(story), centre_ms=centre,
               intercept_ms=ic, tc=tc, lags=lags, bl=bl, axis=axis)
    if method == "B" and JOINT:
        fits = [joint_fit(z[f"dnn_scores_{story}"], z[f"dnn_starts_{story}"], z["dnn_lags"], FS_DNN, SEG,
                          drift_grid_ppm=np.arange(-400, 400.5, 2.0)) for story in z["stories"]]
        pdft = pooled_drift(fits, FS_DNN)
        res.update(joint_ppm=-pdft["drift_ppm"], joint_se=pdft["drift_se"])
    return res


def system_pool(results, units, method, rng):
    """results: {(sub, day): res}; units: {sub: [(sub, day), ...]}. Pooled line over subjects + subject medians."""
    def unit_curves(keys):
        bl = {}
        for k in keys:
            for s, v in results[k]["bl"].items():
                bl[(k, s)] = v
        return pooled_curves(bl)
    axis = next(iter(results.values()))["axis"]
    per = {u: unit_curves(ks) for u, ks in units.items()}
    centre = float(np.median([results[k]["centre_ms"] for ks in units.values() for k in ks]))

    def fit(us):
        n = min(len(per[u][0]) for u in us)
        tc = np.mean([per[u][0][:n] for u in us], 0)
        cur = np.mean([per[u][1][:n] for u in us], 0)
        return line(tc, np.array([peak(c, axis, centre) for c in cur]), method)[0]
    us = list(units)
    ppm = fit(us)
    boot = [fit(list(rng.choice(us, len(us)))) for _ in range(N_BOOT)]
    subj = {}
    for u, ks in units.items():
        bl = {}
        for k in ks:
            for s, v in results[k]["bl"].items():
                bl[(k, s)] = v
        subj[u] = pooled_fit(bl, axis, method, centre)[0][0]
    sv = np.array(list(subj.values()))
    mboot = [np.median(rng.choice(sv, len(sv))) for _ in range(N_BOOT)]
    return dict(pooled_ppm=ppm, pooled_ci=np.percentile(boot, [2.5, 97.5]), subject_ppm=subj,
                subject_median=float(np.median(sv)), subject_median_ci=np.percentile(mboot, [2.5, 97.5]))
