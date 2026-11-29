"""Attended-vs-ignored backward-decoder check on a standardised (flat) attention dataset.

Per subject, leave-one-trial-out ridge decoders (EEG 0.5-8 Hz, 64 Hz, lags 0-500 ms, original reference) for the
attended stream; held-out r with the attended and each ignored stream, 30-s decoding accuracy, and a lag sweep
(stimulus shifted by -1..+1 s against the EEG; peak should sit at 0). Feature: Hilbert envelope or its half-wave
rectified derivative (onset envelope). Optional: --seconds a,b uses only that window of every trial,
--conditions keeps only trials whose condition starts with one of the given prefixes.

Used for thornton2025 (moved 2026-11-29 from tmp/review/scripts/earEEG/aad_check.py; paths via paths.py,
FlatSourceV1 -> cnsp_datasets.reader.open_source).

usage: thornton2025_aad_check.py STD_DIR OUT_DIR [--feature env|onset] [--seconds a,b] [--conditions p1,p2]
       [--picks eeg]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.fft import next_fast_len  # noqa: E402
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from cnsp_datasets.reader import open_source  # noqa: E402

FS = 64
LAGS = np.arange(0, 33)
SHIFTS = np.arange(-64, 65, 2)
LAMBDA = 1.0  # ridge, relative to the mean diagonal of X'X
p = argparse.ArgumentParser()
p.add_argument("std")
p.add_argument("out")
p.add_argument("--feature", default="env")
p.add_argument("--seconds", default=None)
p.add_argument("--conditions", default=None)
p.add_argument("--picks", default="eeg")
p.add_argument("--max-subjects", type=int, default=0)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
SOS = butter(2, [0.5, 8], "bandpass", fs=FS, output="sos")
_env_cache = {}


def envelope(stim):
    key = (stim.name, a.feature)
    if key not in _env_cache:
        d = stim.data_fn()
        x, fs = np.asarray(d["data"], float)[0], int(d["fs"])
        e = np.abs(hilbert(x, next_fast_len(len(x)))[:len(x)])
        g = np.gcd(FS, fs)
        e = resample_poly(e, FS // g, fs // g)
        if a.feature == "onset":
            e = np.maximum(np.diff(e, prepend=e[0]), 0)
        _env_cache[key] = sosfiltfilt(SOS, e)
    return _env_cache[key]


def eeg(rec):
    raw = rec.neural_data_fn()
    raw.pick(a.picks.split(",") if "," in a.picks else a.picks, exclude="bads")
    x = raw.get_data()
    sf = raw.info["sfreq"]
    g = np.gcd(int(round(sf)), FS)
    x = resample_poly(x, FS // g, int(round(sf)) // g, axis=1)
    return sosfiltfilt(SOS, x, axis=1).T


def lagged(x):
    n, c = x.shape
    out = np.zeros((n, c * len(LAGS)))
    for i, L in enumerate(LAGS):  # EEG at t + L predicts stimulus at t
        out[:n - L, i * c:(i + 1) * c] = x[L:]
    return out


def zs(v):
    return (v - v.mean(0)) / (v.std(0) + 1e-12)


def r(u, v):
    u, v = u - u.mean(), v - v.mean()
    return float(u @ v / np.sqrt((u @ u) * (v @ v) + 1e-30))


trials = defaultdict(list)
for rec in open_source(a.std, assume_first_attended=True).iter_trials():
    if a.conditions and not rec.condition.startswith(tuple(a.conditions.split(","))):
        continue
    trials[rec.subject].append(rec)
subjects = sorted(trials)[:a.max_subjects or None]
lo, hi = (None, None) if not a.seconds else [int(float(s) * FS) for s in a.seconds.split(",")]
results = {}
for s in subjects:
    data = []
    for rec in trials[s]:
        att = [st for st in rec.stimulus if st.is_attended and st.feature_name == "audio"]
        ign = [st for st in rec.stimulus if not st.is_attended and st.feature_name == "audio"]
        if len(att) != 1 or not ign:
            continue
        x = eeg(rec)
        ea, ei = envelope(att[0]), [envelope(st) for st in ign]
        n = min([len(x), len(ea)] + [len(e) for e in ei])
        sl = slice(lo, min(hi, n) if hi else n)
        data.append((zs(x[sl]), zs(ea[sl]), [zs(e[sl]) for e in ei]))
    if len(data) < 3:
        continue
    X = [lagged(d[0]) for d in data]
    res = {"r_att": [], "r_ign": [], "acc30": [], "sweep": []}
    for k in range(len(data)):
        tr = [i for i in range(len(data)) if i != k]
        xx = sum(X[i].T @ X[i] for i in tr)
        xy = sum(X[i].T @ data[i][1] for i in tr)
        lam = LAMBDA * np.trace(xx) / len(xx)
        w = np.linalg.solve(xx + lam * np.eye(len(xx)), xy)
        pred = X[k] @ w
        res["r_att"].append(r(pred, data[k][1]))
        res["r_ign"].append(float(np.mean([r(pred, e) for e in data[k][2]])))
        W = 30 * FS
        for j in range(0, len(pred) - W + 1, W):
            ra = r(pred[j:j + W], data[k][1][j:j + W])
            res["acc30"].append(float(all(ra > r(pred[j:j + W], e[j:j + W]) for e in data[k][2])))
        sw = []
        for sh in SHIFTS:  # positive shift: stimulus delayed relative to the EEG
            e = np.roll(data[k][1], sh)
            m = slice(max(sh, 0), len(e) + min(sh, 0))
            sw.append(r(pred[m], e[m]))
        res["sweep"].append(sw)
    results[s] = {"r_att": float(np.mean(res["r_att"])), "r_ign": float(np.mean(res["r_ign"])),
                  "acc30": float(np.mean(res["acc30"])) if res["acc30"] else None,
                  "n_trials": len(data), "sweep": np.mean(res["sweep"], 0).tolist()}
    print(s, {k: v for k, v in results[s].items() if k != "sweep"}, flush=True)

subs = list(results)
att = np.array([results[s]["r_att"] for s in subs])
ign = np.array([results[s]["r_ign"] for s in subs])
sweep = np.array([results[s]["sweep"] for s in subs])
ms = SHIFTS / FS * 1000
mean_sw = sweep.mean(0)
k = int(np.argmax(mean_sw))
peak = ms[k]
if 0 < k < len(ms) - 1:  # parabolic interpolation
    y0, y1, y2 = mean_sw[k - 1:k + 2]
    peak = ms[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (ms[1] - ms[0])
boot = []
rng = np.random.default_rng(0)
for _ in range(1000):
    m = sweep[rng.integers(0, len(subs), len(subs))].mean(0)
    boot.append(ms[int(np.argmax(m))])
summary = {"feature": a.feature, "seconds": a.seconds, "conditions": a.conditions, "n_subjects": len(subs),
           "r_att_median": float(np.median(att)), "r_ign_median": float(np.median(ign)),
           "att_gt_ign": int((att > ign).sum()), "wilcoxon_p": float(wilcoxon(att, ign).pvalue),
           "acc30_median": float(np.median([results[s]["acc30"] for s in subs if results[s]["acc30"] is not None])),
           "sweep_peak_ms": float(peak), "sweep_peak_ci_ms": [float(np.percentile(boot, 2.5)),
                                                              float(np.percentile(boot, 97.5))]}
print(json.dumps(summary, indent=1))
tag = f"{a.feature}" + (f"_{a.seconds.replace(',', '-')}s" if a.seconds else "") + \
    (f"_{a.conditions.replace(',', '+')}" if a.conditions else "")
json.dump({"summary": summary, "subjects": results}, open(os.path.join(a.out, f"aad_{tag}.json"), "w"))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot(ign, att, "o")
lim = [min(att.min(), ign.min()) - 0.01, max(att.max(), ign.max()) + 0.01]
ax[0].plot(lim, lim, "k--", lw=0.8)
ax[0].set_xlabel("r ignored stream(s)")
ax[0].set_ylabel("r attended stream")
ax[0].set_title(f"backward 0.5-8 Hz ({a.feature}), attended > ignored {(att > ign).sum()}/{len(subs)}\n"
                f"Wilcoxon p {summary['wilcoxon_p']:.2g}; 30-s accuracy median {summary['acc30_median']:.2f}")
for sw in sweep:
    ax[1].plot(ms, sw, lw=0.5, alpha=0.5)
ax[1].plot(ms, mean_sw, "k", lw=2)
ax[1].axvline(0, color="k", ls=":")
ax[1].set_xlabel("stimulus shift (ms; positive = stimulus later)")
ax[1].set_ylabel("r attended")
ax[1].set_title(f"lag sweep: peak {peak:.0f} ms [{summary['sweep_peak_ci_ms'][0]:.0f}, "
                f"{summary['sweep_peak_ci_ms'][1]:.0f}]")
fig.tight_layout()
fig.savefig(os.path.join(a.out, f"r-attended-vs-r-ignored_{tag}.png"), dpi=110)
