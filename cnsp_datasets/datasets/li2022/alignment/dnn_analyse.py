"""Summary of dnn_scan.py: per subject, window-weighted mean score vs d for attended, ignored and the mismatched
nulls; subject offset = sub-sample peak of the attended curve, 95% CI by bootstrapping trials; per trial, the
attended peak d and its z (peak minus median over d, over the SD over d) against the null trials' z distribution.
Also correlates the per-trial d with the marker duration error ((E - S) - wav, markers.csv).
usage: dnn_analyse.py <dnn_dir> <markers_csv> <fig_dir>"""
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D, MK, FIG = sys.argv[1:4]
FS = 128


def peak(c):
    k = int(np.nanargmax(c))
    if 0 < k < len(c) - 1 and np.all(np.isfinite(c[k - 1:k + 2])):
        a, b, cc = c[k - 1:k + 2]
        k = k + 0.5 * (a - cc) / (a - 2 * b + cc)
    return k


def curve(S):
    S = S.astype(float)
    return np.nanmean(S, 1)


def z(c):
    return (np.nanmax(c) - np.nanmedian(c)) / np.nanstd(c)


mk = {(r["subject"], int(r["trial"])): float(r["dur"]) - float(r["wav_identity"]) for r in csv.DictReader(open(MK))}
rows, subj = [], {}
for p in sorted(glob.glob(f"{D}/S*_w*.npz")):
    d = np.load(p)
    s, k = os.path.basename(p)[:-4].split("_w")
    LAGS = d["lags"]
    c = {st: curve(d[st]) for st in ["att", "ign", "null0", "null1"]}
    n = d["att"].shape[1]
    subj.setdefault(s, []).append((n, c))
    rows.append(dict(subject=s, wav=int(k), n=n, d_att=(LAGS[0] + peak(c["att"])) / FS, z_att=z(c["att"]),
                     d_ign=(LAGS[0] + peak(c["ign"])) / FS, z_ign=z(c["ign"]),
                     z_null0=z(c["null0"]), z_null1=z(c["null1"]), d_null0=(LAGS[0] + peak(c["null0"])) / FS,
                     marker_err_ms=1e3 * mk.get((s, int(k)), np.nan)))
zn = np.array([r[f"z_null{i}"] for r in rows for i in range(2)])
for r in rows:
    r["p_att"] = float((1 + np.sum(zn >= r["z_att"])) / (1 + len(zn)))
    r["p_ign"] = float((1 + np.sum(zn >= r["z_ign"])) / (1 + len(zn)))
with open(f"{D}/dnn_trials.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
order = sorted(subj, key=lambda x: int(x[1:]))
rng = np.random.default_rng(0)
summ = {}
for s in order:
    T = subj[s]
    W = np.array([n for n, _ in T], float)
    out = {}
    for st in ["att", "ign", "null0"]:
        C = np.array([c[st] for _, c in T])
        m = np.average(C, 0, W)
        boot = [(LAGS[0] + peak(np.average(C[i], 0, W[i]))) / FS
                for i in (rng.integers(0, len(T), len(T)) for _ in range(500))]
        out[st] = dict(d=(LAGS[0] + peak(m)) / FS, ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                       peak_score=float(np.nanmax(m)), z=float(z(m)))
    summ[s] = out
    print(s, "att d %+.3f [%+.3f %+.3f] z %.1f | ign d %+.3f z %.1f | null d %+.3f z %.1f" % (
        out["att"]["d"], *out["att"]["ci"], out["att"]["z"], out["ign"]["d"], out["ign"]["z"], out["null0"]["d"],
        out["null0"]["z"]))
allC = {st: np.mean([np.average([c[st] for _, c in subj[s]], 0, [n for n, _ in subj[s]]) for s in order], 0)
        for st in ["att", "ign", "null0", "null1"]}
sd = np.array([summ[s]["att"]["d"] for s in order])
boot = [(LAGS[0] + peak(np.mean([np.average([c["att"] for _, c in subj[order[i]]], 0, [n for n, _ in subj[order[i]]])
                                  for i in rng.integers(0, len(order), len(order))], 0))) / FS for _ in range(1000)]
pop = dict(d=(LAGS[0] + peak(allC["att"])) / FS, ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           subject_median=float(np.median(sd)), subject_sd=float(np.std(sd)), d_ign=(LAGS[0] + peak(allC["ign"])) / FS)
print("population", pop)
sig = [r for r in rows if r["p_att"] < 0.01]
print("trials p<0.01 attended: %d/%d; ignored: %d; null rate %.3f" % (
    len(sig), len(rows), sum(r["p_ign"] < 0.01 for r in rows), np.mean(zn >= np.percentile(zn, 99))))
ds = np.array([r["d_att"] for r in sig])
print("significant-trial d: median %+.3f, IQR %.3f, SD %.3f, MAD-SD %.3f" % (
    np.median(ds), np.subtract(*np.percentile(ds, [75, 25])), ds.std(), 1.4826 * np.median(np.abs(ds - np.median(ds)))))
dev_ = [(r["d_att"] - summ[r["subject"]]["att"]["d"], r["marker_err_ms"]) for r in sig if abs(r["d_att"] - pop["d"]) < 0.2]
a = np.array(dev_)
print("corr(per-trial d - subject d, marker duration error): r=%.3f n=%d" % (np.corrcoef(a.T)[0, 1], len(a)))
json.dump(dict(population=pop, subjects=summ), open(f"{D}/dnn_summary.json", "w"), indent=1)

lg = LAGS / FS
fig, axs = plt.subplots(3, 6, figsize=(20, 9), sharex=True, layout="constrained")
for ax, s in zip(axs.ravel(), order):
    for st, col in [("att", "C0"), ("ign", "C1"), ("null0", "0.6"), ("null1", "0.8")]:
        ax.plot(lg, np.average([c[st] for _, c in subj[s]], 0, [n for n, _ in subj[s]]), color=col, lw=1, label=st)
    ax.axvline(0, color="k", lw=0.5)
    ax.axvline(summ[s]["att"]["d"], color="C3", lw=0.8, ls="--")
    ax.set_title("%s: d=%+.3f s" % (s, summ[s]["att"]["d"]), fontsize=9)
ax = axs.ravel()[-1]
for st, col in [("att", "C0"), ("ign", "C1"), ("null0", "0.6"), ("null1", "0.8")]:
    ax.plot(lg, allC[st], color=col, lw=1)
ax.set_title("all: d=%+.3f s [%+.3f %+.3f]" % (pop["d"], *pop["ci"]), fontsize=9)
axs[0, 0].legend(fontsize=7)
fig.supxlabel("d (s): EEG matched to the sound d s after the S marker")
fig.supylabel("DNN match score (mean over 5 s windows)")
fig.suptitle("li2022 accou2023 match-mismatch DNN scan per subject (attended, ignored, two mismatched-wav nulls)")
fig.savefig(f"{FIG}/dnn_scan_per_subject.png", dpi=100)

fig, axs = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
for i, s in enumerate(order):
    R = [r for r in rows if r["subject"] == s]
    x = [i + (r["wav"] - 16) / 40 for r in R]
    axs[0].scatter(x, [r["d_att"] for r in R], c=["C0" if r["p_att"] < 0.01 else "0.75" for r in R], s=8)
axs[0].axhline(pop["d"], color="C3", lw=0.8)
axs[0].set(xticks=range(len(order)), xticklabels=order, ylabel="per-trial peak d (s)",
           title="per-trial DNN peak (blue: p<0.01 vs null trials)")
axs[0].tick_params(axis="x", labelsize=7)
axs[1].hist([r["z_att"] for r in rows], 40, alpha=0.6, label="attended", density=True)
axs[1].hist([r["z_ign"] for r in rows], 40, alpha=0.6, label="ignored", density=True)
axs[1].hist(zn, 40, alpha=0.6, label="mismatched (null)", density=True)
axs[1].set(xlabel="peak z over d", title="per-trial peak z")
axs[1].legend()
if len(a):
    axs[2].scatter(a[:, 1], 1e3 * a[:, 0], s=8)
axs[2].set(xlabel="marker (E-S) - wav duration (ms)", ylabel="per-trial d - subject d (ms)",
           title="does the DNN trial offset follow the marker error? (p<0.01 trials)")
fig.savefig(f"{FIG}/dnn_per_trial.png", dpi=100)
