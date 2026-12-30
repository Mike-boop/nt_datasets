"""DNN offset per subject and 8-trial block (presentation order: wav k at position k for S1-S8, at its index in
the authors' scut_suf_order for S9-S17; blocks were separated by longer breaks), plus per recording file.
Offset = sub-sample peak of the window-weighted mean attended curve; 95% CI by bootstrapping the block's trials;
z = (peak - median) / SD over d. Writes dnn_blocks.csv and a figure.
usage: dnn_blocks.py <dnn_dir> <markers_csv> <fig_dir>"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D, MK, FIG = sys.argv[1:4]
FS = 128
SUF = [24, 8, 32, 31, 7, 15, 29, 6, 12, 26, 9, 1, 5, 28, 20, 11, 30, 21, 2, 4, 10, 13, 17, 25, 14, 22, 23, 19, 16, 27,
       18, 3]
files = {(r["subject"], int(r["trial"])): r["file"] for r in csv.DictReader(open(MK))}


def position(s, k):
    return k if int(s[1:]) <= 8 else SUF.index(k) + 1


def est(C, W, lags):
    m = np.average(C, 0, W)
    k = int(np.nanargmax(m))
    z = (m[k] - np.nanmedian(m)) / np.nanstd(m)
    if not 0 < k < len(m) - 1:
        return (lags[0] + k) / FS, z
    a, b, c = m[k - 1:k + 2]
    return (lags[0] + k + 0.5 * (a - c) / (a - 2 * b + c)) / FS, z


rng = np.random.default_rng(0)
rows = []
for si in range(1, 18):
    s = f"S{si}"
    T = []
    for k in range(1, 33):
        d = np.load(f"{D}/{s}_w{k:02d}.npz")
        T.append(dict(k=k, pos=position(s, k), file=files[(s, k)], c=np.nanmean(d["att"].astype(float), 1),
                      n=d["att"].shape[1]))
        lags = d["lags"]
    groups = [(f"block{b + 1}", [t for t in T if 8 * b < t["pos"] <= 8 * b + 8]) for b in range(4)]
    if len({t["file"] for t in T}) > 1:
        groups += [(f"file {f}", [t for t in T if t["file"] == f]) for f in sorted({t["file"] for t in T})]
    groups += [("all", T)]
    for name, G in groups:
        C, W = np.array([t["c"] for t in G]), np.array([t["n"] for t in G], float)
        d, z = est(C, W, lags)
        boot = [est(C[i], W[i], lags)[0] for i in (rng.integers(0, len(G), len(G)) for _ in range(300))]
        rows.append(dict(subject=s, group=name, n_trials=len(G), d=d, z=z, ci_lo=np.percentile(boot, 2.5),
                         ci_hi=np.percentile(boot, 97.5), wavs=" ".join(str(t["k"]) for t in sorted(G, key=lambda t: t["pos"]))))
        print("%-4s %-15s n=%2d d=%+.3f [%+.3f %+.3f] z=%.1f" % (s, name, len(G), d, rows[-1]["ci_lo"], rows[-1]["ci_hi"], z))
with open(f"{D}/dnn_blocks.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
for si in range(1, 18):
    B = [r for r in rows if r["subject"] == f"S{si}" and r["group"].startswith("block")]
    for j, r in enumerate(B):
        x = si + (j - 1.5) * 0.18
        ax.errorbar(x, r["d"], [[r["d"] - r["ci_lo"]], [r["ci_hi"] - r["d"]]], fmt="o", color=f"C{j}", ms=4,
                    alpha=1 if r["z"] > 4 else 0.4, label=f"block {j + 1}" if si == 1 else None)
ax.axhline(np.median([r["d"] for r in rows if r["group"] == "all"]), color="k", lw=0.6)
ax.set(xticks=range(1, 18), xticklabels=[f"S{k}" for k in range(1, 18)], ylim=(-0.1, 0.7),
       ylabel="DNN offset d (s) re S marker", title="li2022 DNN offset per 8-trial block (95% CI, trial bootstrap; faded: z<=4)")
ax.legend()
fig.savefig(f"{FIG}/dnn_offset_per_block.png", dpi=110)
