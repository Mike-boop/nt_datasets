"""Summary of dnn_scan_hrtf.py: per stimulus (clean attended talker, HRTF mix, HRTF attended-side ear, mismatched HRTF
mix), window-weighted mean DNN curve per subject, pooled d with a subject-bootstrap CI, peak score and z; per-subject
d for clean vs HRTF; figure audio_dnn_clean_vs_hrtf.png. usage: dnn_hrtf_analyse.py <dnn_hrtf_dir> <fig_dir>"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D, FIG = sys.argv[1:3]
FS = 128
ST = [("att", "clean attended talker", "C0"), ("mix", "HRTF mix (as played)", "C2"), ("ear", "HRTF attended-side ear", "C4"),
      ("null0", "HRTF mix of another wav", "0.6")]


def peak(c):
    k = int(np.nanargmax(c))
    if 0 < k < len(c) - 1:
        a, b, cc = c[k - 1:k + 2]
        return k + 0.5 * (a - cc) / (a - 2 * b + cc)
    return k


subj = {}
for p in glob.glob(f"{D}/S*_w*.npz"):
    d = np.load(p)
    s = os.path.basename(p).split("_w")[0]
    subj.setdefault(s, []).append((d["att"].shape[1], {k: np.nanmean(d[k].astype(float), 1) for k, _, _ in ST}))
    lags = d["lags"]
order = sorted(subj, key=lambda x: int(x[1:]))
print("subjects", len(order), "trials", sum(len(v) for v in subj.values()))
per = {k: np.array([np.average([c[k] for _, c in subj[s]], 0, [n for n, _ in subj[s]]) for s in order]) for k, _, _ in ST}
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(order), len(order)) for _ in range(1000)]
res = {}
for k, lab, _ in ST:
    m = per[k].mean(0)
    boot = [(lags[0] + peak(per[k][i].mean(0))) / FS for i in idx]
    res[k] = (lags[0] + peak(m)) / FS
    print("%-26s d = %+.4f s [%+.4f %+.4f]  peak %.3f  z %.1f" % (lab, res[k], np.percentile(boot, 2.5), np.percentile(boot, 97.5),
                                                               np.nanmax(m), (np.nanmax(m) - np.nanmedian(m)) / np.nanstd(m)))
diff = [(lags[0] + peak(per["mix"][i].mean(0)) - lags[0] - peak(per["att"][i].mean(0))) / FS for i in idx]
print("HRTF mix - clean attended d: %+.4f s [%+.4f %+.4f]" % (res["mix"] - res["att"], np.percentile(diff, 2.5), np.percentile(diff, 97.5)))
for s, a, b, e in zip(order, *[[(lags[0] + peak(c)) / FS for c in per[k]] for k in ["att", "mix", "ear"]]):
    print(f"  {s}: clean {a:+.3f}  mix {b:+.3f}  ear {e:+.3f}")
fig, axs = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
for k, lab, col in ST:
    axs[0].plot(lags / FS, per[k].mean(0), color=col, label=f"{lab}: d={res[k]:+.3f} s")
    axs[1].plot(lags / FS, per[k].mean(0), color=col)
axs[0].set(xlabel="d (s) re S marker", ylabel="DNN score (mean of subjects)", title="li2022 DNN scan: clean vs HRTF stimulus (17 subj)")
axs[0].legend(fontsize=8)
axs[1].set(xlim=(0.1, 0.35), xlabel="d (s)", title="zoom")
for ax in axs:
    ax.axvline(0.216, color="k", lw=0.5, ls="--")
fig.savefig(f"{FIG}/audio_dnn_clean_vs_hrtf.png", dpi=110)
