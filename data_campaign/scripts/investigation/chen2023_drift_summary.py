"""chen2023 drift scan summary: low-tier r vs assumed drift per subject, and HF tiers at 0 vs 485 ppm.
Outputs R/chen2023/drift_scan/summary.json and R/chen2023/drift_scan_r.png, drift_scan_hf.png."""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.validate import checks  # noqa: E402

C = str(paths.R / "chen2023")
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
subs = [json.load(open(f)) for f in sorted(glob.glob(f"{C}/drift_scan/S*.json"))]
drifts = sorted(float(d) for d in subs[0]["drifts"])
r = np.array([[s["drifts"][str(d)]["low"]["r"] for d in drifts] for s in subs])
rel = r / r[:, [drifts.index(0.0)]]
best = []
for row in r:  # parabolic peak on the grid around the maximum (grid is uneven: fit a quadratic to 3 points)
    k = int(np.argmax(row))
    k = min(max(k, 1), len(drifts) - 2)
    best.append(float(-np.polyfit(drifts[k - 1:k + 2], row[k - 1:k + 2], 2)[1]
                      / (2 * np.polyfit(drifts[k - 1:k + 2], row[k - 1:k + 2], 2)[0])))
summary = dict(n_subjects=len(subs), drifts_ppm=drifts, mean_r=r.mean(0).tolist(), mean_rel_r=rel.mean(0).tolist(),
               best_drift_ppm_per_subject=best, best_drift_ppm_median=float(np.median(best)))
for d in ("0.0", "485.0"):
    res = [{t: v for t, v in s["drifts"][d].items()} for s in subs]
    g = checks.group_summary(res)
    summary[f"hf_{d}"] = {t: g[t] for t in ("low", "mlr", "brainstem") if t in g}
json.dump(summary, open(f"{C}/drift_scan/summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if not k.startswith("hf")}, indent=1))
for d in ("0.0", "485.0"):
    h = summary[f"hf_{d}"]
    print(d, "low r", round(h["low"]["mean_r"], 4), *(f"{t}: snr={h[t]['mean_snr']:.3f} p={h[t]['p']:.3f} "
                                                       f"frac={h[t]['frac_subjects_sig']:.2f}" for t in ("mlr", "brainstem")))

fig, ax = plt.subplots(figsize=(5.5, 3.2))
for row in rel:
    ax.plot(drifts, row, color=MUTED, lw=0.8, alpha=0.6)
ax.plot(drifts, rel.mean(0), color=BLUE, lw=2.5, label=f"mean of {len(subs)} subjects")
ax.axvline(0, color=MUTED, lw=0.5)
ax.axvline(485, color=ORANGE, lw=1, ls="--", label="+485 ppm (habersetzer2025 audio clock)")
ax.set_xlabel("assumed drift (ppm; MEG samples per audio sample - 1)")
ax.set_ylabel("low-tier r / r at 0 ppm")
ax.set_title("0.5-8 Hz encoding accuracy vs assumed clock drift", loc="left", color=INK)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f"{C}/drift_scan_r.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, tier, label in zip(axes, ("mlr", "brainstem"), ("30-60 Hz", "30-250 Hz")):
    for d, col in (("0.0", BLUE), ("485.0", ORANGE)):
        g = np.array([np.array(s["drifts"][d][tier]["gfp"]) / np.array(s["drifts"][d][tier]["null_gfp_50"])
                      for s in subs])
        lags = np.array(subs[0]["drifts"][d][tier]["lags_s"]) * 1e3
        h = summary[f"hf_{d}"][tier]
        ax.plot(lags, g.mean(0), color=col, lw=2, label=f"{float(d):+.0f} ppm (SNR {h['mean_snr']:.2f}, p={h['p']:.2f})")
    ax.axhline(1, color=MUTED, lw=0.5, ls=":")
    ax.axvline(0, color=MUTED, lw=0.5)
    ax.set_xlabel("lag (ms)")
    ax.set_title(f"{label} TRF GFP / null median", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f"{C}/drift_scan_hf.png", dpi=150)
