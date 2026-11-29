"""chen2023 fine drift scan summary: pooled peak (parabola through the maximum of the subject-mean curve) with a
bootstrap 95% CI over subjects, per-subject peaks; for the 30-60 Hz TRF SNR and the low-tier r.
Outputs R/chen2023/drift_fine/summary.json and R/chen2023/drift_scan_fine.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = str(paths.R / "chen2023")
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
subs = [json.load(open(f)) for f in sorted(glob.glob(f"{C}/drift_fine/S*.json"))]
d = np.array(subs[0]["drifts_ppm"])


def peak(curve):
    """Drift at the maximum, refined by a parabola through it and its neighbours (grid edge: the edge value)."""
    k = int(np.argmax(curve))
    if k in (0, len(curve) - 1):
        return float(d[k])
    y0, y1, y2 = curve[k - 1:k + 2]
    return float(d[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (d[1] - d[0]))


rng = np.random.default_rng(0)
summary = dict(n_subjects=len(subs), subjects=[s["subject"] for s in subs], drifts_ppm=d.tolist())
curves = {}
for key, label in (("mlr_snr", "30-60 Hz TRF SNR"), ("low_r", "low-tier r")):
    c = np.array([s[key] for s in subs])
    curves[key] = c
    boot = [peak(c[rng.integers(0, len(c), len(c))].mean(0)) for _ in range(2000)]
    summary[key] = dict(pooled_peak_ppm=peak(c.mean(0)), ci95_ppm=np.percentile(boot, [2.5, 97.5]).tolist(),
                        per_subject_peak_ppm=[peak(x) for x in c], mean_curve=c.mean(0).tolist())
summary["mlr_p_at_pooled_grid_max"] = [s["mlr_p"][int(np.argmax(curves["mlr_snr"].mean(0)))] for s in subs]
summary["recommended_ppm"] = float(5 * round(summary["mlr_snr"]["pooled_peak_ppm"] / 5))
json.dump(summary, open(f"{C}/drift_fine/summary.json", "w"), indent=1)
for key in ("mlr_snr", "low_r"):
    v = summary[key]
    print(key, "pooled peak", round(v["pooled_peak_ppm"], 1), "CI", np.round(v["ci95_ppm"], 1).tolist(),
          "per subject", np.round(v["per_subject_peak_ppm"], 0).tolist(),
          "median", round(float(np.median(v["per_subject_peak_ppm"])), 1))
print("recommended", summary["recommended_ppm"])

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
for ax, key, label in zip(axes, ("mlr_snr", "low_r"), ("30-60 Hz TRF SNR (18-45 ms vs noise)", "low-tier r (0.5-8 Hz)")):
    c, v = curves[key], summary[key]
    for x in c:
        ax.plot(d, x, color=MUTED, lw=0.7, alpha=0.5)
    ax.plot(d, c.mean(0), color=BLUE, lw=2.5, label=f"mean of {len(c)} subjects")
    ax.axvspan(*v["ci95_ppm"], color=BLUE, alpha=0.12, lw=0,
               label=f"peak {v['pooled_peak_ppm']:.0f} ppm, 95% CI {v['ci95_ppm'][0]:.0f}-{v['ci95_ppm'][1]:.0f}")
    ax.axvline(v["pooled_peak_ppm"], color=BLUE, lw=1)
    ax.axvline(485, color=ORANGE, lw=1, ls="--", label="+485 ppm (habersetzer2025)")
    ax.set_xlabel("assumed drift (ppm)")
    ax.set_title(label, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7, loc="lower center")
fig.tight_layout()
fig.savefig(f"{C}/drift_scan_fine.png", dpi=150)
