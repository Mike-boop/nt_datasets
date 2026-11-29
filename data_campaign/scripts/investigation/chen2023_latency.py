"""chen2023 onset latency from drift-corrected (+485 ppm, validation only) HF TRFs vs habersetzer2025 (tSSS, audio-copy
onsets). Shift = lag d maximising sum_lag chen(lag + d) * ref(lag) over 0-75 ms (positive: chen responses later, i.e.
chen onsets early by d). Per subject: shift of the subject's curve against the reference group mean."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
R = str(paths.R)
C = f"{R}/chen2023"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
chen = [json.load(open(f)) for f in sorted(glob.glob(f"{C}/drift_scan/S*.json"))]
hab = [json.load(open(f))["subsets"]["all"] for f in sorted(glob.glob(f"{R}/habersetzer2025/validation/cache/tsss/*.json"))]
shifts = np.arange(-30, 31)
out, fig, axes = {}, *plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, tier, label in zip(axes, ("mlr", "brainstem"), ("30-60 Hz", "30-250 Hz")):
    rel = lambda a: np.array(a[tier]["gfp"]) / np.array(a[tier]["null_gfp_50"])
    cc = np.array([rel(s["drifts"]["485.0"]) for s in chen]); hh = np.array([rel(a) for a in hab])
    lags = np.array(hab[0][tier]["lags_s"]) * 1e3
    m = (lags >= 0) & (lags <= 75)
    ref = hh.mean(0)[m] - hh.mean(0)[m].mean()
    def best(c):
        return int(shifts[np.argmax([np.dot(np.interp(lags[m] + d, lags, c) - c[m].mean(), ref) for d in shifts])])
    per = [best(c) for c in cc]
    rng = np.random.default_rng(0)
    boot = [best(cc[rng.integers(0, len(cc), len(cc))].mean(0)) for _ in range(500)]
    out[tier] = dict(group_shift_ms=best(cc.mean(0)), ci95_ms=np.percentile(boot, [2.5, 97.5]).tolist(),
                     per_subject_ms=per, chen_peak_ms=float(lags[m][np.argmax(cc.mean(0)[m])]),
                     ref_peak_ms=float(lags[m][np.argmax(hh.mean(0)[m])]))
    ax.scatter(np.arange(1, len(per) + 1), per, s=16, color=BLUE, label="chen2023 subject (vs reference mean)")
    ax.axhline(out[tier]["group_shift_ms"], color=BLUE, lw=1.5, label=f"group {out[tier]['group_shift_ms']:+d} ms "
               f"[{out[tier]['ci95_ms'][0]:+.0f}, {out[tier]['ci95_ms'][1]:+.0f}]")
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_xlabel("subject (12 complete, drift-corrected +485 ppm)")
    ax.set_title(f"{label}: TRF shift vs habersetzer2025 (ms)", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7)
axes[0].set_ylabel("positive = chen2023 responses later")
fig.tight_layout(); fig.savefig(f"{C}/latency_per_subject_drift485.png", dpi=150)
json.dump(out, open(f"{C}/drift_scan/latency.json", "w"), indent=1)
print(json.dumps(out, indent=1))
