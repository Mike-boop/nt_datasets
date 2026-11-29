"""chen2023: tables and figures from validation_cond/cache (chen2023_validate.py) and habersetzer2025's tSSS cache.

Outputs in R/chen2023/: validation_cond/summary.json, r_by_condition.png, hf_trf_vs_habersetzer.png,
latency_per_subject.png, drift_jitter_per_subject.png.
Latency: the 30-60 Hz and 30-250 Hz TRF GFP (relative to the circular-shift null median) of chen2023 (all trials,
clean stimuli) is compared with habersetzer2025 (same TRIUX system, German audiobook, onsets from an audio copy,
tSSS); the shift maximising their cross-correlation over 0-75 ms is the onset difference (bootstrap over subjects).
"""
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

R = str(paths.R)
C = f"{R}/chen2023"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
CONDS = ["original", "7chan", "5chan", "3chan", "2chan", "1chan"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

subs = [json.load(open(f)) for f in sorted(glob.glob(f"{C}/validation_cond/cache/S*.json"))]
keys = sorted({k for s in subs for k in s["subsets"]})
summary = {}
for k in keys:
    res = [{t: v for t, v in s["subsets"][k].items() if v is not None} for s in subs if k in s["subsets"]]
    summary[k] = checks.group_summary(res)
json.dump(summary, open(f"{C}/validation_cond/summary.json", "w"), indent=1)
for k, v in summary.items():
    low = v.get("low", {})
    print(f"{k:18s} n={low.get('n_subjects')} r={low.get('mean_r', np.nan):.4f} p_circ={low.get('p_circ')} "
          f"p_mm={low.get('p_mismatch')} frac={low.get('frac_subjects_sig')} peak={low.get('trf_peak_s')} "
          f"jit_mad={low.get('jitter_mad_ms', np.nan):.1f}ms drift={low.get('drift_ppm_median', np.nan):.1f}"
          f"+-{low.get('drift_ppm_se', np.nan):.1f}ppm | "
          + " ".join(f"{t}: snr={v[t]['mean_snr']:.2f} p={v[t]['p']:.3f} frac={v[t]['frac_subjects_sig']:.2f}"
                     for t in ("mlr", "brainstem") if t in v) + f" | tier={v.get('tier')}")

# 1. low-tier r per subject and condition, clean vs rebuilt
fig, ax = plt.subplots(figsize=(7, 3.2))
for i, c in enumerate(CONDS):
    for j, (variant, col) in enumerate((("clean", BLUE), ("rebuild", ORANGE))):
        k = f"{variant}/{c}" if not (variant == "rebuild" and c == "original") else None
        if k is None:
            continue
        r = [s["subsets"][k]["low"]["r"] for s in subs if k in s["subsets"] and s["subsets"][k].get("low")]
        x = i + (j - 0.5) * 0.3 if c != "original" else i
        ax.scatter(np.full(len(r), x) + np.random.default_rng(i).uniform(-0.05, 0.05, len(r)), r, s=12, color=col,
                   alpha=0.6, edgecolor="none", label=("clean source wav" if variant == "clean" else
                                                       "rebuilt vocoded") if i == 1 else None)
        ax.plot([x - 0.1, x + 0.1], [np.median(r)] * 2, color=col, lw=2)
ax.axhline(0, color=MUTED, lw=0.5)
ax.set_xticks(range(len(CONDS)), CONDS)
ax.set_ylabel("held-out r (0.5-8 Hz, mean over mags)")
ax.set_title("Encoding accuracy per subject and condition", loc="left", color=INK)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(f"{C}/r_by_condition.png", dpi=150)


# 2-3. HF TRFs vs habersetzer2025 (tSSS) and latency
def curves(results, tier):
    out = []
    for a in results:
        if tier in a:
            out.append(np.array(a[tier]["gfp"]) / np.array(a[tier]["null_gfp_50"]))
    return np.array(out), np.array(results[0][tier]["lags_s"]) * 1e3


hab = [json.load(open(f))["subsets"]["all"] for f in sorted(glob.glob(f"{R}/habersetzer2025/validation/cache/tsss/*.json"))]
chen = [s["subsets"]["clean/all"] for s in subs]
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
lat = {}
for ax, tier, label in zip(axes, ("mlr", "brainstem"), ("30-60 Hz", "30-250 Hz")):
    cc, lags = curves(chen, tier)
    hh, _ = curves(hab, tier)
    for arr, col, name in ((cc, BLUE, f"chen2023 (n={len(cc)})"), (hh, ORANGE, f"habersetzer2025 tSSS (n={len(hh)})")):
        ax.plot(lags, arr.mean(0), color=col, lw=2, label=name)
    ax.axhline(1, color=MUTED, lw=0.5, ls=":")
    ax.axvline(0, color=MUTED, lw=0.5)
    ax.set_xlabel("lag (ms)")
    ax.set_title(f"{label} TRF GFP / null median", loc="left", color=INK)
    m = (lags >= 0) & (lags <= 75)
    shifts = np.arange(-30, 31)

    def best(c, h):
        a, b = c[m] - c[m].mean(), h[m] - h[m].mean()
        sc = [np.dot(np.interp(lags[m] + d, lags, c - c[m].mean()), b) for d in shifts]
        return shifts[int(np.argmax(sc))]

    rng = np.random.default_rng(0)
    boot = [best(cc[rng.integers(0, len(cc), len(cc))].mean(0), hh[rng.integers(0, len(hh), len(hh))].mean(0))
            for _ in range(500)]
    lat[tier] = dict(shift_ms=int(best(cc.mean(0), hh.mean(0))), ci95_ms=np.percentile(boot, [2.5, 97.5]).tolist(),
                     chen_peak_ms=[float(lags[m][np.argmax(c[m])]) for c in cc],
                     hab_peak_ms=[float(lags[m][np.argmax(h[m])]) for h in hh])
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f"{C}/hf_trf_vs_habersetzer.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, tier, label in zip(axes, ("mlr", "brainstem"), ("30-60 Hz", "30-250 Hz")):
    c, h = lat[tier]["chen_peak_ms"], lat[tier]["hab_peak_ms"]
    ax.scatter(np.arange(1, len(c) + 1), c, s=14, color=BLUE, label="chen2023 subject")
    ax.axhline(np.median(c), color=BLUE, lw=1.5)
    ax.axhline(np.median(h), color=ORANGE, lw=1.5, ls="--", label="habersetzer2025 median")
    ax.set_xlabel("chen2023 subject")
    ax.set_title(f"{label} TRF peak latency; shift vs ref {lat[tier]['shift_ms']:+d} ms "
                 f"[{lat[tier]['ci95_ms'][0]:+.0f}, {lat[tier]['ci95_ms'][1]:+.0f}]", loc="left", color=INK, fontsize=8)
axes[0].set_ylabel("peak lag (ms, 0-75 ms window)")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f"{C}/latency_per_subject.png", dpi=150)

# 4. drift and jitter per subject (low tier, all trials, clean)
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for i, s in enumerate(subs, 1):
    low = s["subsets"]["clean/all"].get("low")
    if not low:
        continue
    d = np.array([x for x in low["drift_ppm"] if x is not None], dtype=float)
    o = np.array([x for x in low["trial_offsets_s"] if x is not None], dtype=float) * 1e3
    axes[0].scatter(np.full(len(d), i), d, s=6, color=MUTED, alpha=0.5, edgecolor="none")
    axes[0].plot([i - 0.3, i + 0.3], [np.median(d)] * 2, color=BLUE, lw=2)
    axes[1].scatter(np.full(len(o), i), o - np.median(o), s=6, color=MUTED, alpha=0.5, edgecolor="none")
axes[0].axhline(0, color=MUTED, lw=0.5)
axes[0].set_ylim(-5000, 5000)  # half-to-half estimates of short trials reach +-1e5 ppm
axes[0].set_title("per-trial drift (half-to-half), ppm; clipped", loc="left", color=INK)
axes[1].set_title("trial offset - subject median (ms)", loc="left", color=INK)
for ax in axes:
    ax.set_xlabel("subject")
fig.tight_layout()
fig.savefig(f"{C}/drift_jitter_per_subject.png", dpi=150)
json.dump(lat, open(f"{C}/validation_cond/latency.json", "w"), indent=1)
print(json.dumps({t: {k: v for k, v in x.items() if k in ("shift_ms", "ci95_ms")} | {
    "chen_median": float(np.median(x["chen_peak_ms"])), "hab_median": float(np.median(x["hab_peak_ms"]))}
    for t, x in lat.items()}, indent=1))
