"""broderick2019_cocktail: response latency of the attended vs ignored story (same EEG, so an onset error would shift
both) and vs broderick2019_natural, from saved validation jsons (0.5-8 Hz forward-model GFP per subject, 64 Hz) and the
DNN offsets (data_campaign/scripts/dnn_offsets.py). Prints per-subject peak statistics, writes one figure.

    python -I broderick2019_cocktail_latency.py <out.png>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

B = paths.R / "broderick2019"
RUNS = {"cocktail attended": B / "broderick2019_cocktail/validation.json",
        "cocktail ignored": B / "broderick2019_cocktail/validation_unattended.json",
        "natural": B / "broderick2019_natural/validation.json"}
WIN = (0.05, 0.35)  # peak search window (s)


def peaks(path):
    """Per subject: lags, GFP minus the null median, and the lag of its maximum within WIN."""
    out = {}
    for s in json.load(open(path))["subjects"]:
        if "low" not in s:
            continue
        lags = np.asarray(s["low"]["lags_s"])
        g = np.asarray(s["low"]["gfp"]) - np.asarray(s["low"]["null_gfp_50"])
        m = (lags >= WIN[0]) & (lags <= WIN[1])
        out[s["subject"]] = (lags, g, lags[m][np.argmax(g[m])])
    return out


P = {k: peaks(v) for k, v in RUNS.items()}
for k, p in P.items():
    pk = np.array([v[2] for v in p.values()]) * 1000
    print(f"{k}: {len(pk)} subjects, peak median {np.median(pk):.0f} ms (IQR {np.percentile(pk, 25):.0f}-"
          f"{np.percentile(pk, 75):.0f})")
att, ign = P["cocktail attended"], P["cocktail ignored"]
common = sorted(set(att) & set(ign))
d = np.array([att[s][2] - ign[s][2] for s in common]) * 1000
print(f"attended - ignored peak, paired ({len(d)}): median {np.median(d):+.1f} ms, later in {np.sum(d > 0)}, "
      f"earlier in {np.sum(d < 0)}, equal in {np.sum(d == 0)}; Wilcoxon p {wilcoxon(d[d != 0]).pvalue:.3g}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for k, p in P.items():
    lags = next(iter(p.values()))[0]
    g = np.mean([v[1] / np.max(v[1]) for v in p.values()], axis=0)
    ax[0].plot(lags * 1000, g, label=f"{k} ({len(p)})")
ax[0].set(title="A. GFP above null median (max-normalised, mean)", xlabel="lag (ms)",
          ylabel="normalised GFP")
ax[0].legend(fontsize=8)
ax[1].scatter(np.array([ign[s][2] for s in common]) * 1000, np.array([att[s][2] for s in common]) * 1000
              + np.random.default_rng(0).uniform(-3, 3, len(common)), s=14)
ax[1].plot([50, 350], [50, 350], "k", lw=0.5)
ax[1].set(title=f"B. per-subject peak: attended - ignored median {np.median(d):+.0f} ms", xlabel="ignored peak (ms)",
          ylabel="attended peak (ms, jittered)")
for i, name in enumerate(["broderick2019_cocktail", "broderick2019_natural"]):
    off = json.load(open(paths.R / f"dnn_offsets/{name}.json"))
    s = np.asarray(off["subject_offsets_ms"])
    ax[2].scatter(i + np.random.default_rng(1).uniform(-0.15, 0.15, len(s)), s, s=10, color="0.5")
    ax[2].errorbar(i, off["offset_ms"], yerr=np.abs(np.subtract(off["ci95_ms"], off["offset_ms"]))[:, None],
                   fmt="o", color="C3", capsize=4)
ax[2].axhline(0, color="k", lw=0.5)
ax[2].set(title="C. DNN offset per subject, mean + 95% CI", xticks=[0, 1],
          xticklabels=["cocktail (attended)", "natural"], ylabel="offset (ms; < 0: EEG later)", ylim=(-320, 220))
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
