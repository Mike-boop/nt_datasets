"""
broderick2019 cocktail party: attended vs ignored story. TRFs (0.5-8 Hz forward model), per-subject encoding r,
coherence spectra with nulls and per-subject 1-8 Hz coherence.
Usage: plot_cocktail.py <broderick2019 review dir> <out.png>
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.datasets.broderick2019_cocktail.adaptor import ATTENDED_20000  # noqa: E402

ATT, IGN, NULL, INK = "#2a78d6", "#eb6834", "#a3a29c", "#52514e"
root, out = sys.argv[1], sys.argv[2]
val = {k: json.load(open(f"{root}/broderick2019_cocktail/{f}"))
       for k, f in (("attended", "validation.json"), ("ignored", "validation_unattended.json"))}
coh = {k: np.load(f"{root}/coherence/cocktail_{f}.npz") for k, f in (("attended", "attended"), ("ignored", "unattended"))}

fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
ax = axs[0, 0]
for k, col in (("attended", ATT), ("ignored", IGN)):
    subs = [s["low"] for s in val[k]["subjects"] if "low" in s]
    lags = np.array(subs[0]["lags_s"]) * 1e3
    rel = np.array([np.array(s["gfp"]) / np.array(s["null_gfp_50"]) for s in subs])
    ax.plot(lags, rel.mean(0), color=col, linewidth=2, label=f"{k} story")
    ax.fill_between(lags, rel.mean(0) - rel.std(0) / np.sqrt(len(rel)), rel.mean(0) + rel.std(0) / np.sqrt(len(rel)),
                    color=col, alpha=0.2, linewidth=0)
ax.axhline(1, color=NULL, linewidth=1)
ax.set_title("0.5-8 Hz forward TRF: GFP / median null (mean +/- SE over subjects)", loc="left", fontsize=10)
ax.set_xlabel("lag (ms)", color=INK)
ax.set_ylabel("GFP / median null", color=INK)
ax.legend(frameon=False, fontsize=8)

ax = axs[0, 1]
r = {k: {s["subject"]: s["low"]["r"] for s in val[k]["subjects"] if "low" in s} for k in val}
subs = sorted(set(r["attended"]) & set(r["ignored"]))
x, y = np.array([r["ignored"][s] for s in subs]), np.array([r["attended"][s] for s in subs])
story = np.array([s in ATTENDED_20000 for s in subs])
for mask, lab, mk in ((story, "attended 20000 (left)", "o"), (~story, "attended Journey (right)", "s")):
    ax.scatter(x[mask], y[mask], marker=mk, s=30, color=ATT, alpha=0.8, label=lab)
lim = [min(x.min(), y.min()) - 0.002, max(x.max(), y.max()) + 0.002]
ax.plot(lim, lim, color=INK, linewidth=0.8)
ax.set_title(f"encoding r per subject: attended > ignored in {np.sum(y > x)}/{len(subs)}", loc="left", fontsize=10)
ax.set_xlabel("ignored story r", color=INK)
ax.set_ylabel("attended story r", color=INK)
ax.legend(frameon=False, fontsize=8)

ax = axs[1, 0]
for k, col in (("attended", ATT), ("ignored", IGN)):
    f, real, null = coh[k]["freqs"], coh[k]["real_mean"], coh[k]["null_mean"]
    keep = f <= 20
    ax.plot(f[keep], real[keep], color=col, linewidth=2, label=f"{k} story")
    ax.fill_between(f[keep], np.percentile(null, 5, 0)[keep], np.percentile(null, 95, 0)[keep], color=col, alpha=0.15,
                    linewidth=0)
ax.set_title("EEG-envelope coherence (channel mean), null 5-95% shaded", loc="left", fontsize=10)
ax.set_xlabel("frequency (Hz)", color=INK)
ax.set_ylabel("|coherency|", color=INK)
ax.legend(frameon=False, fontsize=8)

ax = axs[1, 1]
band = (coh["attended"]["freqs"] >= 1) & (coh["attended"]["freqs"] <= 8)
ps = {k: dict(zip(sorted(set(coh[k]["subjects"].tolist())), coh[k]["per_subject"][:, band].mean(1))) for k in coh}
subs = sorted(set(ps["attended"]) & set(ps["ignored"]))
x, y = np.array([ps["ignored"][s] for s in subs]), np.array([ps["attended"][s] for s in subs])
ax.scatter(x, y, s=30, color=ATT, alpha=0.8)
lim = [min(x.min(), y.min()) * 0.95, max(x.max(), y.max()) * 1.05]
ax.plot(lim, lim, color=INK, linewidth=0.8)
ax.set_title(f"1-8 Hz coherence per subject: attended > ignored in {np.sum(y > x)}/{len(subs)}", loc="left", fontsize=10)
ax.set_xlabel("ignored story", color=INK)
ax.set_ylabel("attended story", color=INK)
for a in axs.flat:
    a.grid(alpha=0.25, linewidth=0.5)
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("broderick2019 cocktail party (corrected attention labels): attended vs ignored story", x=0.01, ha="left",
             fontsize=12)
fig.savefig(out, dpi=120)
print("encoding attended > ignored:", int(np.sum(np.array([r["attended"][s] > r["ignored"][s] for s in r["attended"]
                                                            if s in r["ignored"]]))), "of", len(r["attended"]))
