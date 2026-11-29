"""Figures and summary from decode.json (and decode_swapped.json if present): attended vs ignored per subject,
lag sweeps, and r under the readme/data order vs the swapped counterbalancing order."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]
res = json.load(open(os.path.join(R, "decode.json")))
subs = sorted({r["subject"] for r in res})
fig_dir = os.path.join(R, "figures")
c = [r for r in res if r["cond"] == "cocktail_party"]
att = np.array([np.mean([r["r"] for r in c if r["subject"] == s]) for s in subs])
ign = np.array([np.mean([r["r_bg"] for r in c if r["subject"] == s]) for s in subs])
print("cocktail: r attended %.3f vs ignored %.3f, attended > ignored in %d/%d, Wilcoxon p %.2g"
      % (att.mean(), ign.mean(), (att > ign).sum(), len(subs), wilcoxon(att, ign).pvalue))
for cond in ("single_speaker", "cocktail_party"):
    rr = [r for r in res if r["cond"] == cond]
    print(cond, "mean r %.3f; residual-envelope rank of assigned wav: median %d of %d candidates (chance %.1f)"
          % (np.mean([r["r"] for r in rr]), np.median([r["rank_res"] for r in rr]), rr[0]["n_cand"], (rr[0]["n_cand"] - 1) / 2))
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(ign, att, "o"); lim = [min(ign.min(), 0) - 0.01, att.max() + 0.02]
ax.plot(lim, lim, "k--", lw=0.8); ax.set_xlabel("r ignored stream (bg)"); ax.set_ylabel("r attended stream (fg)")
ax.set_title(f"cocktail trials, backward model 1-8 Hz\nattended > ignored in {(att > ign).sum()}/{len(subs)}")
fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "r-attended-vs-r-ignored.png"), dpi=110)
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
lags = np.arange(-500, 501, 10)
for a, cond in zip(axs, ("single_speaker", "cocktail_party")):
    for s in subs:
        a.plot(lags, np.mean([r["sweep"] for r in res if r["cond"] == cond and r["subject"] == s], 0), lw=0.6, alpha=0.6)
    a.plot(lags, np.mean([r["sweep"] for r in res if r["cond"] == cond], 0), "k", lw=2)
    a.axvline(0, color="k", ls=":"); a.set_title(f"{cond}: stimulus-shift sweep (per subject, mean)")
    a.set_xlabel("envelope shift (ms; negative = envelope earlier)"); a.set_ylabel("r")
fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "decoder_lag_sweep.png"), dpi=110)
sw = os.path.join(R, "decode_swapped.json")
if os.path.exists(sw):
    alt = json.load(open(sw))
    fig, ax = plt.subplots(figsize=(10, 4)); x = np.arange(len(subs))
    for k, (cond, m) in enumerate((("single_speaker", "o"), ("cocktail_party", "s"))):
        a = [np.mean([r["r"] for r in res if r["cond"] == cond and r["subject"] == s]) for s in subs]
        b = [np.mean([r["r"] for r in alt if r["cond"] == cond and r["subject"] == s]) for s in subs]
        d = np.array(a) - np.array(b)
        print(cond, "r(used order) - r(swapped):", " ".join(f"{s}:{v:+.3f}" for s, v in zip(subs, d)))
        ax.bar(x + (k - 0.5) * 0.4, d, 0.4, label=cond)
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(subs, rotation=90)
    ax.set_ylabel("decoder r: order used - swapped order"); ax.legend(fontsize=8)
    ax.set_title("Block order check (R2522 uses female-first; readme says male-first)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "block_order_decoder_check.png"), dpi=110)
