"""wang2022 validation figures from the wang2022_validate.py caches. Usage: wang2022_figures.py <validation dir>
figs/validation.png  repo report.plot (forward low-band scores vs null; low, mlr, brainstem TRF GFPs)
figs/backward.png    backward-model r per subject vs circular / mismatch nulls; mean lag sweep; latency TRF GFP
"""
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.validate import checks, report  # noqa: E402

TRUE, NULL, MM, INK = "#2a78d6", "#a3a29c", "#eb6834", "#52514e"
vdir = sys.argv[1]
caches = sorted((json.load(open(f)) for f in glob.glob(f"{vdir}/cache/asis/S*.json")), key=lambda c: c["subject"])
os.makedirs(f"{vdir}/figs", exist_ok=True)

subs = [c["subsets"]["all"] for c in caches]
summ = checks.group_summary(subs, checks.ALL_TIERS)
report.plot(dict(config=dict(dataset="wang2022 (authors' tSSS, magnetometers)"), summary=summ, subjects=subs),
            f"{vdir}/figs/validation.png")
print("tier:", summ["validation_tier"])

fig, axs = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
ax = axs[0]
for i, c in enumerate(caches):
    b = c["backward"]
    nc, nm = np.ravel(b["null_circ"]), np.ravel(b["null_mismatch"])
    for x, n, col in ((i - 0.12, nc, NULL), (i + 0.12, nm, MM)):
        ax.plot([x, x], np.percentile(n, [5, 95]), color=col, linewidth=4, solid_capstyle="round", alpha=0.8)
    ax.plot(i, np.mean(b["r"]), "o", color=TRUE, markersize=7)
ax.set_xticks(range(len(caches)), [c["subject"] for c in caches])
ax.plot([], [], color=NULL, linewidth=4, label="circular-shift null (5-95%)")
ax.plot([], [], color=MM, linewidth=4, label="mismatched-story null (5-95%)")
ax.plot([], [], "o", color=TRUE, label="leave-one-trial-out r (mean)")
ax.legend(frameon=False, fontsize=8)
ax.set(title="Backward model 0.5-8 Hz (64 Hz, lags 0-250 ms)", xlabel="subject", ylabel="r")

ax = axs[1]
shifts = np.array(caches[0]["backward"]["shifts_s"])
sw = np.array([np.mean(c["backward"]["sweep"], 0) for c in caches])
for s in sw:
    ax.plot(shifts, s, color=NULL, linewidth=0.8)
ax.plot(shifts, sw.mean(0), color=TRUE, linewidth=2, label="mean over subjects")
ax.axvline(0, color=INK, linewidth=0.6, linestyle=":")
ax.legend(frameon=False, fontsize=8)
ax.set(title=f"Lag sweep (peak {shifts[sw.mean(0).argmax()]:+.3f} s)", xlabel="reconstruction shift (s)", ylabel="r")

ax = axs[2]
lags = np.array(caches[0]["latency_trf"]["lags_s"]) * 1000
g = np.array([c["latency_trf"]["gfp"]["story"] for c in caches])
for x in g:
    ax.plot(lags, x / x.max(), color=NULL, linewidth=0.8)
m = (g / g.max(1, keepdims=True)).mean(0)
ax.plot(lags, m, color=TRUE, linewidth=2)
ax.axvline(0, color=INK, linewidth=0.6, linestyle=":")
ax.set(title=f"Forward TRF 1-15 Hz, GFP (peak {lags[m.argmax()]:.0f} ms)", xlabel="lag (ms)", ylabel="GFP / max")
for a in axs:
    a.grid(alpha=0.25, linewidth=0.5)
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"wang2022: {len(caches)} subjects, {sum(c['n_trials'] for c in caches)} trials", x=0.01, ha="left")
fig.savefig(f"{vdir}/figs/backward.png", dpi=120)
print(f"{vdir}/figs")
