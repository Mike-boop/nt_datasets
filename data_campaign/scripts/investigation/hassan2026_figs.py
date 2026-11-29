"""Evidence figures for the hassan2026 alignment (exploration)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = os.path.join(os.environ.get("CNSP_REVIEW", "/data_storage/gu08wuvu/datasets/tmp/review"), "hassan2026")
C = {"all": "#2a78d6", "dev1": "#eb6834", "dev2": "#1baf7a"}
LAB = {"all": "all attended trials", "dev1": "attended on device 1 (spk 1/2)", "dev2": "attended on device 2 (spk 3/4)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})

d = pd.read_csv(f"{R}/explore/lag_sweep_wide.csv")
subs = sorted(d.subject.unique())
fig, axs = plt.subplots(4, 4, figsize=(11, 8), sharex=True)
for ax, s in zip(axs.flat, subs):
    for g in ["all", "dev1", "dev2"]:
        h = d[(d.subject == s) & (d.group == g)]
        ax.plot(1e3 * h.shift_s, h.r, color=C[g], lw=2 if g == "all" else 1.2, label=LAB[g])
    h = d[(d.subject == s) & (d.group == "all")]
    pk = 1e3 * h.shift_s.iloc[h.r.argmax()]
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"{s}: peak {pk:+.0f} ms", color=INK, fontsize=8)
    ax.grid(color=GRID, lw=0.5)
for ax in axs[-1]:
    ax.set_xlabel("stimulus shift vs anchor (ms); + = sound later")
for ax in axs[:, 0]:
    ax.set_ylabel("decoder r (5-fold CV)")
axs[0, 0].legend(loc="upper left", fontsize=6, frameon=False)
fig.suptitle("hassan2026 lag sweep per subject: backward model 0.5-8 Hz, attended envelope, EEG 0-250 ms lags",
             color=INK)
fig.tight_layout()
fig.savefig(f"{R}/figures/lag_sweep_per_subject.png", dpi=130)

t = pd.read_csv(f"{R}/explore/timing.csv")
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
ax = axs[0]
for g in ["all", "dev1", "dev2"]:
    m = d[d.group == g].groupby("shift_s").r.mean()
    ax.plot(1e3 * m.index, m.values, color=C[g], lw=2 if g == "all" else 1.2, label=LAB[g])
peaks = [1e3 * d[(d.subject == s) & (d.group == "all")].set_index("shift_s").r.idxmax() for s in subs]
ax.plot(peaks, np.full(len(peaks), ax.get_ylim()[0]), "|", color=INK2, ms=10, label="per-subject peaks")
ax.axvline(0, color=INK2, lw=0.8, ls=":")
ax.set_xlabel("stimulus shift vs anchor (ms)")
ax.set_ylabel("decoder r, mean of 16 subjects")
ax.set_title(f"grand average; subject peaks median {np.median(peaks):.0f} ms", color=INK)
ax.legend(fontsize=6, frameon=False)
ax.grid(color=GRID, lw=0.5)
ax = axs[1]
offs = pd.concat([pd.DataFrame({"raw": t[f"dev{i}_raw"], "off": 1e3 * (t[f"dev{i}_start"] - t.anchor)}) for i in (1, 2, 3)])
for k, raw in enumerate([6, 5, 3]):
    v = offs[offs.raw == raw].off
    ax.hist(v, bins=np.arange(-5, 255, 5), color=["#2a78d6", "#eb6834", "#1baf7a"][k], alpha=0.85,
            label=f"device_id_raw {raw}: median {v.median():.0f} ms")
ax.set_xlabel("playback_start - anchor (ms), all 1,680 trials")
ax.set_ylabel("trials")
ax.set_title("playback timestamps per device", color=INK)
ax.legend(fontsize=6, frameon=False)
ax = axs[2]
m = pd.concat([pd.read_csv(f"{R}/explore/mic_lags.csv"), pd.read_csv(f"{R}/explore/mic_lags_lowsnr.csv")])
rows = []
for (s, tr), g in m.groupby(["subject", "trial"]):
    best = g.loc[g.groupby("device").r_env.idxmax()].set_index("device")  # strongest match per device
    if {1, 2} <= set(best.index) and min(best.r_env[1], best.r_env[2]) > 0.13 \
            and abs(best.fine[2] - best.fine[1]) < 0.3:  # wide enough for the 80/160 ms hypotheses
        rows.append((f"{s} {tr}", 1e3 * (best.fine[2] - best.fine[1])))
lab, v = zip(*rows)
ax.barh(range(len(v)), v, color="#2a78d6", height=0.6)
ax.axvline(0, color=INK2, lw=0.8)
for x in (80, 160):
    ax.axvline(x, color="#e34948", lw=0.8, ls="--")
ax.set_yticks(range(len(v)), lab, fontsize=6)
ax.set_xlabel("acoustic dev2 - dev1 in scene microphone (ms)")
ax.set_title("mic (pairs within 0.3 s): devices together\n(dashed: 80 / 160 ms timestamp gaps)", color=INK)
fig.tight_layout()
fig.savefig(f"{R}/figures/alignment_evidence.png", dpi=130)
print("ok", len(rows))
