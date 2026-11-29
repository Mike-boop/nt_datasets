"""Summarise validation_full: per-run numbers, attended vs ignored per subject and group, per-subject lag offsets.
Usage: fuglsang2020_summarise.py <validation dir> <participants.tsv> <figure.png>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

V, tsv, fig_path = sys.argv[1:4]
group = {int(r["participant_id"][4:]): r["hearing_status"] for r in csv.DictReader(open(tsv), delimiter="\t")}
COL = {"hi": "#2a78d6", "nh": "#eb6834"}
MARK = {"hi": "o", "nh": "s"}


def load(run):
    return {s["subject"]: s["low"] for s in json.load(open(f"{V}/{run}/validation.json"))["subjects"]}


def offsets(low):
    x = np.array([np.nan if v is None else v for v in low["trial_offsets_s"]], float)
    return np.nanmedian(x) * 1e3


for run in ["scalp_attended", "scalp_single", "scalp_two", "scalp_ignored", "ear_attended"]:
    j = json.load(open(f"{V}/{run}/validation.json"))
    lo = load(run)
    off = np.array([offsets(v) for v in lo.values()])
    pk = np.median([v["peak_s"] for v in lo.values()]) * 1e3
    summ = {t: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in j["summary"][t].items()
                if k in ("n_subjects", "mean_r", "median_r", "frac_subjects_sig", "mean_snr", "p", "p_circ", "pass")}
            for t in j["summary"]["tiers_run"]}
    print(run, summ, f"peak median {pk:.0f} ms; subject-median offset median {np.median(off):.1f} ms "
          f"(IQR {np.percentile(off, 25):.0f}..{np.percentile(off, 75):.0f}, range {off.min():.0f}..{off.max():.0f})")
att, ign = load("scalp_two"), load("scalp_ignored")
subs = sorted(att)
A, I = np.array([att[s]["r"] for s in subs]), np.array([ign[s]["r"] for s in subs])
print(f"two-talker attended vs ignored: n {len(subs)}, {A.mean():.4f} vs {I.mean():.4f}, att>ign {(A > I).sum()}, "
      f"Wilcoxon p {wilcoxon(A, I).pvalue:.2g}")
for g in ("hi", "nh"):
    m = np.array([group[s] == g for s in subs])
    print(f"  {g}: n {m.sum()} attended {A[m].mean():.4f} ignored {I[m].mean():.4f} att>ign {(A[m] > I[m]).sum()}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for g in ("hi", "nh"):
    m = np.array([group[s] == g for s in subs])
    ax[0].scatter(I[m], A[m], s=40, c=COL[g], marker=MARK[g], edgecolors="white", linewidths=1,
                  label={"hi": "hearing-impaired", "nh": "normal-hearing"}[g])
lim = [min(A.min(), I.min()) - 0.005, max(A.max(), I.max()) + 0.005]
ax[0].plot(lim, lim, color="0.6", lw=1, zorder=0)
ax[0].set(xlabel="ignored (masker) stream r", ylabel="attended (target) stream r", xlim=lim, ylim=lim,
          title=f"Two-talker trials (0.5-8 Hz): attended > ignored in {(A > I).sum()}/{len(subs)}")
ax[0].legend(frameon=False)
for k, (run, lab) in enumerate([("scalp_attended", "attended (target)"), ("scalp_ignored", "ignored (masker)")]):
    lo = load(run)
    off = np.array([offsets(lo[s]) for s in subs])
    ax[1].scatter(off, np.full(len(off), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(off)), s=30,
                  c=[COL[group[s]] for s in subs], edgecolors="white", linewidths=1)
ax[1].axvline(0, color="0.6", lw=1, zorder=0)
ax[1].set(yticks=[0, 1], yticklabels=["attended (target)", "ignored (masker,\nper-listener delay)"],
          xlabel="per-subject median trial offset (ms; search +-500 ms)",
          title="Lag sweep: best stimulus shift per subject")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.3, lw=0.5)
fig.tight_layout()
fig.savefig(fig_path, dpi=120)
