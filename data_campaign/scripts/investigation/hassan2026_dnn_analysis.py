"""Summarise the hassan2026 DNN lag scans (per-trial cache of hassan2026_dnn.py): pooled, per subject (bootstrap over
trials), per attended device; figure with the backward-model lag-sweep peaks. Sign as dnn_offsets: negative = EEG late.
Usage: hassan2026_dnn_analysis.py <dnn_dir> [cache name]"""
import os
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository
from cnsp_datasets.align.scan import peak_offset  # noqa: E402

R = os.path.join(os.environ.get("CNSP_REVIEW", "/data_storage/gu08wuvu/datasets/tmp/review"), "hassan2026")
FS, MAX_LAG = 128, 192
LAGS_MS = 1e3 * np.arange(-MAX_LAG, MAX_LAG + 1) / FS
out = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "hassan2026"
trials = pd.read_csv(f"{R}/download/maestro-eeg-dataset/metadata/trials.csv").set_index("trial_id")
rows = []
for p in glob.glob(f"{out}/cache/{name}/*.npz"):
    sub, trial = map(int, re.search(r"sub-(\d+)_ses-\d+_trial-(\d+)_", p).groups())
    d = np.load(p)
    att = int(trials.loc[f"eval_{trial - 5:03d}", "attended_speaker"])
    rows.append(dict(sub=sub, trial=trial, n=int(d["n"]), curve=d["curve"], device=1 if att <= 2 else 2))
df = pd.DataFrame(rows)
off = lambda c: 1e3 * (-MAX_LAG + peak_offset(c)) / FS  # noqa: E731
rng = np.random.default_rng(0)


def subject_curve(g):
    return np.average(np.stack(g.curve), axis=0, weights=g.n)


def summary(sel):
    subs = sorted(sel["sub"].unique())
    per = np.stack([subject_curve(sel[sel["sub"] == s]) for s in subs])
    boot = [off(per[rng.integers(0, len(subs), len(subs))].mean(0)) for _ in range(1000)]
    return per, dict(offset_ms=off(per.mean(0)), ci95_ms=list(np.percentile(boot, [2.5, 97.5])), n_trials=len(sel))


res = {}
per_all, res["pooled"] = summary(df)
for dev in (1, 2):
    _, res[f"device{dev}"] = summary(df[df.device == dev])
res["subjects"] = {}
for s, g in df.groupby("sub"):
    curves, w = np.stack(g.curve), g.n.to_numpy()
    boot = [off(np.average(curves[i], axis=0, weights=w[i])) for i in
            (rng.integers(0, len(g), len(g)) for _ in range(500))]
    res["subjects"][s] = dict(offset_ms=off(subject_curve(g)), ci95_ms=list(np.percentile(boot, [2.5, 97.5])),
                              device1_ms=off(subject_curve(g[g.device == 1])),
                              device2_ms=off(subject_curve(g[g.device == 2])))
json.dump(res, open(f"{out}/{name}_summary.json", "w"), indent=1, default=float)

sweep = pd.read_csv(f"{R}/explore/lag_sweep_wide.csv")
sweep_pk = {int(s[1:]): 1e3 * h.set_index("shift_s").r.idxmax() for s, h in sweep[sweep.group == "all"].groupby("subject")}
INK2, GRID = "#52514e", "#e4e3df"
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
ax = axs[0]
for dev, col in ((1, "#eb6834"), (2, "#1baf7a")):
    c = np.stack([subject_curve(df[(df["sub"] == s) & (df.device == dev)]) for s in sorted(df["sub"].unique())]).mean(0)
    ax.plot(LAGS_MS, c, color=col, lw=1.2, label=f"attended on device {dev}: {res[f'device{dev}']['offset_ms']:+.0f} ms")
ax.plot(LAGS_MS, per_all.mean(0), color="#2a78d6", lw=2, label=f"pooled: {res['pooled']['offset_ms']:+.0f} ms "
        f"[{res['pooled']['ci95_ms'][0]:+.0f}, {res['pooled']['ci95_ms'][1]:+.0f}]")
ax.axvline(0, color=INK2, lw=0.8, ls=":")
ax.set_xlabel("DNN lag (ms; - = EEG late vs accou2023)")
ax.set_ylabel("classifier score, mean of 16 subjects")
ax.set_title("pooled lag scan (accou2023 match-mismatch)", fontsize=9)
ax.legend(fontsize=7, frameon=False)
ax.grid(color=GRID, lw=0.5)
ax = axs[1]
for i, s in enumerate(sorted(df["sub"].unique())):
    c = per_all[i]
    ax.plot(LAGS_MS, (c - np.median(c)) / (c.max() - np.median(c)) + i, color="#2a78d6", lw=1)
    ax.plot(-sweep_pk[s], i + 0.5, "v", color="#eb6834", ms=5)
ax.set_yticks(range(16), [f"S{s:02d}" for s in sorted(df["sub"].unique())], fontsize=7)
ax.axvline(0, color=INK2, lw=0.8, ls=":")
ax.set_xlabel("DNN lag (ms); orange: - backward-model lag-sweep peak")
ax.set_title("per-subject DNN scans (scaled)", fontsize=9)
ax = axs[2]
subs = sorted(res["subjects"])
y = np.arange(len(subs))
o = np.array([res["subjects"][s]["offset_ms"] for s in subs])
ci = np.array([res["subjects"][s]["ci95_ms"] for s in subs])
ax.errorbar(o, y, xerr=[o - ci[:, 0], ci[:, 1] - o], fmt="o", color="#2a78d6", capsize=2, label="DNN (95% CI, trials)")
ax.plot([-sweep_pk[s] for s in subs], y, "v", color="#eb6834", label="- lag-sweep peak")
ax.set_yticks(y, [f"S{s:02d}" for s in subs], fontsize=7)
ax.set_xlabel("offset (ms)")
ax.set_title("per subject: DNN vs backward-model sweep", fontsize=9)
ax.legend(fontsize=7, frameon=False)
ax.grid(color=GRID, lw=0.5)
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{R}/figures/dnn_offsets_{name}.png", dpi=130)
print(json.dumps({k: v for k, v in res.items() if k != "subjects"}, indent=1, default=float))
for s in subs:
    r = res["subjects"][s]
    print(f"S{s:02d} {r['offset_ms']:+7.0f} [{r['ci95_ms'][0]:+.0f},{r['ci95_ms'][1]:+.0f}] dev1 {r['device1_ms']:+.0f} "
          f"dev2 {r['device2_ms']:+.0f} sweep {-sweep_pk[s]:+.0f}")
