"""Summarise ceegrid_raw/*.json: lag-sweep peaks per half, attended vs ignored, Jaeger identity matrix, beep GFP."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = str(paths.R / "holtze2021_v2")
FIG = f"{R}/figures"
res = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/ceegrid_raw/sub-*.json"))]
lag_ms = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}


def peak(sh, y):
    i = int(np.argmax(y))
    if 0 < i < len(y) - 1:
        d = (y[i - 1] - y[i + 1]) / (2 * (y[i - 1] - 2 * y[i] + y[i + 1]))
    else:
        d = 0
    return (sh[i] + d * (sh[1] - sh[0])) * 1e3


def boot(sweeps, sh, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    S = np.array(sweeps)
    pk = [peak(sh, S[rng.integers(0, len(S), len(S))].mean(0)) for _ in range(n)]
    return peak(sh, S.mean(0)), np.percentile(pk, [2.5, 97.5])


sh = np.array(res[0]["shifts_s"])
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
out = {}
for k, study in enumerate(("holtze2021", "jaeger2020")):
    rs = [x for x in res if x["study"] == study]
    for role in ("att", "ign"):
        sw = [np.mean(x[role]["sweep"], 0) for x in rs]
        pk, ci = boot(sw, sh)
        per = [peak(sh, s) for s in sw]
        out[f"{study}_{role}"] = dict(n=len(rs), peak_ms=pk, ci=ci.tolist(), per_subject_ms=per,
                                      r_median=float(np.median([np.mean(x[role]["r"]) for x in rs])))
        ax[0, k].plot(sh * 1e3, np.mean(sw, 0), label=f"{role}: peak {pk:+.1f} ms [{ci[0]:+.1f}, {ci[1]:+.1f}]")
    ax[0, k].axvline(0, color="k", lw=0.5)
    ax[0, k].set(title=f"{study} cEEGrid decoder lag sweep (shipped StartTrigger), n={len(rs)}",
                 xlabel="stimulus shift (ms; + = stimulus delayed)", ylabel="r")
    ax[0, k].legend(fontsize=8)
    ra = [np.mean(x["att"]["r"]) for x in rs]
    ri = [np.mean(x["ign"]["r"]) for x in rs]
    ax[1, k].plot([0, 1], [ra, ri], color="0.6", lw=0.8)
    ax[1, k].set(xticks=[0, 1], xticklabels=["attended", "ignored"], ylabel="decoder r (subject mean)",
                 title=f"{study}: att > ign in {np.sum(np.array(ra) > ri)}/{len(rs)}")
    out[f"{study}_att_gt_ign"] = int(np.sum(np.array(ra) > ri))
    # beep GFP
    t = np.array(rs[0]["erp_t_s"]) * 1e3
    g = np.mean([x["erp_gfp"] for x in rs], 0)
    ax[0, 2].plot(t, g, label=f"{study} (shipped Beep markers)")
    w = (t > 50) & (t < 250)
    out[f"{study}_beep_gfp_peak_ms"] = float(t[w][np.argmax(g[w])])
ax[0, 2].set(title="beep ERP GFP (cEEGrid, avg ref, 1-15 Hz)", xlabel="ms from beep marker")
ax[0, 2].legend(fontsize=8)
J = [x for x in res if x["study"] == "jaeger2020"]
M = np.full((5, 5), np.nan)
for i in range(5):
    vals = [x["att"]["ident"][i] for x in J if len(x["att"]["ident"]) > i]
    M[i] = np.mean(vals, 0)
im = ax[1, 2].imshow(M, cmap="viridis")
ax[1, 2].set(xticks=range(5), xticklabels=range(1, 6), yticks=range(5), yticklabels=range(1, 6),
             xlabel="story block (attended side)", ylabel="Jaeger EEG block", title="Jaeger: r(reconstruction, story)")
plt.colorbar(im, ax=ax[1, 2])
out["jaeger_identity"] = M.round(4).tolist()
out["jaeger_identity_diag_best"] = [int(np.argmax(x["att"]["ident"][i]) == i) for x in J for i in range(len(x["att"]["ident"]))]
fig.tight_layout()
fig.savefig(f"{FIG}/ceegrid_raw_timing.png", dpi=110)
json.dump(out, open(f"{R}/ceegrid_raw_summary.json", "w"), indent=1)
for k, v in out.items():
    print(k, v if not isinstance(v, dict) else {a: (np.round(b, 2).tolist() if isinstance(b, list) else round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
