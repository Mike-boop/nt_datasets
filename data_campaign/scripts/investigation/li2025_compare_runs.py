"""li2025: compare low-tier validation runs per recording group and for selected subjects.

usage: li2025_compare_runs.py <out png> <label=validation.json> [label=validation.json ...]
Per run and group (A sub-31..47, B sub-48..60, all): n, mean r, fraction of subjects with p_circ < 0.05, TRF peak and
max of the mean GFP / null-median ratio (lags -0.15..0.5 s), jitter MAD of segment offsets around each subject's
median; r of sub-43/48/49/60; paired comparison of each run with the first (mean difference, subjects better).
Prints a markdown table and writes <out png> (GFP ratio per group per run) and <out png>.json.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

png, runs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
GROUPS = {"A": lambda s: s <= 47, "B": lambda s: s >= 48, "all": lambda s: True}
FOCUS = [43, 48, 49, 60]


def stats(subs):
    low = [s["low"] for s in subs]
    ratio = np.mean([np.array(x["gfp"]) / np.array(x["null_gfp_50"]) for x in low], 0)
    offs = [np.array(x["trial_offsets_s"], dtype=float) for x in low]
    rel = np.concatenate([o - np.nanmedian(o) for o in offs if np.isfinite(o).any()])
    rel = rel[np.isfinite(rel)]
    return dict(n=len(low), mean_r=float(np.mean([x["r"] for x in low])),
                frac_sig=float(np.mean([x["p_circ"] < 0.05 for x in low])),
                peak_s=float(low[0]["lags_s"][np.argmax(ratio)]), max_ratio=float(ratio.max()),
                jitter_mad_ms=float(1e3 * 1.4826 * np.median(np.abs(rel))), lags=low[0]["lags_s"],
                ratio=ratio.tolist())


data = {lab: {s["subject"]: s for s in json.load(open(p))["subjects"] if "low" in s} for lab, p in runs}
ref = runs[0][0]
res = {}
print("| run | group | n | mean r | sig | TRF peak (ms) | max GFP ratio | jitter MAD (ms) | vs " + ref + ": mean dr, better |")
print("|---|---|---|---|---|---|---|---|---|")
for lab, _ in runs:
    for g, sel in GROUPS.items():
        subs = [data[lab][s] for s in sorted(data[lab]) if sel(s)]
        st = stats(subs)
        common = [s for s in sorted(data[lab]) if sel(s) and s in data[ref]]
        dr = np.array([data[lab][s]["low"]["r"] - data[ref][s]["low"]["r"] for s in common])
        st.update(dr_mean=float(dr.mean()), n_better=int((dr > 0).sum()), n_common=len(common))
        res[f"{lab}|{g}"] = st
        print(f"| {lab} | {g} | {st['n']} | {st['mean_r']:.4f} | {st['frac_sig'] * 100:.0f} % | "
              f"{st['peak_s'] * 1e3:.0f} | {st['max_ratio']:.2f} | {st['jitter_mad_ms']:.0f} | "
              f"{st['dr_mean']:+.4f}, {st['n_better']}/{st['n_common']} |")
print()
print("| run | " + " | ".join(f"sub-{s}" for s in FOCUS) + " |")
print("|---|" + "---|" * len(FOCUS))
for lab, _ in runs:
    print(f"| {lab} | " + " | ".join(f"{data[lab][s]['low']['r']:.4f}" if s in data[lab] else "-" for s in FOCUS)
          + " |")
    res[f"{lab}|focus"] = {s: data[lab][s]["low"]["r"] for s in FOCUS if s in data[lab]}
json.dump(res, open(png + ".json", "w"), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, g in zip(ax, GROUPS):
    for lab, _ in runs:
        st = res[f"{lab}|{g}"]
        a.plot(np.array(st["lags"]) * 1e3, st["ratio"], label=f"{lab}: r {st['mean_r']:.4f}")
    a.axhline(1, color="k", lw=0.5)
    a.axvline(0, color="k", lw=0.5)
    a.set_title(f"group {g}")
    a.set_xlabel("lag (ms)")
    a.legend(fontsize=7)
ax[0].set_ylabel("mean GFP / null median")
fig.suptitle("li2025: low-tier TRF GFP relative to the circular-shift null (validation only)")
fig.tight_layout()
fig.savefig(png, dpi=100)
