"""rotaru2026: report figure of the 1-s sound-card bursts from the saved explorer outputs.

usage: rotaru2026_bursts_plot.py [out.png]   (reads R/rotaru2026/{survey.json, interval_scan.log, stalls.log,
burst_jitter.log}; made by rotaru2026_survey.py, rotaru2026_stalls.py and the burst-jitter / interval scans)
(A) first-to-last burst drift per BDF (ppm) by participant, stall trials marked (their value includes the stall);
(B) position and size of every interval more than 1 sample off 1 s; (C) residual SD of the per-trial grid fit.
"""
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = R / "rotaru2026"
FS = 1024


def main(out):
    survey = [s for s in json.load(open(D / "survey.json")) if "ppm" in s]
    off = {}
    for ln in open(D / "interval_scan.log"):
        f, lst = ln.split(" off>=2: ")
        off[f] = ast.literal_eval(lst.strip())
    jit = [float(m.group(1)) for m in re.finditer(r"resid sd ([\d.]+) ms", open(D / "burst_jitter.log").read())]
    subs = sorted({s["file"][:6] for s in survey})
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw=dict(width_ratios=[2, 2, 1]))
    for s in survey:
        x = subs.index(s["file"][:6]) + np.random.default_rng(len(s["file"])).uniform(-0.2, 0.2)
        stall = bool(off.get(s["file"]))
        ax[0].plot(x, s["ppm"], "o", ms=4, color="C3" if stall else "C0", alpha=0.8)
    ax[0].plot([], [], "o", color="C0", label="no stall")
    ax[0].plot([], [], "o", color="C3", label="stall (value includes the jump)")
    ax[0].set_xticks(range(len(subs)), subs, rotation=45, fontsize=8)
    lo = [s for s in survey if abs(s["ppm"]) > 40]
    ax[0].set_ylim(-5, 40)
    if lo:
        ax[0].text(0.02, 0.97, "off scale: " + ", ".join(f'{s["file"][:20]} {s["ppm"]:.0f}' for s in lo),
                   transform=ax[0].transAxes, fontsize=7, va="top")
    ax[0].set(ylabel="burst-grid drift, first to last burst (ppm)", title="A: sound card vs BioSemi, per BDF")
    ax[0].legend(fontsize=8)
    for f, lst in sorted(off.items()):
        for sec, samp in lst:
            ax[1].plot(sec, samp / FS * 1e3, "o", color="C3" if samp > 5 else "C1", alpha=0.7)
    ax[1].set(xlabel="audio second of the stall", ylabel="interval excess (ms, whole samples)", xlim=(0, 480),
              title=f"B: playback stalls ({sum(bool(v) for v in off.values())} of {len(off)} BDFs)")
    ax[2].hist(jit, bins=10, color="0.5")
    ax[2].axvline(1e3 / FS / np.sqrt(12), color="k", ls=":", label="1/1024 s quantisation")
    ax[2].set(xlabel="grid-fit residual SD (ms)", ylabel="trials", title=f"C: jitter ({len(jit)} trials)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else D / "investigation" / "bursts.png")
