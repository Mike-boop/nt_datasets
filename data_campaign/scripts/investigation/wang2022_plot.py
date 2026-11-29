"""
wang2022 investigation figure from the saved tables (no MEG needed): drift scan (envelope-MEG score vs assumed drift,
own story, normalised per run, mean per subject) and the trigger-duration fit (End - Beg minus wav length vs length).

    python -I wang2022_plot.py <R/wang2022> <out.png>

Inputs: drift_scan_sub*.csv (wang2022_drift_scan.py), events_table.csv (wang2022_events_table.py). sub-06 runs 58-60
(duplicates of sub-05) are dropped, as in wang2022_scan_summary.py.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a", "#9b59b6", "#c0392b"]


def main(root, out):
    root = Path(root)
    d = pd.concat([pd.read_csv(f) for f in sorted(root.glob("drift_scan_sub*.csv"))])
    d["sub"] = d["sub"].astype(int)
    d = d[~((d["sub"] == 6) & (d.run >= 58)) & (d.story == d.run)]
    ev = pd.read_csv(root / "events_table.csv")
    ev = ev[~((ev["sub"] == 6) & (ev.run >= 58))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for (sub, g), col in zip(d.groupby("sub"), COLORS):
        p = g.pivot(index="run", columns="d_ppm", values="score")
        m = p.div(p.max(axis=1), axis=0).mean()
        a.plot(m.index, m.values, "-o", ms=3, color=col, label=f"sub-{sub:02d}")
    for x, ls, lab in ((0, ":", "no correction"), (486, "--", "trigger fit 486"), (500, "-", "adopted 500")):
        a.axvline(x, color="#333333", ls=ls, lw=0.8, label=lab)
    a.set(xlabel="assumed drift (ppm; MEG clock fast)", ylabel="score / run maximum\n(mean over runs)")
    a.set_title("MEG response vs assumed drift", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=7, ncol=2)
    slope, icpt = np.polyfit(ev.wav_dur, ev.err_ms, 1)
    xs = np.array([ev.wav_dur.min(), ev.wav_dur.max()])
    b.plot(ev.wav_dur, ev.err_ms, ".", ms=4, color="#2a78d6", alpha=0.5, label=f"run ({ev['sub'].nunique()} subjects)")
    b.plot(xs, icpt + slope * xs, color="#eb6834",
           label=f"fit: {slope * 1e3:.1f} ppm, intercept {icpt:.0f} ms")
    b.set(xlabel="wav duration (s)", ylabel="(End - Beg) - wav duration (ms)")
    b.set_title("Triggers: interval error grows with story length", loc="left", fontsize=10)
    b.legend(frameon=False, fontsize=7)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
