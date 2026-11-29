"""
lin2024: per-subject inter-subject offsets (1-8 Hz) next to etard2019's, without subjects whose shared response is
not above the mismatched-sound null (z < 3; S002), which would set the axis.
usage: python -I lin2024_isc_plot.py <results dir with lin_1-8.json, etard_1-8.json> <out.png>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def panel(ax, res, color, title):
    """Offsets with 95% CIs per subject; subjects without a shared response are listed in the title."""
    subs = {s: v for s, v in res["subjects"].items() if v["z_mismatch"] >= 3}
    dropped = sorted(set(res["subjects"]) - set(subs))
    names = sorted(subs)
    for i, s in enumerate(names):
        lo, hi = subs[s]["ci_rel_ms"]
        ax.plot([lo, hi], [i, i], color=color, lw=1)
        ax.plot(subs[s]["offset_rel_ms"], i, "o", color=color, ms=4)
    ax.axvline(0, color="#9c9c9c", lw=0.8)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("offset vs group (ms; > 0 = later), 95% CI")
    ax.set_title(title + (f" (not shown, no shared response: {', '.join(dropped)})" if dropped else ""), fontsize=9)


def main(results, out):
    results = Path(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    panel(axes[0], json.loads((results / "lin_1-8.json").read_text()), "#257de0", "lin2024 (software markers)")
    panel(axes[1], json.loads((results / "etard_1-8.json").read_text()), "#f47230", "etard2019 (stimtrack)")
    for ax in axes:
        ax.set_xlim(-30, 30)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
