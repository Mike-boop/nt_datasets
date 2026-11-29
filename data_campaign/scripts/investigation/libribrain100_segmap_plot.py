"""
libribrain100: per-segment wav lag of the sessions aligned by segalign.py, from the repository table
alignment/segmap.csv (no data needed).

    python -I libribrain100_segmap_plot.py <out.png>

Lag = wav start - events' segment start (timechapter), s; < 0: the release's wav reaches the segment earlier than the
events say, i.e. its pauses are shorter than those played. Legend r: median local correlation (segalign.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SEGMAP = paths.REPO / "cnsp_datasets/datasets/libribrain100/alignment/segmap.csv"


def main(out):
    s = pd.read_csv(SEGMAP)
    tasks = sorted(s.task.unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3.4), sharey=True, squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for ses, g in s[s.task == task].groupby("session"):
            ax.plot(g.src_start / 60, g.lag_s, lw=1.2, label=f"ses-{ses} (r {g.r_local.median():.2f})")
        ax.axhline(0, color="#333333", lw=0.6)
        ax.set(xlabel="chapter time (min)", title=task)
        ax.legend(frameon=False, fontsize=6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("wav lag per segment (s)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
