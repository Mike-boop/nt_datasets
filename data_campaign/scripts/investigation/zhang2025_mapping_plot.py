"""
zhang2025: match scores of the rebuilt trial -> raw recording mapping (alignment/mapping.csv): best r against the
runner-up per shipped trial, and the r distributions, with the acceptance thresholds of make_mapping.py.

    python -I zhang2025_mapping_plot.py <out.png> [mapping.csv]
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import REPO  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R_MIN, MARGIN = 0.3, 0.15  # make_mapping.py


def main():
    out = sys.argv[1]
    src = sys.argv[2] if len(sys.argv) > 2 else REPO / "cnsp_datasets/datasets/zhang2025/alignment/mapping.csv"
    with open(src) as f:
        rows = list(csv.DictReader(f))
    r = np.array([float(x["r"]) for x in rows])
    r2 = np.array([float(x["r_second"]) for x in rows])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    ax.scatter(r2, r, s=4, alpha=0.4, color="#2a78d6", lw=0)
    ax.axhline(R_MIN, color="#8a8a8a", lw=1, ls="--", label=f"r > {R_MIN}")
    lim = np.array([0, max(r.max(), 0.8)])
    ax.plot(lim, lim + MARGIN, color="#eb6834", lw=1, ls="--", label=f"margin {MARGIN}")
    ax.set_xlabel("runner-up r (other recording or position)")
    ax.set_ylabel("best r (mapped recording)")
    ax.set_title(f"{len(rows)} mapped trials", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[1]
    bins = np.linspace(0, max(r.max(), 0.8), 60)
    ax.hist(r, bins, color="#2a78d6", alpha=0.8, label="best")
    ax.hist(r2, bins, color="#eb6834", alpha=0.6, label="runner-up")
    ax.axvline(R_MIN, color="#8a8a8a", lw=1, ls="--")
    ax.set_xlabel("1-8 Hz correlation, shipped trial vs raw segment")
    ax.set_ylabel("trials")
    ax.legend(fontsize=7, frameon=False)
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"{len(rows)} trials; best r median {np.median(r):.3f} (min {r.min():.3f}); runner-up median "
          f"{np.median(r2):.3f} (max {r2.max():.3f}); min margin {np.min(r - r2):.3f}")


if __name__ == "__main__":
    main()
