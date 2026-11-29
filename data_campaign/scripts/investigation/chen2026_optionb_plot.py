"""
chen2026: the default (option B) onset latencies against the per-chapter EEG estimates and the listener medians, per
listener, from the repository tables (alignment/onsets_optionB.csv). Chapters keeping their own estimate are marked.

    python -I chen2026_optionb_plot.py <out.png> [onsets_optionB.csv]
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


def main():
    out = sys.argv[1]
    src = sys.argv[2] if len(sys.argv) > 2 else REPO / "cnsp_datasets/datasets/chen2026/alignment/onsets_optionB.csv"
    with open(src) as f:
        rows = list(csv.DictReader(f))
    subs = sorted({r["sub"] for r in rows})
    fig, axs = plt.subplots(2, 4, figsize=(16, 6.5), sharey=True)
    for ax, s in zip(axs.ravel(), subs):  # 8 listeners
        rs = [r for r in rows if r["sub"] == s]
        x = np.arange(len(rs))
        est = np.array([1e3 * float(r["chapter_estimate_s"]) for r in rs])
        se = np.array([float(r["chapter_se_ms"]) if r["chapter_se_ms"] else np.nan for r in rs])
        opt = np.array([1e3 * float(r["latency_optionB_s"]) for r in rs])
        own = np.array([r["source"] != "listener median" for r in rs])
        med = 1e3 * float(rs[0]["listener_median_s"])
        ax.axhline(med, color="#8a8a8a", lw=1, ls="--")
        ax.errorbar(x, est, yerr=se, fmt="o", ms=3, lw=0.8, color="#9ab8e0", label="chapter estimate (± SE)")
        ax.plot(x[own], opt[own], "o", ms=6, mfc="none", mec="#eb6834", mew=1.5, label="option B: own value")
        ax.set_title(f"sub-{s}: median {med:.0f} ms, {own.sum()} own of {len(rs)}", fontsize=9, loc="left")
        ax.set_xticks(x[::4], [f"{r['story'][0].upper()}{r['chapter']}" for r in rs][::4], fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("latency after t0 (ms)")
    axs[0, 0].legend(fontsize=7, frameon=False)
    axs[0, 0].set_ylim(300, 1700)
    fig.suptitle("chen2026 default onsets (option B): listener median (dashed) unless the chapter deviates "
                 "> max(40 ms, 3 SE)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"{len(rows)} chapters, {sum(r['source'] != 'listener median' for r in rows)} with their own latency")


if __name__ == "__main__":
    main()
