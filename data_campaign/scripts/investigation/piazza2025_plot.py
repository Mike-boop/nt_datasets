"""
piazza2025 investigation figure from the saved check tables (no EEG needed): L2L channel-order test per subject and
the L1L 13-15 stimulus-file remapping test.

    python -I piazza2025_plot.py <checks dir> <out.png>

<checks dir> = R/piazza2025/checks (l2l_channel_order.json from piazza2025_l2l_order.py, l2l_sorted_orders.json
from piazza2025_l2l_sorted.py, l1l_13_15_mapping_test.json from piazza2025_mapping.py).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = {"brain": "#2a78d6", "consensus": "#eb6834", "random": "#8a8a8a", "length": "#2a78d6", "label": "#eb6834"}


def main(checks, out):
    checks = Path(checks)
    order = json.loads((checks / "l2l_channel_order.json").read_text())
    sorted_ = json.loads((checks / "l2l_sorted_orders.json").read_text())["scores"]
    remap = json.loads((checks / "l1l_13_15_mapping_test.json").read_text())
    subs = sorted(order, key=int)
    x = np.array([int(s) for s in subs])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
    a.plot(x, [order[s]["chanlocs64Brain"][1] for s in subs], "o", color=C["brain"],
           label="chanlocs64Brain.mat order (shipped)")
    a.plot(x, [sorted_[s]["consensus_like"] for s in subs], "s", ms=4, color=C["consensus"],
           label="data-derived row-sorted order (not adopted)")
    a.plot(x, [order[s]["random_nn"] for s in subs], "x", color=C["random"], label="random orders (mean of 10)")
    a.axvspan(5.5, 25.5, color=C["random"], alpha=0.08, lw=0)
    a.set(xlabel="L2L subject", ylabel="fraction of channels whose best-\ncorrelated channel is a neighbour",
          ylim=(0, 1.05), xticks=x)
    a.tick_params(axis="x", labelsize=7)
    a.set_title("L2L channel order: correct only for subjects 1-5", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=7, loc="center right")
    ids = ["12", "13", "14", "15", "16"]
    pos = np.arange(len(ids))
    b.bar(pos - 0.2, [remap[s]["length_mean_r"] for s in ids], 0.4, color=C["length"],
          label="mapping from trial lengths")
    b.bar(pos + 0.2, [remap[s]["labelled_mean_r"] for s in ids], 0.4, color=C["label"], label="shipped dataStim<N>")
    b.axhline(0, color="#333333", lw=0.6)
    b.set(xticks=pos, xticklabels=[f"L1L {s}" for s in ids], ylabel="LOO forward-model r (mean over channels)")
    b.tick_params(axis="x", labelsize=7)
    b.set_title("L1L 13-15: stim files remapped", loc="left", fontsize=10)
    b.legend(frameon=False, fontsize=7)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
