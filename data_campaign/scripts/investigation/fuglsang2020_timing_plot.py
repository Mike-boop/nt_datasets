"""fuglsang2020: report figure of the trigger timing from timing_table.csv (fuglsang2020_timing_table.py).

usage: fuglsang2020_timing_plot.py [timing_table.csv] [out.png]   (defaults R/fuglsang2020/timing_table.csv,
R/fuglsang2020/investigation/timing.png)
(A) trial-end trigger minus the end of the target envelope, vs trial length, with a Theil-Sen line (drift);
(B) masker trigger minus target trigger vs the shipped masker t[0] (two-talker trials).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import theilslopes  # noqa: E402


def main(csv, out):
    d = pd.read_csv(csv)
    err = 1e3 * (d.d_end - d.t_len)
    slope, icpt, lo, hi = theilslopes(err, d.t_len)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rng = np.random.default_rng(0)
    ax[0].plot(d.t_len, err + rng.uniform(-0.3, 0.3, len(d)), ".", ms=2, alpha=0.4)
    x = np.array([d.t_len.min(), d.t_len.max()])
    ax[0].plot(x, icpt + slope * x, "r", label=f"Theil-Sen: {slope * 1e3:.1f} ppm")
    ax[0].set(xlabel="target envelope length (s)", ylabel="end trigger - envelope end (ms; jittered)",
              title=f"A: trial end, {len(d)} trials (median {err.median():.1f} ms)")
    ax[0].legend(fontsize=8)
    m = d.dropna(subset=["d_masker"])
    dev = 1e3 * (m.d_masker - m.m_t0)
    ax[1].plot(m.m_t0, dev, ".", ms=3)
    ax[1].set(xlabel="shipped masker t[0] (s)", ylabel="trigger interval - t[0] (ms)",
              title=f"B: masker delay, {len(m)} trials (max |dev| {dev.abs().max():.3f} ms)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"end error median {err.median():.2f} ms, sd {err.std():.2f}, slope {slope * 1e3:.2f} ppm "
          f"[{lo * 1e3:.2f}, {hi * 1e3:.2f}]; masker max |dev| {dev.abs().max():.4f} ms")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else R / "fuglsang2020" / "timing_table.csv",
         sys.argv[2] if len(sys.argv) > 2 else R / "fuglsang2020" / "investigation" / "timing.png")
