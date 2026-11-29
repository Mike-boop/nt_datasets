"""Pool dec_cut.json lag curves (whole-trial window) by first-interval deviation; peak (parabolic) and bootstrap CI
over trials. Figure dec_cut_groups.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = f"{paths.R}/rotaru2024/"
rows = [r for r in json.load(open(R + "dec_cut.json")) if r["win"] == [2, 599]]
lags = (np.arange(len(rows[0]["curve"])) - len(rows[0]["curve"]) // 2) / 128 * 1e3


def peak(c):
    j = int(np.argmax(c)); f = 0.0
    if 0 < j < len(c) - 1:
        f = 0.5 * (c[j - 1] - c[j + 1]) / (c[j - 1] - 2 * c[j] + c[j + 1])
    return (j + f - len(c) // 2) / 128 * 1e3


groups = {"no deviation": lambda r: r["first_dev_ms"] == 0 and r["clean"],
          "dev -1..-30 ms": lambda r: -30 < r["first_dev_ms"] < -0.5,
          "dev +46.4 ms": lambda r: abs(r["first_dev_ms"] - 46.4) < 1,
          "dev +69.6 ms": lambda r: abs(r["first_dev_ms"] - 69.6) < 1,
          "dev +92.8/+116 ms": lambda r: r["first_dev_ms"] > 90}
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(8, 4.5))
for g, sel in groups.items():
    C = np.array([r["curve"] for r in rows if sel(r)])
    if not len(C):
        continue
    m = C.mean(0); boot = [peak(C[rng.integers(0, len(C), len(C))].mean(0)) for _ in range(1000)]
    devs = sorted(set(round(r["first_dev_ms"], 1) for r in rows if sel(r)))
    print(f"{g:20s} n={len(C):2d} devs {devs} peak {peak(m):6.1f} ms  CI [{np.percentile(boot, 2.5):.1f}, {np.percentile(boot, 97.5):.1f}]")
    ax.plot(lags, m, label=f"{g} (n={len(C)}), peak {peak(m):.0f} ms")
ax.axvline(0, color="k", lw=0.5); ax.axvline(46.4, color="C2", ls=":", lw=1); ax.axvline(69.6, color="C3", ls=":", lw=1)
ax.set_xlabel("envelope delay (ms)"); ax.set_ylabel("r (reconstruction, attended envelope)"); ax.legend(fontsize=8)
ax.set_title("rotaru2024 shipped epochs: decoder lag by first pulse-interval deviation (s 2-599)")
fig.tight_layout(); fig.savefig(R + "dec_cut_groups.png", dpi=120)
