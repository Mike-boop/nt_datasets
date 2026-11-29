"""wang2025: the per-section DNN onset shifts (alignment/dnn_onsets.csv) by position and z, the weak sections (z < 2)
and what a subject-median fallback (median of the subject's other positions 2-4 with z >= 2) would give; one figure.

usage: wang2025_weak_sections.py OUT_PNG
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ZMIN = 2.0
d = pd.read_csv(paths.REPO / "cnsp_datasets/datasets/wang2025/alignment/dnn_onsets.csv")


def fallback(w):
    """Median shift of the subject's other positions 2-4 with z >= ZMIN."""
    o = d[(d["sub"] == w["sub"]) & (d.pos > 1) & (d.pos != w.pos) & (d.z >= ZMIN)]
    return o.onset_shift_s.median(), len(o)


weak = d[d.z < ZMIN].copy()
weak[["fallback", "n_fallback"]] = [fallback(w) for _, w in weak.iterrows()]
for _, w in weak.iterrows():
    print(f"{w['sub']} p{w.pos} z {w.z:.2f}: applied {w.onset_shift_s:+.3f} s, "
          f"fallback {w.fallback:+.3f} s (n {w.n_fallback:.0f})")
print("z < 3:", int((d.z < 3).sum()), "of", len(d))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 1]})
a = ax[0]
for s, g in d.groupby("sub"):
    a.plot(g.pos, g.onset_shift_s, color="0.8", lw=0.7, zorder=1)
sc = a.scatter(d.pos, d.onset_shift_s, c=d.z, cmap="viridis", s=22, zorder=2, vmin=1.5, vmax=4.8)
a.scatter(weak.pos, weak.onset_shift_s, s=110, facecolors="none", edgecolors="r", zorder=3, label=f"z < {ZMIN:g}")
a.plot(weak.pos + 0.12, weak.fallback, "rx", zorder=3)
for _, w in weak.iterrows():
    a.annotate(w["sub"], (w.pos, w.onset_shift_s), textcoords="offset points", xytext=(8, -3), fontsize=7)
a.plot([], [], "rx", label="subject-median fallback (positions 2-4)")
a.axhline(0, color="k", lw=0.5)
a.set(xticks=[1, 2, 3, 4], xticklabels=["1 (trigger)", "2", "3", "4"], xlabel="section position",
      ylabel="onset shift applied (s; + = sound later)", title="per-section DNN onset shift")
a.legend(fontsize=8, loc="lower right")
fig.colorbar(sc, ax=a, label="DNN lag-scan z")
ax[1].hist(d.z, bins=20, color="0.5")
ax[1].axvline(ZMIN, color="r", ls="--")
ax[1].set(xlabel="z (peak - median) / SD", ylabel="sections", title=f"z of {len(d)} sections ({len(weak)} below {ZMIN:g})")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
