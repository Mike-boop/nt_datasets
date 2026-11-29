"""Per-trial lag-sweep offsets of the rogachev2024 low-tier validation: summary per story and a per-subject figure."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = str(paths.R / "rogachev2024")
v = json.load(open(f"{R}/validation.json"))
rows = [(s["subject"], t["stimulus"][:2], t["offset_s"], t["r"], s["low"]["p_circ"] < 0.05)
        for s in v["subjects"] for t in s["trials"] if t.get("offset_s") is not None]
subs = sorted({r[0] for r in rows})
for story in ["HG", "BW", "GD", "WB"]:
    o = np.array([r[2] for r in rows if r[1] == story]) * 1e3
    os_ = np.array([r[2] for r in rows if r[1] == story and r[4]]) * 1e3
    print(f"{story}: n={len(o)} median {np.median(o):.1f} ms, MAD {np.median(abs(o - np.median(o))):.1f}; "
          f"sig subjects n={len(os_)} median {np.median(os_):.1f} ms")
o = np.array([r[2] for r in rows if r[4]]) * 1e3
print(f"all sig: median {np.median(o):.1f} ms, IQR {np.percentile(o, 25):.1f}..{np.percentile(o, 75):.1f}, "
      f"|o|<50 ms: {np.mean(abs(o) < 50):.2f}")
print("subject peak latency (ms), sig subjects: median",
      1e3 * np.median([s["low"]["peak_s"] for s in v["subjects"] if s["low"]["p_circ"] < 0.05]))
fig, ax = plt.subplots(figsize=(13, 4.5))
colors = {"HG": "C0", "BW": "C1", "GD": "C2", "WB": "C3"}
for story, c in colors.items():
    pts = [(subs.index(r[0]), r[2] * 1e3, r[4]) for r in rows if r[1] == story]
    x, y, sig = map(np.array, zip(*pts))
    ax.scatter(x[sig], y[sig], c=c, s=22, label=story)
    ax.scatter(x[~sig], y[~sig], facecolors="none", edgecolors=c, s=22)
ax.axhline(0, c="k", lw=0.8)
ax.set_xticks(range(len(subs)), [f"NP{s:06d}" for s in subs], rotation=90, fontsize=7)
ax.set_ylabel("lag-sweep offset (ms)")
ax.set_title("rogachev2024: per-trial offset of the 0.5-8 Hz forward model (filled: subject p_circ < 0.05)")
ax.legend(ncol=4, fontsize=8)
fig.tight_layout()
fig.savefig(f"{R}/offsets_per_subject.png", dpi=110)
