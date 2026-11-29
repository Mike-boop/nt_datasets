"""Summarise the 100-s window lag check: r at +0.20 s and the peak lag within 0-0.5 s per window."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json
import numpy as np
R = str(paths.R / "momenian2024") + "/"
L = np.arange(-50, 151) / 100
i20, rng = np.argmin(abs(L - 0.2)), (L >= 0) & (L <= 0.5)
res = {**json.load(open(R + "std_lagcheck_100s_A.json")), **json.load(open(R + "std_lagcheck_100s_B.json"))}
for s, v in res.items():
    for p in sorted(v["placed"]):
        line = [s, p]
        for lab in ("placed", "concatenated"):
            m = np.array(v[lab][p]["cc"])
            pk = L[rng][np.argmax(m[:, rng], 1)]
            line.append(f"{lab[:4]}: r@0.2 mean {m[:, i20].mean():+.3f} (>0 in {np.sum(m[:, i20] > 0)}/{len(m)}), "
                        f"0-0.5 s peak lags {' '.join(f'{q:.2f}' for q in pk)}")
        print(" | ".join(line))

# pooled over participants (window by position in the Part; HK005 Part 1 is shorter and left out of Part 1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for p in "1234":
    for row, lab in enumerate(("placed", "concatenated")):
        ms = [np.array(v[lab][p]["cc"]) for s, v in res.items() if not (s == "HK005" and p == "1")]
        n = min(len(m) for m in ms)
        pooled = np.mean([m[:n] for m in ms], 0)
        pk = L[np.argmax(pooled, 1)]
        print(f"pooled Part {p} {lab}: window peak lags {' '.join(f'{q:.2f}' for q in pk)}; "
              f"r@0.2 {' '.join(f'{q:.3f}' for q in pooled[:, i20])}")
        ax = axes[row, int(p) - 1]
        ax.imshow(pooled.T, aspect="auto", origin="lower", extent=[0, n * 50, L[0], L[-1]], cmap="RdBu_r",
                  vmin=-0.06, vmax=0.06)
        ax.plot((np.arange(n) + 1) * 50, pk, "k.")
        ax.set_title(f"Part {p} {lab} (5 subjects pooled)"); ax.set_xlabel("window centre (s)"); ax.set_ylabel("lag (s)")
fig.tight_layout(); fig.savefig(R + "std_lagcheck_pooled.png", dpi=80)
