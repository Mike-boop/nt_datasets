"""peng2026: per-subject 1-15 Hz fronto-central TRFs (mixture regressor, default onsets) for the subjects whose match
peaks at negative shifts vs those near +25 ms (cycle ambiguity check). Figure subject_trfs.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402

OUT = L.R / "peng2026" / "investigation"
r = json.loads((OUT / "inv.json").read_text())
z = np.load(OUT / "inv.npz")
rchs, pairs = list(z["rchs"]), z["pairs"]
fc_t = [i for i, j in pairs if rchs[j] in ("Fz", "FCz", "Cz", "FC1", "FC2")]
off = {s["subject"]: s["mean/att"]["peak_s"] for s in r["subjects"]}
lags = L.lag_idx((-0.5, 0.9), 128)
fig, axs = plt.subplots(5, 6, figsize=(18, 11), sharex=True)
for ax, sub in zip(axs.ravel(), L.load_cache("peng2026", "cache128")):
    st = [L.stats(*L.prep(t, 0, (1.0, 15.0)), lags) for t in sub["trials"]]
    w = L.solve(st)[fc_t].mean(0)
    sid = int(sub["subject"])
    ax.plot(1e3 * lags / 128, w / np.abs(w).max(), color=L.C[0] if off[sid] > -0.05 else L.C[1])
    g = z["grand_mean"][[k for k, (i, j) in enumerate(pairs) if rchs[j] in ("Fz", "FCz", "Cz", "FC1", "FC2")]].mean(0)
    ax.plot(1e3 * z["lags"] / 128, g / np.abs(g).max(), color="#999999", lw=1, ls="--")
    ax.axvline(0, color="#8a8a8a", lw=0.8)
    ax.set_xlim(-200, 500)
    ax.set_title(f"sub-{sid:02d} match {1e3 * off[sid]:+.0f} ms", fontsize=8)
fig.suptitle("peng2026 1-15 Hz fronto-central TRF per subject (orange: match peak < -50 ms); dashed: grand mean", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "subject_trfs.png", dpi=110)
