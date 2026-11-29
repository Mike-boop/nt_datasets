"""bentum2023 report figure from saved tables: marker drift, classifier grid drift and onsets per block, DNN offsets.

Reads R/bentum2023/grid_align/{,news-broadcast/,read-aloud-story/}grid_align.csv (bentum2023_grid_align.py) and
R/dnn_offsets/bentum2023_{dialogue,news,story}.json (data_campaign/scripts/dnn_offsets.py). Grid drift has the opposite
sign to the marker drift (joint_fit convention), so grid minus marker = drift_ppm + marker_drift_ppm.

    python -I bentum2023_grid_plot.py <out.png>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

G = paths.R / "bentum2023/grid_align"
CONDS = {"dialogue": G / "grid_align.csv", "story": G / "read-aloud-story/grid_align.csv",
         "news": G / "news-broadcast/grid_align.csv"}
grid = pd.concat([pd.read_csv(p).assign(cond=c) for c, p in CONDS.items()], ignore_index=True)
grid["grid_minus_marker"] = grid.drift_ppm + grid.marker_drift_ppm

fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
rec = grid.drop_duplicates("recording")
ax[0].hist(rec.marker_drift_ppm, bins=25, color="0.4")
ax[0].set(title=f"A. marker drift per recording ({len(rec)})", xlabel="ppm (EEG vs sound card)",
          ylabel="recordings")
for i, (c, d) in enumerate(grid.groupby("cond", sort=False)):
    conc = d[d.conclusive]
    ax[1].scatter(conc.marker_drift_ppm, conc.grid_minus_marker, s=10, label=f"{c} ({len(conc)} blocks), "
                  f"median {conc.grid_minus_marker.median():+.1f}")
    beat = d[d.beats_null]
    ax[2].hist(beat.onset_ms, bins=np.arange(-160, 41, 5), histtype="step", lw=1.5,
               label=f"{c}: median {beat.onset_ms.median():.0f} ms ({len(beat)}/{len(d)} blocks)")
    off = json.load(open(paths.R / f"dnn_offsets/bentum2023_{c}.json"))
    s = np.asarray(off["subject_offsets_ms"])
    ax[3].scatter(i + np.random.default_rng(0).uniform(-0.15, 0.15, len(s)), s, s=10, color="0.5")
    ax[3].errorbar(i, off["offset_ms"], yerr=np.abs(np.subtract(off["ci95_ms"], off["offset_ms"]))[:, None],
                   fmt="o", color="C3", capsize=4)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set(title="B. grid minus marker drift, conclusive blocks", xlabel="marker drift of the recording (ppm)",
          ylabel="grid - marker (ppm)")
ax[1].legend(fontsize=7)
ax[2].axvline(0, color="k", lw=0.5)
ax[2].set(title="C. grid onset per block (blocks beating nulls)", xlabel="onset (ms; < 0: EEG later than accou2023)",
          ylabel="blocks")
ax[2].legend(fontsize=7)
ax[3].axhline(0, color="k", lw=0.5)
ax[3].set(title="D. DNN offset per subject, mean + 95% CI", xticks=range(3), xticklabels=list(CONDS),
          ylabel="offset (ms; < 0: EEG later)")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
