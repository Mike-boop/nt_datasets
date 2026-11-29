"""wang2025: per-section 1-15 Hz TRF-match offsets vs the earlier per-trial DNN offsets (sign flipped), and the
per-subject spread. Figure match_vs_dnn.png."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402

OUT = L.R / "wang2025" / "investigation"
r = json.loads((OUT / "inv.json").read_text())
dnn = {(int(s), int(p)): (-o / 1e3, z) for s, p, c, o, z in json.loads((L.R / "wang2025/dnn_drift/per_trial.json").read_text())}
rows = []
for x in r["subjects"]:
    m = x["mix"] if x["condition"] == "mixed" else x["att"]
    ci = m["ci"] or [np.nan, np.nan]
    tight = (ci[1] - ci[0]) < 0.06
    dd = dnn.get((int(x["subject"]), x["position"]))
    rows.append((int(x["subject"]), x["position"], m["peak_s"], tight, dd[0] if dd else np.nan, dd[1] if dd else np.nan))
a = np.array(rows, float)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axs[0]
for p in range(1, 5):
    s = a[a[:, 1] == p]
    ax.scatter(1e3 * s[:, 4], 1e3 * s[:, 2], s=np.where(s[:, 3] > 0, 40, 10), color=L.C[p - 1], label=f"position {p}")
ax.plot([-100, 400], [-100, 400], color="#8a8a8a", lw=1)
ax.set_xlim(-100, 400)
ax.set_ylim(-520, 520)
ax.set_xlabel("DNN offset (ms, sign flipped: + = EEG late)")
ax.set_ylabel("1-15 Hz TRF match offset (ms)")
t = a[a[:, 3] > 0]
ax.set_title(f"per section (large dots: match CI < 60 ms, n={len(t)}; |diff| <= 40 ms in "
             f"{np.mean(np.abs(t[:, 2] - t[:, 4]) <= 0.04):.0%})", fontsize=8, loc="left")
ax.legend(fontsize=7, frameon=False)
ax = axs[1]
subs = sorted(set(a[:, 0].astype(int)))
med = []
for i, s in enumerate(subs):
    v = a[a[:, 0] == s]
    ax.scatter(1e3 * v[:, 4], np.full(len(v), i), color="#bbbbbb", s=12)
    tt = v[v[:, 3] > 0]
    ax.scatter(1e3 * tt[:, 2], np.full(len(tt), i), color=L.C[0], s=20)
    med.append(np.median(v[:, 4]))
ax.set_yticks(range(len(subs)), subs)
ax.axvline(0, color="#8a8a8a")
ax.set_xlabel("offset (ms): grey DNN per section, blue TRF match (tight CI only)")
ax.set_title(f"per subject; DNN subject medians {1e3 * np.min(med):.0f}..{1e3 * np.max(med):.0f} ms, "
             f"SD {1e3 * np.std(med):.0f} ms", fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(OUT / "match_vs_dnn.png", dpi=130)
res = dict(n_tight=int(len(t)), frac_within_40ms=float(np.mean(np.abs(t[:, 2] - t[:, 4]) <= 0.04)),
           median_diff_ms=float(1e3 * np.median(t[:, 2] - t[:, 4])), dnn_subject_median_ms=[1e3 * v for v in med],
           dnn_subject_sd_ms=float(1e3 * np.std(med)),
           dnn_within_subject_sd_ms=float(1e3 * np.mean([np.std(a[a[:, 0] == s][:, 4]) for s in subs if (a[:, 0] == s).sum() > 1])),
           dnn_by_position_ms={p: float(1e3 * np.median(a[a[:, 1] == p][:, 4])) for p in range(1, 5)})
(OUT / "match_vs_dnn.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
