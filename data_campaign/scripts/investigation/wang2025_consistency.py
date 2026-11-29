"""wang2025: are the per-section offsets subject-specific? DNN per-section offsets (sign flipped) correlated between
positions across subjects; the same for the TRF-match offsets with tight CIs. Writes consistency.json."""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import inv_lib as L  # noqa: E402

OUT = L.R / "wang2025" / "investigation"
dnn = {(int(s), int(p)): -o for s, p, c, o, z in json.loads((L.R / "wang2025/dnn_drift/per_trial.json").read_text())}
r = json.loads((OUT / "inv.json").read_text())
mt = {}
for x in r["subjects"]:
    m = x["mix"] if x["condition"] == "mixed" else x["att"]
    if m["ci"] and m["ci"][1] - m["ci"][0] < 0.06:
        mt[(int(x["subject"]), x["position"])] = 1e3 * m["peak_s"]
res = {}
subs = sorted({s for s, _ in dnn})
for a, b in itertools.combinations(range(1, 5), 2):
    pa = [(dnn[(s, a)], dnn[(s, b)]) for s in subs if (s, a) in dnn and (s, b) in dnn]
    v = np.array(pa)
    rho, p = spearmanr(v[:, 0], v[:, 1])
    res[f"dnn_pos{a}_vs_pos{b}"] = dict(n=len(v), spearman=float(rho), p=float(p), sd_diff_ms=float(np.std(v[:, 0] - v[:, 1])),
                                       mean_diff_ms=float(np.mean(v[:, 1] - v[:, 0])))
# subject mean (DNN) between-subject SD vs within-subject SD
V = np.array([[dnn.get((s, p), np.nan) for p in range(1, 5)] for s in subs])
res["dnn_between_subject_sd_of_mean_ms"] = float(np.nanstd(np.nanmean(V, 1)))
res["dnn_within_subject_sd_ms"] = float(np.nanmean(np.nanstd(V, 1)))
both = [(mt[(s, 3)], mt[(s, 4)]) for s in subs if (s, 3) in mt and (s, 4) in mt]
res["match_tight_pos3_pos4"] = both
res["match_vs_dnn_tight_residual_sd_ms"] = float(np.std([mt[k] - dnn[k] for k in mt if k in dnn]))
(OUT / "consistency.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
