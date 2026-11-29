"""rotaru2024: label check by backward decoder (attended vs ignored envelope), leave-one-trial-out per subject.

64 Hz, 1-9 Hz, average reference, EEG lags 0-250 ms, ridge (lambda = 1e2 x mean eigenvalue); per trial r_att, r_ign
on 60-s windows; accuracy per condition. usage: rotaru2024_aad_backward.py <standardised dir> <out dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json
import os
from collections import defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402

from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate.load import bandpass, load_neural, resampled, stimulus_feature  # noqa: E402

FS, NL, WIN = 64, 17, 60 * 64
std, out = sys.argv[1], sys.argv[2]
cache = {}


def zs(s):
    return (s - s.mean(-1, keepdims=True)) / s.std(-1, keepdims=True)


def lagged(x):
    """(n, ch*NL): EEG at t + lag (EEG follows the stimulus)."""
    n = x.shape[1]
    out_ = np.zeros((n, x.shape[0] * NL))
    for k in range(NL):
        out_[:n - k, k * x.shape[0]:(k + 1) * x.shape[0]] = x[:, k:].T
    return out_


groups = defaultdict(list)
for t in open_source(std, assume_first_attended=True).iter_trials():
    groups[t.subject].append(t)
rows = []
for sub, trials in sorted(groups.items()):
    X, A, I, C, F = [], [], [], [], []
    for t in sorted(trials, key=lambda r: r.trial):
        raw = load_neural(t, "eeg", reference="average")
        d = json.loads(raw.info["description"])
        x, fs = resampled(raw, FS)
        x = zs(bandpass(x, (1.0, 9.0), fs))
        n = x.shape[1]
        env = {s.is_attended: s for s in t.stimulus if s.feature_name == "envelope"}
        X.append(lagged(x))
        A.append(zs(bandpass(stimulus_feature(env[True], "low", FS, cache)[:n], (1.0, 9.0), FS)))
        I.append(zs(bandpass(stimulus_feature(env[False], "low", FS, cache)[:n], (1.0, 9.0), FS)))
        C.append(t.condition)
        F.append(d.get("timing_flag") is not None)
    XX = [x.T @ x for x in X]
    XY = [x.T @ a for x, a in zip(X, A)]
    for i in range(len(X)):
        cxx = sum(XX[j] for j in range(len(X)) if j != i)
        cxy = sum(XY[j] for j in range(len(X)) if j != i)
        lam = 1e2 * np.trace(cxx) / len(cxx)
        w = np.linalg.solve(cxx + lam * np.eye(len(cxx)), cxy)
        rec = X[i] @ w
        nw = len(rec) // WIN
        ra = [np.corrcoef(rec[k * WIN:(k + 1) * WIN], A[i][k * WIN:(k + 1) * WIN])[0, 1] for k in range(nw)]
        ri = [np.corrcoef(rec[k * WIN:(k + 1) * WIN], I[i][k * WIN:(k + 1) * WIN])[0, 1] for k in range(nw)]
        rows.append(dict(subject=sub, condition=C[i], flagged=F[i], r_att=float(np.corrcoef(rec, A[i])[0, 1]),
                         r_ign=float(np.corrcoef(rec, I[i])[0, 1]), acc60=float(np.mean(np.array(ra) > ri))))
    sr = [r for r in rows if r["subject"] == sub]
    print(sub, "acc60", round(np.mean([r["acc60"] for r in sr]), 3), "r_att", round(np.mean([r["r_att"] for r in sr]), 3),
          "r_ign", round(np.mean([r["r_ign"] for r in sr]), 3), flush=True)
summ = {}
for c in sorted({r["condition"] for r in rows}) + ["all"]:
    rr = [r for r in rows if c in ("all", r["condition"])]
    summ[c] = dict(n_trials=len(rr), acc60=float(np.mean([r["acc60"] for r in rr])),
                   r_att=float(np.mean([r["r_att"] for r in rr])), r_ign=float(np.mean([r["r_ign"] for r in rr])),
                   trials_att_higher=int(sum(r["r_att"] > r["r_ign"] for r in rr)))
print(json.dumps(summ, indent=1))
json.dump(dict(summary=summ, rows=rows), open(f"{out}/aad_backward.json", "w"), indent=1)
