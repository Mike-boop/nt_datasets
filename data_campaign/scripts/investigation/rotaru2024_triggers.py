"""Trigger positions (8192 Hz, metadata.RawData.Triggers): 1-s grid fit per trial -> drift (ppm), jitter, stalls,
extra events. Writes triggers.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json
import numpy as np
from pymatreader import read_mat

FS = 8192
D = f"{paths.R}/rotaru2024/download/"
out = []
for f in sorted(glob.glob(D + "*.mat")):
    d = read_mat(f)
    for i in range(len(d["data"])):
        md = d["metadata"][i]
        t = np.asarray(md["RawData"]["Triggers"], dtype=np.int64)
        names = md["RawData"]["TriggerNames"]
        # keep events on a ~1 s grid: greedy chain from the first event with intervals ~FS
        keep = [t[0]]
        for x in t[1:]:
            if abs((x - keep[-1]) - FS * max(1, round((x - keep[-1]) / FS))) < 0.02 * FS and x - keep[-1] > 0.5 * FS:
                keep.append(x)
        keep = np.array(keep)
        k = np.round((keep - keep[0]) / FS).astype(int)
        A = np.c_[k, np.ones_like(k)].astype(float)
        coef, *_ = np.linalg.lstsq(A, keep.astype(float), rcond=None)
        res = keep - A @ coef
        di = np.diff(keep) - FS * np.diff(k)
        row = dict(sub=d["subjID"][-5:], i=i, cond=d["conditionID"][i], n_events=len(t), n_grid=len(keep),
                   k_last=int(k[-1]), missing=int(k[-1] + 1 - len(keep)), first=int(keep[0]), total=int(md["FileHeader"]["TotalFrames"]),
                   drift_ppm=(coef[0] / FS - 1) * 1e6, jitter_ms=float(res.std() / FS * 1e3), maxres_ms=float(np.abs(res).max() / FS * 1e3),
                   big_steps=[(int(k[j + 1]), int(di[j])) for j in np.flatnonzero(np.abs(di) > 2)],
                   extra=[int(x - keep[0]) for x in t if x not in set(keep.tolist())][:8],
                   names=sorted(set(map(str, names)))[:5] if isinstance(names, list) else str(names)[:50])
        out.append(row)
        print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in row.items()}, flush=True)
json.dump(out, open(f"{paths.R}/rotaru2024/triggers.json", "w"), indent=1)
dr = np.array([r["drift_ppm"] for r in out]); print("drift ppm median", np.median(dr), "range", dr.min(), dr.max())
