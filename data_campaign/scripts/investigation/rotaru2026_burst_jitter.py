"""Residual of each Status-bit-0 burst onset around the adaptor's per-run line (one trial per subject-session)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob
import numpy as np
from cnsp_datasets.datasets.rotaru2026.adaptor import FS, GLITCH, _bursts, _runs
E = f"{paths.R}/rotaru2026/extracted/eeg/"
seen = set()
for bdf in sorted(glob.glob(E + "sub-*/*_task-O*_eeg.bdf")) + sorted(glob.glob(E + "sub-*/*_task-CLA_eeg.bdf")):
    key = bdf.split("/")[-1][:13] + ("CAL" if "CAL" in bdf else "")
    if key in seen:
        continue
    seen.add(key)
    st = _bursts(bdf); k = np.round((st - st[0]) / FS).astype(int)
    dur = 300 if "CAL" in bdf else 480
    runs = _runs(st, dur)
    res = []
    for i, (k0, on, dr) in enumerate(runs):
        k1 = runs[i + 1][0] if i + 1 < len(runs) else 10 ** 9
        m = (k >= k0) & (k < k1)
        res.append(st[m] - (on + (k[m] - k0) * FS * (1 + dr)))
    r = np.concatenate(res)
    print(bdf.split("/")[-1], "bursts", len(st), "runs", len(runs), "resid sd %.3f ms max %.2f ms" %
          (r.std() / FS * 1e3, np.abs(r).max() / FS * 1e3), "drift ppm", [round(x[2] * 1e6, 2) for x in runs], flush=True)
