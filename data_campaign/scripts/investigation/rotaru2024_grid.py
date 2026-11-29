"""Robust 1-s grid per trial from the 8192 Hz trigger list: grid(k) = a + b k fitted to the events that sit on it
(k >= 1); offset of the first event from grid(0); drift; number of grid pulses. Writes grid.json / grid.log."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json
import numpy as np
from pymatreader import read_mat

FS = 8192
D = f"{paths.R}/rotaru2024/download/"


def grid(t):
    """Fit the 1-s grid by voting: for each event as anchor, count events within 3 samples of anchor + k*FS."""
    best = None
    for a in t[:40]:
        k = np.round((t - a) / FS)
        on = np.abs(t - a - k * FS * (1 - 6.2e-6)) < 4
        if best is None or on.sum() > best[1].sum():
            best = (a, on)
    a, on = best
    ev = t[on]; k = np.round((ev - a) / FS)
    k, ev = np.unique(k, return_index=True)[0], ev[np.unique(k, return_index=True)[1]]
    coef = np.polyfit(k, ev, 1)
    return coef, k, ev


rows = []
for f in sorted(glob.glob(D + "*.mat")):
    d = read_mat(f)
    for i in range(len(d["data"])):
        t = np.asarray(d["metadata"][i]["RawData"]["Triggers"], dtype=float)
        (b, a), k, ev = grid(t)
        k0 = int(k.min())  # grid index of the first on-grid event relative to the anchor
        g0 = a + b * k0
        first = t[0]
        res = ev - (a + b * k)
        row = dict(sub=d["subjID"][-5:], i=i, cond=d["conditionID"][i], n_events=len(t), n_grid=len(ev),
                   span_s=float((k.max() - k0)), first_off_samples=float(first - g0), first_off_ms=float((first - g0) / FS * 1e3),
                   first_on_grid=bool(abs(first - g0) < 4), drift_ppm=float((b / FS - 1) * 1e6),
                   jitter_ms=float(res.std() / FS * 1e3), n_before_grid=int((t < g0 - 4).sum()),
                   end_s=float((d["metadata"][i]["FileHeader"]["TotalFrames"] - g0) / FS))
        rows.append(row)
        print(row["sub"], i, f"{row['cond']:20s} ev {len(t):3d} grid {len(ev):3d} span {row['span_s']:.0f} "
              f"first_off {row['first_off_samples']:7.1f} smp ({row['first_off_ms']:6.1f} ms) drift {row['drift_ppm']:.2f} "
              f"jit {row['jitter_ms']:.3f} ms  rec_after_grid0 {row['end_s']:.1f} s", flush=True)
json.dump(rows, open(f"{paths.R}/rotaru2024/grid.json", "w"), indent=1)
off = np.array([r["first_off_ms"] for r in rows])
print("first event off-grid in", int((np.abs(off) > 0.5).sum()), "of", len(rows), "trials; values (ms):", np.round(np.sort(off[np.abs(off) > 0.5]), 1))
