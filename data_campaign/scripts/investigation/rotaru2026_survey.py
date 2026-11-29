"""rotaru2026: per-BDF trigger bursts, durations, and the authors' .mat metadata (one row per file)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob
import json
import os

import mne
import numpy as np
import scipy.io as sio

X, OUT = sys.argv[1], sys.argv[2]
rows = []
for bdf in sorted(glob.glob(os.path.join(X, "eeg", "sub-*", "*.bdf"))):
    raw = mne.io.read_raw_bdf(bdf, preload=False, verbose="ERROR")
    try:
        st = raw.get_data(picks=["Status"])[0].astype(np.int64)
    except ValueError as err:
        rows.append(dict(file=os.path.basename(bdf), n_times=int(raw.n_times), error=str(err)))
        print(bdf, err, flush=True)
        continue
    b = st & 1
    d = np.flatnonzero(np.diff(b) != 0) + 1
    g = np.diff(d)
    starts = np.r_[d[0], d[1:][g > 200]] if d.size else np.array([], int)
    sp = np.diff(starts)
    row = dict(file=os.path.basename(bdf), n_times=int(raw.n_times), sfreq=raw.info["sfreq"],
               meas_date=str(raw.info["meas_date"]), n_ch=len(raw.ch_names),
               other_bits=sorted(set(np.unique(st & 0xFFFE).tolist()))[:8],
               n_bursts=int(starts.size), first=int(starts[0]) if starts.size else None,
               last=int(starts[-1]) if starts.size else None,
               spacing=dict(zip(*[a.tolist() for a in np.unique(sp, return_counts=True)])) if sp.size else {})
    if starts.size > 1:
        row["ppm"] = ((starts[-1] - starts[0]) / ((starts.size - 1) * 1024) - 1) * 1e6
        row["tail_s"] = (raw.n_times - starts[-1]) / 1024
    mat = bdf[:-4] + "_preprocessed.mat"
    if os.path.exists(mat):
        m = sio.loadmat(mat, squeeze_me=True, struct_as_record=False)
        p = m["params_randomization"]
        row.update({f"p_{k}": (getattr(p, k).tolist() if isinstance(getattr(p, k), np.ndarray) else getattr(p, k))
                    for k in p._fieldnames})
        e = m["eeg_raw"].data
        row["mat_segments"] = int(e.shape[0])
        row["attention_labels"] = np.asarray(m["attention_labels"]).astype(int).tolist()
        if starts.size:
            x = raw.get_data(picks=[0], start=int(starts[0]) - 20, stop=int(starts[0]) + 5120 + 20)[0] * 1e6
            cs = [np.corrcoef(x[o:o + 5120], e[0, :, 0])[0, 1] for o in range(41)]
            row["mat_offset_vs_first_burst"] = int(np.argmax(cs)) - 20
            row["mat_corr"] = float(max(cs))
    rows.append(row)
    print(row["file"], row["n_bursts"], row.get("ppm"), row.get("mat_offset_vs_first_burst"), flush=True)
json.dump(rows, open(OUT, "w"), indent=1, default=str)
