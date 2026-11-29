"""Per trial: chain of 1-s buffer pulses from the first trigger; every interval that deviates from 8192 samples by
more than 1 (stall or early pulse), with its audio second and size; events off the chain (extra codes); the cut
sample implied by "first trigger" and the trial end (first + 600 s). Writes stalls.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json
import numpy as np
from pymatreader import read_mat

FS = 8192
R = f"{paths.R}/rotaru2024/"
rows = []
for f in sorted(glob.glob(R + "download/*.mat")):
    d = read_mat(f); s = d["subjID"][-5:]
    for i in range(len(d["data"])):
        md = d["metadata"][i]
        t = np.asarray(md["RawData"]["Triggers"], np.int64); names = np.asarray(md["RawData"]["TriggerNames"]).ravel()
        chain = [0]
        for j in range(1, len(t)):  # next pulse 0.5-1.5 s after the last chain pulse
            if 0.5 * FS < t[j] - t[chain[-1]] < 1.5 * FS:
                chain.append(j)
        c = t[chain]; iv = np.diff(c)
        dev = [(k + 1, int(v - FS)) for k, v in enumerate(iv) if abs(v - FS) > 1]
        extra = [(int(t[j] - t[0]), str(names[j])) for j in range(len(t)) if j not in set(chain)]
        slope = np.polyfit(np.arange(len(iv)), np.cumsum(iv), 1)[0] if len(iv) > 2 else np.nan
        rows.append(dict(sub=s, i=i, cond=d["conditionID"][i], n=len(t), chain=len(c), dev=dev, extra=extra[:10],
                         n_extra=len(extra), chain_span_s=float((c[-1] - c[0]) / FS),
                         rec_after_first_s=float((md["FileHeader"]["TotalFrames"] - c[0]) / FS)))
        print(s, i, f"{d['conditionID'][i]:19s} n {len(t)} chain {len(c)} span {rows[-1]['chain_span_s']:.1f} dev {dev} "
              f"extra {len(extra)} {extra[:4]}", flush=True)
json.dump(rows, open(R + "stalls.json", "w"), indent=1)
