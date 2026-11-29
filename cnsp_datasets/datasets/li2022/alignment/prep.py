"""li2022 analysis cache: per subject and trial (marker name = wav number), the 64 EEG channels from S - PAD to
S + wav duration + PAD (clipped to the recording), resampled 1000 -> 128 Hz (resample_poly 16/125), in volts.
Marker Position is 1-based. Writes <out>/S<k>.npz with eeg_<wav> (64, n) float32 and pre_<wav> (samples at 128 Hz
before the S marker actually included). Resumable per subject.
usage: prep.py <extracted_dir> <out_dir> [subjects]"""
import glob
import os
import sys

import numpy as np
import scipy.io as sio
import soundfile as sf
from scipy.signal import resample_poly

EX, OUT = sys.argv[1:3]
SUBJ = sys.argv[3].split(",") if len(sys.argv) > 3 else [f"S{k}" for k in range(1, 18)]
PAD = 10000
CH = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz',
      'Pz', 'Oz', 'FC1', 'FC2', 'CP1', 'CP2', 'FC5', 'FC6', 'CP5', 'CP6', 'TP9', 'TP10', 'POz', 'F1', 'F2', 'C1', 'C2',
      'P1', 'P2', 'AF3', 'AF4', 'FC3', 'FC4', 'CP3', 'CP4', 'PO3', 'PO4', 'F5', 'F6', 'C5', 'C6', 'P5', 'P6', 'AF7',
      'AF8', 'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'FT9', 'FT10', 'Fpz', 'CPz', 'FCz']
DUR = {k: sf.info(f"{EX}/hrtf/Trail{k}.wav").frames / 44100 for k in range(1, 33)}
os.makedirs(OUT, exist_ok=True)
for s in SUBJ:
    path = f"{OUT}/{s}.npz"
    if os.path.exists(path):
        continue
    res = {}
    for f in sorted(glob.glob(f"{EX}/{s}/**/{s}*.mat", recursive=True)):
        m = sio.loadmat(f, variable_names=CH + ["Markers"])
        x = np.array([m[c].ravel() for c in CH], dtype=np.float64) * 1e-6
        for e in m["Markers"][0]:
            d = str(np.ravel(e["Description"])[0]) if np.size(e["Description"]) else ""
            if not (d.startswith("trail") and d.endswith("S")):
                continue
            k = int(d[5:-1])
            st = int(np.ravel(e["Position"])[0]) - 1
            a, b = max(0, st - PAD), min(x.shape[1], st + round(DUR[k] * 1000) + PAD)
            a -= (st - a) % 125  # keep the S marker on the 128 Hz grid (125 ms = 16 samples)
            a = max(a, st % 125)
            seg = resample_poly(x[:, a:b], 16, 125, axis=1).astype(np.float32)
            res[f"eeg_{k}"] = seg
            res[f"pre_{k}"] = (st - a) * 16 // 125
            res[f"full_{k}"] = st + round(DUR[k] * 1000) <= x.shape[1]
        del m, x
    np.savez(path, **res)
    print(s, len([k for k in res if k.startswith("eeg_")]), "trials", flush=True)
