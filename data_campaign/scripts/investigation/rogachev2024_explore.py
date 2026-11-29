"""Tabulate rogachev2024 CND files: EEG fs, channels, trial lengths, amplitude; stim names, fs, lengths."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob
import json
import os
import warnings

import numpy as np
from pymatreader import read_mat
import soundfile as sf

warnings.filterwarnings("ignore")
D = str(paths.R / "rogachev2024/download")
OUT = str(paths.R / "rogachev2024/explore")
os.makedirs(OUT, exist_ok=True)
wavs = {os.path.basename(f)[:2]: sf.info(f) for f in glob.glob(f"{D}/stimuli/*.wav")}
for k, i in sorted(wavs.items()):
    print(k, i.samplerate, i.channels, i.subtype, f"{i.duration:.3f} s")
rows = []
labels0 = None
for f in sorted(glob.glob(f"{D}/dataCND/dataParticipant_*.mat")):
    sub = os.path.basename(f)[16:-4]
    e = read_mat(f)["eeg"]
    s = read_mat(f"{D}/dataCND/dataStim_{sub}.mat")["stim"]
    labels = e["chanlocs"]["labels"]
    if labels0 is None:
        labels0 = labels
        print("labels", labels)
        print("stim keys", list(s.keys()), "names", s.get("names"), "fs", s.get("fs"))
        for k in s:
            print(" ", k, type(s[k]).__name__, s[k] if k != "data" else [[type(c).__name__ + str(np.shape(c)) for c in r] for r in s[k]])
    data = e["data"]
    sd = [float(np.median(np.std(x, axis=0))) for x in data]
    stimdata = s["data"]
    row = dict(sub=sub, fs=e["fs"], nch=data[0].shape[1], same_labels=labels == labels0,
               order=np.atleast_1d(e["origTrialPosition"]).tolist(),
               eeg_len=[x.shape[0] for x in data], sd=sd,
               stim_fs=s["fs"], stim_idx=np.atleast_1d(s["stimIdxs"]).tolist(),
               stim_shape=[[np.shape(c) for c in r] for r in stimdata])
    rows.append(row)
    print(row)
json.dump(rows, open(f"{OUT}/explore.json", "w"), default=str, indent=1)
