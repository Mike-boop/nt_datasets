"""Burst intervals off the 1-s grid by >= 2 samples (quantisation alone gives at most 1), per trial with a .mat."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, os
import numpy as np
from cnsp_datasets.datasets.rotaru2026.adaptor import FS, _bursts
for b in sorted(glob.glob(f"{paths.R}/rotaru2026/extracted/eeg/sub-*/*_eeg.bdf")):
    if not os.path.exists(b[:-4] + "_preprocessed.mat"):
        continue
    st = _bursts(b); k = np.round((st - st[0]) / FS).astype(int)
    d = np.diff(st) - FS * np.diff(k)
    big = np.flatnonzero(np.abs(d) >= 2)
    print(os.path.basename(b), "off>=2:", [(int(k[i + 1]), int(d[i])) for i in big], flush=True)
