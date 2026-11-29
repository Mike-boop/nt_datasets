"""Reproduce the Processed EEG from the Preprocessed EEG with the authors' script (causal Butterworth order 10,
designed for 128 Hz, applied at 512 Hz; decimate by 4 (MATLAB: Chebyshev I order 8, zero-phase); samples 641..7680).

Moved 2026-11-29 from tmp/review/scripts/newds/simon2024/reproduce_processed.py (paths via paths.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402
import numpy as np
from pymatreader import read_mat
from scipy.signal import butter, sosfilt, decimate
D = paths.R / "simon2024" / "download" / "extracted"
pre = read_mat(f"{D}/Preprocessed/S1_preprocessed.mat")["Data"]["data"]
x = read_mat(f"{D}/Processed/Data_Music_Cello.mat")["Data_Music_Cello"]
for band, fs in [([0.5, 8], 128), ([0.5, 8], 512)]:
    sos = butter(5, band, "bandpass", fs=fs, output="sos")
    rs = []
    for p, n, e in zip(x["Participant"], x["Audio_Name"], x["EEG_processed"]):
        if p != 1:
            continue
        y = decimate(sosfilt(sos, pre["EEG"][pre["TargetType"].index(n)].astype(float), axis=1), 4, ftype="iir", axis=1)
        y = y[:, 640:640 + 7680]
        rs.append(np.mean([np.corrcoef(y[c], e[c])[0, 1] for c in range(64)]))
        amp = np.std(e) / np.std(y)
    print(f"design {band} at fs {fs} applied to 512 Hz data: r with Processed {np.round(rs, 4)}, SD ratio {amp:.3f}")
