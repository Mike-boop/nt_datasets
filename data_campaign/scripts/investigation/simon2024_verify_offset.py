"""Find where Processed EEG (128 Hz, 60 s) sits in the Preprocessed trial (512 Hz, 70 s): lag of max correlation
after band-passing both identically (zero-phase 1-8 Hz) and decimating Preprocessed to 128 Hz.

Moved 2026-11-29 from tmp/review/scripts/newds/simon2024/verify_offset.py (paths via paths.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402
import numpy as np
from pymatreader import read_mat
from scipy.signal import butter, sosfiltfilt, resample_poly
D = paths.R / "simon2024" / "download" / "extracted"
sub = int(sys.argv[1])
pre = read_mat(f"{D}/Preprocessed/S{sub}_preprocessed.mat")["Data"]["data"]
sos = butter(4, [2, 8], "bandpass", fs=128, output="sos")
for cat in ["Music_Cello", "Speech_Danish"]:
    x = read_mat(f"{D}/Processed/Data_{cat}.mat")[f"Data_{cat}"]
    for p, n, e in zip(x["Participant"], x["Audio_Name"], x["EEG_processed"]):
        if p != sub:
            continue
        i = pre["TargetType"].index(n)
        a = sosfiltfilt(sos, resample_poly(pre["EEG"][i].astype(float), 1, 4, axis=1), axis=1)
        b = sosfiltfilt(sos, e, axis=1)
        best = max(range(0, a.shape[1] - b.shape[1] + 1), key=lambda L: np.mean(
            [np.corrcoef(a[c, L:L + b.shape[1]], b[c])[0, 1] for c in range(0, 64, 8)]))
        r = np.mean([np.corrcoef(a[c, best:best + b.shape[1]], b[c])[0, 1] for c in range(64)])
        amp = np.std(b) / np.std(a[:, best:best + b.shape[1]])
        print(f"S{sub} {n}: Processed starts at Preprocessed {best / 128:.4f} s (sample {best} @128), mean r {r:.3f}, "
              f"SD ratio proc/pre {amp:.2f}")
