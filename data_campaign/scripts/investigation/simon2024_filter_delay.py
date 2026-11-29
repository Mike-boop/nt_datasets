"""Group delay of the authors' causal 10th-order Butterworth band-pass (MATLAB designfilt bandpassiir, order 10 =
butter(5, band)), as designed for 128 Hz and as effectively applied to 512 Hz EEG (band x4), and the envelope filter
(0.5-8 Hz, 48 kHz; same analog response as the 128 Hz design).

Moved 2026-11-29 from tmp/review/scripts/newds/simon2024/filter_delay.py (paths via paths.py).
"""
import numpy as np
from scipy.signal import butter, sosfreqz, sosfilt
for label, band, fs in [("0.5-8 Hz @128 (envelope, nominal EEG)", [0.5, 8], 128), ("2-32 Hz @512 (EEG as run)", [2, 32], 512)]:
    sos = butter(5, band, "bandpass", fs=fs, output="sos")
    f = np.array([1, 2, 3, 4, 6, 8])
    w, h = sosfreqz(sos, worN=2 ** 16, fs=fs)
    ph = np.unwrap(np.angle(h)); gd = -np.gradient(ph, 2 * np.pi * w)
    imp = sosfilt(sos, np.r_[1, np.zeros(fs * 10)])
    print(label, "group delay ms at", dict(zip(f.tolist(), [round(1000 * np.interp(x, w, gd)) for x in f])),
          "impulse-response peak ms", round(1000 * np.argmax(np.abs(imp)) / fs), "centroid of |h|^2 ms",
          round(1000 * np.sum(np.arange(len(imp)) * imp ** 2) / np.sum(imp ** 2) / fs))
