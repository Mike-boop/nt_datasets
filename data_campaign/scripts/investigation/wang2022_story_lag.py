"""Full-run GFP^2(lag) of the envelope cross-covariance per run at drift D ppm (onset Beg + 39.5 ms), saved per run,
to compare per-story response lags with the per-story trigger-duration residuals (is the Beg trigger story-dependent?).
The cross-covariance (10 ms lags, band-limited to 20 Hz) is interpolated to 1 ms lags (FFT resampling) before GFP^2.

Usage: story_lag.py ROOT CACHE OUT_NPZ D_PPM SUB [SUB ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, hilbert, resample, resample_poly, sosfiltfilt

root, cache, out, d_ppm, subs = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5:]
FS, DELAY = 100, 0.0395
LAGS = np.arange(-50, 100)  # 10 ms steps, -500..990 ms
LAGS_MS = np.arange(LAGS[0] * 10, LAGS[-1] * 10 + 10)
SOS = butter(4, [1, 20], 'bp', fs=FS, output='sos')
_env = {}


def envelope(story):
    if story not in _env:
        sr, a = wavfile.read(f'{root}/stimuli/audio/story_{story}.wav')
        e = np.abs(hilbert(a.astype(np.float32), N=1 << int(np.ceil(np.log2(len(a))))))[:len(a)]
        _env[story] = sosfiltfilt(SOS, resample_poly(e, 1, sr // FS))
    return _env[story]


res = {}
for sub in subs:
    for run in range(1, 61):
        f = f'{cache}/sub-{sub}_run-{run:02d}.npz'
        if not os.path.exists(f) or (sub == '06' and run >= 58):
            continue
        z = np.load(f)
        ev, fs0 = z['ev'], int(z['first_samp']) * 10
        t0 = (ev[ev[:, 2] == 1, 0][0] - fs0) / 1000 + DELAY
        x = z['x'].astype(np.float64)
        x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        es = envelope(run)
        # envelope on the MEG grid: MEG time t -> story time (t - t0) / (1 + d)
        i0 = int(np.ceil(t0 * FS))
        n = min(int(len(es) * (1 + d_ppm * 1e-6)) - 1, x.shape[1] - i0 - LAGS[-1] - 1)
        tau = ((i0 + np.arange(n)) / FS - t0) / (1 + d_ppm * 1e-6) * FS
        e = np.interp(tau, np.arange(len(es)), es)
        seg = x[:, i0 + LAGS[0]:i0 + n + LAGS[-1] + 1]
        nfft = 1 << int(np.ceil(np.log2(seg.shape[1] + n)))
        c = np.fft.irfft(np.fft.rfft(seg, nfft) * np.conj(np.fft.rfft(e, nfft)), nfft)[:, :len(LAGS)]
        c /= n * e.std()
        c1 = resample(c, len(LAGS) * 10, axis=1)
        res[f'{sub}_{run}'] = (c1 ** 2).mean(0)
        print(sub, run, flush=True)
np.savez(out, lags_ms=LAGS_MS, **res)
