"""Scan clock drift with the MEG response: warp the envelope by d ppm, full-run cross-covariance with every
MEG channel, score = peak of GFP^2 at lags 0-400 ms minus its mean at lags -300..-100 ms (noise floor).

Story time tau maps to MEG time Beg + 39.5 ms + tau * (1 + d). Cache from cache_runs.py (100 Hz, 1-20 Hz).
Also scores the run against other stories (mapping check, at d = MAP_D).

Usage: drift_scan.py ROOT CACHE OUT_CSV SUB [SUB ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
import sys
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

root, cache, out_csv, subs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
FS, DELAY = 100, 0.0395
LAGS = np.arange(-30, 81)
D_PPM = np.arange(-400, 1401, 100)
MAP_D = 500
ALT = {7: [17], 17: [7], 8: [59], 59: [8], 3: [43], 43: [3], 4: [14], 14: [4], 2: [51], 51: [2]}
SOS = butter(4, [1, 20], 'bp', fs=FS, output='sos')
_env = {}


def envelope(story):
    if story not in _env:
        sr, a = wavfile.read(f'{root}/stimuli/audio/story_{story}.wav')
        e = np.abs(hilbert(a.astype(np.float32), N=1 << int(np.ceil(np.log2(len(a))))))[:len(a)]
        _env[story] = sosfiltfilt(SOS, resample_poly(e, 1, sr // FS))
    return _env[story]


def score(x, e_story, d_ppm):
    """GFP^2 score and peak lag (ms) of the envelope warped by d_ppm against x (x[:, 0] = story onset)."""
    n_meg = int(len(e_story) * (1 + d_ppm * 1e-6))
    n_meg = min(n_meg, x.shape[1] - LAGS[-1] - 1)
    tau = np.arange(n_meg) / (1 + d_ppm * 1e-6)
    e = np.interp(tau, np.arange(len(e_story)), e_story)
    seg = x[:, :n_meg + LAGS[-1] + 1]
    pad = -LAGS[0]
    seg = np.concatenate([np.zeros((x.shape[0], pad)), seg], 1)
    nfft = 1 << int(np.ceil(np.log2(seg.shape[1] + n_meg)))
    c = np.fft.irfft(np.fft.rfft(seg, nfft) * np.conj(np.fft.rfft(e, nfft)), nfft)[:, :len(LAGS)]
    c /= n_meg * e.std()
    g2 = (c ** 2).mean(0)
    pos = (LAGS >= 0) & (LAGS <= 40)
    k = np.argmax(np.where(pos, g2, -np.inf))
    return g2[k] - g2[(LAGS >= -30) & (LAGS <= -10)].mean(), LAGS[k] * 10


rows = []
for sub in subs:
    for run in range(1, 61):
        f = f'{cache}/sub-{sub}_run-{run:02d}.npz'
        if not os.path.exists(f):
            continue
        z = np.load(f)
        ev, fs0 = z['ev'], int(z['first_samp']) * 10  # cache first_samp is at 100 Hz
        beg = (ev[ev[:, 2] == 1, 0][0] - fs0) / 1000 + DELAY
        i0 = int(round(beg * FS))
        x = z['x'][:, i0:].astype(np.float64)
        n = min(x.shape[1], int(len(envelope(run)) * 1.002) + LAGS[-1] + 1)
        x = x[:, :n]
        x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        for d in D_PPM:
            s, lag = score(x, envelope(run), d)
            rows.append(dict(sub=sub, run=run, story=run, d_ppm=d, score=s, peak_lag_ms=lag))
        others = ALT.get(run, []) + list(np.random.default_rng(run).choice([r for r in range(1, 61) if r != run], 3, replace=False))
        for o in others:
            s, lag = score(x, envelope(int(o)), MAP_D)
            rows.append(dict(sub=sub, run=run, story=int(o), d_ppm=MAP_D, score=s, peak_lag_ms=lag))
        print(sub, run, flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
