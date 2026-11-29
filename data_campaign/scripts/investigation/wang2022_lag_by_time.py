"""Response latency along the story, with and without drift correction (per subject, pooled over runs).

For each run (cache, 100 Hz, 1-20 Hz MEG; first_samp stored at 100 Hz), story time tau -> MEG time
Beg + 39.5 ms + tau * (1 + d). Cross-covariance of the envelope with every z-scored channel in story-time
blocks of 100 s; GFP^2(lag) averaged over runs per block. Peak lag (parabolic) per block for d = 0 and
d = D_FIT. Writes a CSV and a figure.

Usage: lag_by_time.py ROOT CACHE OUT_PREFIX D_FIT_PPM SUB [SUB ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

root, cache, prefix, d_fit, subs = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5:]
FS, DELAY = 100, 0.0395
LAGS = np.arange(-30, 81)
BLOCKS = [(0, 100), (100, 200), (200, 300), (300, 410)]
SOS = butter(4, [1, 20], 'bp', fs=FS, output='sos')


def envelope(story):
    sr, a = wavfile.read(f'{root}/stimuli/audio/story_{story}.wav')
    e = np.abs(hilbert(a.astype(np.float32), N=1 << int(np.ceil(np.log2(len(a))))))[:len(a)]
    return sosfiltfilt(SOS, resample_poly(e, 1, sr // FS))


envs = {}
rows = []
fig, axes = plt.subplots(len(subs), 2, figsize=(9, 2.2 * len(subs)), squeeze=False, sharex=True)
for si, sub in enumerate(subs):
    acc = {d: np.zeros((len(BLOCKS), len(LAGS))) for d in (0.0, d_fit)}
    cnt = np.zeros(len(BLOCKS))
    for run in range(1, 61):
        if sub == '06' and run >= 58:
            continue  # duplicates of sub-05 (notes section 2)
        f = f'{cache}/sub-{sub}_run-{run:02d}.npz'
        if not os.path.exists(f):
            continue
        z = np.load(f)
        ev, fs0 = z['ev'], int(z['first_samp']) * 10
        t0 = (ev[ev[:, 2] == 1, 0][0] - fs0) / 1000 + DELAY  # s from first stored sample
        x = z['x'].astype(np.float64)
        x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        if run not in envs:
            envs[run] = envelope(run)
        e = envs[run]
        tx = np.arange(x.shape[1]) / FS
        for d in acc:
            for bi, (a, b) in enumerate(BLOCKS):
                ia, ib = a * FS, min(b * FS, len(e))
                if ib - ia < 50 * FS:
                    continue
                w = e[ia:ib]
                tau = np.arange(ia, ib) / FS
                c = np.empty((x.shape[0], len(LAGS)))
                for li, lag in enumerate(LAGS):
                    tm = t0 + tau * (1 + d * 1e-6) + lag / FS
                    k = np.clip(np.round(tm * FS).astype(int), 0, x.shape[1] - 1)
                    c[:, li] = x[:, k] @ w / len(w) / w.std()
                acc[d][bi] += (c ** 2).mean(0)
                if d == 0.0:
                    cnt[bi] += 1
        print(sub, run, flush=True)
    for di, d in enumerate(acc):
        ax = axes[si, di]
        for bi, (a, b) in enumerate(BLOCKS):
            g = acc[d][bi] / max(cnt[bi], 1)
            sel = (LAGS >= 0) & (LAGS <= 40)
            k = np.flatnonzero(sel)[np.argmax(g[sel])]
            den = g[k - 1] - 2 * g[k] + g[k + 1]
            pk = (LAGS[k] + 0.5 * (g[k - 1] - g[k + 1]) / den) * 10 if den else LAGS[k] * 10
            rows.append(dict(sub=sub, d_ppm=d, block=f'{a}-{b}', n_runs=cnt[bi], peak_lag_ms=pk,
                             peak=g[k], floor=g[LAGS < -10].mean()))
            ax.plot(LAGS * 10, g, label=f'{a}-{b} s: {pk:.0f} ms')
        ax.set_title(f'sub-{sub}, drift {d:.0f} ppm', fontsize=8)
        ax.legend(fontsize=6)
axes[-1, 0].set_xlabel('lag (ms)')
axes[-1, 1].set_xlabel('lag (ms)')
fig.tight_layout()
fig.savefig(prefix + '.png', dpi=110)
pd.DataFrame(rows).to_csv(prefix + '.csv', index=False)
print(pd.DataFrame(rows).pivot_table(index='sub', columns=['d_ppm', 'block'], values='peak_lag_ms').round(0).to_string())
