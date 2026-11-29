"""Envelope -> MEG response latency in 100 s story-time blocks on the standardised trials (adaptor output).

GFP^2 of the envelope-channel cross-covariance (1-20 Hz, 100 Hz), averaged over runs per block; parabolic peak
in 0-400 ms. Usage: latency_check.py DOWNLOAD OUT_CSV SUB [SUB ...]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from cnsp_datasets.datasets.wang2022.adaptor import Wang2022Adaptor

root, out, subs = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]
FS = 100
LAGS = np.arange(-30, 81)
BLOCKS = [(0, 100), (100, 200), (200, 300), (300, 410)]
SOS = butter(4, [1, 20], "bp", fs=FS, output="sos")


def envelope(wav):
    sr, a = wavfile.read(wav)
    e = np.abs(hilbert(a.astype(np.float32), N=1 << int(np.ceil(np.log2(len(a))))))[:len(a)]
    return sosfiltfilt(SOS, resample_poly(e, 1, sr // FS))


acc, cnt, rows = {}, {}, []
for rec in Wang2022Adaptor(root).parse():
    if rec.subject not in subs:
        continue
    raw = rec.neural_data
    x = sosfiltfilt(SOS, resample_poly(raw.get_data(picks="meg"), 1, 10, axis=1), axis=1)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    e = envelope(f"{root}/stimuli/audio/story_{rec.trial}.wav")
    n = min(len(e), x.shape[1])
    for bi, (a, b) in enumerate(BLOCKS):
        ia, ib = a * FS, min(b * FS, n)
        if ib - ia < 50 * FS:
            continue
        w = e[ia:ib]
        k = np.arange(ia, ib)
        c = np.stack([x[:, np.clip(k + lag, 0, x.shape[1] - 1)] @ w / len(w) / w.std() for lag in LAGS], 1)
        acc.setdefault((rec.subject, bi), np.zeros(len(LAGS)))
        acc[(rec.subject, bi)] += (c ** 2).mean(0)
        cnt[(rec.subject, bi)] = cnt.get((rec.subject, bi), 0) + 1
    print(rec.subject, rec.trial, flush=True)

for (sub, bi), g in sorted(acc.items()):
    g = g / cnt[(sub, bi)]
    sel = np.flatnonzero((LAGS >= 0) & (LAGS <= 40))
    k = sel[np.argmax(g[sel])]
    den = g[k - 1] - 2 * g[k] + g[k + 1]
    pk = (LAGS[k] + 0.5 * (g[k - 1] - g[k + 1]) / den) * 10
    rows.append(dict(sub=sub, block=f"{BLOCKS[bi][0]}-{BLOCKS[bi][1]}", n_runs=cnt[(sub, bi)], peak_lag_ms=pk,
                     peak_over_floor=g[k] / g[LAGS < -10].mean()))
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
print(df.round(2).to_string())
