"""Which rotaru2026 wavs are SparrKULee (accou2023) podcasts? 4-s envelope probes (100 Hz) cross-correlated."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, fftconvolve

def env100(x, fs):
    e = resample_poly(np.abs(x.astype(np.float64)), 100, fs)
    return (e - e.mean()) / (e.std() + 1e-12)

A = f"{paths.R.parents[1]}/accou2023/standardised-flat/audio/"
S = f"{paths.R}/rotaru2026/extracted/stimuli/"
ref = {}
for f in sorted(glob.glob(A + "podcast_*_-_audio.npz")):
    d = np.load(f); ref[os.path.basename(f).split("_-_")[0]] = env100(d["data"][0], int(d["fs"]))
for w in sorted(glob.glob(S + "*.wav")):
    fs, x = wavfile.read(w); e = env100(x, fs)
    hits = {}
    for t0 in (30, 150, 300, 450):  # s into the trimmed wav
        p = e[t0 * 100:(t0 + 4) * 100]; p = (p - p.mean()) / p.std(); n = len(p)
        for name, r in ref.items():
            num = fftconvolve(r, p[::-1], mode="valid")
            c2 = np.convolve(r ** 2, np.ones(n), mode="valid"); c1 = np.convolve(r, np.ones(n), mode="valid")
            sd = np.sqrt(np.maximum(c2 / n - (c1 / n) ** 2, 1e-12))
            cc = num / n / sd
            k = int(np.argmax(cc))
            if cc[k] > 0.8:
                hits.setdefault(name, []).append((t0, round(float(cc[k]), 2), round(k / 100)))
    print(os.path.basename(w)[:60], hits if hits else "-", flush=True)
