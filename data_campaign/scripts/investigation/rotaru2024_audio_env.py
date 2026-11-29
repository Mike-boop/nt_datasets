"""Envelopes of candidate audio in the authors' style (README): resample to 8192 Hz, gammatone filterbank
(15 bands, 150-4000 Hz, ERB spaced), |.|^0.6 per band, zero-phase 1-40 Hz band-pass (Chebyshev II, as the EEG),
sum, resample to 128 Hz. Sources: rotaru2026 wavs (silence-trimmed) and SparrKULee podcast_*.npz.
Writes audio_env/<source>__<name>.npy (resumable)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, os
from multiprocessing import get_context
import numpy as np

R = f"{paths.R}/rotaru2024/"
OUT = R + "audio_env/"
FS0, FS = 8192, 128


def envelope(x, fs):
    from scipy.signal import resample_poly, gammatone, sosfiltfilt, cheby2, lfilter
    from math import gcd
    g = gcd(FS0, fs); x = resample_poly(x.astype(np.float64), FS0 // g, fs // g)
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    cfs = inv(np.linspace(erb(150), erb(4000), 15))
    sos = cheby2(8, 80, [1, 40], "bandpass", fs=FS0, output="sos")
    tot = 0
    for cf in cfs:
        b, a = gammatone(cf, "iir", fs=FS0)
        y = np.abs(lfilter(b, a, x)) ** 0.6
        tot = tot + sosfiltfilt(sos, y)
    return resample_poly(tot, FS, FS0).astype(np.float32)


def job(args):
    src, path = args
    name = os.path.basename(path).rsplit(".", 1)[0]
    out = f"{OUT}{src}__{name}.npy"
    if os.path.exists(out):
        return out
    if path.endswith(".wav"):
        import soundfile as sf
        x, fs = sf.read(path, dtype="float64")
    else:
        d = np.load(path); x, fs = d["audio"].ravel(), int(d["fs"])
    np.save(out, envelope(x, fs))
    print(out, flush=True)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [("r2026", p) for p in sorted(glob.glob(R + "rotaru2026_stimuli/extracted/stimuli/*.wav"))]
    jobs += [("sparr", p) for p in sorted(glob.glob(f"{paths.R.parents[1]}/accou2023/downloaded/stimuli/eeg/podcast_*.npz"))
             if os.path.basename(p)[:-4].replace("podcast_", "").isdigit()]
    with get_context("spawn").Pool(4) as pool:
        for _ in pool.imap_unordered(job, jobs):
            pass
    print("done", len(jobs))
