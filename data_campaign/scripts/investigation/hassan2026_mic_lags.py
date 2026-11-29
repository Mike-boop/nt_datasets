"""Lag of each loudspeaker stream in the Tobii scene-video microphone (hassan2026), per trial.

Envelope xcorr (1 kHz) for a coarse lag, then GCC-PHAT on the 16 kHz waveforms within +-20 ms of it.
Lag = time of the stream's sample 0 in the video audio timeline (s).
"""
import os
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft, signal

FS = 16000
R = Path(os.environ.get("CNSP_REVIEW", "/data_storage/gu08wuvu/datasets/tmp/review")) / "hassan2026"
DL = R / "download/maestro-eeg-dataset"


def decode(path, fs=FS):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(fs), "-f", "f32le",
                          "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).astype(float)


def env(x, fs=FS, out=1000):
    e = np.abs(signal.hilbert(x, fft.next_fast_len(len(x)))[:len(x)])
    e = signal.resample_poly(e, out, fs)
    return e - e.mean()


def coarse_lag(mic_e, s_e, fs=1000):
    c = signal.correlate(mic_e, s_e, mode="full", method="fft")
    lags = np.arange(-len(s_e) + 1, len(mic_e))
    k = np.argmax(c)
    return lags[k] / fs, c[k] / (np.linalg.norm(mic_e) * np.linalg.norm(s_e))


def fine_lag(mic, s, lag0, win=0.02):
    n = len(mic) + len(s)
    nf = fft.next_fast_len(n)
    X = np.fft.rfft(mic, nf) * np.conj(np.fft.rfft(s, nf))
    c = np.fft.irfft(X / (np.abs(X) + 1e-12), nf)
    lags = np.arange(nf)
    lags[lags > nf // 2] -= nf
    m = np.abs(lags / FS - lag0) <= win
    k = np.flatnonzero(m)[np.argmax(c[m])]
    return lags[k] / FS, c[k] / np.median(np.abs(c[m]))


def main(subject, trials):
    manifest = json.loads((DL / "metadata/audio_manifest.json").read_text())
    rows = []
    for t in trials:
        mic = decode(R / f"video_subset/media/video/subject={subject}/{t}.mp4")
        mic_e = env(mic)
        for spk, fn in manifest[t].items():
            s = decode(DL / f"media/audio/{t}/{fn}")
            lag0, r = coarse_lag(mic_e, env(s))
            lag, pk = fine_lag(mic, s, lag0)
            rows.append(dict(subject=subject, trial=t, speaker=int(spk), device=int(fn.split("_dev")[1][0]),
                             coarse=lag0, r_env=r, fine=lag, phat_peak=pk))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.concat([main(a.split(":")[0], a.split(":")[1].split(",")) for a in sys.argv[2:]])
    df.to_csv(sys.argv[1], index=False)
