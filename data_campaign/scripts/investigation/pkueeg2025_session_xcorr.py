"""Envelope-EEG cross-correlation per session (raw download, markers from events.tsv): +-60 s lag scan of the
matched story and of the stories k = -2..2 positions away in presentation order (story/marker shift check).
usage: session_xcorr.py <sub> <day> [...]; prints a summary and saves scratch/xcorr_sub-XX_dayN.npz"""
import sys
import numpy as np
import pandas as pd
import mne
from scipy.signal import resample_poly, butter, sosfiltfilt
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import paths  # noqa: E402  (puts the repository on sys.path)
from cnsp_datasets.datasets.pkueeg2025.adaptor import _decode

R = str(paths.R / "pkueeg2025")
D = f"{R}/download"
FS, MAXLAG = 64, 60
env_cache = {}


def envelope(story):
    if story not in env_cache:
        x = np.abs(_decode(f"{D}/stimuli/audio/story-{story:02d}.mp3"))
        e = resample_poly(x, 1, 750)
        e = sosfiltfilt(butter(4, [1, 8], "bandpass", fs=FS, output="sos"), e)
        env_cache[story] = (e - e.mean()) / e.std()
    return env_cache[story]


def xcorr(e, y, maxlag):
    """c[ch, lag] = mean_t e(t) y(ch, t + lag); y starts maxlag samples before e."""
    n = len(e)
    L = int(maxlag * FS)
    out = np.empty((y.shape[0], 2 * L + 1))
    nf = 1 << int(np.ceil(np.log2(y.shape[1] + n)))
    E = np.fft.rfft(e, nf)
    Y = np.fft.rfft(y, nf, axis=1)
    c = np.fft.irfft(Y * np.conj(E), nf, axis=1)
    return c[:, :2 * L + 1] / n


sos = butter(4, [1, 8], "bandpass", fs=1000, output="sos")
for sub, day in zip(sys.argv[1::2], sys.argv[2::2]):
    base = f"{D}/sub-{int(sub):02d}/ses-day{day}/eeg/sub-{int(sub):02d}_ses-day{day}_task-audio"
    raw = mne.io.read_raw_brainvision(base + "_eeg.vhdr", preload=False, verbose="ERROR")
    ch = pd.read_csv(base + "_channels.tsv", sep="\t")
    eeg = [i for i, t in enumerate(ch.type) if t == "EEG"]
    ev = pd.read_csv(base + "_events.tsv", sep="\t")
    ev = ev[ev.trial_type == "speech"].sort_values("onset")
    stories = ev.story_id.astype(int).tolist()
    m = int(MAXLAG * 1000)
    sd = []
    C = {k: [] for k in range(-2, 3)}
    for i, (s0, story) in enumerate(zip(ev["sample"], stories)):
        n = len(envelope(story)) * 1000 // FS
        a, b = max(s0 + 23 - m, 0), min(s0 + 23 + n + m, raw.n_times)
        y = raw.get_data(picks=eeg, start=a, stop=b)
        y = y - y.mean(0)
        y = sosfiltfilt(sos, y, axis=1)
        sd.append(np.median(y.std(1)) * 1e6)
        y = resample_poly(y, 8, 125, axis=1)
        pad = (s0 + 23 - m - a) * FS // 1000  # negative if clipped at start
        if pad < 0:
            y = np.concatenate([np.zeros((y.shape[0], -pad)), y], 1)
        y = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)
        for k in C:
            if 0 <= i + k < len(stories):
                e = envelope(stories[i + k])[: len(envelope(story))]
                C[k].append(xcorr(e, y[:, : len(e) + 2 * MAXLAG * FS], MAXLAG))
    lags = np.arange(-MAXLAG * FS, MAXLAG * FS + 1) / FS
    res = {}
    for k, cs in C.items():
        g = np.sqrt((np.mean(cs, 0) ** 2).mean(0))  # GFP of trial-mean xcorr
        win = (lags > 0) & (lags < 0.4)
        base_ = np.median(g[(np.abs(lags) > 5)])
        res[k] = g
        print(f"sub-{int(sub):02d} day{day} k={k:+d}: GFP peak {g.max() / base_:.2f}x at {lags[g.argmax()]:+.3f} s;"
              f" 0-0.4 s max {g[win].max() / base_:.2f}x at {lags[win][g[win].argmax()]:+.3f} s")
    print(f"sub-{int(sub):02d} day{day}: 1-8 Hz SD per trial (uV) median {np.median(sd):.2f} range "
          f"{min(sd):.2f}-{max(sd):.2f}", flush=True)
    np.savez(f"{R}/scratch/xcorr_sub-{int(sub):02d}_day{day}.npz", lags=lags, sd=sd,
             **{f"k{k}": g for k, g in res.items()},
             per_trial=np.array([np.sqrt((c ** 2).mean(0)) for c in C[0]]))
