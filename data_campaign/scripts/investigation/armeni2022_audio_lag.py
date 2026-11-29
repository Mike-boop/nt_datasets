"""Armeni 2022: audio channel UADC003 vs the shipped wav_onset events, per story part and session.

usage: armeni2022_audio_lag.py   (one json per session in tmp/review/armeni2022/audio_lag/)

Per wav_onset event (codes 10..70: stimuli/<ses>_<part>.wav; 100/150: noise_ceiling.wav): the wav and UADC003 are
taken to 1200 Hz; their 2-40 Hz Hilbert envelopes are cross-correlated within +-1 s of the event (lag_env_ms, >0:
sound after the event); then a Theil-Sen line through 10 s windows (70-250 Hz waveform, |lag| <= 30 ms around the
envelope lag) gives onset_ms and drift_ppm.
"""
import glob, json, os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402
import numpy as np
import pandas as pd
import mne
from scipy.io import wavfile
from scipy.signal import butter, correlate, hilbert, resample_poly, sosfiltfilt
from scipy.stats import theilslopes

D = f"{R}/armeni2022/download"
OUT = f"{R}/armeni2022/audio_lag"
os.makedirs(OUT, exist_ok=True)
FS = 1200
HF = butter(4, [70, 250], "bandpass", fs=FS, output="sos")
LF = butter(4, [2, 40], "bandpass", fs=FS, output="sos")


def peak(sig, ref, lo, hi):
    seg = sig[lo:hi + len(ref)]
    c = correlate(seg, ref, "valid", method="fft")
    k = int(np.argmax(np.abs(c)))
    d = 0.0
    if 0 < k < len(c) - 1:
        y0, y1, y2 = np.abs(c[k - 1:k + 2])
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    r = c[k] / np.sqrt(np.sum(ref ** 2) * np.sum(seg[k:k + len(ref)] ** 2) + 1e-30)
    return lo + k + d, float(r)


for ds in sorted(glob.glob(f"{D}/sub-*/ses-*/meg/*_task-compr_meg.ds")):
    tag = os.path.basename(ds)[:15]
    out = f"{OUT}/{tag}.json"
    if os.path.exists(out):
        continue
    raw = mne.io.read_raw_ctf(ds, preload=False, verbose="ERROR")
    a = raw.get_data(picks=[c for c in raw.ch_names if c.startswith("UADC003")])[0]
    ah, ae = sosfiltfilt(HF, a), sosfiltfilt(LF, np.abs(hilbert(a)))
    ev = pd.read_csv(ds.replace("_meg.ds", "_events.tsv"), sep="\t")
    ses = int(tag.split("ses-")[1])
    rows = []
    for _, e in ev[ev.type == "wav_onset"].iterrows():
        code = int(e.value)
        wav = "noise_ceiling.wav" if code >= 100 else f"{ses:02d}_{code // 10}.wav"
        fs, x = wavfile.read(f"{D}/stimuli/{wav}")
        x = x.astype(float)
        x = x[:, 0] if x.ndim == 2 else x
        s = resample_poly(x, FS, fs) if fs != FS else x
        sh, se = sosfiltfilt(HF, s), sosfiltfilt(LF, np.abs(hilbert(s)))
        s0 = int(round(e.onset * FS))
        n = min(len(s), len(a) - s0 - 2 * FS)
        lo, hi = max(0, s0 - FS), s0 + FS
        le, re_ = peak(ae, se[:n], lo, hi)
        tt, ll = [], []
        for w in range(0, n - 10 * FS, 5 * FS):
            p, r = peak(ah, sh[w:w + 10 * FS], int(le) + w - 36, int(le) + w + 36)
            if abs(r) >= 0.1:
                tt.append((w + 5 * FS) / FS)
                ll.append(1e3 * (p - w - s0) / FS)
        slope = icpt = np.nan
        if len(tt) >= 5:
            slope, icpt = theilslopes(ll, tt)[:2]
        rows.append(dict(code=code, wav=wav, event_onset_s=e.onset, event_sample=e["sample"], dur_s=len(s) / FS,
                         n_used_s=n / FS, lag_env_ms=1e3 * (le - s0) / FS, r_env=re_, n_windows=len(tt),
                         onset_ms=icpt, drift_ppm=slope * 1e3))
    json.dump(dict(file=tag, sfreq=raw.info["sfreq"], first_samp=int(raw.first_samp), rows=rows), open(out, "w"),
              indent=1)
    print(tag, pd.DataFrame(rows)[["code", "lag_env_ms", "r_env", "onset_ms", "drift_ppm"]].round(2).to_dict("records"),
          flush=True)
