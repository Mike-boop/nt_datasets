"""Robust low-frequency version of match_audio.py: envelopes low-passed at 10 Hz, 64 Hz rate, 10 s windows.
Includes a positive control (2018 wav, pauses > 450 ms truncated, Hilbert envelope) to show matches are found.
Usage: fuglsang2020_match_audio_lf.py <match_dir with streams2018.npy> <wav_dir> <root> <sub> [<sub> ...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, resample_poly, hilbert
from pymatreader import read_mat
from fuglsang2020_match_audio import ncc

SOS = butter(4, 10, fs=512, output="sos")


def lf(e):
    return resample_poly(sosfiltfilt(SOS, e), 1, 8)  # 512 -> 64 Hz


def best(w, st):
    out = (-1, None, None)
    for s, e in st.items():
        c = ncc(w, e)
        i = int(np.argmax(c))
        if c[i] > out[0]:
            out = (float(c[i]), s, i)
    return out


def windows(env, st, win=640, hop=320):
    return [dict(pos=p, **dict(zip(("r", "story", "spos"), best(env[p:p + win], st))))
            for p in range(0, len(env) - win + 1, hop)]


def truncate_pauses(x, fs, max_pause=0.45, thr_db=-40):
    e = np.abs(hilbert(x.astype(float)))
    e = np.convolve(e, np.ones(int(0.01 * fs)) / int(0.01 * fs), "same")
    quiet = e < e.max() * 10 ** (thr_db / 20)
    keep = np.ones(len(x), bool)
    i = 0
    while i < len(x):
        if quiet[i]:
            j = i
            while j < len(x) and quiet[j]:
                j += 1
            if (j - i) / fs > max_pause:
                keep[i + int(max_pause * fs):j] = False
            i = j
        else:
            i += 1
    return x[keep]


if __name__ == "__main__":
    mdir, wav_dir, root = sys.argv[1:4]
    st = {k: lf(v["env"]) for k, v in np.load(os.path.join(mdir, "streams2018.npy"), allow_pickle=True).item().items()}
    for f in ["aske_story3_trial_5.wav", "marianne_story4_trial_10.wav"]:
        fs, x = wavfile.read(os.path.join(wav_dir, f))
        y = truncate_pauses(x[:, 0] if x.ndim == 2 else x, fs)
        e = resample_poly(np.abs(hilbert(y.astype(float))) ** 0.3, 512, fs)
        w = windows(lf(e), st)
        print("CONTROL", f, f"{len(x)/fs:.1f}->{len(y)/fs:.1f}s", [(round(v["r"], 2), v["story"]) for v in w], flush=True)
    idx = json.load(open(os.path.join(os.path.dirname(mdir.rstrip("/")), "envelope_index.json")))
    for sub in sys.argv[4:]:
        res = []
        for r in [r for r in idx if r["sub"] == sub]:
            env = lf(np.asarray(read_mat(os.path.join(root, r["file"]))["dat"]["feat"], float))
            w = windows(env, st)
            res.append(dict(r, windows=w))
            print(sub, r["role"], r["trial"], f"max r={max(v['r'] for v in w):.2f} median={np.median([v['r'] for v in w]):.2f}", flush=True)
        json.dump(res, open(os.path.join(mdir, f"lf_{sub}.json"), "w"))
