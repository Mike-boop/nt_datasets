"""Match fuglsang2020 shipped envelopes against envelopes computed from the fuglsang2018 wavs.

Envelope as in the derivatives README: mono -> 12 kHz, 24 gammatone channels (ERB, 100-4000 Hz), |.|^0.3, mean,
-> 512 Hz. Each 2018 story (talker_storyN, trials concatenated in trial order) is one stream. Each shipped
envelope is cut into windows; each window is located in all streams by normalised cross-correlation.
Usage: fuglsang2020_match_audio.py <wav_dir> <ds-eeg-snhl root> <out_dir> [sub ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json, os, re
from functools import lru_cache
import numpy as np
from scipy.io import wavfile
from scipy.signal import gammatone, lfilter, resample_poly, fftconvolve
from pymatreader import read_mat

FS = 512
WIN, HOP = 8.0, 2.0


def erb_space(lo, hi, n):
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    return inv(np.linspace(erb(lo), erb(hi), n))


def envelope(x, fs):
    x = resample_poly(x.astype(float), 12000, fs) if fs != 12000 else x.astype(float)
    acc = 0
    for cf in erb_space(100, 4000, 24):
        b, a = gammatone(cf, "iir", fs=12000)
        acc = acc + np.abs(lfilter(b, a, x)) ** 0.3
    return resample_poly(acc / 24, 32, 750)  # 12000 -> 512 Hz


def streams(wav_dir, cache):
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True).item()
        return d
    groups = {}
    for f in glob.glob(os.path.join(wav_dir, "*_story*_trial_*.wav")):
        m = re.match(r"(\w+_story\d+)_trial_(\d+)\.wav", os.path.basename(f))
        groups.setdefault(m.group(1), []).append((int(m.group(2)), f))
    out = {}
    for story, items in sorted(groups.items()):
        envs, bounds = [], []
        for k, f in sorted(items):
            fs, x = wavfile.read(f)
            x = x[:, 0] if x.ndim == 2 else x
            e = envelope(x, fs)
            bounds.append((k, sum(len(v) for v in envs), len(e), len(x) / fs))
            envs.append(e)
        out[story] = dict(env=np.concatenate(envs), bounds=bounds)
        print(story, len(items), "files", flush=True)
    np.save(cache, out)
    return out


def ncc(w, s):
    """Normalised cross-correlation of window w at every position of s."""
    L = len(w)
    w = (w - w.mean()) / (w.std() * L)
    num = fftconvolve(s, w[::-1], mode="valid")
    c1 = np.concatenate([[0], np.cumsum(s)])
    c2 = np.concatenate([[0], np.cumsum(s * s)])
    mu = (c1[L:] - c1[:-L]) / L
    sd = np.sqrt(np.maximum((c2[L:] - c2[:-L]) / L - mu ** 2, 1e-20))
    return num / sd


def locate(env, st):
    L, H = int(WIN * FS), int(HOP * FS)
    res = []
    for p in range(0, len(env) - L + 1, H):
        w = env[p:p + L]
        best = (-1, None, None)
        for story, d in st.items():
            c = ncc(w, d["env"])
            i = int(np.argmax(c))
            if c[i] > best[0]:
                best = (float(c[i]), story, i)
        res.append(dict(pos=p, r=best[0], story=best[1], spos=best[2]))
    return res


if __name__ == "__main__":
    wav_dir, root, out = sys.argv[1:4]
    subs = sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    st = streams(wav_dir, os.path.join(out, "streams2018.npy"))
    idx = json.load(open(os.path.join(os.path.dirname(out.rstrip("/")), "envelope_index.json")))
    for sub in subs:
        fn = os.path.join(out, f"{sub}.json")
        if os.path.exists(fn):
            continue
        res = []
        for r in [r for r in idx if r["sub"] == sub]:
            env = np.asarray(read_mat(os.path.join(root, r["file"]))["dat"]["feat"], float)
            res.append(dict(r, windows=locate(env, st)))
            w = res[-1]["windows"]
            print(sub, r["role"], r["trial"], f"median r={np.median([x['r'] for x in w]):.3f}",
                  {s: sum(x['story'] == s for x in w) for s in set(x['story'] for x in w)}, flush=True)
        json.dump(res, open(fn, "w"))
