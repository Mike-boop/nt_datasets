"""Match the shipped envelopes (one per podcast, names mapped by conditionID: names_by_cond.json) against envelopes of
candidate audio (audio_env.py: rotaru2026 silence-trimmed wavs, SparrKULee podcasts). 10-s probes every 30 s;
normalised xcorr; a candidate matches when most probes peak above 0.8. For each match: position of every 10-s
window of the shipped envelope in the candidate (x8 band-limited upsampled, ~1 ms), the offset fit (Theil-Sen:
offset at 0 and slope in ppm), residuals. Writes match_audio.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json, os
import numpy as np
from pymatreader import read_mat
from scipy.signal import fftconvolve, resample_poly
from scipy.stats import theilslopes

FS, W = 128, 10
R = f"{paths.R}/rotaru2024/"


def ncc(ref, p):
    """Normalised cross-correlation of probe p at every position of ref."""
    n = len(p); p = (p - p.mean()) / p.std()
    num = fftconvolve(ref, p[::-1], mode="valid")
    c1 = fftconvolve(ref, np.ones(n), mode="valid"); c2 = fftconvolve(ref ** 2, np.ones(n), mode="valid")
    sd = np.sqrt(np.maximum(c2 / n - (c1 / n) ** 2, 1e-12))
    return num / n / sd


def shipped():
    names = json.load(open(R + "names_by_cond.json"))
    env = {}
    for f in sorted(glob.glob(R + "download/*.mat")):
        d = read_mat(f); s = d["subjID"][-5:]
        for i in range(len(d["data"])):
            m = names[f"{s}:{i}"]
            for role, key in (("att", "attendedEnvelopes"), ("una", "unattendedEnvelopes")):
                env.setdefault(m[role].removesuffix(".wav"), np.asarray(d["stimulus"][key][i], float))
        if len(env) == 30:
            break
    return env


env = shipped()
cands = {os.path.basename(p)[:-4]: np.load(p).astype(float) for p in sorted(glob.glob(R + "audio_env/*.npy"))}
out = {}
for name, e in env.items():
    hits = {}
    starts = np.arange(5, 590, 30)
    for cn, c in cands.items():
        rs, pos = [], []
        for t0 in starts[::4]:
            cc = ncc(c, e[t0 * FS:(t0 + W) * FS]); k = int(np.argmax(cc)); rs.append(cc[k]); pos.append(k / FS - t0)
        if np.median(rs) > 0.8 or (cn.startswith("r2026") and np.max(rs) > 0.8):
            hits[cn] = (np.round(rs, 2).tolist(), np.round(pos, 2).tolist())
    row = dict(hits=hits)
    for cn in hits:  # fine windowed positions
        c = cands[cn]; cu = resample_poly(c, 8, 1)
        t, off, rr = [], [], []
        for t0 in starts:
            cc = ncc(c, e[t0 * FS:(t0 + W) * FS]); k = int(np.argmax(cc))
            lo = max(0, (k - 4) * 8); p = resample_poly(e[t0 * FS:(t0 + W) * FS], 8, 1)
            ccu = ncc(cu[lo:lo + len(p) + 64 + 1], p); ku = int(np.argmax(ccu))
            t.append(t0); off.append((lo + ku) / (FS * 8) - t0); rr.append(float(ccu[ku]))
        t, off, rr = map(np.array, (t, off, rr)); good = rr > 0.8
        fit = theilslopes(off[good], t[good]) if good.sum() > 2 else (np.nan, np.nan)
        row[cn] = dict(t=t.tolist(), offset_s=off.round(5).tolist(), r=rr.round(3).tolist(), n_good=int(good.sum()),
                       slope_ppm=float(fit[0] * 1e6), offset0_s=float(fit[1]),
                       resid_ms=float(np.std(off[good] - (fit[1] + fit[0] * t[good])) * 1e3) if good.sum() > 2 else None,
                       cand_len_s=len(c) / FS)
        print(f"{name[:45]:45s} {cn[:50]:50s} good {good.sum()}/{len(t)} r_med {np.median(rr):.3f} "
              f"off0 {fit[1]:.4f} s slope {fit[0]*1e6:.1f} ppm resid {row[cn]['resid_ms']} ms", flush=True)
    if not hits:
        print(f"{name[:45]:45s} no match", flush=True)
    out[name] = row
json.dump(out, open(R + "match_audio.json", "w"), indent=1)
np.savez(R + "shipped_env_bycond.npz", **env)
