"""Whole-trial decoder lag scan, +-1.5 s (dec_rec.npz vs shipped attended envelope, s 2..599), x8 upsampled: peak
lag, r, and z of the peak against the curve outside +-150 ms of it. Also first/second half separately. Writes
dec_whole.json, dec_whole.png (all trials: peak lag vs z)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json
import numpy as np
from pymatreader import read_mat
from scipy.signal import butter, sosfiltfilt, resample_poly, correlate
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

FS, UP, MAXL = 128, 8, 1.5
R = f"{paths.R}/rotaru2024/"
SOS = butter(4, [1, 9], "bandpass", fs=FS, output="sos")
rec = np.load(R + "dec_rec.npz")
st = {f"{r['sub']}:{r['i']}": r for r in json.load(open(R + "stalls.json"))}


def scan(r, e, a, b):
    m = slice(a * FS, b * FS)
    x, y = resample_poly(r[m], UP, 1), resample_poly(e[m], UP, 1)
    x = (x - x.mean()) / x.std(); y = (y - y.mean()) / y.std()
    c = correlate(x, y, mode="full", method="fft") / len(x); mid = len(y) - 1; L = int(MAXL * FS * UP)
    cur = c[mid - L:mid + L + 1]; j = int(np.argmax(cur)); lags = (np.arange(len(cur)) - L) / (FS * UP) * 1e3
    rest = cur[np.abs(lags - lags[j]) > 150]
    return float(lags[j]), float(cur[j]), float((cur[j] - rest.mean()) / rest.std()), float(cur[L])


out = {}
for s in sorted({k.split(":")[0] for k in rec.files}):
    d = read_mat(f"{R}download/2024-AV-GC-AAD-{s}_preprocessed.mat", variable_names=["stimulus", "conditionID"])
    for i, e in enumerate(d["stimulus"]["attendedEnvelopes"]):
        k = f"{s}:{i}"; e = sosfiltfilt(SOS, np.asarray(e, float))[:76800]
        full, h1, h2 = scan(rec[k], e, 2, 599), scan(rec[k], e, 2, 300), scan(rec[k], e, 300, 599)
        dev1 = next((v for kk, v in st[k]["dev"] if kk == 1), 0) / 8.192
        out[k] = dict(cond=d["conditionID"][i], chain=st[k]["chain"], dev1_ms=dev1, full=full, h1=h1, h2=h2)
        print(f"{k:8s} {d['conditionID'][i]:19s} chain {st[k]['chain']} dev1 {dev1:6.1f}  full lag {full[0]:7.1f} r {full[1]:.3f} "
              f"z {full[2]:5.1f} r0 {full[3]:.3f} | h1 {h1[0]:7.1f} z {h1[2]:4.1f} | h2 {h2[0]:7.1f} z {h2[2]:4.1f}", flush=True)
json.dump(out, open(R + "dec_whole.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(8, 4.5))
for k, v in out.items():
    c = "C3" if v["dev1_ms"] > 1 else "C1" if v["dev1_ms"] < -1 else "C0"
    ax.scatter(v["full"][0], v["full"][2], color=c, s=14)
    if abs(v["full"][0]) > 100 and v["full"][2] > 5:
        ax.annotate(k, (v["full"][0], v["full"][2]), fontsize=7)
ax.axhline(5, color="k", ls=":", lw=0.8)
ax.set_xlabel("peak lag of the whole-trial decoder scan (ms)"); ax.set_ylabel("peak z (vs curve away from peak)")
ax.set_title("rotaru2024 shipped epochs (blue: no first-pulse deviation, red: positive, orange: negative)")
fig.tight_layout(); fig.savefig(R + "dec_whole.png", dpi=120)
