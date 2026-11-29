"""Time-resolved decoder lag (dec_rec.npz reconstructions vs shipped attended envelope, 1-9 Hz): 100-s windows,
50-s step, lag -1.5..1.5 s (x8 upsampled). Compared with the pulse-predicted offset if the epoch was cut at the first
trigger and the audio follows the pulse grid: cumulative deviation of the chain intervals (stalls.json; +-x pairs
cancel). Writes dec_time.json and dec_time.png (trials with a net deviation + 4 clean controls)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json
import numpy as np
from pymatreader import read_mat
from scipy.signal import butter, sosfiltfilt, resample_poly, correlate
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

FS, UP, WIN, STEP, MAXL = 128, 8, 100, 50, 1.5
R = f"{paths.R}/rotaru2024/"
SOS = butter(4, [1, 9], "bandpass", fs=FS, output="sos")
rec = np.load(R + "dec_rec.npz")
st = {f"{r['sub']}:{r['i']}": r for r in json.load(open(R + "stalls.json"))}


def predicted(dev, t):
    return np.array([sum(v for k, v in dev if k <= tt) for tt in t]) / 8.192  # ms


def lag_scan(r, e, a, b):
    m = slice(int(a * FS), int(b * FS))
    x, y = resample_poly(r[m], UP, 1), resample_poly(e[m], UP, 1)
    x = (x - x.mean()) / x.std(); y = (y - y.mean()) / y.std()
    c = correlate(x, y, mode="full", method="fft") / len(x); mid = len(y) - 1; L = int(MAXL * FS * UP)
    cur = c[mid - L:mid + L + 1]; j = int(np.argmax(cur))
    return (j - L) / (FS * UP) * 1e3, float(cur[j])


out = {}
envs = {}
for s in sorted({k.split(":")[0] for k in rec.files}):
    d = read_mat(f"{R}download/2024-AV-GC-AAD-{s}_preprocessed.mat", variable_names=["stimulus", "conditionID"])
    for i, e in enumerate(d["stimulus"]["attendedEnvelopes"]):
        k = f"{s}:{i}"; e = sosfiltfilt(SOS, np.asarray(e, float))[:76800]
        t0 = np.arange(1, 600 - WIN + 1, STEP)
        res = [lag_scan(rec[k], e, a, a + WIN) for a in t0]
        tc = t0 + WIN / 2
        out[k] = dict(cond=d["conditionID"][i], t=tc.tolist(), lag_ms=[x for x, _ in res], r=[y for _, y in res],
                      pred_ms=predicted(st[k]["dev"], tc).tolist(), dev=st[k]["dev"])
        print(k, out[k]["cond"], "lag", np.round(out[k]["lag_ms"]).astype(int).tolist(), "r", np.round(out[k]["r"], 2).tolist(),
              "pred", np.round(out[k]["pred_ms"]).astype(int).tolist(), flush=True)
json.dump(out, open(R + "dec_time.json", "w"), indent=1)
net = [k for k, v in out.items() if any(abs(p) > 1 for p in v["pred_ms"])]
ctrl = [k for k, v in out.items() if not v["dev"]][:4]
keys = net + ctrl
nc = 5; nr = int(np.ceil(len(keys) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.4 * nr), sharex=True, sharey=True)
for ax, k in zip(axs.ravel(), keys):
    v = out[k]; r = np.array(v["r"])
    ax.scatter(v["t"], v["lag_ms"], c=r, cmap="viridis", vmin=0, vmax=0.15, s=18)
    ax.plot(v["t"], v["pred_ms"], "r-", lw=1)
    ax.set_title(f"{k} {v['cond']}" + ("" if v["dev"] else " (clean)"), fontsize=7); ax.set_ylim(-400, 400)
    ax.axhline(0, color="k", lw=0.4)
for ax in axs.ravel()[len(keys):]:
    ax.axis("off")
fig.supxlabel("trial time (s), 100-s windows"); fig.supylabel("decoder lag (ms); red: pulse-grid prediction")
fig.tight_layout(); fig.savefig(R + "dec_time.png", dpi=110)
