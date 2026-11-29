"""Windowed envelope-EEG cross-correlation per Part with the adaptor's stimulus (sentences at their triggers)
vs the plain concatenated sentence wavs from the first trigger. windows of argv[1] s, half-window step, 1-8 Hz, 100 Hz."""
import json, sys
import numpy as np
import scipy.signal as ss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.datasets.momenian2024 import adaptor as A
R = str(paths.R / "momenian2024")
SUBS = sys.argv[2:] or ["HK001", "HK023", "HK025"]
FS, WIN, STEP = 100, int(sys.argv[1]) * 100, int(sys.argv[1]) * 50
LAGS = np.arange(-50, 151)
CH = ["FZ", "FCZ", "CZ", "FC1", "FC2", "C1", "C2", "F1", "F2"]
sos = ss.butter(2, [1, 8], "bandpass", fs=FS, output="sos")
ad = A.Momenian2024Adaptor(R + "/download")


def env(x):
    x = np.abs(x[: len(x) // 441 * 441]).reshape(-1, 441).mean(1)
    return ss.sosfiltfilt(sos, x)


def sweep(e, y):
    out = []
    for s0 in range(0, min(len(e), len(y) - LAGS[-1]) - WIN, STEP):
        seg = e[s0:s0 + WIN]; seg = (seg - seg.mean()) / seg.std()
        cc = [np.mean([np.dot(seg, y[s0 + l:s0 + l + WIN, c]) / WIN / y[s0 + l:s0 + l + WIN, c].std()
                       for c in range(y.shape[1])]) for l in LAGS if s0 + l >= 0]
        cc = [np.nan] * (len(LAGS) - len(cc)) + cc
        out.append(cc)
    return np.array(out)


res = {}
fig, axes = plt.subplots(len(SUBS) * 2, 4, figsize=(16, 5 * len(SUBS)), squeeze=False)
for rec in ad.parse():
    pid = f"HK{rec.subject:03d}"
    if pid not in SUBS:
        continue
    raw = rec.neural_data
    y = raw.get_data(picks=CH) - raw.get_data(picks=["M1", "M2"]).mean(0)
    y = ss.sosfiltfilt(sos, ss.decimate(y, 10, axis=1), axis=1).T
    a = rec.stimulus[0].data_fn()["data"][0]
    concat = np.concatenate([A._read_mono(p) for p in ad.sentences[rec.trial]["path"]])
    for row, (label, x) in enumerate((("placed", a), ("concatenated", concat))):
        m = sweep(env(x), y)
        pk = LAGS[np.nanargmax(m, 1)] / FS
        r_mean = np.nanmean(m, 0)
        res.setdefault(pid, {}).setdefault(label, {})[rec.trial] = dict(
            window_peak_lag_s=pk.tolist(), mean_peak_lag_s=float(LAGS[np.nanargmax(r_mean)] / FS),
            mean_peak_r=float(np.nanmax(r_mean)), cc=np.nan_to_num(m).tolist())
        ax = axes[2 * SUBS.index(pid) + row, rec.trial - 1]
        ax.imshow(m.T, aspect="auto", origin="lower", extent=[0, len(m) * STEP / FS, LAGS[0] / FS, LAGS[-1] / FS],
                  cmap="RdBu_r", vmin=-0.1, vmax=0.1)
        ax.plot((np.arange(len(m)) + 0.5) * STEP / FS, pk, "k.", ms=4)
        ax.set_title(f"{pid} Part {rec.trial} {label}"); ax.set_xlabel("window start (s)"); ax.set_ylabel("lag (s)")
    print(pid, rec.trial, {k: (v[rec.trial]["mean_peak_lag_s"], round(v[rec.trial]["mean_peak_r"], 3))
                           for k, v in res[pid].items()}, flush=True)
fig.tight_layout(); fig.savefig(R + f"/std_lagcheck_{sys.argv[1]}s.png", dpi=80)
json.dump(res, open(R + f"/std_lagcheck_{sys.argv[1]}s.json", "w"))
