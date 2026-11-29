"""rogachev2024: shipped envelope vs wav (lag, form), identity across subjects, average reference, channel order."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob
import json
import os
import warnings

import numpy as np
import soundfile as sf
from pymatreader import read_mat
from scipy.signal import hilbert, resample_poly, correlate

warnings.filterwarnings("ignore")
D = str(paths.R / "rogachev2024/download")
OUT = str(paths.R / "rogachev2024/explore")
NAMES = {(1, 146088): "HG", (2, 91114): "BW", (3, 168838): "GD", (3, 150395): "WB"}
wav = {}
for k in ["HG", "BW", "GD", "WB"]:
    x, fs = sf.read(f"{D}/stimuli/{k}_audio.wav")
    print(k, "L==R", np.allclose(x[:, 0], x[:, 1]), "corr", np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    env = np.abs(hilbert(x, axis=0))
    wav[k] = resample_poly(env, 500, 44100, axis=0)
ref, res = {}, {}
for f in sorted(glob.glob(f"{D}/dataCND/dataStim_*.mat")):
    sub = os.path.basename(f)[9:-4]
    s = read_mat(f)["stim"]
    e = read_mat(f"{D}/dataCND/dataParticipant_{sub}.mat")["eeg"]
    out = {}
    for i, idx in enumerate(np.atleast_1d(s["stimIdxs"])):
        envs = np.asarray(s["data"][0][i])
        name = NAMES[(int(idx), envs.shape[0])]
        if name not in ref:
            ref[name] = envs
            w = wav[name][: len(envs)]
            for ch in range(2):
                a = envs[:, ch] - envs[:, ch].mean(); b = w[:, ch] - w[:, ch].mean()
                xc = correlate(a, b, mode="full", method="fft")
                lag = int(np.argmax(xc)) - (len(b) - 1)
                r0 = np.corrcoef(a, b)[0, 1]
                print(name, "ch", ch, "lag (samples, +: shipped later)", lag, "r at 0", round(r0, 4),
                      "ratio", float(np.median(envs[:, ch] / np.maximum(w[:, ch], 1e-9))))
            wo, sd = np.asarray(s["data"][1][i]), np.asarray(s["data"][2][i])
            print(name, "word onsets: nonzero", int((wo != 0).sum()), "unique", np.unique(wo)[:5],
                  "first at s", np.flatnonzero(wo)[0] / 500, "SD nonzero", int((sd != 0).sum()))
        same = envs.shape == ref[name].shape and np.allclose(envs, ref[name], atol=1e-6 * np.abs(ref[name]).max())
        x = e["data"][i]
        out[name] = dict(same_env=bool(same), sum_over_ch_rel=float(np.abs(x.sum(1)).mean() / np.abs(x).mean()))
    res[sub] = out
labels = e["chanlocs"]["labels"]
xyz = np.array([e["chanlocs"][k] for k in "XYZ"], float).T
x = e["data"][0]
c = np.corrcoef(x.T)
dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
np.fill_diagonal(dist, np.inf); np.fill_diagonal(c, -np.inf)
nn_geo = dist.argmin(1); nn_cor = c.argmax(1)
print("nearest-neighbour agreement (corr vs geometry):", int((nn_geo == nn_cor).sum()), "/", len(labels))
print("rank of last subject's trial 1:", np.linalg.matrix_rank(x[:5000]))
print("not identical envelopes:", {s: [k for k, v in o.items() if not v["same_env"]] for s, o in res.items() if not all(v["same_env"] for v in o.values())})
print("avg-ref residual (|sum|/mean|x|) max:", max(v["sum_over_ch_rel"] for o in res.values() for v in o.values()))
print("WB subjects:", [s for s, o in res.items() if "WB" in o])
json.dump(res, open(f"{OUT}/check_env.json", "w"), indent=1)
