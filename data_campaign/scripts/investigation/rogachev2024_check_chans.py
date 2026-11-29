"""rogachev2024: shipped chanlocs vs standard_1020; corr-vs-distance of the data vs random label permutations."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob
import warnings

import mne
import numpy as np
from pymatreader import read_mat
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
D = str(paths.R / "rogachev2024/download/dataCND")
e = read_mat(sorted(glob.glob(f"{D}/dataParticipant_*.mat"))[0])["eeg"]
labels = e["chanlocs"]["labels"]
xyz = np.array([e["chanlocs"][k] for k in "XYZ"], float).T
pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
std = np.array([pos[l] for l in labels])
# EEGLAB X = nose, Y = left; MNE X = right, Y = nose
u = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
shipped = u(np.c_[-xyz[:, 1], xyz[:, 0], xyz[:, 2]])
ang = np.degrees(np.arccos(np.clip((shipped * u(std)).sum(1), -1, 1)))
print("angle shipped vs standard_1020 (deg): median", np.median(ang), "max", ang.max(), labels[int(ang.argmax())])
dist = np.linalg.norm(std[:, None] - std[None], axis=-1)
iu = np.triu_indices(len(labels), 1)
rng = np.random.default_rng(0)
for f in sorted(glob.glob(f"{D}/dataParticipant_*.mat"))[:5]:
    x = read_mat(f)["eeg"]["data"][0]
    c = np.corrcoef(x.T)
    rho = spearmanr(dist[iu], c[iu])[0]
    null = [spearmanr(dist[iu], c[np.ix_(p, p)][iu])[0] for p in (rng.permutation(31) for _ in range(200))]
    print(f[-12:-4], "rho(dist, corr)", round(rho, 3), "null min", round(min(null), 3), "p", np.mean(np.array(null) <= rho))
