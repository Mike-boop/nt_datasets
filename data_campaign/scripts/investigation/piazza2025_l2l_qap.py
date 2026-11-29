"""Recover the L2L 6-25 channel order by matching correlation matrices to L2L 1-5 (known order), quadratic assignment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import json, collections
import numpy as np, mne
from pymatreader import read_mat
from scipy.optimize import quadratic_assignment
R = str(paths.R / "piazza2025"); D = R + '/download/data_CND'
pos = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']
REN = {'T7 (T3)': 'T7', 'T8 (T4)': 'T8', 'Iz (inion)': 'Iz', 'Afz': 'AFz'}
ref = list(read_mat(D + '/L2L/chanlocs64Brain.mat')['chanlocs']['labels'])
def corr(g, s):
    e = read_mat(f'{D}/{g}/pre_dataSub{s}.mat')['eeg']
    x = np.concatenate([np.asarray(t, float) for t in e['data'] if len(t) > 500]); x = x - x.mean(1, keepdims=True)
    return np.corrcoef(x.T)
def nn(C, lab):
    P = np.array([pos[c] for c in lab]); d = np.linalg.norm(P[:, None] - P[None], axis=-1); np.fill_diagonal(d, np.inf)
    Cc = C.copy(); np.fill_diagonal(Cc, -np.inf); n4 = np.argsort(d, 1)[:, :4]; b = np.argmax(Cc, 1)
    return float(np.mean([b[i] in n4[i] for i in range(64)]))
bios = [REN.get(c, c) for c in read_mat(D + '/L1L/BioSchanlocs64.mat')['chanlocs']['labels']]
print('L1L control nn (BioSemi labels):', [round(nn(corr('L1L', s), bios), 2) for s in (1, 9, 20)], flush=True)
Cref = np.mean([corr('L2L', s) for s in range(1, 6)], 0)
perms = {}
for s in range(1, 26):
    C = corr('L2L', s)
    best = max((quadratic_assignment(Cref, C, options=dict(maximize=True, P0='randomized', rng=k)) for k in range(8)),
               key=lambda r: r.fun)
    p = best.col_ind  # data channel assigned to reference position i
    labels = [None] * 64
    for i, j in enumerate(p): labels[j] = ref[i]
    perms[s] = labels
    print(s, 'nn with recovered labels %.2f' % nn(C, labels), 'identity frac %.2f' % np.mean(p == np.arange(64)), flush=True)
grp = list(range(6, 26))
agree = [np.mean([perms[a][i] == perms[b][i] for i in range(64)]) for k, a in enumerate(grp) for b in grp[k + 1:]]
print('pairwise agreement of recovered orders, L2L 6-25: median %.2f min %.2f' % (np.median(agree), np.min(agree)))
cons = [collections.Counter(perms[s][i] for s in grp).most_common(1)[0] for i in range(64)]
print('consensus order:', [c for c, _ in cons]); print('votes:', [n for _, n in cons])
json.dump(dict(perms=perms, consensus=[c for c, _ in cons], votes=[n for _, n in cons]), open(R + '/checks/l2l_qap.json', 'w'))
