"""L2L channel order per subject: chanlocs64Brain.mat vs the FieldTrip layout order (FT10 or Iz), by spatial tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import json
import numpy as np, mne
from pymatreader import read_mat
from scipy.stats import spearmanr
R = str(paths.R / "piazza2025"); D = R + '/download/data_CND/L2L'
pos = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']
ref = list(read_mat(D + '/chanlocs64Brain.mat')['chanlocs']['labels'])
lay = list(read_mat(D + '/pre_dataSub2.mat')['eeg']['chanlocs']['label'][:64])
orders = {'chanlocs64Brain': ref, 'layout': lay, 'layout_Iz': [('Iz' if c == 'FT10' else c) for c in lay]}
iu = np.triu_indices(64, 1); rng = np.random.default_rng(0)
def scores(C, lab):
    P = np.array([pos[c] for c in lab]); d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    rho = spearmanr(d[iu], C[iu])[0]
    np.fill_diagonal(d, np.inf); Cc = C.copy(); np.fill_diagonal(Cc, -np.inf)
    nn = np.argsort(d, 1)[:, :4]; best = np.argmax(Cc, 1)
    return rho, float(np.mean([best[i] in nn[i] for i in range(64)]))
out = {}
for s in range(1, 26):
    e = read_mat(f'{D}/pre_dataSub{s}.mat')['eeg']
    x = np.concatenate([np.asarray(t, float) for t in e['data'] if len(t) > 500]); x = x - x.mean(1, keepdims=True)
    C = np.corrcoef(x.T)
    kind = 'none' if 'chanlocs' not in e else ('layout' if 'label' in e['chanlocs'] else 'eeglab')
    res = {k: scores(C, v) for k, v in orders.items()}
    rnd = np.mean([scores(C, list(np.array(ref)[rng.permutation(64)]))[1] for _ in range(10)])
    out[s] = dict(kind=kind, **{k: v for k, v in res.items()}, random_nn=rnd)
    print(s, kind, '  '.join('%s rho %.2f nn %.2f' % (k, *v) for k, v in res.items()), ' random nn %.2f' % rnd, flush=True)
json.dump(out, open(R + '/checks/l2l_channel_order.json', 'w'))
