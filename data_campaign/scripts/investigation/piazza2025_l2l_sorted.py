"""Test explicit row-wise sorted channel orders for L2L subjects (nearest-neighbour score)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import json
import numpy as np, mne
from pymatreader import read_mat
R = str(paths.R / "piazza2025"); D = R + '/download/data_CND'
pos = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']
ref = list(read_mat(D + '/L2L/chanlocs64Brain.mat')['chanlocs']['labels'])
rows = [['Fp1', 'Fp2', 'Fpz'], ['AF3', 'AF4', 'AF7', 'AF8', 'AFz'], [f'F{i}' for i in range(1, 9)] + ['Fz'],
        [f'FC{i}' for i in range(1, 7)] + ['FCz'], ['FT7', 'FT8'], [f'C{i}' for i in range(1, 7)] + ['Cz'], ['T7', 'T8'],
        [f'CP{i}' for i in range(1, 7)] + ['CPz'], ['TP7', 'TP8', 'TP9', 'TP10'], [f'P{i}' for i in range(1, 9)] + ['Pz'],
        ['PO3', 'PO4', 'PO7', 'PO8', 'POz'], ['O1', 'O2', 'Oz'], ['Iz']]
A = [c for r in rows for c in r]
assert sorted(A) == sorted(ref), (set(A) ^ set(ref))
# B: z channels moved as in the recovered consensus (Fpz after Fz, FCz before FC1, TP9/TP10 at the end)
B = [c for r in rows for c in r if c not in ('Fpz', 'TP9', 'TP10', 'FCz')]
B.insert(B.index('Fz') + 1, 'Fpz'); B.insert(B.index('FC1'), 'FCz'); B += ['TP9', 'TP10']
C_ = sorted(ref, key=lambda c: (c.rstrip('0123456789z'), c[-1] == 'z', int(''.join(ch for ch in c if ch.isdigit()) or 0)))
cands = {'chanlocs64Brain': ref, 'rowsorted': A, 'consensus_like': B, 'alpha_prefix': C_}
def nn(C, lab):
    P = np.array([pos[c] for c in lab]); d = np.linalg.norm(P[:, None] - P[None], axis=-1); np.fill_diagonal(d, np.inf)
    Cc = C.copy(); np.fill_diagonal(Cc, -np.inf); n4 = np.argsort(d, 1)[:, :4]; b = np.argmax(Cc, 1)
    return float(np.mean([b[i] in n4[i] for i in range(64)]))
out = {}
for s in range(1, 26):
    e = read_mat(f'{D}/L2L/pre_dataSub{s}.mat')['eeg']
    x = np.concatenate([np.asarray(t, float) for t in e['data'] if len(t) > 500]); x = x - x.mean(1, keepdims=True)
    Cm = np.corrcoef(x.T); out[s] = {k: nn(Cm, v) for k, v in cands.items()}
    print(s, '  '.join('%s %.2f' % kv for kv in out[s].items()), flush=True)
json.dump(dict(scores=out, orders=cands), open(R + '/checks/l2l_sorted_orders.json', 'w'))
