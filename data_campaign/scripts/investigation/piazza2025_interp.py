"""Detect interpolated channels (exact linear combinations of the others) per piazza2025 subject."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import glob, json, re
import numpy as np
from pymatreader import read_mat
R = str(paths.R / "piazza2025"); D = R + '/download/data_CND'
lab = {'L1L': read_mat(D + '/L1L/BioSchanlocs64.mat')['chanlocs']['labels'],
       'L2L': read_mat(D + '/L2L/chanlocs64Brain.mat')['chanlocs']['labels']}
out = {}
for g in ['L1L', 'L2L']:
    for s in sorted(int(re.findall(r'\d+', os.path.basename(p))[0]) for p in glob.glob(f'{D}/{g}/pre_dataSub*.mat')):
        data = read_mat(f'{D}/{g}/pre_dataSub{s}.mat')['eeg']['data']
        x = np.concatenate([np.asarray(t, float) for t in data if len(t) > 500])[::3]
        x = x - x.mean(0)
        res = []
        for c in range(x.shape[1]):
            o = np.delete(x, c, 1); b, *_ = np.linalg.lstsq(o, x[:, c], rcond=None)
            res.append(float(np.var(x[:, c] - o @ b) / np.var(x[:, c])))
        res = np.array(res)
        interp = [lab[g][c] for c in np.flatnonzero(res < 1e-6)]
        sv = np.linalg.svd(x, compute_uv=False)
        out[f'{g}/{s}'] = dict(interp=interp, min_resid=float(res.min()), sv_tail=(sv[-3:] / sv[0]).tolist(),
                               mean_rel=float(x.mean(1).std() / x.std(0).mean()))
        print(g, s, 'interp', interp, 'min resid %.2e' % res.min(), 'sv tail', np.round(sv[-3:] / sv[0], 8),
              'chan-mean rel %.3f' % out[f'{g}/{s}']['mean_rel'], flush=True)
json.dump(out, open(R + '/checks/interpolated.json', 'w'))
