"""Quick wide-lag forward TRF (-3..+3 s) on given piazza2025 subjects, using the length-derived assignment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os, sys, json
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np
from pymatreader import read_mat
R = str(paths.R / "piazza2025"); D = R + '/download/data_CND'
S = json.load(open(R + '/survey.json'))
COND = {1: 'L2A', 2: 'NDS', 3: 'Slow_NDS'}; STORY = {1: 'HOLE', 2: 'Love', 3: 'Guerrilla'}
def z(x): x = x - x.mean(0); return x / (x.std(0) + 1e-12)
lags = np.arange(-300, 301, 2)
for k in sys.argv[1:]:
    g, s = k.split('/')
    st = read_mat(f'{D}/{g}/dataStim{s}.mat')['stim']; eeg = read_mat(f'{D}/{g}/pre_dataSub{s}.mat')['eeg']['data']
    xc = np.zeros(len(lags)); xs = []
    for i, (e, en) in enumerate(zip(eeg, st['data'][0])):
        e = np.asarray(e, float); en = np.asarray(en, float)
        if len(e) < 500: continue
        e = z(e); en = z(en)
        # cross-correlation of envelope with each channel; RMS over channels
        c = []
        for L in lags:
            if L >= 0: a, b = en[:len(en) - L], e[L:len(en)]  # EEG later than stim by L
            else: a, b = en[-L:], e[:len(en) + L]
            n = min(len(a), len(b)); c.append(np.sqrt(np.mean(((a[:n, None] * b[:n]).mean(0)) ** 2)))
        c = np.array(c); xs.append(lags[np.argmax(c)] * 10); xc += c
    print(k, 'peak lag (ms) pooled', lags[np.argmax(xc)] * 10, 'per trial', xs)
    np.save(f'{R}/checks/xcorr_{g}_{s}.npy', xc)
