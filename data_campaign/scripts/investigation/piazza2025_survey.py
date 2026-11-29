"""Survey piazza2025 CND files: EEG/stim structure, trial counts, lengths, stim identity across subjects."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob, hashlib, json, os, re, sys
import numpy as np
from pymatreader import read_mat
D = str(paths.R / "piazza2025/download/data_CND")
OUT = str(paths.R / "piazza2025/survey.json")
res = {}
for g in ['L1L', 'L2L']:
    subs = sorted(int(re.findall(r'\d+', os.path.basename(p))[0]) for p in glob.glob(f'{D}/{g}/pre_dataSub*.mat'))
    for s in subs:
        e = read_mat(f'{D}/{g}/pre_dataSub{s}.mat')['eeg']
        st = read_mat(f'{D}/{g}/dataStim{s}.mat')['stim']
        if s == subs[0] or 'chanlocs' not in e:
            print(g, 'eeg keys', list(e.keys()))
            for k, v in e.items():
                if k not in ('data', 'chanlocs', 'extChan'):
                    print('  ', k, v)
            print('  chanlocs', e['chanlocs']['labels'] if 'chanlocs' in e else None)
            if 'extChan' in e: print('  extChan', e['extChan'])
        data = e['data']
        eeg_len = [int(np.shape(x)[0]) for x in data]
        nch = sorted({int(np.shape(x)[1]) for x in data})
        env = st['data'][0]
        env_len = [int(np.shape(x)[0]) for x in env]
        dig = hashlib.md5(b''.join(np.ascontiguousarray(x, dtype=np.float64).tobytes() for x in env)).hexdigest()[:10]
        x = np.concatenate([np.asarray(t) for t in data])
        stats = dict(std=float(np.nanstd(x)), nan=int(np.isnan(x).sum()), flat=int((np.std(x, 0) == 0).sum()))
        r = dict(eeg_len=eeg_len, nch=nch, env_len=env_len, env_digest=dig, fs=float(e['fs']),
                 cond=np.ravel(st['condIdxs']).tolist(), stim=np.ravel(st['stimIdxs']).tolist(), **stats)
        for k in ('origTrialPosition', 'paddingStartSample', 'reRef'):
            if k in e: r[k] = np.ravel(e[k]).tolist() if not isinstance(e[k], str) else e[k]
        res[f'{g}/{s}'] = r
        print(g, s, len(eeg_len), nch, r['std'], r['nan'], r['flat'], dig, r['cond'], r['stim'], flush=True)
        print('    eeg', eeg_len); print('    env', env_len, flush=True)
json.dump(res, open(OUT, 'w'))
