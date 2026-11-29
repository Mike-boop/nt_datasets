"""Beg/End trigger durations vs wav durations for all downloaded runs (run n = story n)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import csv
import glob
import re
import sys
import numpy as np
from scipy.io import wavfile
root = sys.argv[1]
out = sys.argv[2]
wdur = {}
for f in glob.glob(f'{root}/stimuli/audio/story_*.wav'):
    sr, x = wavfile.read(f, mmap=True)
    wdur[int(re.findall(r'story_(\d+)', f)[0])] = x.shape[0] / sr
rows = []
for f in sorted(glob.glob(f'{root}/sub-*/meg/*_events.tsv')):
    sub = re.findall(r'sub-(\d+)', f)[0]
    run = int(re.findall(r'run-(\d+)', f)[0])
    ev = list(csv.DictReader(open(f, encoding='utf-8-sig'), delimiter='\t'))
    vals = [e['value'] for e in ev]
    beg = [float(e['onset']) for e in ev if e['value'] == '1']
    end = [float(e['onset']) for e in ev if e['value'] == '2']
    d = end[0] - beg[0] if beg and end else np.nan
    rows.append(dict(sub=sub, run=run, codes=''.join(vals), beg=beg[0] if beg else np.nan,
                     end=end[0] if end else np.nan, trig_dur=d, wav_dur=wdur[run],
                     err_ms=(d - wdur[run]) * 1000))
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
e = np.array([r['err_ms'] for r in rows])
L = np.array([r['wav_dur'] for r in rows])
print('n', len(rows), 'codes', set(r['codes'] for r in rows))
print('err ms: mean %.2f sd %.2f min %.2f max %.2f' % (np.nanmean(e), np.nanstd(e), np.nanmin(e), np.nanmax(e)))
A = np.c_[L, np.ones_like(L)]
coef, *_ = np.linalg.lstsq(A, e, rcond=None)
res = e - A @ coef
print('pooled fit: drift %.1f ppm, intercept %.2f ms, resid sd %.2f ms' % (coef[0] * 1e3, coef[1], res.std()))
for s in sorted(set(r['sub'] for r in rows)):
    m = np.array([r['sub'] == s for r in rows])
    c, *_ = np.linalg.lstsq(A[m], e[m], rcond=None)
    r_ = e[m] - A[m] @ c
    print(f'sub-{s}: drift {c[0]*1e3:6.1f} ppm, intercept {c[1]:6.2f} ms, resid sd {r_.std():.2f} ms, '
          f'err mean {e[m].mean():.2f} min {e[m].min():.1f} max {e[m].max():.1f}')
