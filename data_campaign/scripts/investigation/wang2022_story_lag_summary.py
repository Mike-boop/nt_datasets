"""Per-run and per-story GFP peak lag (story_lag.py output) vs trigger-duration residual (events_table.csv)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import sys
import numpy as np
import pandas as pd
ev = pd.read_csv(sys.argv[1])
z = {}
for f in sys.argv[2:]:
    d = np.load(f)
    lags = d['lags_ms']
    z.update({k: d[k] for k in d.files if k != 'lags_ms'})
A = np.c_[ev.wav_dur, np.ones(len(ev))]
coef, *_ = np.linalg.lstsq(A, ev.err_ms, rcond=None)
ev['resid_ms'] = ev.err_ms - A @ coef
ev['story_resid'] = ev.groupby('run').resid_ms.transform('median')
ev['dev_ms'] = ev.resid_ms - ev.story_resid  # subject-specific deviation within a story (the 10 ms modes)
sel = (lags >= 40) & (lags <= 250)
rows = []
for k, g in z.items():
    sub, run = k.split('_')
    j = np.argmax(np.where(sel, g, -np.inf))
    floor = g[(lags >= -500) & (lags <= -200)].mean()
    rows.append(dict(sub=int(sub), run=int(run), peak_ms=lags[j], snr=g[j] / floor))
r = pd.DataFrame(rows).merge(ev[['sub', 'run', 'resid_ms', 'story_resid', 'dev_ms']], on=['sub', 'run'])
print('runs', len(r), 'peak lag median %.0f ms (IQR %.0f-%.0f), GFP^2 peak/floor median %.2f' % (
    r.peak_ms.median(), r.peak_ms.quantile(.25), r.peak_ms.quantile(.75), r.snr.median()))
good = r[r.snr > 2]
print('runs with snr>2:', len(good))
print('per-run: corr(peak lag, trigger residual) r = %.2f (n %d)' % (good.peak_ms.corr(good.resid_ms), len(good)))
# pooled per story: sum curves across subjects
ps = []
for run in sorted(r.run.unique()):
    keys = [k for k in z if int(k.split('_')[1]) == run]
    g = np.mean([z[k] / z[k][(lags >= -500) & (lags <= -200)].mean() for k in keys], 0)
    j = np.argmax(np.where(sel, g, -np.inf))
    ps.append(dict(run=run, peak_ms=lags[j], story_resid=ev[ev.run == run].story_resid.iloc[0]))
ps = pd.DataFrame(ps)
print('per-story pooled: peak lag median %.0f, sd %.1f ms; corr with story residual r = %.2f (n %d)' % (
    ps.peak_ms.median(), ps.peak_ms.std(), ps.peak_ms.corr(ps.story_resid), len(ps)))
b = np.polyfit(ps.story_resid, ps.peak_ms, 1)
print('slope peak lag vs residual: %.2f ms/ms (1 = Beg trigger carries the residual, 0 = End trigger)' % b[0])
# subject-specific deviations (10 ms modes) vs within-story lag deviations
r['lag_dev'] = r.peak_ms - r.groupby('run').peak_ms.transform('median')
big = r[r.dev_ms.abs() > 4]
print('runs with |dev| > 4 ms:', len(big), 'mean lag_dev there %.1f ms vs dev %.1f ms' % (big.lag_dev.mean(), big.dev_ms.mean()))
