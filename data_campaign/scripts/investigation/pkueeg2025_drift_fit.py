"""Fit (trigger interval - full-frame mp3 playback length) = c + drift*length per subject-session; plots."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import theilslopes

d = sys.argv[1]
t = pd.read_csv(f'{d}/trials.tsv', sep='\t'); a = pd.read_csv(f'{d}/audio_info.tsv', sep='\t')
a['story'] = a.story.str[6:].astype(int); a['full'] = a.n_skipmanual / 48000
s = t[t.type == 'speech'].copy(); s['story'] = s.story.astype(float).astype(int)
s = s.merge(a[['story', 'full']], on='story')
s['err_ms'] = (s.dur - s.full) * 1000           # interval minus full-frame playback length
rows = []
for (sub, ses), g in s.groupby(['sub', 'ses']):
    p = np.polyfit(g.full, g.err_ms, 1); ts = theilslopes(g.err_ms, g.full)
    res = g.err_ms - np.polyval(p, g.full)
    rows.append(dict(sub=sub, ses=ses, n=len(g), c_ms=p[1], drift_ppm=p[0] * 1000, ts_ppm=ts[0] * 1000,
                     ts_lo=ts[2] * 1000, ts_hi=ts[3] * 1000, resid_sd_ms=res.std(ddof=2), mean_err=g.err_ms.mean()))
r = pd.DataFrame(rows); r.to_csv(f'{d}/drift_fit.tsv', sep='\t', index=False, float_format='%.3f')
pd.set_option('display.width', 200)
print(r.round(2).to_string())
print(r.groupby('ses')[['c_ms', 'drift_ppm', 'ts_ppm', 'resid_sd_ms', 'mean_err']].describe().T.round(2).to_string())
# pooled per session with subject intercepts
for ses, g in s.groupby('ses'):
    g = g.copy(); g['e0'] = g.err_ms - g.groupby('sub').err_ms.transform('mean'); g['l0'] = g.full - g.groupby('sub').full.transform('mean')
    k = np.sum(g.e0 * g.l0) / np.sum(g.l0 ** 2); res = g.e0 - k * g.l0
    print(ses, 'pooled within-subject drift ppm %.1f, resid sd %.2f ms, n=%d' % (k * 1000, res.std(), len(g)))
s.to_csv(f'{d}/trials_err.tsv', sep='\t', index=False)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for i, (ses, g) in enumerate(s.groupby('ses')):
    for sub, h in g.groupby('sub'):
        ax[i].plot(h.full, h.err_ms, '.', ms=4)
    ax[i].set_title(ses); ax[i].set_xlabel('full-frame mp3 length (s)'); ax[i].set_ylabel('interval - length (ms)')
fig.tight_layout(); fig.savefig(f'{d}/err_vs_length.png', dpi=110)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for ses, g in r.groupby('ses'):
    x = g['sub'].str[4:].astype(int)
    ax[0].errorbar(x + {'ses-day1': -.2, 'ses-day2': 0, 'ses-day3': .2}[ses], g.ts_ppm, yerr=[g.ts_ppm - g.ts_lo, g.ts_hi - g.ts_ppm], fmt='o', label=ses)
    ax[1].plot(x, g.resid_sd_ms, 'o', label=ses)
ax[0].set_ylabel('Theil-Sen drift (ppm), 95% CI'); ax[0].axhline(0, c='k', lw=.5); ax[0].legend(); ax[0].set_xlabel('subject')
ax[1].set_ylabel('residual SD (ms)'); ax[1].set_xlabel('subject'); ax[1].legend()
fig.tight_layout(); fig.savefig(f'{d}/drift_per_subject.png', dpi=110)
