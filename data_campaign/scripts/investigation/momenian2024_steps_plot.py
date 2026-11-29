"""Per subject: own sentence-trigger times minus cross-subject median timeline (per run), to show steps."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
base = str(paths.R / "momenian2024") + "/"
s = json.load(open(base + 'sent_onsets.json')); keys = [tuple(k) for k in s['order']]; on = np.array(s['onsets'])
fit = json.load(open(base + 'match.json'))
edges = np.r_[0, np.cumsum([13247845, 13092022, 13283711, 11973510]) / 44100]
run_of = np.searchsorted(edges, on, side='right') - 1
subs = sorted(fit)
T = np.array([[np.nan if q is None else q for q in fit[k]['t']] for k in subs])
fig, ax = plt.subplots(4, 1, figsize=(12, 14))
stats = []
for r in range(4):
    m = np.where(run_of == r)[0]; A = T[:, m]
    good = [i for i, k in enumerate(subs) if k != 'sub-HK005' and np.isfinite(A[i, 0])]
    med = np.nanmedian(A[good] - A[good, :1], 0)
    for i, sub in enumerate(subs):
        d = A[i] - med; d = d - d[np.where(np.isfinite(d))[0][0]]
        ax[r].plot(med, d * 1e3, '-', lw=0.7)
        dd = np.diff(d); dd = dd[np.isfinite(dd)]
        span = np.nanmax(d) - np.nanmin(d)
        lin = np.isfinite(d)
        c = np.polyfit(med[lin], d[lin], 1); res = d[lin] - np.polyval(c, med[lin])
        stats.append((sub, r + 1, span * 1e3, np.max(np.abs(res)) * 1e3, np.percentile(np.abs(res), 95) * 1e3, np.sum(np.abs(dd) > 0.03)))
    ax[r].set_ylim(-300, 300); ax[r].set_ylabel('ms'); ax[r].set_title('run %d: subject trigger - median trigger timeline' % (r + 1))
ax[-1].set_xlabel('time since first trigger of run (s)')
fig.tight_layout(); fig.savefig(base + 'trigger_steps_per_subject.png', dpi=80)
st = np.array([x[2:] for x in stats], float)
print('span of (subject - median) per subject-run, ms: median %.0f, 90%% %.0f, max %.0f' % tuple(np.percentile(st[:, 0], [50, 90, 100])))
print('max |residual| after own linear fit, ms: median %.0f, 90%% %.0f, max %.0f' % tuple(np.percentile(st[:, 1], [50, 90, 100])))
print('95th pct |residual| after own linear fit, ms: median %.0f, 90%% %.0f, max %.0f' % tuple(np.percentile(st[:, 2], [50, 90, 100])))
print('n interval jumps >30 ms per subject-run: ', np.bincount(st[:, 3].astype(int)))
print('worst:', sorted(stats, key=lambda x: -x[3])[:12])
