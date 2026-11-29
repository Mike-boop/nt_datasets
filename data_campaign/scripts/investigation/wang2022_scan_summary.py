"""Summarise drift_scan output: score vs drift per subject (normalised per run), and the mapping check."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import sys
import numpy as np
import pandas as pd
d = pd.concat([pd.read_csv(f) for f in sys.argv[1:]])
d['sub'] = d['sub'].astype(int)
d = d[~((d['sub'] == 6) & (d.run >= 58))]  # duplicates of sub-05
own = d[d.story == d.run]
for sub, g in own.groupby('sub'):
    p = g.pivot(index='run', columns='d_ppm', values='score')
    pn = p.div(p.max(1), axis=0)
    best = p.idxmax(1)
    m = pn.mean()
    lag = g.pivot(index='run', columns='d_ppm', values='peak_lag_ms')
    def peak(curve):
        dd = curve.index.values.astype(float)
        sel = (dd >= 200) & (dd <= 800) if len(dd) > 12 else np.ones(len(dd), bool)
        c = np.polyfit(dd[sel], curve.values[sel], 2)
        return -c[1] / (2 * c[0])
    rng = np.random.default_rng(0)
    boots = [peak(pn.iloc[rng.integers(0, len(pn), len(pn))].mean()) for _ in range(500)]
    print(f'    quadratic peak of the mean curve (200-800 ppm): {peak(m):.0f} ppm, bootstrap 95% CI '
          f'{np.percentile(boots, 2.5):.0f}-{np.percentile(boots, 97.5):.0f}')
    print(f'sub-{sub:02d}: per-run best d median {best.median():.0f} ppm (IQR {best.quantile(.25):.0f}-{best.quantile(.75):.0f}); '
          f'mean normalised score by d:', ' '.join(f'{k}:{v:.2f}' for k, v in m.items()))
    print('    peak lag ms (median over runs) at d=0:', lag[0].median(), 'at best d:', np.median([lag.loc[r, best[r]] for r in lag.index]))
alt = d[(d.story != d.run)]
o5 = own[own.d_ppm == 500][['sub', 'run', 'score']].rename(columns={'score': 'own'})
a = alt.merge(o5, on=['sub', 'run'])
a['ratio'] = a.score / a.own
print('mapping: other-story score / own score: median %.3f, max %.3f, n %d' % (a.ratio.median(), a.ratio.max(), len(a)))
print(a.sort_values('ratio').tail(8).to_string())
