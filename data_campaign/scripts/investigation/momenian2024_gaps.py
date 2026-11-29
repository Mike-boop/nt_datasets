"""Inter-sentence gap = next trigger - (trigger + sentence wav duration), per subject, sentence, Part.
Also: drift (ppm) vs jitter from trigger interval = duration*(1+drift) + gap0 + noise, fitted per subject."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
base = str(paths.R / "momenian2024") + "/"
tab = json.load(open(base + 'v112/sentence_table.json'))
mt = json.load(open(base + 'match.json'))
s = json.load(open(base + 'sent_onsets.json')); keys = np.array(['%d.%03d' % tuple(k) for k in s['order']])
dur = {x['name']: x['n'] / x['sr'] for x in tab}; part = {x['name']: x['part'] for x in tab}
assert set(dur) == set(keys), (len(dur), len(keys))
subs = sorted(mt)
G = {}; allg = []
fig, ax = plt.subplots(2, 1, figsize=(12, 8))
res = {}
for sub in subs:
    t = np.array([np.nan if q is None else q for q in mt[sub]['t']])
    d = np.array([dur[k] for k in keys]); pr = np.array([part[k] for k in keys])
    same = pr[1:] == pr[:-1]
    iv = np.diff(t)[same]; dd = d[:-1][same]
    g = iv - dd
    ok = np.isfinite(g)
    G[sub] = g
    # model: iv = dd*(1+e) + g0  (robust: exclude |g - median| > 0.1 s)
    inl = ok & (np.abs(g - np.nanmedian(g)) < 0.1)
    A = np.c_[dd[inl], np.ones(inl.sum())]
    c, *_ = np.linalg.lstsq(A, iv[inl] - dd[inl], rcond=None)
    rr = iv[inl] - dd[inl] - A @ c
    res[sub] = dict(drift_ppm=c[0] * 1e6, gap0_ms=c[1] * 1e3, jitter_sd_ms=rr.std() * 1e3, gap_med_ms=np.nanmedian(g) * 1e3,
                    gap_min_ms=np.nanmin(g) * 1e3, n_big=int((g[ok] > 0.1).sum()), n_neg=int((g[ok] < -0.002).sum()),
                    big=[(keys[:-1][same][j], round(g[j] * 1e3)) for j in np.where(ok & (g > 0.1))[0]])
    allg.append(g[inl])
    ax[0].plot(g * 1e3, ',', alpha=0.5)
allg = np.concatenate(allg)
ax[0].set_ylim(-40, 80); ax[0].set_ylabel('gap ms'); ax[0].set_xlabel('sentence index (within-Part pairs)')
ax[1].hist(allg * 1e3, bins=np.arange(-20, 60, 1)); ax[1].set_xlabel('gap ms (next trigger - trigger - sentence duration), all subjects')
fig.tight_layout(); fig.savefig(base + 'sentence_gaps.png', dpi=90)
vals, cnt = np.unique(np.round(allg * 1e3), return_counts=True)
print('gap distribution (ms: count):', [(int(v), int(c)) for v, c in zip(vals, cnt) if c > 20])
print('gap percentiles 1/5/50/95/99 ms:', np.round(np.percentile(allg * 1e3, [1, 5, 50, 95, 99]), 1))
dr = np.array([r['drift_ppm'] for r in res.values()]); js = np.array([r['jitter_sd_ms'] for r in res.values()])
print('per-subject drift (ppm, sentence-duration slope): median %.0f, IQR %.0f..%.0f, range %.0f..%.0f' % (np.median(dr), *np.percentile(dr, [25, 75]), dr.min(), dr.max()))
print('per-subject jitter SD ms: median %.1f range %.1f..%.1f' % (np.median(js), js.min(), js.max()))
for sub, r in res.items():
    print(sub, '%7.0f ppm gap0 %5.1f ms sd %4.1f med %5.1f min %6.1f big %d neg %d %s' % (r['drift_ppm'], r['gap0_ms'], r['jitter_sd_ms'], r['gap_med_ms'], r['gap_min_ms'], r['n_big'], r['n_neg'], r['big'][:4]))
json.dump(res, open(base + 'gaps.json', 'w'), default=str)
