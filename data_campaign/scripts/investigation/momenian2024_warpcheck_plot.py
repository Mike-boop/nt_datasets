import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
base = str(paths.R / "momenian2024") + "/"
d = json.load(open(base + 'warpcheck.json')); lags = np.array(d['lags']); res = d['res']; subs = sorted(res)
fig, ax = plt.subplots(3, 4, figsize=(16, 11))
for mi, model in enumerate(['A0', 'A1', 'B']):
    for r in range(4):
        W = [res[s][str(r)][model] for s in subs if res[s][str(r)][model] is not None]
        nwin = max(len(w['wins']) for w in W)
        M = np.full((nwin, len(lags)), np.nan)
        for wi in range(nwin):
            rows = [w['wins'][wi] for w in W if wi < len(w['wins']) and w['wins'][wi] is not None]
            if rows: M[wi] = np.mean(rows, 0)
        whole = np.mean([w['whole'] for w in W], 0)
        j = np.argmax(np.abs(whole))
        pk = [lags[np.argmax(np.abs(M[wi]))] for wi in range(nwin) if np.isfinite(M[wi]).all()]
        print('%s run %d: n=%d grand whole-run peak %.2f s (r=%.4f); window peak lags %s' % (model, r + 1, len(W), lags[j], whole[j], np.round(pk, 2).tolist()))
        a = ax[mi, r]; a.imshow(M, aspect='auto', extent=[lags[0], lags[-1], nwin * 20, 0], cmap='RdBu_r', vmin=-np.nanmax(np.abs(M)), vmax=np.nanmax(np.abs(M)))
        a.set_title('%s part %d' % (model, r + 1)); a.set_xlabel('EEG lag (s)')
    ax[mi, 0].set_ylabel('wav time (s)')
fig.tight_layout(); fig.savefig(base + 'warpcheck_models.png', dpi=80)
# per subject whole-run peak (model B), mean over parts
print('per-subject (model B, mean over parts) peak |r| and lag; and A1 at same lag:')
for s in subs:
    wb = [res[s][str(r)]['B']['whole'] for r in range(4) if res[s][str(r)]['B'] is not None]
    wa = [res[s][str(r)]['A1']['whole'] for r in range(4) if res[s][str(r)]['A1'] is not None]
    b = np.mean(wb, 0); a1 = np.mean(wa, 0)
    jb = np.argmax(np.abs(b)); ja = np.argmax(np.abs(a1))
    print(s, 'B peak %.2f s r=%+.4f | A1 peak %.2f s r=%+.4f' % (lags[jb], b[jb], lags[ja], a1[ja]))
