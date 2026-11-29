"""Robust sentence-trigger matching: LCS on codes (pass 1); timing check against the cross-subject template (pass 2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json, numpy as np
base = str(paths.R / "momenian2024") + "/"
hdr = json.load(open(base + 'hdr.json'))
s = json.load(open(base + 'sent_onsets.json')); keys = [tuple(k) for k in s['order']]; on = np.array(s['onsets'])
codes = [str(k[1]) for k in keys]
edges = np.r_[0, np.cumsum([13247845, 13092022, 13283711, 11973510]) / 44100]
run_of = np.searchsorted(edges, on, side='right') - 1
def lcs(a, b):
    n, m = len(a), len(b)
    L = np.zeros((n + 1, m + 1), np.int32)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i, j] = L[i + 1, j + 1] + 1 if a[i] == b[j] else max(L[i + 1, j], L[i, j + 1])
    i = j = 0; pairs = []
    while i < n and j < m:
        if a[i] == b[j]: pairs.append((i, j)); i += 1; j += 1
        elif L[i + 1, j] >= L[i, j + 1]: i += 1
        else: j += 1
    return pairs
subs = sorted(hdr)
EV = {}; T1 = np.full((len(subs), len(codes)), np.nan)
for si, sub in enumerate(subs):
    ev = [(e[0], (e[1] - 1) / 1000.) for e in hdr[sub]['events']]
    EV[sub] = ev
    for i, j in lcs([c for c, _ in ev], codes):
        T1[si, j] = ev[i][1]
T2 = T1.copy(); flags = {}
for r in range(4):
    m = np.where(run_of == r)[0]
    rel = T1[:, m] - np.nanmedian(T1[:, m] - np.nanmedian(T1[:, m] - T1[:, m[:1]], 0), 1, keepdims=True)
    tmpl = np.nanmedian(T1[:, m] - T1[:, m[:1]], 0)
    for si, sub in enumerate(subs):
        off = np.nanmedian(T1[si, m] - tmpl)
        ec = [c for c, _ in EV[sub]]; et = np.array([t for _, t in EV[sub]])
        new = np.full(len(m), np.nan)
        for q, j in enumerate(m):
            p = off + tmpl[q]
            cand = [(abs(et[i] - p), et[i]) for i in range(len(ec)) if ec[i] == codes[j] and abs(et[i] - p) < 1.5]
            if cand: new[q] = min(cand)[1]
        changed = np.sum(~np.isclose(new, T1[si, m], equal_nan=True))
        if np.isfinite(new).sum() < np.isfinite(T1[si, m]).sum() - 5:
            flags.setdefault(sub, []).append('run %d: timing check fails for %d of %d (kept LCS)' % (r + 1, np.isnan(new).sum(), len(m)))
            continue
        if changed:
            flags.setdefault(sub, []).append('run %d: %d triggers changed by timing check' % (r + 1, changed))
        T2[si, m] = new
out = {}
for si, sub in enumerate(subs):
    miss = [keys[j] for j in np.where(~np.isfinite(T2[si]))[0]]
    out[sub] = dict(t=[None if not np.isfinite(x) else float(x) for x in T2[si]], missing=miss, flags=flags.get(sub, []))
    if miss or sub in flags:
        print(sub, 'missing', miss, flags.get(sub, ''))
json.dump(out, open(base + 'match.json', 'w'))
print('all others: 535/535 matched')
