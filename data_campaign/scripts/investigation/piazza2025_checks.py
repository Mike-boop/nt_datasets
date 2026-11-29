"""piazza2025 checks: design from lengths, wide-lag TRF, trial identity, wav vs authors' envelope, channels.
Usage: piazza2025_checks.py  (writes R/piazza2025/checks/*)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import glob, itertools, json, re
import numpy as np
from pymatreader import read_mat
from scipy.io import wavfile
from scipy.signal import hilbert, resample_poly, butter, sosfiltfilt
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R = str(paths.R / "piazza2025")
D = R + '/download/data_CND'
OUT = R + '/checks'; os.makedirs(OUT, exist_ok=True)
COND = {1: 'L2A', 2: 'NDS', 3: 'Slow_NDS'}; STORY = {1: 'HOLE', 2: 'Love', 3: 'Guerrilla'}
S = json.load(open(R + '/survey.json'))

# canonical envelopes per block from files whose labels fit their EEG lengths
env = {}
for k, r in S.items():
    g, s = k.split('/')
    if not all(85 <= e - n <= 110 for e, n in zip(r['eeg_len'], r['env_len'])): continue
    st = None
    for i, (c, sidx) in enumerate(zip(r['cond'], r['stim'])):
        key = (STORY[sidx], COND[c], i % 5 + 1)
        if key in env: continue
        st = st or read_mat(f'{D}/{g}/dataStim{s}.mat')['stim']
        env[key] = np.asarray(st['data'][0][i], float)
    if len(env) == 45: break
assert len(env) == 45
lens = {k: len(v) for k, v in env.items()}

def designs():
    for cp in itertools.permutations([1, 2, 3]):
        for sp in itertools.permutations([1, 2, 3]):
            yield cp, sp, [(STORY[sp[b]], COND[cp[b]], p) for b in range(3) for p in range(1, 6)]

def fit(eeg_len, slots):
    """Assign EEG trials in order to design slots; stubs (<500) take a slot unmatched. None if impossible."""
    out, j = [], 0
    for n in eeg_len:
        while j < len(slots) and not (n < 500 or 85 <= n - lens[slots[j]] <= 110):
            j += 1
        if j == len(slots): return None
        out.append(None if n < 500 else slots[j]); j += 1
    return out if len(slots) - len(eeg_len) <= 2 else None

assign = {}
for k, r in S.items():
    ok = [(cp, sp, a) for cp, sp, sl in designs() if (a := fit(r['eeg_len'], sl)) is not None]
    labelled = [(STORY[s], COND[c], i % 5 + 1) for i, (c, s) in enumerate(zip(r['cond'], r['stim']))]
    print(k, 'designs fitting:', [(cp, sp) for cp, sp, _ in ok], 'labelled cond', r['cond'][::5], 'stim', r['stim'][::5])
    assign[k] = ok[0][2] if len(ok) == 1 else None
json.dump({k: v for k, v in assign.items()}, open(OUT + '/assign.json', 'w'))

def z(x): x = x - x.mean(0); return x / (x.std(0) + 1e-12)
def lagmat(x, lags):
    X = np.zeros((len(x), len(lags)))
    for i, L in enumerate(lags):
        if L >= 0: X[L:, i] = x[:len(x) - L]
        else: X[:L, i] = x[-L:]
    return X

WIDE = np.arange(-100, 251); SHORT = np.arange(0, 51)
gfp, ident, chk = {}, [], {}
for k, a in assign.items():
    if a is None: continue
    g, s = k.split('/')
    eeg = read_mat(f'{D}/{g}/pre_dataSub{s}.mat')['eeg']['data']
    trials = [(z(np.asarray(e, float)), key) for e, key in zip(eeg, a) if key is not None]
    # channel checks on concatenated data
    X = np.concatenate([t for t, _ in trials])
    sv = np.linalg.svd(X[::5] - X[::5].mean(0), compute_uv=False)
    raw = np.concatenate([np.asarray(e, float) for e, key in zip(eeg, a) if key is not None])
    chk[k] = dict(rank_rel=[float(v) for v in sv[-6:] / sv[0]],
                  mean_over_ch_rel=float(np.std(raw.mean(1)) / np.mean(np.std(raw, 0))))
    # wide TRF on all trials
    XtX = 0; XtY = 0
    for t, key in trials:
        n = min(len(t), lens[key]); L = lagmat(z(env[key])[:n], WIDE)
        XtX = XtX + L.T @ L; XtY = XtY + L.T @ t[:n]
    w = np.linalg.solve(XtX + 1e3 * np.trace(XtX) / len(WIDE) * np.eye(len(WIDE)) * 1e-3, XtY)
    gfp[k] = w.std(1).tolist()
    # trial identity, leave-one-out short TRF
    for i, (t, key) in enumerate(trials):
        A = 0; B = 0
        for j, (u, kj) in enumerate(trials):
            if j == i: continue
            n = min(len(u), lens[kj]); L = lagmat(z(env[kj])[:n], SHORT); A = A + L.T @ L; B = B + L.T @ u[:n]
        W = np.linalg.solve(A + 0.1 * np.trace(A) / len(SHORT) * np.eye(len(SHORT)), B)
        rs = {}
        for cand, e in env.items():
            n = min(len(t), len(e)); P = lagmat(z(e)[:n], SHORT) @ W
            rs[cand] = float(np.mean([np.corrcoef(P[:, c], t[:n, c])[0, 1] for c in range(t.shape[1])]))
        best = max(rs, key=rs.get)
        ident.append(dict(subject=k, trial=i, assigned=list(key), best=list(best), r_assigned=rs[key],
                          r_best_other=max(v for c, v in rs.items() if c != key)))
    print(k, 'ident ok', sum(d['assigned'] == d['best'] for d in ident if d['subject'] == k), '/', len(trials),
          'rank tail', np.round(chk[k]['rank_rel'], 6), 'mean/ch', round(chk[k]['mean_over_ch_rel'], 4), flush=True)
json.dump(dict(gfp=gfp, ident=ident, chk=chk, lags=WIDE.tolist()), open(OUT + '/checks.json', 'w'))

# wav vs authors' envelope lag
sos = butter(2, [1, 8], 'bandpass', fs=100, output='sos')
wl = {}
for p in sorted(glob.glob(R + '/download/STIMULI/Audio/*_16dB.wav')):
    m = re.match(r'(\w+?)_(NDS|Slow_NDS)_p(\d)_16dB', os.path.basename(p)); key = (m[1], m[2], int(m[3]))
    fs, x = wavfile.read(p); x = x.astype(float)
    e = resample_poly(np.abs(hilbert(x)), 1, 441)
    a, b = sosfiltfilt(sos, e), sosfiltfilt(sos, env[key])
    n = min(len(a), len(b)); c = np.correlate(z(a[:n]), z(b[:n]), 'full') / n; lag = int(np.argmax(c)) - (n - 1)
    wl['%s_%s_p%d' % key] = dict(lag_samples=lag, r=float(c.max()), len_wav_100=len(e), len_env=len(env[key]))
json.dump(wl, open(OUT + '/wav_vs_env.json', 'w')); print('wav vs env lags', {k: (v['lag_samples'], round(v['r'], 3)) for k, v in wl.items()})

# figures: wide TRF GFP per subject
fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, g in zip(axs, ['L1L', 'L2L']):
    for k, v in gfp.items():
        if k.startswith(g): ax.plot(WIDE * 10, np.array(v) / np.max(v), lw=.6, alpha=.6)
    ax.axvline(0, c='k', lw=.5); ax.set_title(f'{g}: envelope TRF GFP per subject (sample 0 = audio start)')
    ax.set_xlabel('lag (ms)')
axs[0].set_ylabel('GFP (normalised)'); fig.tight_layout(); fig.savefig(OUT + '/wide_trf_gfp_per_subject.png', dpi=120)
