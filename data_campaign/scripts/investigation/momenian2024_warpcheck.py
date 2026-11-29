"""EEG check of the alignment models. EEG (FC/C channels re mastoid mean, 1-8 Hz, 100 Hz) is sampled on the wav time grid
under: A0 = continuous wav from the first sentence trigger, no stretch; A1 = per-run linear map (robust fit of own
triggers vs template wav times); B = piecewise-linear map between sentence triggers (anchors = template wav times).
Windowed (40 s) and whole-run cross-correlation with the wav envelope; saved per subject."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json, os, numpy as np, scipy.io.wavfile as w, scipy.signal as ss
from scipy.stats import theilslopes
base = str(paths.R / "momenian2024") + "/"
hdr = json.load(open(base + 'hdr.json')); mt = json.load(open(base + 'match.json'))
s = json.load(open(base + 'sent_onsets.json')); on = np.array(s['onsets'])
edges = np.r_[0, np.cumsum([13247845, 13092022, 13283711, 11973510]) / 44100]
run_of = np.searchsorted(edges, on, side='right') - 1
loc = on - edges[run_of]
subs = sorted(hdr)
T = np.array([[np.nan if q is None else q for q in mt[k]['t']] for k in subs])
# template wav time of each sentence trigger: median trigger timeline mapped linearly onto annotation (Theil-Sen)
wav_anchor = np.full(len(on), np.nan)
for r in range(4):
    m = np.where(run_of == r)[0]
    good = [i for i, k in enumerate(subs) if k != 'sub-HK005']
    tm = np.nanmedian(T[good][:, m] - T[good][:, m[:1]], 0)
    sl, ic, _, _ = theilslopes(tm, loc[m])
    wav_anchor[m] = (tm - ic) / sl
np.save(base + 'wav_anchor.npy', wav_anchor)
fs = 100
sos = ss.butter(2, [1, 8], 'bandpass', fs=1000, output='sos'); sos_e = ss.butter(2, [1, 8], 'bandpass', fs=fs, output='sos')
envs = []
for r in range(4):
    sr, x = w.read(base + 'download/stimuli/task-lppHK_run-%d.wav' % (r + 1))
    x = np.abs(x.astype(np.float32)); x = x[: len(x) // 441 * 441].reshape(-1, 441).mean(1)
    envs.append(ss.sosfiltfilt(sos_e, x))
chans = ['FZ', 'FCZ', 'CZ', 'FC1', 'FC2', 'C1', 'C2', 'F1', 'F2']
win, step, maxlag = 40 * fs, 20 * fs, 100
lags = np.arange(-maxlag, maxlag + 1)
def xc(e, y):
    """Normalised cross-correlation, mean over channels; positive lag = EEG after envelope."""
    e = (e - e.mean()) / e.std(); y = (y - y.mean(0)) / y.std(0)
    n = len(e)
    full = np.mean([ss.correlate(y[:, c], e, mode='full', method='fft') for c in range(y.shape[1])], 0) / n
    mid = n - 1
    return full[mid - maxlag: mid + maxlag + 1]
out = {}
for si, sub in enumerate(subs):
    v = hdr[sub]; nb = v['nbchan']
    fdt = base + 'download/%s/eeg/%s_task-lppHK_eeg.fdt' % (sub, sub)
    n_ok = os.path.getsize(fdt) // (4 * nb)
    mm = np.memmap(fdt, dtype='<f4', mode='r', shape=(n_ok, nb))
    idx = [v['labels'].index(c) for c in chans]; mi = [v['labels'].index('M1'), v['labels'].index('M2')]
    y = np.asarray(mm[:, idx], dtype=np.float64) - np.asarray(mm[:, mi], dtype=np.float64).mean(1, keepdims=True)
    y = ss.sosfiltfilt(sos, y, axis=0)
    teeg = np.arange(len(y)) / 1000.
    res = {}
    for r in range(4):
        m = np.where(run_of == r)[0]; t = T[si, m]; ok = np.isfinite(t)
        e = envs[r]; wt = np.arange(len(e)) / fs
        maps = {}
        maps['A0'] = t[ok][0] + (wt - wav_anchor[m][ok][0])
        sl, ic, _, _ = theilslopes(t[ok], wav_anchor[m][ok])
        maps['A1'] = ic + sl * wt
        maps['B'] = np.interp(wt, wav_anchor[m][ok], t[ok], left=np.nan, right=np.nan)
        lo, hi = wav_anchor[m][ok][0], wav_anchor[m][ok][-1]
        maps['B'][wt < lo] = (t[ok][0] + (wt - lo))[wt < lo]; maps['B'][wt > hi] = (t[ok][-1] + (wt - hi))[wt > hi]
        rr = {}
        for name, mp in maps.items():
            valid = (mp >= 1.5) & (mp < teeg[-1] - 1.5)
            if valid.sum() < 60 * fs:
                rr[name] = None; continue
            ys = np.stack([np.interp(mp, teeg, y[:, c]) for c in range(len(chans))], 1)
            whole = xc(e[valid], ys[valid]).tolist()
            wins = []
            for s0 in range(0, len(e) - win, step):
                sl_ = slice(s0, s0 + win)
                wins.append(xc(e[sl_], ys[sl_]).tolist() if valid[sl_].all() else None)
            rr[name] = dict(whole=whole, wins=wins)
        res[r] = rr
    out[sub] = res
    print(sub, 'done', flush=True)
json.dump(dict(lags=(lags / fs).tolist(), res=out), open(base + 'warpcheck.json', 'w'))
