"""Subject-independent backward decoder (day 3, Neuracle) trained on well-tracking pilot subjects at the marker
alignment, applied to whole sessions: per-trial and per-40-s-window lag of the reconstructed envelope vs the story
envelope (+-MAXLAG s), to locate onset offsets in suspect sessions.
usage: decoder_scan.py <day> <maxlag_s> <test subs...>"""
import sys
import numpy as np
import pandas as pd
import mne
from scipy.signal import resample_poly, butter, sosfiltfilt, fftconvolve
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import paths  # noqa: E402  (puts the repository on sys.path)
from cnsp_datasets.datasets.pkueeg2025.adaptor import _decode

R = str(paths.R / "pkueeg2025")
D = f"{R}/download"
FS, LAGS = 64, np.arange(0, 27)  # 0-406 ms
SHIFT = 23  # ms, adaptor default
sos = butter(4, [1, 8], "bandpass", fs=FS, output="sos")
_env = {}


def envelope(story):
    if story not in _env:
        e = sosfiltfilt(sos, resample_poly(np.abs(_decode(f"{D}/stimuli/audio/story-{story:02d}.mp3")), 1, 750))
        _env[story] = (e - e.mean()) / e.std()
    return _env[story]


def session(sub, day):
    base = f"{D}/sub-{sub:02d}/ses-day{day}/eeg/sub-{sub:02d}_ses-day{day}_task-audio"
    raw = mne.io.read_raw_brainvision(base + "_eeg.vhdr", preload=False, verbose="ERROR")
    ch = pd.read_csv(base + "_channels.tsv", sep="\t")
    picks = [i for i, t in enumerate(ch.type) if t == "EEG"]
    step, pad, out = 250000, 2000, []
    for a in range(0, raw.n_times, step):
        lo, hi = max(a - pad, 0), min(a + step + pad, raw.n_times)
        y = raw.get_data(picks=picks, start=lo, stop=hi)
        y = resample_poly(y - y.mean(0), 8, 125, axis=1)
        out.append(y[:, (a - lo) * 8 // 125: (a - lo) * 8 // 125 + step * 8 // 125])
    y = sosfiltfilt(sos, np.concatenate(out, 1), axis=1)
    y = np.clip(y / np.median(y.std(1)), -10, 10)  # robust scale, clip artefacts
    ev = pd.read_csv(base + "_events.tsv", sep="\t")
    ev = ev[ev.trial_type == "speech"].sort_values("onset")
    return y, [((s + SHIFT) * FS / 1000, int(st)) for s, st in zip(ev["sample"], ev.story_id)]


def pearson_scan(e, rec, o, L):
    """Pearson r of z-scored e with rec[o + k: o + k + len(e)] for k = -L..L (nan outside the recording)."""
    n = len(e)
    lo, hi = o - L, o + L + n
    seg = np.full(hi - lo, np.nan)
    a, b = max(lo, 0), min(hi, len(rec))
    seg[a - lo:b - lo] = rec[a:b]
    valid = np.isfinite(seg)
    seg0 = np.where(valid, seg, 0)
    c = fftconvolve(seg0, e[::-1], "valid")
    cs, cs2 = np.concatenate([[0], np.cumsum(seg0)]), np.concatenate([[0], np.cumsum(seg0 ** 2)])
    cv = np.concatenate([[0], np.cumsum(valid)])
    m, m2 = (cs[n:] - cs[:-n]) / n, (cs2[n:] - cs2[:-n]) / n
    r = c / (n * np.sqrt(np.maximum(m2 - m ** 2, 1e-12)))
    r[(cv[n:] - cv[:-n]) < n] = np.nan
    return r


def lagged(y, o, n):
    return np.concatenate([y[:, o + l: o + l + n] for l in LAGS], 0)


day, MAXLAG = int(sys.argv[1]), int(sys.argv[2])
tests = [int(s) for s in sys.argv[3:]]
train = [s for s in range(1, 13) if s not in tests + [1, 11]]  # sub-01/11 day 3 are offset (notes section 14)
XX, Xy = 0, 0
for s in train:
    y, trials = session(s, day)
    for o, st in trials:
        e = envelope(st)
        X = lagged(y, int(round(o)), len(e))
        XX, Xy = XX + X @ X.T, Xy + X @ e
    print("trained on", s, flush=True)
w = np.linalg.solve(XX + 1e-2 * np.trace(XX) / len(XX) * np.eye(len(XX)), Xy)
for s in tests:
    y, trials = session(s, day)
    rec = np.zeros(y.shape[1])
    for j, l in enumerate(LAGS):
        seg = w[j * y.shape[0]:(j + 1) * y.shape[0]] @ y
        rec[: len(rec) - l] += seg[l:]
    if MAXLAG == 0:  # locate every story anywhere in the session, ignoring the markers
        for st in range(1, 51):
            e = envelope(st)
            mid = len(rec) // 2 - len(e) // 2
            r = pearson_scan(e, rec, mid, mid)
            k = np.nanargmax(r)
            z = (r[k] - np.nanmedian(r)) / np.nanstd(r)
            near = [t + 1 for t, (o, s_) in enumerate(trials) if s_ == st]
            print(f"sub-{s:02d} day{day} story {st}: peak r {r[k]:.3f} (z {z:.1f}) at {(mid - mid + k) / FS:.2f} s "
                  f"[marker trial {near}, marker onset {[o / FS for o, s_ in trials if s_ == st]}]", flush=True)
        continue
    rows, curves = [], []
    for i, (o, st) in enumerate(trials):
        e = envelope(st)
        o = int(round(o))
        L = MAXLAG * FS
        lags = np.arange(-L, L + 1)
        r = pearson_scan(e, rec, o, L)
        k = np.nanargmax(r)
        curves.append(r)
        # 40 s windows around the trial's best lag (+-5 s)
        win = []
        for a in range(0, len(e) - 40 * FS + 1, 40 * FS):
            seg = e[a:a + 40 * FS]
            rr = np.nan_to_num(pearson_scan((seg - seg.mean()) / seg.std(), rec, o + a + lags[k], 5 * FS), nan=-1)
            win.append((lags[k] + np.argmax(rr) - 5 * FS) / FS * 1000)
        rows.append(dict(trial=i + 1, story=st, onset_s=o / FS, r0=r[L], best_lag_ms=lags[k] / FS * 1000,
                         r_best=r[k], r_noise_sd=np.nanstd(r), win_lags_ms=" ".join(f"{v:.0f}" for v in win)))
        print(rows[-1], flush=True)
    pooled = np.nanmean(curves, 0)
    k = np.nanargmax(pooled)
    a, b, c = pooled[k - 1:k + 2]
    fine = (lags[k] + 0.5 * (a - c) / (a - 2 * b + c)) / FS * 1000
    print(f"sub-{s:02d} day{day}: pooled peak r {pooled[k]:.3f} at {fine:.1f} ms (r at 0: {pooled[L]:.3f}; "
          f"pooled noise SD {np.nanstd(pooled):.3f})", flush=True)
    np.savez(f"{R}/scratch/decoder_scan_sub-{s:02d}_day{day}_{MAXLAG}s.npz", lags=lags / FS, r=np.array(curves))
    pd.DataFrame(rows).to_csv(f"{R}/scratch/decoder_scan_sub-{s:02d}_day{day}_{MAXLAG}s.tsv", sep="\t", index=False)
