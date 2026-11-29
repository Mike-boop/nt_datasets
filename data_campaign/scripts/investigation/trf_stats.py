"""
Per-trial TRF sufficient statistics (stimulus autocorrelation and EEG-stimulus cross-correlation) of a standardised
copy, for template matching with trf_offset.py. Only these are cached (no EEG copy): one npz per subject.

    python -I trf_stats.py <standardised> <out_dir> [--fs 128] [--band 1,15] [--lags -0.7,1.1] [--subjects 1,5]
        [--onset-delta -0.216] [--halves] [--jobs 2]

Loading as the validator (cnsp_datasets.validate.load): EEG picks, average reference, bads interpolated, resampled
to fs; the attended (else first) audio stimulus as its Hilbert envelope at fs; both band-passed and z-scored.
Variants, each an (ac, xc) pair per trial:
- `shipped`: the standardised alignment;
- `delta` (with --onset-delta d): the stimulus onset moved by d s (d < 0: earlier), i.e. EEG time t paired with
  the envelope at t - d (linear interpolation; samples without a partner dropped). For li2022, d = -0.216 undoes
  the default DNN onset (onset="marker");
- `half1`, `half2` (with --halves): the first and second half of each trial (drift within trials).
The EEG keeps its whole-trial z-scoring in the `delta` and half variants (only the envelope is re-z-scored); this
scales their TRFs slightly, which the correlation-based match ignores.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)

import numpy as np  # noqa: E402
from scipy.stats import zscore  # noqa: E402

from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate.checks import _subject_bads  # noqa: E402
from cnsp_datasets.validate.load import (bandpass, group_by_subject, load_neural, pick_stimulus,  # noqa: E402
                                         resampled, stimulus_feature)
from cnsp_datasets.validate.models import autocorr, xcorr  # noqa: E402


def stats(x, s, lags):
    """Autocorrelation of s at lags 0..L-1 and cross-correlation x/s at the lags, as float32."""
    return autocorr(s, len(lags)).astype(np.float32), xcorr(x, s, lags, [0])[0].astype(np.float32)


def moved(x, s, delta, fs):
    """x and s paired as if the stimulus onset were delta s later (EEG t <-> stimulus t - delta), z-scored."""
    t = np.arange(len(s)) / fs
    keep = (t - delta >= 0) & (t - delta <= t[-1])
    return x[:, keep], zscore(np.interp(t[keep] - delta, t, s))


def trial_stats(rec, bads, args, lags, cache):
    """Statistics of every variant for one trial (None without an audio stimulus)."""
    stim = pick_stimulus(rec)
    if stim is None:
        return None
    raw = load_neural(rec, args.picks, "average", subject_bads=bads)
    x, fs = resampled(raw, args.fs)
    if fs != args.fs:
        raise ValueError(f"native rate {fs} Hz below --fs {args.fs}")
    s = bandpass(stimulus_feature(stim, "low", fs, cache), args.band, fs)
    n = min(x.shape[1], len(s))
    x, s = zscore(bandpass(x, args.band, fs), axis=-1)[:, :n], s[:n]
    out = dict(shipped=stats(x, zscore(s), lags), ch_names=raw.ch_names, n=n)
    if args.onset_delta:
        out["delta"] = stats(*moved(x, s, args.onset_delta, fs), lags)
    if args.halves:
        h = n // 2
        out["half1"] = stats(x[:, :h], zscore(s[:h]), lags)
        out["half2"] = stats(x[:, h:], zscore(s[h:]), lags)
    return out


def one_subject(args, lags, cache, item):
    """Write sub-<subject>.npz with the statistics of all trials of one subject (cache: envelopes, shared)."""
    subject, records = item
    path = Path(args.out_dir) / f"sub-{subject}.npz"
    if path.exists():
        return f"{subject}: cached"
    bads = _subject_bads(records)
    rows = []
    for rec in records:
        try:
            r = trial_stats(rec, bads, args, lags, cache)
        except Exception as e:  # noqa: BLE001 - report and skip the trial
            print(f"{subject} trial {rec.trial}: {e}", flush=True)
            continue
        if r is not None:
            rows.append((rec, r))
    if not rows:
        return f"{subject}: no usable trials"
    chs = rows[0][1]["ch_names"]
    rows = [(rec, r) for rec, r in rows if r["ch_names"] == chs]  # one channel set per subject
    arrays = dict(subject=str(subject), ch_names=np.array(chs), fs=args.fs, band=np.array(args.band), lags=lags,
                  trial=np.array([rec.trial for rec, _ in rows]),
                  session=np.array([str(rec.session) for rec, _ in rows]),
                  condition=np.array([str(rec.condition) for rec, _ in rows]), n=np.array([r["n"] for _, r in rows]),
                  onset_delta=args.onset_delta)
    for v in ("shipped", "delta", "half1", "half2"):
        if v in rows[0][1]:
            arrays[f"ac_{v}"] = np.stack([r[v][0] for _, r in rows])
            arrays[f"xc_{v}"] = np.stack([r[v][1] for _, r in rows])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    return f"{subject}: {len(rows)} trials"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("standardised")
    p.add_argument("out_dir")
    p.add_argument("--fs", type=int, default=128)
    p.add_argument("--band", default="1,15")
    p.add_argument("--lags", default="-0.7,1.1", help="TRF lags (s)")
    p.add_argument("--subjects", help="comma-separated subject ids (default: all)")
    p.add_argument("--picks", default="eeg")
    p.add_argument("--onset-delta", type=float, default=0.0, help="extra variant with the onset moved by this (s)")
    p.add_argument("--halves", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    args.band = tuple(float(v) for v in args.band.split(","))
    lo, hi = (float(v) for v in args.lags.split(","))
    lags = np.arange(round(lo * args.fs), round(hi * args.fs) + 1)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    records = open_source(args.standardised).iter_trials()
    if args.subjects:
        keep = set(args.subjects.split(","))
        records = (r for r in records if str(r.subject) in keep)
    cache = {}
    with ThreadPoolExecutor(args.jobs) as ex:
        for msg in ex.map(partial(one_subject, args, lags, cache), group_by_subject(records).items()):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
