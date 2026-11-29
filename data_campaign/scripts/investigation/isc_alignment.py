"""
Stimulus-free alignment check: relative onset offsets between subjects who heard the same sound, from the lag of
the inter-subject cross-correlation of their EEG.

Generic entry point (any dataset, no stimulus needed):
    from isc_alignment import Trial, prepare, run
    trials = [Trial(subject, key, *prepare(raw_or_array, sfreq, ch_names=...), condition=...), ...]
    result = run(trials, band=(1, 8), exclude=("Fp1", "Fp2"))   # dict: summary, subjects, trials, curves
`key` names the sound a trial heard (same key = same sound, starting at sample 0 of the trial). `prepare` takes an
mne Raw (EEG channels only; bads are interpolated) or a (channels x time) array with its sfreq, and returns
(data, fs, channel names): 0.5-40 Hz, average reference, 100 Hz. Channels common to all trials are used.

Method, per trial: band-pass, robust z-score per channel, clip. Spatial filters: correlated-component analysis
(CorrCA), leave-one-subject-out over all keys (a subject's filters never see its own data). For subject s and key k
the first `ncomp` components of s are cross-correlated with those of the mean of the other subjects, summed over
components, in `block`-s blocks; the peak lag (parabolic) of the summed curve is the offset, its 95% CI a bootstrap
over blocks. Pooled over keys per subject; first vs second half of every trial gives the drift.

Sign: offset > 0 = the subject's EEG response comes later than the group's (its sound started later relative to
its trial onset). `offset_ms` is against the mean of the other subjects; `offset_rel_ms` is rescaled to the
whole group and re-centred on the median (injected shifts come back there as +shift). A latency common to all
subjects is invisible.

Nulls: (1) mismatched sound: subject s on key k against the group mean on a different key (derangements, pooled
like the real curves); (2) circular shift of the subject's data by >= 10 s.

CLI on an isc_cache.py cache:
python -I isc_alignment.py <cache dir> <out.json> [--band 1 8] [--exclude Fp1,Fp2] [--ncomp 3] [--maxlag 2]
       [--block 20] [--clip 4] [--shrink 0.2] [--min-subjects 5] [--inject-ms 0] [--inject-frac 0.25] [--seed 0]
       [--nboot 1000] [--nnull 50] [--curves out.npz] [--condition REGEX] [--keys REGEX]
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from scipy.linalg import eigh
from scipy.signal import correlate

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the checkout this script is in
from cnsp_datasets.preprocess.pipeline import bandpass_array  # noqa: E402

FS = 100.0


@dataclass
class Trial:
    subject: str
    key: str
    x: np.ndarray  # channels x time, as returned by prepare()
    fs: float
    ch_names: list
    condition: str = ""


def prepare(x, sfreq=None, ch_names=None, fs=FS):
    """0.5-40 Hz, bads interpolated, average reference, resampled to fs: (array, fs, channel names).
    x: mne Raw, or a (channels x time) array with sfreq (wrapped in a RawArray, so both take the same path)."""
    if hasattr(x, "get_data"):
        raw = x.copy().load_data(verbose="ERROR")
    else:
        x = np.asarray(x, float)
        names = list(ch_names or [f"ch{i}" for i in range(len(x))])
        raw = mne.io.RawArray(x, mne.create_info(names, sfreq, "eeg"), verbose="ERROR")
    raw.filter(0.5, 40.0, verbose="ERROR")
    if raw.info["bads"]:
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR").resample(fs, verbose="ERROR")
    return raw.get_data().astype(np.float32), fs, list(raw.ch_names)


def by_key(trials, band, clip, min_subjects, exclude=()):
    """{key: {subject: band-passed, robust-z, clipped array}} on the common channels, cut to each key's shortest
    trial; keys heard by fewer than min_subjects dropped."""
    fs = trials[0].fs
    if any(t.fs != fs for t in trials):
        raise ValueError("all trials must have the same rate (use prepare)")
    names = [c for c in trials[0].ch_names if c not in exclude and all(c in t.ch_names for t in trials)]
    data = defaultdict(dict)
    for t in trials:
        if t.subject in data[t.key]:
            raise ValueError(f"{t.subject} has key {t.key} twice")
        x = bandpass_array(t.x[[t.ch_names.index(c) for c in names]].astype(float), fs, *band, 4)
        med = np.median(x, axis=1, keepdims=True)
        mad = np.maximum(1.4826 * np.median(np.abs(x - med), axis=1, keepdims=True), 1e-12)
        data[t.key][t.subject] = np.clip((x - med) / mad, -clip, clip)
    out = {}
    for key, subs in data.items():
        if len(subs) >= min_subjects:
            n = min(x.shape[1] for x in subs.values())
            out[key] = {s: x[:, :n] for s, x in subs.items()}
    return out, fs, names


def inject(data, fs, ms, frac, seed):
    """Delay the EEG of a random fraction of subjects by `ms` (zero-padded at the start)."""
    subs = sorted({s for d in data.values() for s in d})
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(subs, max(1, round(frac * len(subs))), replace=False).tolist())
    n = round(ms * fs / 1000)
    for d in data.values():
        for s in chosen:
            if s in d and n:
                x = np.zeros_like(d[s])
                x[:, n:] = d[s][:, :-n]
                d[s] = x
    return chosen


def corrca_loo(data, ncomp, shrink):
    """Leave-one-subject-out CorrCA filters {subject: (channels x ncomp)} and their eigenvalues."""
    stats = {}
    for key, subs in data.items():
        total = sum(subs.values())
        stats[key] = (total @ total.T, {s: (x @ x.T, total @ x.T) for s, x in subs.items()})
    filters, evals = {}, {}
    for s in sorted({s for d in data.values() for s in d}):
        rw = rt = 0
        for css, per in stats.values():
            rw = rw + sum(c for t, (c, _) in per.items() if t != s)
            if s in per:
                cxx, csx = per[s]
                rt = rt + css - csx - csx.T + cxx
            else:
                rt = rt + css
        rb = rt - rw
        rw = (1 - shrink) * rw + shrink * np.trace(rw) / len(rw) * np.eye(len(rw))
        w, v = eigh(rb, rw)
        filters[s], evals[s] = v[:, ::-1][:, :ncomp], w[::-1][:ncomp]
    return filters, evals


def blocks(y, g, m, nb):
    """Per-block cross-products c_b(tau) = sum_t y(t) g(t + tau), tau = -m..m samples, and block energies."""
    n = y.shape[1]
    edges = np.linspace(0, n, max(1, n // nb) + 1).astype(int)
    gp = np.pad(g, ((0, 0), (m, m)))
    c, ey, eg = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        c.append(sum(correlate(gp[k, a:b + 2 * m], y[k, a:b], mode="valid") for k in range(len(y))))
        ey.append((y[:, a:b] ** 2).sum())
        eg.append((g[:, a:b] ** 2).sum())
    return np.array(c), np.array(ey), np.array(eg)


def peak(r, dt):
    """Peak lag (s, parabolic) and height of each row of r (lags centred on 0); a vectorised
    align/scan.py:peak_offset, for the bootstrap."""
    r = np.atleast_2d(r)
    i = np.clip(r.argmax(1), 1, r.shape[1] - 2)
    rows = np.arange(len(r))
    y0, y1, y2 = r[rows, i - 1], r[rows, i], r[rows, i + 1]
    den = y0 - 2 * y1 + y2
    frac = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0)
    return (i + frac - (r.shape[1] - 1) / 2) * dt, y1


def curve(c, ey, eg):
    """Normalised cross-correlation from block sums."""
    return c.sum(0) / np.sqrt(ey.sum() * eg.sum())


def estimate(c, ey, eg, dt, nboot, rng):
    """Offset (ms; > 0 = later than the group), peak r, 95% bootstrap CI over blocks."""
    lag, h = peak(curve(c, ey, eg), dt)
    idx = rng.integers(0, len(c), (nboot, len(c)))
    lb, _ = peak(c[idx].sum(1) / np.sqrt(ey[idx].sum(1) * eg[idx].sum(1))[:, None], dt)
    lo, hi = np.percentile(-1000 * lb, [2.5, 97.5])
    return {"offset_ms": float(-1000 * lag[0]), "ci_ms": [float(lo), float(hi)], "peak_r": float(h[0])}


def zscore(x, null):
    """(x - mean) / SD of the null; NaN when the null has no spread (e.g. only two keys)."""
    return float((x - null.mean()) / null.std()) if null.std() > 0 else float("nan")


def pooled(parts):
    """Concatenate the blocks of several (c, ey, eg) parts."""
    return tuple(np.concatenate(p) for p in zip(*parts))


def run(trials, band=(1.0, 8.0), exclude=(), ncomp=3, maxlag=2.0, block=20.0, clip=4.0, shrink=0.2, min_subjects=5,
        inject_ms=0.0, inject_frac=0.25, seed=0, nboot=1000, nnull=50, verbose=True):
    """Offsets per subject (pooled over keys) and per trial; see the module docstring."""
    rng = np.random.default_rng(seed)
    data, fs, names = by_key(trials, band, clip, min_subjects, exclude)
    cond = {(t.subject, t.key): t.condition for t in trials}
    injected = inject(data, fs, inject_ms, inject_frac, seed) if inject_ms else []
    filters, evals = corrca_loo(data, ncomp, shrink)
    m, nb, dt = round(maxlag * fs), round(block * fs), 1 / fs
    keys = sorted(data)
    subjects = sorted({s for d in data.values() for s in d})
    proj = {k: {s: filters[s].T @ x for s, x in d.items()} for k, d in data.items()}
    totals = {k: sum(d.values()) for k, d in data.items()}
    # mean of the other subjects on each key, through s's filters
    group = {s: {k: filters[s].T @ ((totals[k] - d.get(s, 0)) / (len(d) - (s in d))) for k, d in data.items()}
             for s in subjects}

    per_trial, per_sub, curves, trial_null = [], {}, {}, []
    for s in subjects:
        mine = [k for k in keys if s in data[k]]
        parts, first, second = [], [], []
        for k in mine:
            c, ey, eg = blocks(proj[k][s], group[s][k], m, nb)
            parts.append((c, ey, eg))
            h = len(c) // 2
            first.append((c[:h], ey[:h], eg[:h]))
            second.append((c[h:], ey[h:], eg[h:]))
            per_trial.append({"subject": s, "key": k, "condition": cond[(s, k)],
                              "duration_s": proj[k][s].shape[1] / fs, **estimate(c, ey, eg, dt, nboot, rng)})
        est = estimate(*pooled(parts), dt, nboot, rng)
        e1, e2 = estimate(*pooled(first), dt, nboot, rng), estimate(*pooled(second), dt, nboot, rng)
        sep = np.mean([data[k][s].shape[1] / fs / 2 for k in mine])
        null_mm, null_cs = [], []
        for _ in range(nnull if len(mine) > 1 else 0):
            perm = rng.permutation(mine)
            while np.any(perm == np.array(mine)):  # derangement: every trial against another sound
                perm = rng.permutation(mine)
            mm, cs = [], []
            for k, k2 in zip(mine, perm):
                y, g2 = proj[k][s], group[s][k2]
                n = min(y.shape[1], g2.shape[1])
                mm.append(blocks(y[:, :n], g2[:, :n], m, nb))
                trial_null.append(peak(curve(*mm[-1]), dt)[1][0])
                shift = rng.integers(round(10 * fs), max(round(10 * fs) + 1, y.shape[1] - round(10 * fs)))
                cs.append(blocks(np.roll(y, shift, axis=1), group[s][k], m, nb))
            null_mm.append(peak(curve(*pooled(mm)), dt)[1][0])
            null_cs.append(peak(curve(*pooled(cs)), dt)[1][0])
        null_mm, null_cs = np.array(null_mm), np.array(null_cs)
        per_sub[s] = {**est, "n_trials": len(mine), "injected": s in injected, "first_half": e1, "second_half": e2,
                      "drift_ppm": float((e2["offset_ms"] - e1["offset_ms"]) / 1000 / sep * 1e6)}
        if len(null_mm):
            per_sub[s].update({"null_mismatch_p95": float(np.percentile(null_mm, 95)),
                               "null_circ_p95": float(np.percentile(null_cs, 95)),
                               "z_mismatch": zscore(est["peak_r"], null_mm), "z_circ": zscore(est["peak_r"], null_cs)})
        curves[s] = curve(*pooled(parts))
        if verbose:
            print(s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in per_sub[s].items()
                      if k not in ("first_half", "second_half")}, flush=True)

    p95 = float(np.percentile(trial_null, 95)) if trial_null else None
    for t in per_trial:
        t["above_trial_null_p95"] = p95 is not None and t["peak_r"] > p95
    # each offset is against the mean of the others: o_s - mean(o_t, t != s) = o_s N / (N - 1) - sum(o) / (N - 1),
    # so (N - 1) / N * offset, re-centred on the median, is the offset against the whole group (a common gauge)
    n = len(per_sub)
    scale = (n - 1) / n
    centre = np.median([scale * v["offset_ms"] for v in per_sub.values()])
    for v in per_sub.values():
        v["offset_rel_ms"] = float(scale * v["offset_ms"] - centre)
        v["ci_rel_ms"] = [float(scale * c - centre) for c in v["ci_ms"]]
    off = np.array([v["offset_rel_ms"] for v in per_sub.values()])
    summary = {"n_subjects": len(per_sub), "n_keys": len(keys), "channels": names, "fs": fs,
               "params": dict(band=list(band), exclude=list(exclude), ncomp=ncomp, maxlag=maxlag, block=block,
                              clip=clip, shrink=shrink, min_subjects=min_subjects, inject_ms=inject_ms,
                              inject_frac=inject_frac, seed=seed, nboot=nboot, nnull=nnull),
               "injected_subjects": injected,
               "corrca_eigenvalues_median": np.median([evals[s] for s in subjects], axis=0).tolist(),
               "offset_ms_median": float(np.median(off)), "offset_ms_sd": float(off.std(ddof=1)),
               "offset_ms_mad": float(1.4826 * np.median(np.abs(off - np.median(off)))),
               "ci_width_ms_median": float(np.median([np.diff(v["ci_ms"])[0] for v in per_sub.values()])),
               "peak_r_median": float(np.median([v["peak_r"] for v in per_sub.values()])),
               "trial_null_mismatch_p95": p95}
    if trial_null:
        summary["null_mismatch_p95_median"] = float(np.median([v["null_mismatch_p95"] for v in per_sub.values()]))
    return {"summary": summary, "subjects": per_sub, "trials": per_trial,
            "curves": {"lags_s": np.arange(-m, m + 1) * dt, "subjects": list(curves),
                       "curves": np.array(list(curves.values()))}}


def load_cache(cache: Path):
    """Trials from an isc_cache.py directory."""
    trials = []
    for f in sorted(cache.glob("*.npz")):
        z = np.load(f)
        trials.append(Trial(str(z["subject"]), str(z["key"]), z["data"], float(z["fs"]), list(z["ch_names"]),
                            str(z["condition"])))
    return trials


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--band", type=float, nargs=2, default=[1.0, 8.0])
    ap.add_argument("--exclude", type=lambda v: v.split(","), default=[],
                    help="channels to leave out, e.g. Fp1,Fp2 (eye artefacts)")
    ap.add_argument("--ncomp", type=int, default=3)
    ap.add_argument("--maxlag", type=float, default=2.0)
    ap.add_argument("--block", type=float, default=20.0)
    ap.add_argument("--clip", type=float, default=4.0)
    ap.add_argument("--shrink", type=float, default=0.2)
    ap.add_argument("--min-subjects", type=int, default=5)
    ap.add_argument("--inject-ms", type=float, default=0.0)
    ap.add_argument("--inject-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--nnull", type=int, default=50)
    ap.add_argument("--curves", type=Path, help="save the pooled curves per subject (npz)")
    ap.add_argument("--condition", default=".*", help="use only trials whose condition matches this regex")
    ap.add_argument("--keys", default=".*", help="use only trials whose key matches this regex")
    a = vars(ap.parse_args())
    cache, out, curves_path = a.pop("cache"), a.pop("out"), a.pop("curves")
    only, keys = a.pop("condition"), a.pop("keys")
    res = run([t for t in load_cache(cache) if re.fullmatch(only, t.condition) and re.fullmatch(keys, t.key)], **a)
    curves = res.pop("curves")
    res["summary"]["cache"] = str(cache)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    if curves_path:
        np.savez(curves_path, **curves)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
