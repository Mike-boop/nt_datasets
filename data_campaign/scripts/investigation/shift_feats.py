"""
Low-tier (validator band, cache/ at 64 Hz or native below) checks per group of trials, for a dataset-specific set of
stimulus features (name -> fn(trial) -> (stimulus index, onset delta s) or None):
- cross-validated r (channel mean, 5 folds over trials) vs global stimulus shift (+ = stimulus delayed), causal
  model 0..0.4 s; peak (interpolated);
- cross-validated r at shift 0 with the validator's lags (-0.2..0.6 s);
- wide TRF GFP (lags -0.6..1.0 s) against 30 circular-shift nulls;
- mapping: each held-out trial scored against every distinct stimulus of the group (rank of its own; first feature).

    run(dataset, feats, group_fn, max_shift=1.0, tag='shift_feats')
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402
from cnsp_datasets.validate.models import autocorr, convolve, forward_trf, xcorr  # noqa: E402

STD = (-0.2, 0.6)


def mean_corr(x, p):
    x = x - x.mean(1, keepdims=True)
    p = p - p.mean(1, keepdims=True)
    return float(((x * p).sum(1) / np.sqrt((x ** 2).sum(1) * (p ** 2).sum(1))).mean())


def mapping(trials, xs, ss, fs):
    lags = L.lag_idx(STD, fs)
    names = []
    cand = {}
    for t, s in zip(trials, ss):
        cand.setdefault(t["stim_names"][0], s)
    names = list(cand)
    if len(names) < 2 or len(xs) < 3:
        return None
    ac = [autocorr(s, len(lags)) for s in ss]
    xc = [xcorr(x, s, lags, [0])[0] for x, s in zip(xs, ss)]
    A, X = sum(ac), sum(xc)
    ranks, own, other = [], [], []
    for i, x in enumerate(xs):
        W = forward_trf(A - ac[i], X - xc[i], 1.0)
        rs = []
        for nm in names:
            c = cand[nm]
            n = min(len(c), x.shape[1])
            cc = np.zeros(x.shape[1])
            cc[:n] = c[:n]
            rs.append(mean_corr(x[:, :n], convolve(cc, W, lags, x.shape[1])[:, :n]))
        rs = np.array(rs)
        k = names.index(trials[i]["stim_names"][0])
        ranks.append(int((rs > rs[k]).sum()) + 1)
        own.append(float(rs[k]))
        other.append(float(np.median(np.delete(rs, k))))
    return dict(n_candidates=len(names), ranks=ranks, own_r=own, other_median_r=other)


def run(dataset, feats, group_fn, max_shift=1.0, tag="shift_feats", band=(0.5, 8.0), n_null=30, do_map=True):
    rng = np.random.default_rng(0)
    out_dir = L.R / dataset / "investigation"
    res, arrays = [], {}
    for sub in L.load_cache(dataset, "cache"):
        groups = {}
        for t in sub["trials"]:
            groups.setdefault(group_fn(sub["subject"], t), []).append(t)
        for gname, trials in groups.items():
            if gname is None:
                continue
            chs = trials[0]["ch_names"]
            trials = [t for t in trials if t["ch_names"] == chs]
            fs = trials[0]["fs"]
            g = dict(subject=sub["subject"], group=gname, n_trials=len(trials), fs=fs,
                     hours=sum(t["x"].shape[1] for t in trials) / fs / 3600, feats={})
            for fname, fn in feats.items():
                sel = [(t, fn(t)) for t in trials]
                sel = [(t, kd) for t, kd in sel if kd is not None]
                if len(sel) < 2:
                    continue
                pp = [L.prep(t, k, band, dl) for t, (k, dl) in sel]
                xs, ss = [p[0] for p in pp], [p[1] for p in pp]
                d, r = L.cv_shift_curve(xs, ss, fs, max_shift)
                rm = np.nanmean(r, 0)
                bpk = [L.peak_interp(d, np.nanmean(r[rng.integers(0, len(r), len(r))], 0)) for _ in range(200)]
                _, r0 = L.cv_shift_curve(xs, ss, fs, 0.0, STD)
                f = dict(n=len(xs), r_std=float(np.nanmean(r0)), shift_peak_s=L.peak_interp(d, rm),
                         shift_peak_r=float(np.nanmax(rm)), shift_r0=float(rm[np.argmin(abs(d))]),
                         shift_ci=[float(np.nanpercentile(bpk, 2.5)), float(np.nanpercentile(bpk, 97.5))])
                arrays[f"{sub['subject']}/{gname}/{fname}/cv_r"] = rm
                arrays["cv_d" if fs == 64 else f"cv_d_{fs}"] = d
                if fname == list(feats)[0]:
                    lags = L.lag_idx((-0.6, 1.0), fs)
                    gt, n50, n95 = L.gfp_null(xs, ss, lags, fs, rng, n_null)
                    arrays[f"{sub['subject']}/{gname}/gfp"] = np.stack([gt, n50, n95])
                    arrays["gfp_lags" if fs == 64 else f"gfp_lags_{fs}"] = lags / fs
                    if do_map:
                        f["mapping"] = mapping([t for t, _ in sel], xs, ss, fs)
                g["feats"][fname] = f
            res.append(g)
            print(sub["subject"], gname, {k: (round(v["r_std"], 4), round(1e3 * v["shift_peak_s"])
                                              if np.isfinite(v["shift_peak_s"]) else None)
                                          for k, v in g["feats"].items()}, flush=True)
    (out_dir / f"{tag}.json").write_text(json.dumps(dict(groups=res), indent=1, default=float))
    np.savez_compressed(out_dir / f"{tag}.npz", **arrays)
    return res
