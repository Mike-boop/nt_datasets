"""
Wide offset investigation on the cached low-tier arrays (extract.py): 64 Hz, 0.5-8 Hz envelope models.

    python -I analyse.py <dataset> [--max-shift 1.0] [--subjects 1,2] [--fixed accou2023,fuglsang2018]

Per subject:
- wide TRF (lags -max_shift-0.3 .. max_shift+0.6 s) with a circular-shift null: GFP / null median curve; its peak
  latency, the first lag where GFP > null 95% for >= 3 samples (onset of response), and the lag of the best match of
  the accou2023 / fuglsang2018 templates (validator method, widened to +-max_shift), with bootstrap CIs over trials;
- cross-validated r (5 folds over trials) of a causal model (lags 0..0.4 s) vs a global stimulus shift d in
  +-max_shift; peak and bootstrap CI over trials;
- fixed-model scan (EEG with 10-20/BioSemi names): each trial predicted by a reference dataset's grand TRF
  (channels in common) from the stimulus shifted by d; the d maximising sum_c corr gives an absolute offset per trial
  and per trial half (drift);
- features: attended / unattended / mixture envelope, CV r at shift 0 (standard lags -0.2..0.6);
- mapping test: each held-out trial scored against every distinct stimulus of the subject (rank of its own).
Sign: +d = the EEG fits best with the stimulus delayed by d (response later than expected = onsets late), the
validator's convention (the DNN offsets in timing.md have the opposite sign).
Writes investigation/analysis.json and per-subject arrays analysis.npz.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402  (also puts the repository on sys.path)

import numpy as np  # noqa: E402
from scipy.fft import irfft, rfft  # noqa: E402
from scipy.stats import zscore  # noqa: E402

from cnsp_datasets.validate.load import bandpass  # noqa: E402
from cnsp_datasets.validate.models import autocorr, convolve, forward_trf, score, xcorr  # noqa: E402
from cnsp_datasets.validate.offset import estimate_lag, load_templates  # noqa: E402

FS = 64
STD_LAGS = (-0.2, 0.6)
CAUSAL = (0.0, 0.4)
REF_JSON = {"accou2023": R / "accou2023/run2/validation_all/validation.json",
            "fuglsang2018": R / "fuglsang2018/run2/validation/validation.json"}


def lag_samples(lags):
    return np.arange(round(lags[0] * FS), round(lags[1] * FS) + 1)


def templates():
    """accou2023 template (validator) and a fuglsang2018 one (subject-mean GFP / null median, competing talkers)."""
    t = {"accou2023": load_templates()["accou2023"]["low"]}
    r = json.loads(REF_JSON["fuglsang2018"].read_text())
    lags = np.array(r["subjects"][0]["low"]["lags_s"])
    curve = np.mean([np.array(s["low"]["gfp"]) / np.array(s["low"]["null_gfp_50"]) for s in r["subjects"]], 0)
    t["fuglsang2018"] = dict(lags_s=lags.tolist(), curve=curve.tolist())
    return t


def ref_models():
    out = {}
    for k, p in REF_JSON.items():
        g = json.loads(p.read_text())["summary"]["low"]["grand_trf"]
        out[k] = dict(ch=list(g["channels"]), trf=np.array(g["trf"]), lags=np.round(np.array(g["lags_s"]) * FS).astype(int))
    return out


def prep(trial, k):
    """z-scored neural (C, n) and stimulus k (n,), cut to the shorter (stimuli are not cut by convention)."""
    s = trial["env_raw"][k].astype(float)
    n = min(trial["x"].shape[1], len(s))
    return trial["x"][:, :n].astype(float), zscore(bandpass(s, (0.5, 8.0), FS)[:n])


def gfp(trf):
    return np.sqrt((trf ** 2).mean(-2))


def wide_trf(xs, ss, lags, rng, n_null=30, n_boot=200):
    ac = [autocorr(s, len(lags)) for s in ss]
    shifts = [np.concatenate([[0], rng.integers(5 * FS, len(s) - 5 * FS, n_null)]) if len(s) > 12 * FS
              else np.array([0]) for s in ss]
    xc = [xcorr(x, s, lags, k) for x, s, k in zip(xs, ss, shifts)]
    n_ok = min(len(k) for k in shifts)
    A = sum(ac)
    X = sum(c[:n_ok] for c in xc)
    inv = np.linalg.inv(__import__("scipy.linalg").linalg.toeplitz(A) + A[0] * np.eye(len(A)))
    trf = X @ inv
    g = gfp(trf)
    true, null = g[0], g[1:]
    if len(null) == 0:  # short trials: null from trial-mismatched pairing
        null = g[:1] * np.nan
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(xs), len(xs))
        Ab = sum(ac[i] for i in idx)
        Xb = sum(xc[i][0] for i in idx)
        boot.append(gfp(Xb @ np.linalg.inv(__import__("scipy.linalg").linalg.toeplitz(Ab) + Ab[0] * np.eye(len(Ab)))))
    return trf[0], true, np.nanmedian(null, 0), np.nanpercentile(null, 95, 0), np.array(boot)


def onset_latency(lags_s, g, n95, lo=-0.1):
    above = (g > n95) & (lags_s >= lo)
    for i in range(len(above) - 2):
        if above[i:i + 3].all():
            return float(lags_s[i])
    return np.nan


def curve_stats(lags_s, curve, tpls, max_shift, window_peak=(0.0, 0.5)):
    out = {}
    sel = (lags_s >= window_peak[0]) & (lags_s <= window_peak[1])
    out["peak_s"] = float(lags_s[sel][np.argmax(curve[sel])])
    cfg = dict(window=(-0.04, 0.25), max_shift=max_shift, step=0.002)
    for k, t in tpls.items():
        out[f"tpl_{k}_s"], out[f"tpl_{k}_r"] = estimate_lag(lags_s, curve, np.array(t["lags_s"]), np.array(t["curve"]),
                                                            cfg)
    return out


def cv_shift_curve(xs, ss, max_shift, lags_win=CAUSAL, n_folds=5):
    """Held-out r (channel mean) per trial for a global stimulus shift d (samples, -M..M)."""
    lags = lag_samples(lags_win)
    d = np.arange(-round(max_shift * FS), round(max_shift * FS) + 1)
    ac = [autocorr(s, len(lags)) for s in ss]
    xc = [xcorr(x, s, lags, d) for x, s in zip(xs, ss)]  # (D, C, L)
    sums = [(s.sum(), x.sum(1), (x ** 2).sum(1), x.shape[1]) for x, s in zip(xs, ss)]
    r = np.full((len(xs), len(d)), np.nan)
    for idx in np.array_split(np.arange(len(xs)), min(n_folds, len(xs))):
        train = [i for i in range(len(xs)) if i not in set(idx)]
        if not train:
            continue
        W = forward_trf(sum(ac[i] for i in train), sum(xc[i] for i in train), 1.0)  # (D, C, L)
        for i in idx:
            ssum, sx, sxx, n = sums[i]
            r[i] = score(W, xc[i], ac[i], ssum, sx, sxx, n).mean(-1)
    return d / FS, r


def peak_interp(d, y):
    i = int(np.nanargmax(y))
    if i in (0, len(y) - 1):
        return np.nan
    a, b, c = y[i - 1:i + 2]
    return float(d[i] + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0) * (d[1] - d[0]))


def fixed_scan(x, s, chs, ref, max_shift):
    """Correlation curve (sum over common channels of x_c . pred_c(t - d)) / norms, d in +-max_shift."""
    common = [c for c in ref["ch"] if c in chs]
    if len(common) < 8:
        return None, None
    xi = x[[chs.index(c) for c in common]]
    W = ref["trf"][[ref["ch"].index(c) for c in common]]
    n = x.shape[1]
    pred = convolve(s, W, ref["lags"], n)
    g = irfft((rfft(xi, axis=-1) * np.conj(rfft(pred, axis=-1))).sum(0), n=n)
    d = np.arange(-round(max_shift * FS), round(max_shift * FS) + 1)
    norm = np.sqrt((xi ** 2).sum() * (pred ** 2).sum())
    return d / FS, g[d % n] / norm


def loo_trf(xs, ss, lags, i):
    A = sum(autocorr(s, len(lags)) for j, s in enumerate(ss) if j != i)
    X = sum(xcorr(x, s, lags, [0])[0] for j, (x, s) in enumerate(zip(xs, ss)) if j != i)
    return forward_trf(A, X, 1.0)


def mean_corr(x, p):
    x = x - x.mean(1, keepdims=True)
    p = p - p.mean(1, keepdims=True)
    return float(((x * p).sum(1) / np.sqrt((x ** 2).sum(1) * (p ** 2).sum(1))).mean())


def analyse_subject(sub, args, tpls, refs, rng):
    trials = sub["trials"]
    chs = trials[0]["ch_names"]
    trials = [t for t in trials if t["ch_names"] == chs]
    pairs = [prep(t, 0) for t in trials]
    xs, ss = [p[0] for p in pairs], [p[1] for p in pairs]
    M = args.max_shift
    out = dict(subject=sub["subject"], n_trials=len(xs), n_ch=len(chs), hours=sum(x.shape[1] for x in xs) / FS / 3600,
               trials=[dict(session=t["session"], trial=t["trial"], condition=t["condition"], stim=t["stim_names"][0],
                            dur_s=x.shape[1] / FS) for t, x in zip(trials, xs)])
    arrays = {}
    # wide TRF
    lags = lag_samples((-M - 0.3, M + 0.6))
    lags_s = lags / FS
    trf, g, n50, n95, boot = wide_trf(xs, ss, lags, rng, n_boot=args.n_boot)
    cs = curve_stats(lags_s, g / n50, tpls, M)
    bs = [curve_stats(lags_s, b / n50, tpls, M) for b in boot]
    for k in list(cs):
        if k.endswith("_s"):
            v = np.array([b[k] for b in bs], float)
            cs[k + "_ci"] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if np.isfinite(v).sum() > 10 else None
            cs[k + "_n_edge"] = int((~np.isfinite(v)).sum())
    cs["onset_s"] = onset_latency(lags_s, g, n95)
    out["wide"] = cs
    arrays.update(wide_lags=lags_s, wide_gfp=g, wide_n50=n50, wide_n95=n95, wide_trf=trf.astype(np.float32))
    # CV r vs shift (causal window)
    d, r = cv_shift_curve(xs, ss, M)
    rm = np.nanmean(r, 0)
    pk = peak_interp(d, rm)
    bpk = [peak_interp(d, np.nanmean(r[rng.integers(0, len(r), len(r))], 0)) for _ in range(args.n_boot)]
    out["cv_shift"] = dict(peak_s=pk, peak_r=float(np.nanmax(rm)), r0=float(rm[np.argmin(abs(d))]),
                           ci=[float(np.nanpercentile(bpk, 2.5)), float(np.nanpercentile(bpk, 97.5))],
                           n_boot_edge=int(np.sum(~np.isfinite(bpk))),
                           trial_peaks_s=[peak_interp(d, rt) for rt in r])
    arrays.update(cv_d=d, cv_r=r)
    # fixed reference models
    for name in args.fixed:
        curves, halves = [], []
        for x, s in zip(xs, ss):
            dd, c = fixed_scan(x, s, chs, refs[name], M)
            if c is None:
                break
            curves.append(c)
            h = x.shape[1] // 2
            halves.append([peak_interp(*fixed_scan(x[:, :h], s[:h], chs, refs[name], M)),
                           peak_interp(*fixed_scan(x[:, h:], s[h:], chs, refs[name], M))])
        if not curves:
            continue
        curves = np.array(curves)
        w = np.array([x.shape[1] for x in xs], float)
        pooled = (curves * w[:, None]).sum(0) / w.sum()
        bp = [peak_interp(dd, (curves[i] * w[i, None]).sum(0) / w[i].sum())
              for i in (rng.integers(0, len(curves), len(curves)) for _ in range(args.n_boot))]
        trial_pk = [peak_interp(dd, c) for c in curves]
        halves = np.array(halves, float)
        durs = np.array([x.shape[1] / FS for x in xs])
        drift = 1e6 * (halves[:, 1] - halves[:, 0]) / (durs / 2)
        out[f"fixed_{name}"] = dict(pooled_peak_s=peak_interp(dd, pooled), pooled_peak_corr=float(pooled.max()),
                                    corr_at0=float(pooled[np.argmin(abs(dd))]),
                                    ci=[float(np.nanpercentile(bp, 2.5)), float(np.nanpercentile(bp, 97.5))],
                                    trial_peaks_s=trial_pk, half_peaks_s=halves.tolist(),
                                    drift_ppm_median=float(np.nanmedian(drift)) if np.isfinite(drift).any() else None)
        arrays[f"fixed_{name}_d"], arrays[f"fixed_{name}_curves"] = dd, curves
    # features (standard lags, shift 0): attended, unattended, mixture
    lags_std = lag_samples(STD_LAGS)
    feats = {}
    nstim = min(len(t["env_raw"]) for t in trials)
    labels = ["attended"] + (["unattended"] if nstim >= 2 else []) + (["unattended2"] if nstim >= 4 else [])
    if all(t["mixture"] for t in trials):
        labels = labels[:nstim - 1] + ["mixture"]
    for k, lab in enumerate(labels):
        kk = -1 if lab == "mixture" else k
        pp = [prep(t, kk) for t in trials]
        _, rr = cv_shift_curve([p[0] for p in pp], [p[1] for p in pp], 0.0, STD_LAGS)
        feats[lab] = float(np.nanmean(rr))
    out["features_r"] = feats
    # mapping: held-out trial vs every distinct stimulus of the subject (attended envelopes)
    cand = {}
    for t, s in zip(trials, ss):
        cand.setdefault(t["stim_names"][0], s)
    names = list(cand)
    ranks, own_r, other_r = [], [], []
    if len(names) > 1:
        ac_all = [autocorr(s, len(lags_std)) for s in ss]
        xc_all = [xcorr(x, s, lags_std, [0])[0] for x, s in zip(xs, ss)]
        A_tot, X_tot = sum(ac_all), sum(xc_all)
        for i, (x, s) in enumerate(zip(xs, ss)):
            W = forward_trf(A_tot - ac_all[i], X_tot - xc_all[i], 1.0)
            rs = []
            for nm in names:
                c = cand[nm]
                n = min(len(c), x.shape[1])
                cc = np.zeros(x.shape[1])
                cc[:n] = c[:n]
                rs.append(mean_corr(x[:, :n], convolve(cc, W, lags_std, x.shape[1])[:, :n]))
            rs = np.array(rs)
            own = names.index(trials[i]["stim_names"][0])
            ranks.append(int((rs > rs[own]).sum()) + 1)
            own_r.append(float(rs[own]))
            other_r.append(float(np.median(np.delete(rs, own))))
    out["mapping"] = dict(n_candidates=len(names), ranks=ranks, own_r=own_r, other_median_r=other_r)
    return out, arrays


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--max-shift", type=float, default=1.0)
    p.add_argument("--subjects")
    p.add_argument("--fixed", default="")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--tag", default="analysis")
    args = p.parse_args()
    args.fixed = [f for f in args.fixed.split(",") if f]
    base = R / args.dataset / "investigation"
    tpls, refs = templates(), ref_models()
    files = sorted((base / "cache").glob("sub-*.pkl"))
    if args.subjects:
        keep = {f"sub-{s}.pkl" for s in args.subjects.split(",")}
        files = [f for f in files if f.name in keep]
    results, arrays = [], {}
    for f in files:
        with open(f, "rb") as fh:
            sub = pickle.load(fh)
        if not sub["trials"]:
            continue
        rng = np.random.default_rng(0)
        res, arr = analyse_subject(sub, args, tpls, refs, rng)
        results.append(res)
        for k, v in arr.items():
            arrays[f"{sub['subject']}/{k}"] = v
        w = res["wide"]
        print(f"{sub['subject']}: n={res['n_trials']} peak {w['peak_s']:.3f} onset {w['onset_s']} tplA "
              f"{w['tpl_accou2023_s']} tplF {w['tpl_fuglsang2018_s']} cv {res['cv_shift']['peak_s']} "
              + " ".join(f"{k} {res[k]['pooled_peak_s']}" for k in res if k.startswith("fixed_"))
              + f" feats {res['features_r']}", flush=True)
    (base / f"{args.tag}.json").write_text(json.dumps(dict(config=vars(args), subjects=results), indent=1,
                                                      default=lambda o: None if o is None else float(o)))
    np.savez_compressed(base / f"{args.tag}.npz", **arrays)


if __name__ == "__main__":
    main()
