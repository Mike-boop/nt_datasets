"""
Broader-band (1-15 Hz, 128 Hz) envelope TRFs of a dataset vs a hardware-aligned reference run the same way
(caches from extract.py with INV_FS=128 INV_BAND=1,15 INV_CACHE=cache128). Sharper components than 0.5-8 Hz, so the
multichannel template match is less cycle-ambiguous.

    python -I hf_trf.py <dataset> <reference> [--max-shift 0.5] [--window -0.05,0.3]

Per subject: TRF (lags -0.2..0.6 s, ridge alpha 1 relative); the reference grand TRF (mean over its subjects, channels
in common); match corr(d) over |d| <= max_shift (peak = offset, + = later than the reference) with a bootstrap over
trials; the reference's own subjects matched leave-one-subject-out as a calibration. Figure hf_trf.png.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402  (also puts the repository on sys.path)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import toeplitz  # noqa: E402
from scipy.stats import zscore  # noqa: E402

from cnsp_datasets.validate.load import bandpass  # noqa: E402
from cnsp_datasets.validate.models import autocorr, xcorr  # noqa: E402

FS, BAND = 128, (1.0, 15.0)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def subject_stats(path, lags):
    sub = pickle.load(open(path, "rb"))
    trials = sub["trials"]
    chs = trials[0]["ch_names"]
    stats = []
    for t in trials:
        if t["ch_names"] != chs:
            continue
        s = t["env_raw"][0].astype(float)
        n = min(t["x"].shape[1], len(s))
        x, s = t["x"][:, :n].astype(float), zscore(bandpass(s, BAND, FS)[:n])
        stats.append((autocorr(s, len(lags)), xcorr(x, s, lags, [0])[0]))
    return sub["subject"], chs, stats


def solve(stats, idx=None):
    idx = range(len(stats)) if idx is None else idx
    A = sum(stats[i][0] for i in idx)
    X = sum(stats[i][1] for i in idx)
    return X @ np.linalg.inv(toeplitz(A) + A[0] * np.eye(len(A)))


def match(trf, chs, ref, ref_chs, lags, win, max_shift):
    common = [c for c in ref_chs if c in chs]
    T = trf[[chs.index(c) for c in common]]
    Rf = ref[[ref_chs.index(c) for c in common]]
    w = (lags >= round(win[0] * FS)) & (lags <= round(win[1] * FS))
    Rv = Rf[:, w]
    Rv = (Rv - Rv.mean()).ravel()
    d = np.arange(-round(max_shift * FS), round(max_shift * FS) + 1)
    out = np.full(len(d), np.nan)
    base = np.where(w)[0]
    for j, dd in enumerate(d):
        idx = base + dd
        if idx[0] < 0 or idx[-1] >= len(lags):
            continue
        v = T[:, idx]
        v = (v - v.mean()).ravel()
        out[j] = v @ Rv / np.sqrt((v @ v) * (Rv @ Rv))
    return d / FS, out


def peak(d, y):
    i = int(np.nanargmax(y))
    return float(d[i])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("reference")
    p.add_argument("--max-shift", type=float, default=0.5)
    p.add_argument("--window", default="-0.05,0.3")
    p.add_argument("--n-boot", type=int, default=200)
    args = p.parse_args()
    win = [float(v) for v in args.window.split(",")]
    M = args.max_shift
    lags = np.arange(round((-0.2 - M) * FS), round((0.6 + M) * FS) + 1)
    lags_s = lags / FS
    ref = [subject_stats(f, lags) for f in sorted((R / args.reference / "investigation" / "cache128").glob("*.pkl"))]
    ref_chs = ref[0][1]
    ref_trfs = {s: solve(st)[[chs.index(c) for c in ref_chs]] for s, chs, st in ref}
    grand = np.mean(list(ref_trfs.values()), 0)
    cal = {}
    for s in ref_trfs:
        g = np.mean([v for k, v in ref_trfs.items() if k != s], 0)
        d, c = match(ref_trfs[s], ref_chs, g, ref_chs, lags, win, M)
        cal[str(s)] = peak(d, c)
    rng = np.random.default_rng(0)
    subs, curves, trfs = [], [], []
    for f in sorted((R / args.dataset / "investigation" / "cache128").glob("*.pkl"),
                    key=lambda q: int(q.stem[4:]) if q.stem[4:].isdigit() else 0):
        s, chs, st = subject_stats(f, lags)
        trf = solve(st)
        d, c = match(trf, chs, grand, ref_chs, lags, win, M)
        boot = [peak(d, match(solve(st, rng.integers(0, len(st), len(st))), chs, grand, ref_chs, lags, win, M)[1])
                for _ in range(args.n_boot)]
        subs.append(dict(subject=s, peak_s=peak(d, c), peak_r=float(np.nanmax(c)), r_at0=float(c[np.argmin(abs(d))]),
                         ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                         boot_frac_within_50ms_of_peak=float(np.mean(np.abs(np.array(boot) - peak(d, c)) <= 0.05))))
        curves.append(c)
        trfs.append(trf[[chs.index(c_) for c_ in ref_chs if c_ in chs]])
        print(subs[-1], flush=True)
    out = R / args.dataset / "investigation"
    mc = np.nanmean(curves, 0)
    summary = dict(reference=args.reference, window=win, calibration_loso_s=cal, mean_curve_peak_s=peak(d, mc),
                   median_subject_peak_s=float(np.median([x["peak_s"] for x in subs])), subjects=subs)
    (out / "hf_trf.json").write_text(json.dumps(summary, indent=1))
    common = [c for c in ref_chs if c in chs]
    fc = [c for c in ("Fz", "FCz", "Cz", "FC1", "FC2") if c in common]
    gd = np.mean(trfs, 0)
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    ax = axs[0]
    ax.plot(1e3 * lags_s, gd[[common.index(c) for c in fc]].mean(0) / np.abs(gd).max(), color=C[0], lw=2.5,
            label=f"{args.dataset} ({len(subs)} subj)")
    ax.plot(1e3 * lags_s, grand[[ref_chs.index(c) for c in fc]].mean(0) / np.abs(grand).max(), color=C[1], lw=2,
            ls="--", label=f"{args.reference} ({len(ref)} subj)")
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.axhline(0, color="#8a8a8a", lw=0.8)
    ax.set_xlim(-200, 600)
    ax.set_xlabel("lag (ms)")
    ax.set_title(f"1-15 Hz TRF, {'+'.join(fc)} (avg ref), normalised", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[1]
    gg = np.sqrt((gd ** 2).mean(0))
    gr = np.sqrt((grand[[ref_chs.index(c) for c in common]] ** 2).mean(0))
    ax.plot(1e3 * lags_s, gg / gg.max(), color=C[0], lw=2.5, label=args.dataset)
    ax.plot(1e3 * lags_s, gr / gr.max(), color=C[1], lw=2, ls="--", label=args.reference)
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlim(-200, 600)
    ax.set_xlabel("lag (ms)")
    ax.set_title("GFP, normalised", fontsize=9, loc="left")
    ax = axs[2]
    for c in curves:
        ax.plot(1e3 * d, c, color=C[0], lw=0.6, alpha=0.35)
    ax.plot(1e3 * d, mc, color=C[1], lw=2.5, label=f"mean (peak {1e3 * peak(d, mc):.0f} ms)")
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlabel("shift of the subject TRF (ms; + = later than reference)")
    ax.set_ylabel("corr with reference grand TRF")
    ax.set_title(f"multichannel match, reference window {win[0]:g}..{win[1]:g} s; LOSO calibration "
                 f"{np.median(list(cal.values())) * 1e3:.0f} ms", fontsize=8, loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "hf_trf.png", dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if k != "subjects"}, indent=1))


if __name__ == "__main__":
    main()
