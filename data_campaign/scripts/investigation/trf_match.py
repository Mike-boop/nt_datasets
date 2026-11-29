"""
Multichannel TRF template match: each subject's 0.5-8 Hz forward TRF (channels x lags, wide lags) is compared with a
reference dataset's grand TRF (validation.json summary low grand_trf, lags -0.14..0.5 s) on the channels in common:
corr(d) = Pearson r between vec(TRF_ref) and vec(TRF_subject at lags_ref + d), |d| <= max_shift. The peak d is the
latency offset (+ = the subject's response later than the reference's = onsets late, if the morphology is the same).
Unlike the GFP template (validator) it uses topography and polarity; unlike prediction scans it is not smeared by the
envelope autocorrelation.
Bootstrap over trials (per subject), per condition, and per block of trials (consistency over the session).

    python -I trf_match.py <dataset> [--max-shift 1.0] [--refs accou2023,fuglsang2018] [--block 5]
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

from analyse import FS, REF_JSON, lag_samples, peak_interp, prep  # noqa: E402
from cnsp_datasets.validate.models import autocorr, xcorr  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def refs(names, window=None):
    out = {}
    for k in names:
        g = json.loads(REF_JSON[k].read_text())["summary"]["low"]["grand_trf"]
        lags_s = np.array(g["lags_s"])
        keep = np.ones(len(lags_s), bool) if window is None else (lags_s >= window[0] - 1e-9) & (lags_s <= window[1] + 1e-9)
        out[k] = dict(ch=list(g["channels"]), trf=np.array(g["trf"])[:, keep],
                      lags=np.round(lags_s[keep] * FS).astype(int))
    return out


def solve(A, X):
    return X @ np.linalg.inv(toeplitz(A) + A[0] * np.eye(len(A)))


def match(trf, lags, chs, ref, max_shift):
    common = [c for c in ref["ch"] if c in chs]
    if len(common) < 8:
        return None, None
    T = trf[[chs.index(c) for c in common]]
    Rf = ref["trf"][[ref["ch"].index(c) for c in common]]
    Rf = (Rf - Rf.mean()).ravel()
    d = np.arange(-round(max_shift * FS), round(max_shift * FS) + 1)
    pos = {l: i for i, l in enumerate(lags)}
    r = np.full(len(d), np.nan)
    for j, dd in enumerate(d):
        idx = [pos.get(l + dd) for l in ref["lags"]]
        if None in idx:
            continue
        v = T[:, idx]
        v = (v - v.mean()).ravel()
        r[j] = v @ Rf / np.sqrt((v @ v) * (Rf @ Rf))
    return d / FS, r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--max-shift", type=float, default=1.0)
    p.add_argument("--refs", default="accou2023,fuglsang2018")
    p.add_argument("--block", type=int, default=5, help="trials per block for the consistency check")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--feature", default="0", help="stimulus index (0 attended) or 'mix'")
    p.add_argument("--tag", default="trf_match")
    p.add_argument("--ref-window", help="lags of the reference TRF used, e.g. -0.05,0.3 (default: all, -0.14..0.5)")
    args = p.parse_args()
    base = R / args.dataset / "investigation"
    rf = refs(args.refs.split(","), None if not args.ref_window else [float(v) for v in args.ref_window.split(",")])
    M = args.max_shift
    lags = lag_samples((-M - 0.2, M + 0.6))
    out, curves = [], {}
    for f in sorted((base / "cache").glob("sub-*.pkl"), key=lambda p: int(p.stem[4:]) if p.stem[4:].isdigit() else p.stem):
        sub = pickle.load(open(f, "rb"))
        trials = sub["trials"]
        if not trials:
            continue
        chs = trials[0]["ch_names"]
        trials = [t for t in trials if t["ch_names"] == chs]
        k = -1 if args.feature == "mix" else int(args.feature)
        if k == -1 and not all(t["mixture"] for t in trials):
            continue
        stats = []
        for t in trials:
            x, s = prep(t, k)
            stats.append((autocorr(s, len(lags)), xcorr(x, s, lags, [0])[0]))
        rng = np.random.default_rng(0)
        res = dict(subject=sub["subject"], n_trials=len(trials))
        for name, ref in rf.items():
            full = solve(sum(a for a, _ in stats), sum(x for _, x in stats))
            d, r = match(full, lags, chs, ref, M)
            if r is None:
                continue
            curves[f"{sub['subject']}/{name}"] = r
            boot = []
            for _ in range(args.n_boot):
                idx = rng.integers(0, len(stats), len(stats))
                boot.append(peak_interp(d, match(solve(sum(stats[i][0] for i in idx), sum(stats[i][1] for i in idx)),
                                                 lags, chs, ref, M)[1]))
            boot = np.array(boot)
            blocks = []
            for b in range(0, len(stats), args.block):
                sel = stats[b:b + args.block]
                blocks.append(peak_interp(d, match(solve(sum(a for a, _ in sel), sum(x for _, x in sel)), lags, chs,
                                                   ref, M)[1]))
            conds = {}
            for c in sorted({t["condition"] for t in trials}):
                sel = [st for st, t in zip(stats, trials) if t["condition"] == c]
                conds[c] = peak_interp(d, match(solve(sum(a for a, _ in sel), sum(x for _, x in sel)), lags, chs,
                                                ref, M)[1])
            res[name] = dict(peak_s=peak_interp(d, r), peak_r=float(np.nanmax(r)), r_at0=float(r[np.argmin(abs(d))]),
                             ci=[float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))],
                             n_boot_nan=int(np.isnan(boot).sum()), blocks_s=blocks, conditions_s=conds)
        out.append(res)
        print(sub["subject"], {n: (round(1e3 * res[n]["peak_s"]), [round(1e3 * c) for c in res[n]["ci"]],
                                   round(res[n]["peak_r"], 2), round(res[n]["r_at0"], 2))
                               for n in rf if n in res}, flush=True)
    (base / f"{args.tag}.json").write_text(json.dumps(dict(config=vars(args), subjects=out), indent=1))
    np.savez_compressed(base / f"{args.tag}.npz", d=d, **curves)
    # figure
    names = [n for n in rf if any(n in s for s in out)]
    fig, axs = plt.subplots(1, len(names) + 1, figsize=(5.2 * (len(names) + 1), 3.8))
    for ax, n in zip(axs, names):
        cs = [curves[f"{s['subject']}/{n}"] for s in out if f"{s['subject']}/{n}" in curves]
        for c in cs:
            ax.plot(1e3 * d, c, color=C[0], lw=0.6, alpha=0.35)
        m = np.nanmean(cs, 0)
        ax.plot(1e3 * d, m, color=C[1], lw=2.5, label=f"mean (peak {1e3 * peak_interp(d, m):.0f} ms)")
        ax.axvline(0, color="#8a8a8a", lw=1)
        ax.set_xlabel("shift d of the subject TRF (ms)")
        ax.set_ylabel("corr with reference TRF")
        ax.set_title(f"{args.dataset} TRF vs {n} grand TRF", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False)
    ax = axs[-1]
    y = np.arange(len(out))
    for j, n in enumerate(names):
        v = np.array([1e3 * s[n]["peak_s"] if n in s else np.nan for s in out])
        ci = np.array([[1e3 * c for c in s[n]["ci"]] if n in s else [np.nan, np.nan] for s in out])
        ax.errorbar(v, y + 0.2 * j, xerr=[v - ci[:, 0], ci[:, 1] - v], fmt="o", ms=4, color=C[j], lw=1, label=n)
        for i, s in enumerate(out):
            if n in s:
                b = 1e3 * np.array(s[n]["blocks_s"], float)
                ax.plot(b, np.full(len(b), i + 0.2 * j), "|", color=C[j], alpha=0.5, ms=6)
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_yticks(y, [str(s["subject"]) for s in out])
    ax.set_xlabel("offset (ms; ticks: blocks of trials)")
    ax.set_title("per subject, bootstrap 95% CI", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(base / f"{args.tag}.png", dpi=130)


if __name__ == "__main__":
    main()
