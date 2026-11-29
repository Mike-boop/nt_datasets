"""
Latency offset of a dataset's TRFs against a reference dataset's grand TRF (multichannel template match), from the
per-trial statistics of trf_stats.py, with consistency splits.

    python -I trf_offset.py <stats_dir> <ref_stats_dir> <out_dir> [--name li2022] [--ref-name fuglsang2018]
        [--window -0.05,0.3] [--max-shift 0.5] [--n-boot 200] [--block 8] [--groups "A=1-8;B=9-17"]
        [--delta-label marker] [--condition-tokens fL,fR]

Match (as hf_trf.py): Pearson r between the reference grand TRF (mean of its subjects' TRFs; channels in common,
names matched case-insensitively; lags in --window) and the subject's TRF read at the same lags + d,
|d| <= --max-shift; offset = parabolic peak.
d > 0: the dataset's response comes d later than the reference's (the stated onset is earlier than the sound, or
the response is slower), the sign of docs/VALIDATION.md (offset).
Reported: per subject and variant (trf_stats.py `shipped`, `delta`) with a bootstrap CI over trials; pooled (peak
of the subject-mean curve, bootstrap CI over subjects); for `shipped` also per subject group, per block of --block
trial positions, per condition token (trials whose condition contains it) and per trial half (half1 / half2; drift
in ppm), each pooled over subjects; the reference's own
subjects matched leave-one-subject-out (calibration). Ridge alpha 1 (relative to the stimulus power).
Writes <out_dir>/<name>_trf_offset.json and two figures (<name>_trf_waveforms.png, <name>_trf_offsets.png).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mne.channels import make_standard_montage  # noqa: E402
from scipy.linalg import solve_toeplitz  # noqa: E402

C = {"shipped": "#2a78d6", "delta": "#eb6834", "ref": "#333333", "muted": "#8a8a8a", "half": "#1baf7a"}
FRONTO_CENTRAL = ("Fz", "FCz", "Cz", "FC1", "FC2")
MIN_CI = 11  # finite bootstrap values needed for a CI
# channel names matched case-insensitively (Neuroscan 'FZ', 'FP1' = 'Fz', 'Fp1'): spelled as in standard_1005
STANDARD = {c.upper(): c for c in make_standard_montage("standard_1005").ch_names}


def load(stats_dir):
    """The trf_stats.py npz files of a folder, as dicts, in subject order."""
    out = []
    for f in sorted(Path(stats_dir).glob("sub-*.npz"), key=lambda q: (len(q.stem), q.stem)):
        with np.load(f) as z:
            out.append({k: z[k] for k in z.files})
        out[-1]["ch_names"] = np.array([STANDARD.get(str(c).upper(), str(c)) for c in out[-1]["ch_names"]])
    return out


def solve(sub, variant, idx=None, alpha=1.0):
    """Ridge TRF (channels x lags) from the summed statistics of the trials idx (default all)."""
    ac, xc = sub[f"ac_{variant}"].astype(float), sub[f"xc_{variant}"].astype(float)
    if idx is not None:
        ac, xc = ac[idx], xc[idx]
    a = ac.sum(0)
    a[0] += alpha * a[0]
    return solve_toeplitz(a, xc.sum(0).T).T


def match(trf, lags, pairs, ref, ref_lags, win, max_shift, fs):
    """corr(d) of ref[ref ch, lags in win] with trf[ch, same lags + d] (multichannel, mean removed), |d| <= max."""
    ti, ri = [p[0] for p in pairs], [p[1] for p in pairs]
    w = (ref_lags >= round(win[0] * fs)) & (ref_lags <= round(win[1] * fs))
    rv = ref[ri][:, w]
    rv = (rv - rv.mean()).ravel()
    pos = {int(v): i for i, v in enumerate(lags)}
    d = np.arange(-round(max_shift * fs), round(max_shift * fs) + 1)
    out = np.full(len(d), np.nan)
    for j, dd in enumerate(d):
        idx = [pos.get(int(v) + dd) for v in ref_lags[w]]
        if None in idx:
            continue
        v = trf[ti][:, idx]
        v = (v - v.mean()).ravel()
        out[j] = v @ rv / np.sqrt((v @ v) * (rv @ rv))
    return d / fs, out


def peak(d, y):
    """Parabolic-refined lag of the maximum (NaN at the search edge or for an all-NaN curve)."""
    if not np.isfinite(y).any():
        return np.nan
    i = int(np.nanargmax(y))
    if i in (0, len(y) - 1) or not np.isfinite(y[i - 1:i + 2]).all():
        return np.nan
    a, b, c = y[i - 1:i + 2]
    den = a - 2 * b + c
    return float(d[i] + (0.5 * (a - c) / den if den < 0 else 0.0) * (d[1] - d[0]))


def ci(values):
    """95% percentile interval of the finite values, None if fewer than MIN_CI."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) >= MIN_CI else None


def pooled(d, curves, rng, n_boot):
    """Peak of the mean curve and its bootstrap CI over the curves (subjects)."""
    curves = np.asarray(curves)
    boot = [peak(d, np.nanmean(curves[rng.integers(0, len(curves), len(curves))], 0)) for _ in range(n_boot)]
    return dict(peak_s=peak(d, np.nanmean(curves, 0)), ci=ci(boot), n=len(curves))


def parse_groups(spec):
    """'A=1-8;B=9-17' -> {'A': {'1', ..., '8'}, ...} (subject ids as strings)."""
    out = {}
    for part in filter(None, (spec or "").split(";")):
        name, ranges = part.split("=")
        ids = set()
        for r in ranges.split(","):
            lo, _, hi = r.partition("-")
            ids |= {str(k) for k in range(int(lo), int(hi or lo) + 1)}
        out[name] = ids
    return out


def fc_mean(trf, chs):
    """Mean over the fronto-central channels present (all channels if none is)."""
    idx = [chs.index(c) for c in FRONTO_CENTRAL if c in chs] or list(range(len(chs)))
    return trf[idx].mean(0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stats_dir")
    p.add_argument("ref_stats_dir")
    p.add_argument("out_dir")
    p.add_argument("--name", default="dataset")
    p.add_argument("--ref-name", default="reference")
    p.add_argument("--window", default="-0.05,0.3")
    p.add_argument("--max-shift", type=float, default=0.5)
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--block", type=int, default=8, help="trial positions per block")
    p.add_argument("--groups", help="subject groups, e.g. 'A=1-8;B=9-17'")
    p.add_argument("--delta-label", default="onset moved", help="legend label of the `delta` variant")
    p.add_argument("--condition-tokens", help="comma-separated substrings of the condition names, pooled per token")
    args = p.parse_args()
    win = [float(v) for v in args.window.split(",")]
    rng = np.random.default_rng(0)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    refs = load(args.ref_stats_dir)
    ref_lags, fs = refs[0]["lags"], int(refs[0]["fs"])
    ref_chs = [c for c in refs[0]["ch_names"] if all(c in r["ch_names"] for r in refs)]  # in every reference
    ref_trfs = {}
    for r in refs:
        chs = list(r["ch_names"])
        ref_trfs[str(r["subject"])] = solve(r, "shipped")[[chs.index(c) for c in ref_chs]]
    grand = np.mean(list(ref_trfs.values()), 0)
    self_pairs = [(i, i) for i in range(len(ref_chs))]
    calibration = {}
    for s, trf in ref_trfs.items():
        g = np.mean([v for k, v in ref_trfs.items() if k != s], 0)
        calibration[s] = peak(*match(trf, ref_lags, self_pairs, g, ref_lags, win, args.max_shift, fs))

    subs = load(args.stats_dir)
    variants = [v for v in ("shipped", "delta") if f"ac_{v}" in subs[0]]
    rows, curves, trfs, d = [], {v: [] for v in variants}, {v: [] for v in variants}, None
    splits = {"half1": [], "half2": []}
    group_ids = parse_groups(args.groups)
    blocks, groups = {}, {g: [] for g in group_ids}
    tokens = {k: [] for k in (args.condition_tokens.split(",") if args.condition_tokens else [])}
    common = [c for c in ref_chs if all(c in s["ch_names"] for s in subs)]  # for the pooled waveforms
    for sub in subs:
        chs, lags = list(sub["ch_names"]), sub["lags"]
        pairs = [(chs.index(c), i) for i, c in enumerate(ref_chs) if c in chs]
        n_tr = len(sub["trial"])
        row = dict(subject=str(sub["subject"]), n_trials=n_tr, n_channels=len(pairs))
        for v in variants:
            trf = solve(sub, v)
            d, c = match(trf, lags, pairs, grand, ref_lags, win, args.max_shift, fs)
            boot = [peak(d, match(solve(sub, v, rng.integers(0, n_tr, n_tr)), lags, pairs, grand, ref_lags, win,
                                  args.max_shift, fs)[1]) for _ in range(args.n_boot)]
            row[v] = dict(peak_s=peak(d, c), peak_r=float(np.nanmax(c)), r_at0=float(c[np.argmin(abs(d))]),
                          ci=ci(boot))
            curves[v].append(c)
            trfs[v].append(trf[[chs.index(x) for x in common]])
        if "ac_half1" in sub:
            for h in ("half1", "half2"):
                splits[h].append(match(solve(sub, h), lags, pairs, grand, ref_lags, win, args.max_shift, fs)[1])
        order = np.argsort(sub["trial"])  # blocks of trial positions; a last short block counts like a full one
        row["blocks_s"] = []
        for b in range(0, n_tr, args.block):
            c = match(solve(sub, "shipped", order[b:b + args.block]), lags, pairs, grand, ref_lags, win,
                      args.max_shift, fs)[1]
            blocks.setdefault(b // args.block + 1, []).append(c)
            row["blocks_s"].append(peak(d, c))
        for k in tokens:
            sel = np.flatnonzero([k in str(c) for c in sub["condition"]])
            if len(sel):
                tokens[k].append(match(solve(sub, "shipped", sel), lags, pairs, grand, ref_lags, win, args.max_shift,
                                       fs)[1])
        for g, ids in group_ids.items():
            if row["subject"] in ids:
                groups[g].append(curves["shipped"][-1])
        rows.append(row)
        print(row["subject"], {v: round(1e3 * row[v]["peak_s"], 1) for v in variants}, flush=True)

    summary = dict(name=args.name, reference=args.ref_name, n_reference_subjects=len(refs), window_s=win,
                   max_shift_s=args.max_shift, fs=fs, band=[float(x) for x in subs[0]["band"]],
                   onset_delta_s=float(subs[0]["onset_delta"]), calibration_loso_s=calibration,
                   sign="d > 0: response later than the reference's (stated onset earlier than the sound)")
    for v in variants:
        summary[v] = pooled(d, curves[v], rng, args.n_boot)
        summary[v]["median_subject_peak_s"] = float(np.nanmedian([r[v]["peak_s"] for r in rows]))
    summary["groups"] = {g: pooled(d, c, rng, args.n_boot) for g, c in groups.items() if c}
    summary["blocks"] = {str(b): pooled(d, c, rng, args.n_boot) for b, c in blocks.items()}
    summary["conditions"] = {k: pooled(d, c, rng, args.n_boot) for k, c in tokens.items() if c}
    if splits["half1"]:
        summary["halves"] = {h: pooled(d, splits[h], rng, args.n_boot) for h in splits}
        h = summary["halves"]
        h1, h2 = np.asarray(splits["half1"]), np.asarray(splits["half2"])
        diff = [peak(d, np.nanmean(h2[i], 0)) - peak(d, np.nanmean(h1[i], 0))
                for i in (rng.integers(0, len(subs), len(subs)) for _ in range(args.n_boot))]
        half_s = np.mean([np.mean(s["n"]) for s in subs]) / fs / 2
        h["late_minus_early_s"] = h["half2"]["peak_s"] - h["half1"]["peak_s"]
        h["late_minus_early_ci"] = ci(diff)
        h["drift_ppm"] = 1e6 * h["late_minus_early_s"] / half_s
    summary["subjects"] = rows
    (out / f"{args.name}_trf_offset.json").write_text(json.dumps(summary, indent=1))

    labels = {"shipped": "as standardised", "delta": args.delta_label}
    # figure 1: waveforms
    lag_ms = 1e3 * subs[0]["lags"] / fs
    ref_ms = 1e3 * ref_lags / fs
    g_ref = grand[[ref_chs.index(c) for c in common]]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for v in variants:
        m = np.mean(trfs[v], 0)
        axs[0].plot(lag_ms, fc_mean(m, common) / np.abs(m).max(), color=C[v], lw=2.2,
                    label=f"{args.name} {labels[v]} ({len(subs)} subj)")
        gfp = np.sqrt((m ** 2).mean(0))
        axs[1].plot(lag_ms, gfp / gfp.max(), color=C[v], lw=2.2, label=f"{args.name} {labels[v]}")
    axs[0].plot(ref_ms, fc_mean(g_ref, common) / np.abs(g_ref).max(), color=C["ref"], lw=1.8, ls="--",
                label=f"{args.ref_name} ({len(refs)} subj)")
    gr = np.sqrt((g_ref ** 2).mean(0))
    axs[1].plot(ref_ms, gr / gr.max(), color=C["ref"], lw=1.8, ls="--", label=args.ref_name)
    for t in trfs["shipped"]:
        y = fc_mean(t, common)
        axs[2].plot(lag_ms, y / np.abs(y).max(), color=C["shipped"], lw=0.7, alpha=0.4)
    axs[2].plot(ref_ms, fc_mean(g_ref, common) / np.abs(fc_mean(g_ref, common)).max(), color=C["ref"], lw=1.8,
                ls="--", label=args.ref_name)
    fc = "+".join(c for c in FRONTO_CENTRAL if c in common) or "all channels"
    titles = [f"{summary['band'][0]:g}-{summary['band'][1]:g} Hz TRF, {fc} (avg ref), normalised",
              "GFP, normalised", f"per subject, {labels['shipped']} (thin)"]
    for ax, t in zip(axs, titles):
        ax.axvline(0, color=C["muted"], lw=1)
        ax.axhline(0, color=C["muted"], lw=0.6)
        ax.set_xlim(-200, 600)
        ax.set_xlabel("lag (ms)")
        ax.set_title(t, fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"{args.name}_trf_waveforms.png", dpi=130)
    plt.close(fig)

    # figure 2: match curves, per subject, consistency
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    ax = axs[0]
    for v in variants:
        for c in curves[v]:
            ax.plot(1e3 * d, c, color=C[v], lw=0.6, alpha=0.3)
        ax.plot(1e3 * d, np.nanmean(curves[v], 0), color=C[v], lw=2.5,
                label=f"{labels[v]}: mean peak {1e3 * summary[v]['peak_s']:.0f} ms")
    ax.axvline(0, color=C["muted"], lw=1)
    ax.set_xlabel("shift d of the subject TRF (ms; + = later than reference)")
    ax.set_ylabel(f"corr with {args.ref_name} grand TRF")
    ax.set_title(f"multichannel match, window {win[0]:g}..{win[1]:g} s", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[1]
    y = np.arange(len(rows))
    for j, v in enumerate(variants):
        pk = np.array([1e3 * r[v]["peak_s"] for r in rows])
        lo = np.array([1e3 * r[v]["ci"][0] if r[v]["ci"] else np.nan for r in rows])
        hi = np.array([1e3 * r[v]["ci"][1] if r[v]["ci"] else np.nan for r in rows])
        ax.errorbar(pk, y + 0.2 * j, xerr=[pk - lo, hi - pk], fmt="o", ms=4, lw=1, color=C[v], label=labels[v])
    cal = 1e3 * np.array([v for v in calibration.values() if np.isfinite(v)])
    if cal.size:
        ax.axvspan(cal.min(), cal.max(), color=C["muted"], alpha=0.2, lw=0, label=f"{args.ref_name} LOSO range")
    ax.axvline(0, color=C["muted"], lw=1)
    ax.set_yticks(y, [r["subject"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("offset (ms), 95% CI over trials")
    ax.set_title("per subject", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[2]
    items = [("all", summary["shipped"])] + [(f"group {g}", s) for g, s in summary["groups"].items()]
    items += [(f"trials {(int(b) - 1) * args.block + 1}-{int(b) * args.block}", s)
              for b, s in summary["blocks"].items()]
    items += [(f"condition *{k}*", s) for k, s in summary["conditions"].items()]
    if "halves" in summary:
        items += [("first half of trials", summary["halves"]["half1"]), ("second half", summary["halves"]["half2"])]
    for i, (lab, s) in enumerate(items):
        lo, hi = (1e3 * np.array(s["ci"])) if s["ci"] else (np.nan, np.nan)
        pk = 1e3 * s["peak_s"]
        ax.errorbar([pk], [i], xerr=[[pk - lo], [hi - pk]], fmt="o", ms=5, lw=1.2, color=C["shipped"])
    if cal.size:
        ax.axvspan(cal.min(), cal.max(), color=C["muted"], alpha=0.2, lw=0)
    ax.axvline(0, color=C["muted"], lw=1)
    ax.set_yticks(range(len(items)), [lab for lab, _ in items])
    ax.invert_yaxis()
    ax.set_xlabel("pooled offset (ms), 95% CI over subjects")
    ax.set_title(f"consistency ({labels['shipped']})", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / f"{args.name}_trf_offsets.png", dpi=130)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != "subjects"}, indent=1))


if __name__ == "__main__":
    main()
