"""
Figures for analyse.py results.

    python -I plot.py <dataset> [--tag analysis] [--refs fuglsang2018,accou2023] [--dnn das2019]

Writes into tmp/review/<dataset>/investigation/:
- offsets_per_subject.png: per-subject offset estimates (fixed reference models, CV r-vs-shift peak, TRF GFP peak,
  template match) with CIs; optional DNN offsets (sign flipped to this convention);
- offsets_per_trial.png: fixed-model per-trial offsets vs trial order, their histogram, and half-trial drift;
- r_vs_shift.png: cross-validated r (causal 0-0.4 s model) vs global stimulus shift, per subject and mean, with
  reference datasets run the same way;
- fixed_model_curves.png: correlation with the reference model's prediction vs shift;
- trf_before_after.png: wide-TRF GFP / null median (subject mean) as shipped and shifted by the estimated offset,
  against the accou2023 / fuglsang2018 curves from the same analysis;
- mapping_features.png: rank of the trial's own stimulus among the subject's stimuli; r per envelope feature.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED = "#333333", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2, "font.size": 9})


def load(dataset, tag):
    base = R / dataset / "investigation"
    p = base / f"{tag}.json"
    if not p.exists():
        return None, None
    return json.loads(p.read_text().replace("NaN", "null")), np.load(base / f"{tag}.npz")


def f(v):
    return np.nan if v is None else float(v)


def offsets_per_subject(res, out, dnn=None):
    subs = res["subjects"]
    names = [str(s["subject"]) for s in subs]
    y = np.arange(len(subs))
    methods = [(k, f"fixed model: {k[6:]}") for k in subs[0] if k.startswith("fixed_")]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(subs) + 1.8))
    i = 0
    for k, lab in methods:
        v = np.array([1e3 * f(s[k]["pooled_peak_s"]) for s in subs])
        ci = np.array([[1e3 * f(c) for c in s[k]["ci"]] for s in subs])
        ax.errorbar(v, y + 0.15 * (i - 1.5), xerr=[v - ci[:, 0], ci[:, 1] - v], fmt="o", ms=4, color=C[i], lw=1,
                    label=lab)
        i += 1
    v = np.array([1e3 * f(s["cv_shift"]["peak_s"]) for s in subs])
    ci = np.array([[1e3 * f(c) for c in s["cv_shift"]["ci"]] for s in subs])
    ax.errorbar(v, y + 0.15 * (i - 1.5), xerr=[v - ci[:, 0], ci[:, 1] - v], fmt="s", ms=4, color=C[i], lw=1,
                label="CV r vs shift peak (0-0.4 s model)")
    i += 1
    v = np.array([1e3 * f(s["wide"]["peak_s"]) for s in subs])
    ax.plot(v, y + 0.15 * (i - 1.5), "^", ms=5, color=C[i], label="wide TRF GFP peak latency (not an offset)")
    if dnn is not None:
        ax.plot(dnn, y, "x", ms=6, color=INK, label="DNN offset (timing.md, sign flipped)")
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, names)
    ax.set_ylabel("subject")
    ax.set_xlabel("ms  (+ = EEG response later than the reference = onsets late)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.set_title("Per-subject offset estimates (bootstrap 95% CI over trials)", fontsize=10, loc="left")
    fig.savefig(out / "offsets_per_subject.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def offsets_per_trial(res, out):
    subs = res["subjects"]
    keys = [k for k in subs[0] if k.startswith("fixed_")]
    src = keys[0] if keys else None
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    if src:
        allv = []
        for j, s in enumerate(subs):
            v = 1e3 * np.array([f(x) for x in s[src]["trial_peaks_s"]])
            allv.append(v)
            axs[0].plot(np.arange(1, len(v) + 1), v, "-o", ms=3, lw=0.8, alpha=0.6, color=C[j % len(C)])
        axs[0].set_xlabel("trial (recording order)")
        axs[0].set_ylabel("offset (ms)")
        axs[0].set_title(f"per-trial offset vs {src[6:]} model", fontsize=9, loc="left")
        a = np.concatenate(allv)
        a = a[np.isfinite(a)]
        axs[1].hist(a, bins=np.linspace(-1000 * res["config"]["max_shift"], 1000 * res["config"]["max_shift"], 61),
                    color=C[0], edgecolor="white")
        axs[1].set_xlabel("offset (ms)")
        axs[1].set_title(f"all trials: median {np.median(a):.0f} ms, IQR {np.percentile(a, 25):.0f}.."
                         f"{np.percentile(a, 75):.0f}", fontsize=9, loc="left")
        d = []
        for s in subs:
            h = 1e3 * np.array(s[src]["half_peaks_s"], float)
            d.append(h[:, 1] - h[:, 0])
        d = np.concatenate(d)
        d = d[np.isfinite(d)]
        axs[2].hist(d, bins=41, color=C[1], edgecolor="white")
        axs[2].set_xlabel("second half - first half (ms)")
        axs[2].set_title(f"within-trial change: median {np.median(d):.0f} ms", fontsize=9, loc="left")
    else:
        for j, s in enumerate(subs):
            v = 1e3 * np.array([f(x) for x in s["cv_shift"]["trial_peaks_s"]])
            axs[0].plot(np.arange(1, len(v) + 1), v, "o", ms=2, alpha=0.5, color=C[j % len(C)])
        a = np.concatenate([1e3 * np.array([f(x) for x in s["cv_shift"]["trial_peaks_s"]]) for s in subs])
        a = a[np.isfinite(a)]
        axs[0].set_title("per-trial CV r-vs-shift peak (own-subject model)", fontsize=9, loc="left")
        axs[0].set_xlabel("trial")
        axs[0].set_ylabel("ms")
        axs[1].hist(a, bins=61, color=C[0], edgecolor="white")
        axs[1].set_title(f"median {np.median(a):.0f} ms, IQR {np.percentile(a, 25):.0f}..{np.percentile(a, 75):.0f}",
                         fontsize=9, loc="left")
        axs[2].axis("off")
    fig.tight_layout()
    fig.savefig(out / "offsets_per_trial.png", dpi=130)
    plt.close(fig)


def r_vs_shift(dataset, res, arr, refs, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    curves = []
    for s in res["subjects"]:
        d = arr[f"{s['subject']}/cv_d"]
        c = np.nanmean(arr[f"{s['subject']}/cv_r"], 0)
        curves.append(c)
        ax.plot(1e3 * d, c, color=C[0], lw=0.6, alpha=0.3)
    m = np.mean(curves, 0)
    ax.plot(1e3 * d, m, color=C[0], lw=2.5, label=f"{dataset} mean (peak {1e3 * d[np.argmax(m)]:.0f} ms)")
    for j, (name, (rr, aa)) in enumerate(refs.items()):
        cc = [np.nanmean(aa[f"{s['subject']}/cv_r"], 0) for s in rr["subjects"]]
        dd = aa[f"{rr['subjects'][0]['subject']}/cv_d"]
        mm = np.mean(cc, 0)
        scale = np.max(m) / np.max(mm)
        ax.plot(1e3 * dd, mm * scale, color=C[j + 1], lw=2, ls="--",
                label=f"{name} mean x{scale:.2f} (peak {1e3 * dd[np.argmax(mm)]:.0f} ms)")
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("stimulus shift d (ms; + = stimulus delayed)")
    ax.set_ylabel("held-out r (channel mean)")
    ax.set_title("Cross-validated r of a 0-0.4 s model vs global stimulus shift", fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(out / "r_vs_shift.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def fixed_curves(res, arr, out):
    keys = [k for k in res["subjects"][0] if k.startswith("fixed_")]
    if not keys:
        return
    fig, axs = plt.subplots(1, len(keys), figsize=(6 * len(keys), 3.6), squeeze=False)
    for ax, k in zip(axs[0], keys):
        means = []
        for s in res["subjects"]:
            d = arr[f"{s['subject']}/{k}_d"]
            c = arr[f"{s['subject']}/{k}_curves"].mean(0)
            means.append(c)
            ax.plot(1e3 * d, c, color=C[0], lw=0.6, alpha=0.35)
        mm = np.mean(means, 0)
        ax.plot(1e3 * d, mm, color=C[1], lw=2.5, label=f"mean (peak {1e3 * d[np.argmax(mm)]:.0f} ms)")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(f"EEG vs {k[6:]} grand-TRF prediction", fontsize=9, loc="left")
        ax.set_xlabel("stimulus shift d (ms)")
        ax.set_ylabel("correlation")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fixed_model_curves.png", dpi=130)
    plt.close(fig)


def mean_wide(res, arr):
    lags = arr[f"{res['subjects'][0]['subject']}/wide_lags"]
    c = np.mean([arr[f"{s['subject']}/wide_gfp"] / arr[f"{s['subject']}/wide_n50"] for s in res["subjects"]], 0)
    n95 = np.mean([arr[f"{s['subject']}/wide_n95"] / arr[f"{s['subject']}/wide_n50"] for s in res["subjects"]], 0)
    return lags, c, n95


def trf_before_after(dataset, res, arr, refs, shift_ms, out):
    lags, c, n95 = mean_wide(res, arr)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, sh, title in ((axs[0], 0.0, "as shipped"), (axs[1], shift_ms, f"shifted by {-shift_ms:+.0f} ms")):
        ax.plot(1e3 * (lags - sh / 1e3), c, color=C[0], lw=2.5, label=dataset)
        ax.plot(1e3 * (lags - sh / 1e3), n95, color=C[0], lw=1, ls=":", label=f"{dataset} null 95%")
        for j, (name, (rr, aa)) in enumerate(refs.items()):
            l2, c2, _ = mean_wide(rr, aa)
            ax.plot(1e3 * l2, 1 + (c2 - 1) * (c.max() - 1) / (c2.max() - 1), color=C[j + 1], lw=1.8, ls="--",
                    label=f"{name} (scaled)")
        ax.axvline(0, color=MUTED, lw=1)
        for v in (50, 100, 200):
            ax.axvline(v, color="#dddddd", lw=0.8)
        ax.set_xlim(-400, 700)
        ax.set_title(f"wide-TRF GFP / null median, {title}", fontsize=9, loc="left")
        ax.set_xlabel("lag (ms)")
    axs[0].set_ylabel("GFP / null median")
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "trf_before_after.png", dpi=130)
    plt.close(fig)


def mapping_features(res, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    ranks = np.concatenate([s["mapping"]["ranks"] for s in res["subjects"] if s["mapping"]["ranks"]] or [[]])
    nc = [s["mapping"]["n_candidates"] for s in res["subjects"]]
    if len(ranks):
        axs[0].hist(ranks, bins=np.arange(0.5, max(nc) + 1.5), color=C[0], edgecolor="white")
        axs[0].set_title(f"rank of own stimulus (1 = best) among {int(np.median(nc))} candidates: "
                         f"{np.mean(ranks == 1):.0%} rank 1, chance {1 / np.median(nc):.0%}", fontsize=9, loc="left")
        axs[0].set_xlabel("rank")
    feats = list(res["subjects"][0]["features_r"])
    vals = np.array([[s["features_r"].get(k, np.nan) for k in feats] for s in res["subjects"]])
    for i in range(len(vals)):
        axs[1].plot(range(len(feats)), vals[i], color=MUTED, lw=0.6, alpha=0.5)
    axs[1].plot(range(len(feats)), np.nanmean(vals, 0), "o-", color=C[1], lw=2.5, label="mean")
    axs[1].set_xticks(range(len(feats)), feats)
    axs[1].axhline(0, color=MUTED, lw=1)
    axs[1].set_ylabel("CV r (-0.2..0.6 s model, shift 0)")
    axs[1].set_title("envelope feature", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "mapping_features.png", dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--tag", default="analysis")
    p.add_argument("--refs", default="fuglsang2018,accou2023")
    p.add_argument("--dnn")
    p.add_argument("--shift-ms", type=float, help="shift for the after panel (default: median fixed-model offset)")
    args = p.parse_args()
    res, arr = load(args.dataset, args.tag)
    out = R / args.dataset / "investigation"
    refs = {}
    for r in args.refs.split(","):
        rr, aa = load(r, "analysis")
        if rr is not None:
            refs[r] = (rr, aa)
    dnn = None
    if args.dnn:
        dnn = -np.array(json.loads((R / "dnn_offsets" / f"{args.dnn}.json").read_text())["subject_offsets_ms"])
        if len(dnn) != len(res["subjects"]):
            dnn = None
    offsets_per_subject(res, out, dnn)
    offsets_per_trial(res, out)
    r_vs_shift(args.dataset, res, arr, refs, out)
    fixed_curves(res, arr, out)
    keys = [k for k in res["subjects"][0] if k.startswith("fixed_")]
    shift = args.shift_ms
    if shift is None:
        shift = (1e3 * np.nanmedian([f(s[keys[0]]["pooled_peak_s"]) for s in res["subjects"]]) if keys else
                 1e3 * np.nanmedian([f(s["cv_shift"]["peak_s"]) for s in res["subjects"]]))
    trf_before_after(args.dataset, res, arr, refs, shift, out)
    mapping_features(res, out)
    print("figures in", out)


if __name__ == "__main__":
    main()
