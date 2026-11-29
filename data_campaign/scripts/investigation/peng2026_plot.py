"""Figures for peng2026_inv.py / peng2026_shift.py (tmp/review/peng2026/investigation/)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402

OUT = L.R / "peng2026" / "investigation"
C = L.C
FC = ("Fz", "FCz", "Cz", "FC1", "FC2")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "font.size": 9})


def main():
    r = json.loads((OUT / "inv.json").read_text())
    z = np.load(OUT / "inv.npz")
    lags = z["lags"] / 128
    rlags = z["rlags"] / 128
    rchs = list(z["rchs"])
    pairs = z["pairs"]
    rows = [k for k, (_, j) in enumerate(pairs) if rchs[j] in FC]
    rfc = [rchs.index(c) for c in FC]
    # 1. TRF waveforms
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    ax = axs[0]
    for k, (f, lab) in enumerate([("mean", "mixture (validator)"), ("cued", "cued ear"), ("other", "other ear"),
                                  ("mean_authors", "mixture, authors' onsets")]):
        g = z[f"grand_{f}"]
        w = g[rows].mean(0)
        ax.plot(1e3 * lags, w / np.abs(g).max(), color=C[k], lw=2 if k == 0 else 1.3, label=lab)
    for k, (nm, lab) in enumerate([("ref_att", "fuglsang2018 attended"), ("ref_mix", "fuglsang2018 mixture")]):
        g = z[nm]
        ax.plot(1e3 * rlags, g[rfc].mean(0) / np.abs(g).max(), color="#555555", ls=["--", ":"][k], lw=1.5, label=lab)
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlim(-200, 600)
    ax.set_xlabel("lag (ms)")
    ax.set_title("1-15 Hz TRF, fronto-central (Fz FCz Cz FC1 FC2 / nearest EGI), avg ref, normalised", fontsize=8,
                 loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[1]
    for k, f in enumerate(["mean", "cued", "other"]):
        g = z[f"grand_{f}"]
        gg = np.sqrt((g ** 2).mean(0))
        ax.plot(1e3 * lags, gg / gg.max(), color=C[k], label=f)
    gr = np.sqrt((z["ref_att"] ** 2).mean(0))
    ax.plot(1e3 * rlags, gr / gr.max(), color="#555555", ls="--", label="fuglsang2018 att")
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlim(-200, 600)
    ax.set_title("GFP, normalised", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[2]
    d = z["d"]
    cs = [z[f"curve/{s['subject']}/mean/att"] for s in r["subjects"]]
    for c in cs:
        ax.plot(1e3 * d, c, color=C[0], lw=0.6, alpha=0.35)
    m = np.nanmean(cs, 0)
    ax.plot(1e3 * d, m, color=C[1], lw=2.5, label=f"mean of subjects (peak {1e3 * L.peak(d, m):.0f} ms)")
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlabel("shift of the subject TRF (ms; + = later than fuglsang2018)")
    ax.set_ylabel("corr with fuglsang2018 grand TRF")
    ax.set_title("multichannel match, window -50..300 ms (mixture regressor)", fontsize=8, loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "trf_waveforms.png", dpi=130)
    # 2. per-subject offsets
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.5))
    ax = axs[0]
    subs = r["subjects"]
    y = np.arange(len(subs))
    for j, (f, lab) in enumerate([("mean", "default onsets"), ("mean_authors", "onset='authors'"),
                                  ("cued", "cued ear")]):
        v = np.array([1e3 * s[f"{f}/att"]["peak_s"] for s in subs])
        ci = np.array([[1e3 * c for c in s[f"{f}/att"]["ci"]] if s[f"{f}/att"]["ci"] else [np.nan] * 2 for s in subs])
        pr = np.array([s[f"{f}/att"]["peak_r"] for s in subs])
        ax.errorbar(v, y + 0.25 * j, xerr=[v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor=C[j], lw=0.8, alpha=0.6)
        ax.scatter(v, y + 0.25 * j, s=12 + 60 * pr, color=C[j], label=lab, zorder=3)
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.axhspan(-0.5, 8.5, color="#f3e6d8", zorder=0)
    ax.set_yticks(y, [f"{s['subject']}" for s in subs])
    ax.set_xlabel("1-15 Hz TRF match offset vs fuglsang2018 (ms; dot size = peak corr; bars bootstrap 95% CI)")
    ax.set_title("per subject (shaded: sub-01..09, log/marker onset reconstruction)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax = axs[1]
    p = r["pooled"]
    keys = sorted({k.split("/", 2)[2] for k in p})
    keys = [k for k in ["pos0", "pos1", "meeting", "restaurant", "tv", "all"] if k in keys]
    for j, (grp, f, lab) in enumerate([("s01-08", "mean", "sub-01..08 default"),
                                       ("s01-08", "mean_authors", "sub-01..08 authors"),
                                       ("s10-30", "mean", "sub-10..30 (markers)"), ("s09", "mean", "sub-09"),
                                       ("s09", "mean_authors", "sub-09 authors")]):
        for i, k in enumerate(keys):
            m = p.get(f"{grp}/{f}/{k}")
            if not m:
                continue
            ci = m["ci"] or [np.nan, np.nan]
            ax.errorbar(1e3 * m["peak_s"], i + 0.14 * j, xerr=[[1e3 * (m["peak_s"] - ci[0])], [1e3 * (ci[1] - m["peak_s"])]],
                        fmt="o", color=C[j], ms=3 + 8 * m["peak_r"], lw=1, label=lab if i == 0 else None)
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_yticks(range(len(keys)), ["trials 1-5 of run", "trials 6-10 of run", "meeting", "restaurant", "tv", "all"][:len(keys)])
    ax.set_xlabel("offset (ms), TRF pooled over the group's subjects")
    ax.set_title("pooled over subjects: run position and scene", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "offsets_per_subject.png", dpi=130)
    # 3. low tier: r vs shift and features
    sf = OUT / "shift_feats.json"
    if sf.exists():
        s = json.loads(sf.read_text())["groups"]
        zz = np.load(OUT / "shift_feats.npz")
        fig, axs = plt.subplots(1, 3, figsize=(16, 4))
        ax = axs[0]
        d = zz["cv_d"]
        for k, f in enumerate(["mean", "cued", "other", "mean_authors"]):
            cs = np.array([zz[f"{g['subject']}/all/{f}/cv_r"] for g in s if f in g["feats"]])
            ax.plot(1e3 * d, cs.mean(0), color=C[k], label=f"{f} (peak {1e3 * L.peak_interp(d, cs.mean(0)):.0f} ms)")
        ax.axvline(0, color="#8a8a8a", lw=1)
        ax.set_xlabel("stimulus shift (ms; + = stimulus delayed)")
        ax.set_ylabel("CV r, causal 0-400 ms model (subject mean)")
        ax.set_title("0.5-8 Hz r vs shift", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False)
        ax = axs[1]
        feats = ["mean", "left", "right", "cued", "other", "mean_authors"]
        vals = np.array([[g["feats"][f]["r_std"] for f in feats] for g in s])
        for i, row in enumerate(vals):
            ax.plot(range(len(feats)), row, color="#bbbbbb", lw=0.6)
        ax.plot(range(len(feats)), vals.mean(0), "o-", color=C[0], lw=2)
        ax.set_xticks(range(len(feats)), feats, rotation=20)
        ax.set_ylabel("CV r at shift 0, lags -200..600 ms")
        ax.set_title("regressor comparison per subject", fontsize=9, loc="left")
        ax = axs[2]
        ranks = np.concatenate([g["feats"]["mean"]["mapping"]["ranks"] for g in s if g["feats"]["mean"].get("mapping")])
        n = s[0]["feats"]["mean"]["mapping"]["n_candidates"]
        ax.hist(ranks, bins=np.arange(0.5, n + 1.5), color=C[0])
        ax.axhline(len(ranks) / n, color=C[1], ls="--", label="chance")
        ax.set_xlabel(f"rank of the trial's own scene among {n}")
        ax.set_title(f"mapping test ({len(ranks)} trials; rank 1: {np.mean(ranks == 1):.2f}, chance {1 / n:.2f})",
                     fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "low_tier_features.png", dpi=130)


if __name__ == "__main__":
    main()
