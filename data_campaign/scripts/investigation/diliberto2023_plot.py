"""Figures for diliberto2023_inv.py (tmp/review/diliberto2023/investigation/)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402

OUT = L.R / "diliberto2023" / "investigation"
C = L.C
AGES = ["4mo", "7mo", "11mo", "adults"]
FEATS = ["envelope", "env_deriv_hwr", "visual_motion"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "font.size": 9})


def main():
    s = json.loads((OUT / "shift_feats.json").read_text())["groups"]
    z = np.load(OUT / "shift_feats.npz")
    d = z["cv_d_50"]
    gl = z["gfp_lags_50"]
    fig, axs = plt.subplots(2, 4, figsize=(18, 8))
    summary = {}
    for j, age in enumerate(AGES):
        gs = [g for g in s if g["group"] == age]
        ax = axs[0, j]
        for k, f in enumerate(FEATS):
            cs = np.array([z[f"{g['subject']}/{age}/{f}/cv_r"] for g in gs if f in g["feats"]])
            m = cs.mean(0)
            se = cs.std(0) / np.sqrt(len(cs))
            ax.fill_between(1e3 * d, m - se, m + se, color=C[k], alpha=0.15)
            ax.plot(1e3 * d, m, color=C[k], label=f"{f} (peak {1e3 * L.peak_interp(d, m):.0f} ms)")
            summary[f"{age}/{f}"] = dict(n=len(cs), peak_ms=1e3 * L.peak_interp(d, m), r_peak=float(m.max()),
                                         r_at0=float(m[np.argmin(abs(d))]),
                                         r_std_mean=float(np.mean([g["feats"][f]["r_std"] for g in gs])),
                                         frac_r_std_pos=float(np.mean([g["feats"][f]["r_std"] > 0 for g in gs])))
        ax.axvline(0, color="#8a8a8a", lw=1)
        ax.axhline(0, color="#8a8a8a", lw=0.6)
        ax.set_title(f"{age} (n={len(gs)}): CV r vs stimulus shift, causal 0-400 ms", fontsize=8, loc="left")
        ax.set_xlabel("shift (ms; + = stimulus delayed)")
        ax.legend(fontsize=7, frameon=False)
        ax = axs[1, j]
        G = np.array([z[f"{g['subject']}/{age}/gfp"] for g in gs])  # (n, 3, L)
        ratio = G[:, 0] / G[:, 1]
        ax.plot(1e3 * gl, ratio.mean(0), color=C[0], lw=2, label="GFP / null median (envelope), subject mean")
        ax.plot(1e3 * gl, (G[:, 2] / G[:, 1]).mean(0), color="#999999", ls="--", label="null 95th / median")
        ax.axvline(0, color="#8a8a8a", lw=1)
        ranks = np.concatenate([g["feats"]["envelope"]["mapping"]["ranks"] for g in gs
                                if g["feats"]["envelope"].get("mapping")])
        ncand = np.concatenate([[g["feats"]["envelope"]["mapping"]["n_candidates"]] *
                                len(g["feats"]["envelope"]["mapping"]["ranks"]) for g in gs
                                if g["feats"]["envelope"].get("mapping")])
        summary[f"{age}/mapping"] = dict(n=len(ranks), rank1=float(np.mean(ranks == 1)), chance=float(np.mean(1 / ncand)),
                                         mean_rel_rank=float(np.mean((ranks - 1) / (ncand - 1))))
        ax.set_title(f"{age}: wide TRF GFP; mapping rank1 {np.mean(ranks == 1):.2f} (chance {np.mean(1 / ncand):.2f})",
                     fontsize=8, loc="left")
        ax.set_xlabel("lag (ms)")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "ages_shift_gfp.png", dpi=120)
    # match vs fuglsang
    m = json.loads((OUT / "match.json").read_text())
    zm = np.load(OUT / "match.npz")
    lags, rlags = zm["lags"] / 50, zm["rlags"] / 50
    rchs, pairs = list(zm["rchs"]), zm["pairs"]
    fcp = [(i, j) for i, j in pairs if rchs[j] in ("Fz", "FCz", "Cz", "FC1", "FC2")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    ax = axs[0]
    for k, age in enumerate(AGES):
        g = zm[f"grand/{age}/envelope"]
        w = g[[i for i, _ in fcp]].mean(0)
        ax.plot(1e3 * lags, w / np.abs(w).max(), color=C[k], label=age)
    rf = zm["ref"][[j for _, j in fcp]].mean(0)
    ax.plot(1e3 * rlags, rf / np.abs(rf).max(), color="#555555", ls="--", label="fuglsang2018 (0.5-8 Hz)")
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlim(-400, 700)
    ax.set_xlabel("lag (ms)")
    ax.set_title("0.5-8 Hz envelope TRF, fronto-central (nearest EGI), avg ref, normalised", fontsize=8, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[1]
    for k, age in enumerate(AGES):
        for j, f in enumerate(["envelope", "env_deriv_hwr"]):
            v = m["pooled"][f"{age}/{f}"]
            ci = v["ci"] or [np.nan, np.nan]
            ax.errorbar(1e3 * v["peak_s"], k + 0.2 * j, xerr=[[1e3 * (v["peak_s"] - ci[0])], [1e3 * (ci[1] - v["peak_s"])]],
                        fmt="o", ms=3 + 8 * v["peak_r"], color=C[j], label=f if k == 0 else None)
    ax.set_yticks(range(4), AGES)
    ax.axvline(0, color="#8a8a8a")
    ax.set_xlabel("match offset vs fuglsang2018 (ms; pooled over subjects; dot size = corr)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "match_trf.png", dpi=130)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
