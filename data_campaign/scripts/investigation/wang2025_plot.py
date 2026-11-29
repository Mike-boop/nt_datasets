"""Figures for wang2025_inv.py / wang2025_shift.py (tmp/review/wang2025/investigation/)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402

OUT = L.R / "wang2025" / "investigation"
C = L.C
FC = ("Fz", "FCz", "Cz", "FC1", "FC2")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "font.size": 9})


def main():
    r = json.loads((OUT / "inv.json").read_text())
    z = np.load(OUT / "inv.npz")
    lags, rlags = z["lags"] / 128, z["rlags"] / 128
    rchs = list(z["rchs"])
    fc = [rchs.index(c) for c in FC]
    shift = r["grand_match"]["all"]["peak_s"]
    # 1. waveforms
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    ax = axs[0]
    for k, cond in enumerate(["single-female", "single-male", "mixed"]):
        g = z[f"grand_{cond}"]
        ax.plot(1e3 * lags, np.nanmean(g[fc], 0) / np.nanmax(np.abs(g)), color=C[k], label=cond)
    g = z["ref_att"]
    ax.plot(1e3 * rlags, g[fc].mean(0) / np.abs(g).max(), color="#555555", ls="--", label="fuglsang2018 attended")
    ax.plot(1e3 * (rlags + shift), g[fc].mean(0) / np.abs(g).max(), color="#999999", ls=":",
            label=f"fuglsang2018 shifted +{1e3 * shift:.0f} ms")
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlim(-200, 700)
    ax.set_xlabel("lag (ms)")
    ax.set_title("1-15 Hz TRF, Fz FCz(nearest) Cz FC1 FC2, avg ref, normalised (played sound)", fontsize=8, loc="left")
    ax.legend(fontsize=7, frameon=False)
    # 2. per subject x position
    ax = axs[1]
    rows = r["subjects"]
    subs = sorted({x["subject"] for x in rows}, key=lambda s: int(s))
    for x in rows:
        y = subs.index(x["subject"]) + 0.15 * (x["position"] - 2.5)
        m = x["mix"] if x["condition"] == "mixed" else x["att"]
        ci = m["ci"] or [np.nan, np.nan]
        ax.errorbar(1e3 * m["peak_s"], y, xerr=[[1e3 * (m["peak_s"] - ci[0])], [1e3 * (ci[1] - m["peak_s"])]],
                    fmt="o", ms=2 + 8 * m["peak_r"], color=C[x["position"] - 1], lw=0.7, alpha=0.85)
    for p in range(4):
        ax.plot([], [], "o", color=C[p], label=f"position {p + 1}" + (" (trigger)" if p == 0 else ""))
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_yticks(range(len(subs)), subs)
    ax.set_xlim(-520, 520)
    ax.set_xlabel("offset vs fuglsang2018 (ms; + = onsets late); 60-s segment bootstrap CI")
    ax.set_title("per subject and section (mixed: vs fuglsang mixture TRF)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    # 3. pooled: positions, segments within section
    ax = axs[2]
    p = r["pooled"]
    for k in range(1, 5):
        segs = sorted([g for g in p if g.startswith(f"pos{k}/seg")], key=lambda g: int(g.split("seg")[1]))
        v = [1e3 * p[g]["peak_s"] for g in segs]
        ax.plot(np.arange(len(v)) * 60 + 30, v, "o-", color=C[k - 1], ms=3,
                label=f"pos{k}: {1e3 * p[f'pos{k}']['peak_s']:.0f} ms")
    ax.set_xlabel("segment centre within the section (s)")
    ax.set_ylabel("pooled offset (ms)")
    ax.set_title("residual drift within sections (pooled over subjects)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "trf_offsets.png", dpi=130)
    # 4. low tier r vs shift
    sf = OUT / "shift_feats.json"
    if sf.exists():
        s = json.loads(sf.read_text())["groups"]
        zz = np.load(OUT / "shift_feats.npz")
        d = zz["cv_d"]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, grp in zip(axs, ["single", "mixed"]):
            for k, f in enumerate(["played", "female", "male", "played_plus190ms"]):
                cs = np.array([zz[f"{g['subject']}/{grp}/{f}/cv_r"] for g in s if g["group"] == grp and f in g["feats"]])
                if len(cs) == 0:
                    continue
                m = cs.mean(0)
                ax.plot(1e3 * d, m, color=C[k], label=f"{f} (peak {1e3 * L.peak_interp(d, m):.0f} ms, n={len(cs)})")
            ax.axvline(0, color="#8a8a8a", lw=1)
            ax.set_xlabel("stimulus shift (ms; + = stimulus delayed)")
            ax.set_ylabel("CV r, causal 0-400 ms model")
            ax.set_title(f"0.5-8 Hz r vs shift, {grp} sections", fontsize=9, loc="left")
            ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "r_vs_shift.png", dpi=130)


if __name__ == "__main__":
    main()
