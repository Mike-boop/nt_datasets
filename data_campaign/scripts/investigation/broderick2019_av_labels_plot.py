"""
Figures and summary numbers for the broderick2019_av label check (broderick2019_av_labels.py results in <work>).

usage: python -I broderick2019_av_labels_plot.py <work> <figure dir>
Writes the figures (onset, trf, trf_subjects, signatures, isc_topo, mapping) to <figure dir> and summary.json
to <work>.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402

CONDS = ("A", "V", "AV")
COL = {"A": "#1f77b4", "V": "#d62728", "AV": "#2ca02c"}
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 2), (1, 2), (0, 1)]  # (subject condition, others' condition)
SE15 = 1 / np.sqrt(15)  # SE of the mean of 15 unit-variance run z


def clusters(pos):
    """Fronto-central and occipital channel masks from head coordinates (m)."""
    x, y, z = pos.T
    return {"FC": (np.abs(x) < 0.04) & (y > -0.01) & (y < 0.06) & (z > 0.09), "OCC": (y < -0.08) & (z < 0.06)}


def info(names, pos):
    mont = mne.channels.make_dig_montage(dict(zip(names, pos)), coord_frame="head")
    return mne.create_info(list(names), 128.0, "eeg").set_montage(mont)


def topo(ax, v, inf, vlim=None):
    mne.viz.plot_topomap(v, inf, axes=ax, show=False, contours=0, vlim=vlim or (-np.abs(v).max(), np.abs(v).max()))


def fig_onset(work, figs, pos, inf, summ):
    d = np.load(work / "onset.npz")
    t, cl = d["t"], clusters(pos)
    times = (0.1, 0.2, 0.45)
    fig = plt.figure(figsize=(11, 6.5))
    for k, name in enumerate(("FC", "OCC")):
        ax = fig.add_subplot(2, 4, 4 * k + 1)
        for c in CONDS:
            a = d[f"avg_{c}"][:, cl[name]].mean(1) * 1e6
            m, se = a.mean(0), a.std(0) / np.sqrt(len(a))
            ax.plot(t, m, color=COL[c], label=c)
            ax.fill_between(t, m - se, m + se, color=COL[c], alpha=.2)
        ax.axhline(0, color="k", lw=.5)
        ax.set(title=f"trial onset, {name} cluster", xlabel="time from trial start (s)", ylabel="µV")
        ax.legend(fontsize=7)
    # topographies: rows = latency, columns = condition
    for k, tt in enumerate(times):
        i = int(round(tt * 128))
        lim = max(np.abs(np.median(d[f"avg_{c}"], 0)[:, i]).max() for c in CONDS) * 1e6
        for j, c in enumerate(CONDS):
            ax = fig.add_axes([0.30 + 0.23 * j, 0.68 - 0.31 * k, 0.2, 0.25])
            topo(ax, np.median(d[f"avg_{c}"], 0)[:, i] * 1e6, inf, (-lim, lim))
            ax.set_title(f"{c}, {int(tt * 1000)} ms (±{lim:.1f} µV)", fontsize=8)
    fig.suptitle(f"broderick2019_av: response to trial onset, {len(d['subjects'])} subjects, "
                 "mean ± SE (traces), median (maps); 0-20 Hz, average reference, first 16 ms as baseline", fontsize=9)
    fig.savefig(figs / "onset.png", dpi=110)
    plt.close(fig)
    oj = json.loads((work / "onset.json").read_text())
    summ["onset"] = {"confusion": oj["confusion"], "n_misclassified": len(oj["misclassified"]),
                     "misclassified": oj["misclassified"]}
    # per-subject mean responses: each condition mean nearest its own LOSO template?
    sm = oj["subject_means"]
    summ["onset"]["subject_means_correct"] = {c: sum(int(np.argmax(v[c]) == CONDS.index(c)) for v in sm.values())
                                              for c in CONDS}
    amp = {}
    for name, (lo, hi), sgn in (("FC_N1", (0.08, 0.14), -1), ("OCC_late", (0.35, 0.55), 1)):
        ii = (t >= lo) & (t <= hi)
        amp[name] = {c: np.round(d[f"avg_{c}"][:, cl[name.split("_")[0]]][:, :, ii].mean((1, 2)) * 1e6,
                                 2).tolist() for c in CONDS}
    summ["onset"]["cluster_amp_uV_per_subject"] = amp


def trf_arrays(work):
    d = np.load(work / "trf.npz")
    subs = list(d["subjects"])
    g = lambda s, c, k: d[f"{s}|{c}|{k}"]  # noqa: E731
    return d, subs, g


def fig_trf(work, figs, pos, inf, summ):
    d, subs, g = trf_arrays(work)
    lags, cl = d["lags"], clusters(pos)
    fig = plt.figure(figsize=(11, 6.5))
    for k, name in enumerate(("FC", "OCC")):
        ax = fig.add_subplot(2, 4, 4 * k + 1)
        for c in CONDS:
            w = np.array([g(s, c, "w")[:, cl[name]].mean(1) for s in subs])
            m, se = w.mean(0), w.std(0) / np.sqrt(len(w))
            ax.plot(lags, m, color=COL[c], label=c)
            ax.fill_between(lags, m - se, m + se, color=COL[c], alpha=.2)
        ax.axhline(0, color="k", lw=.5)
        ax.axvline(0, color="k", lw=.5)
        ax.set(title=f"word-onset TRF, {name}", xlabel="lag (s)", ylabel="weight (z units)")
        ax.legend(fontsize=7)
    # topographies: CV r gain over the mismatched-text null, and TRF weights at 0.1-0.25 s
    gain = {c: np.array([g(s, c, "r_true").mean(0) - g(s, c, "r_null").mean((0, 1)) for s in subs]) for c in CONDS}
    for j, c in enumerate(CONDS):
        ax = fig.add_axes([0.30 + 0.23 * j, 0.55, 0.2, 0.35])
        v = gain[c].mean(0)
        mne.viz.plot_topomap(v, inf, axes=ax, show=False, contours=0, cmap="Reds", vlim=(0, v.max()))
        ax.set_title(f"{c}: CV r - null r (0-{v.max():.3f})", fontsize=8)
    ii = (lags >= 0.1) & (lags <= 0.25)
    for j, c in enumerate(CONDS):
        w = np.array([g(s, c, "w")[ii].mean(0) for s in subs]).mean(0)
        ax = fig.add_axes([0.30 + 0.23 * j, 0.1, 0.2, 0.35])
        topo(ax, w, inf)
        ax.set_title(f"{c}: TRF weight 100-250 ms", fontsize=8)
    fig.suptitle(f"broderick2019_av: content-word onset TRFs (1-8 Hz, leave-one-run-out), grand mean of "
                 f"{len(subs)} subjects", fontsize=9)
    fig.savefig(figs / "trf.png", dpi=110)
    plt.close(fig)

    # per subject: gain in FC and OCC with the subject's null p95 (mismatched texts)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    out = {}
    rng = np.random.default_rng(0)
    for ax, name in zip(axs, ("FC", "OCC")):
        out[name] = {}
        for j, c in enumerate(CONDS):
            tr = np.array([g(s, c, "r_true")[:, cl[name]].mean() for s in subs])
            nl = [g(s, c, "r_null")[:, :, cl[name]].mean(-1) for s in subs]  # runs x 14
            # null distribution of the subject mean: mean over runs of one random mismatch each
            p95 = np.array([np.percentile([n[np.arange(len(n)), rng.integers(0, n.shape[1], len(n))].mean()
                                           for _ in range(1000)], 95) for n in nl])
            x = np.arange(len(subs)) + (j - 1) * 0.25
            ax.plot(x, tr, "o", color=COL[c], ms=4, label=c)
            ax.plot(x, p95, "_", color=COL[c], ms=7)
            out[name][c] = dict(median_r=round(float(np.median(tr)), 4), n_above_p95=int((tr > p95).sum()),
                                per_subject=np.round(tr, 4).tolist(), p95=np.round(p95, 4).tolist())
        ax.axhline(0, color="k", lw=.5)
        ax.set_xticks(range(len(subs)))
        ax.set_xticklabels([s[-2:] for s in subs], fontsize=7)
        ax.set_title(f"{name} cluster: CV r per subject (dots), mismatched-text p95 (ticks)", fontsize=9)
        ax.set(xlabel="subject", ylabel="r")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "trf_subjects.png", dpi=110)
    plt.close(fig)
    summ["trf"] = out
    # per-run mapping: rank of the run's own text among the 15 (all channels)
    rank = {c: [] for c in CONDS}
    for s in subs:
        for c in CONDS:
            tr, nl = g(s, c, "r_true").mean(-1), g(s, c, "r_null").mean(-1)
            rank[c] += (1 + (nl > tr[:, None]).sum(1)).tolist()
    summ["trf_text_rank"] = {c: dict(median=float(np.median(v)), n_rank1=int(np.sum(np.array(v) == 1)), n=len(v),
                                     chance_rank1=round(len(v) / 15, 1)) for c, v in rank.items()}


def run_z(M):
    """Z[s, c, c', i]: same-video r against the r of the 28 mismatched pairs in row i and column i."""
    nv = M.shape[-1]
    Z = np.zeros(M.shape[:4])
    for i in range(nv):
        o = np.concatenate([np.delete(M[..., i, :], i, -1), np.delete(M[..., :, i], i, -1)], -1)
        Z[..., i] = (M[..., i, i] - o.mean(-1)) / o.std(-1)
    return Z


def auc(pos, neg):
    pos, neg = np.ravel(pos), np.ravel(neg)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def fig_signatures(work, figs, summ):
    """Auditory signature = same-video match with the other subjects' A runs, visual = with their V runs."""
    d = np.load(work / "isc.npz")
    Z, subs = run_z(d["M"]), list(d["subjects"])
    aud, vis = Z[:, :, 0], Z[:, :, 1]  # subjects x labelled condition x run
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
    for j, c in enumerate(CONDS):
        axs[0].plot(aud[:, j].mean(-1), vis[:, j].mean(-1), "o", color=COL[c], label=f"{c}-labelled runs")
        axs[1].plot(aud[:, j].ravel(), vis[:, j].ravel(), ".", color=COL[c], ms=3, alpha=.6, label=c)
    lim = 1.96 * SE15  # 95% limit of the mean of 15 run z under the null
    for ax, t in zip(axs[:2], ("per subject (mean over 15 runs)", "per run")):
        ax.axhline(0, color="k", lw=.5)
        ax.axvline(0, color="k", lw=.5)
        ax.set(xlabel="auditory signature: z vs others' A runs", ylabel="visual signature: z vs others' V runs",
               title=t)
        ax.legend(fontsize=7)
    axs[0].axhline(lim, color="grey", ls=":", lw=.8)
    axs[0].axvline(lim, color="grey", ls=":", lw=.8)
    g = np.einsum("sabii->sab", d["M"]) / 15 - (d["M"].sum((-1, -2)) - np.einsum("sabii->sab", d["M"])) / 210
    m = g.mean(0) * 1e3
    axs[2].imshow(m, cmap="viridis")
    for i in range(3):
        for k in range(3):
            axs[2].text(k, i, f"{m[i, k]:.1f}", ha="center", va="center", color="w" if m[i, k] < m.max() / 2 else "k")
    axs[2].set(xticks=range(3), yticks=range(3), xticklabels=[f"others {c}" for c in CONDS],
               yticklabels=[f"subject {c}" for c in CONDS], title="same video - other videos (r x 1000)")
    fig.suptitle("Condition signatures from inter-subject EEG similarity (1-8 Hz): A runs should be auditory-only, "
                 "V runs visual-only, AV runs both", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "signatures.png", dpi=110)
    plt.close(fig)
    se = SE15
    summ["signatures"] = dict(
        group_gain_x1000=np.round(m, 1).tolist(),
        subject_mean_z={c: dict(aud=np.round(aud[:, j].mean(-1), 2).tolist(), vis=np.round(vis[:, j].mean(-1), 2)
                                .tolist()) for j, c in enumerate(CONDS)},
        n_subjects_sig={c: dict(aud=int((aud[:, j].mean(-1) > 1.96 * se).sum()),
                                vis=int((vis[:, j].mean(-1) > 1.96 * se).sum())) for j, c in enumerate(CONDS)},
        run_auc=dict(vis_V_vs_A=auc(vis[:, 1], vis[:, 0]), vis_AV_vs_A=auc(vis[:, 2], vis[:, 0]),
                     aud_A_vs_V=auc(aud[:, 0], aud[:, 1]), aud_AV_vs_V=auc(aud[:, 2], aud[:, 1])),
        # within each subject: how many of the 15 runs with the lowest visual signature are A-labelled
        a_in_lowest15_vis=[int((np.argsort(vis[s].ravel())[:15] < 15).sum()) for s in range(len(subs))],
        runs_z_gt3=dict(A_vis=[(subs[s], int(i) + 1) for s, i in zip(*np.nonzero(vis[:, 0] > 3))],
                        V_aud=[(subs[s], 16 + int(i)) for s, i in zip(*np.nonzero(aud[:, 1] > 3))]))


def fig_isc_topo(work, figs, pos, inf, summ):
    d = np.load(work / "isc.npz")
    gain = d["D"].mean(3) - d["O"]  # subjects x c x c' x channel
    pairs = PAIRS
    fig, axs = plt.subplots(1, 6, figsize=(14, 2.9))
    vmax = np.median(gain, 0).max()
    for ax, (a, b) in zip(axs, pairs):
        v = np.median(gain[:, a, b], 0)
        mne.viz.plot_topomap(v, inf, axes=ax, show=False, contours=0, cmap="RdBu_r", vlim=(-vmax, vmax))
        ax.set_title(f"{CONDS[a]} vs others' {CONDS[b]}", fontsize=8)
    fig.suptitle(f"Same-video minus other-video EEG similarity per channel (median of {len(gain)} subjects, "
                 f"±{vmax:.3f})", fontsize=9)
    fig.savefig(figs / "isc_topo.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    cl = clusters(pos)
    summ["isc_clusters"] = {f"{CONDS[a]}-{CONDS[b]}": {k: round(float(np.median(gain[:, a, b][:, m].mean(1))), 4)
                                                       for k, m in cl.items()} for a, b in pairs}


def fig_mapping(work, figs, summ):
    d = np.load(work / "isc.npz")
    M = d["M"]  # subjects x c x c' x video i x video j
    pairs = PAIRS
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.5))
    out = {}
    for k, (a, b) in enumerate(pairs):
        ax = axs.flat[k]
        m = M[:, a, b].mean(0)
        ax.imshow(m, cmap="viridis")
        ax.set(title=f"{CONDS[a]} (subject) vs {CONDS[b]} (others)", xlabel="video j (others)", ylabel="video i")
        diag = np.einsum("sii->si", M[:, a, b])
        off = (M[:, a, b].sum((1, 2)) - diag.sum(1)) / (15 * 14)
        # per subject x video: is the matching video the best of 15?
        best = (M[:, a, b].argmax(2) == np.arange(15)).sum()
        out[f"{CONDS[a]}-{CONDS[b]}"] = dict(diag=round(float(diag.mean()), 4), off=round(float(off.mean()), 4),
                                             n_best=int(best), n=int(diag.size),
                                             subjects_diag_gt_off=int((diag.mean(1) > off).sum()))
    # per subject diagonal advantage, all condition pairs
    ax = axs.flat[6]
    for k, (a, b) in enumerate(pairs):
        diag = np.einsum("sii->si", M[:, a, b])
        off = (M[:, a, b].sum((1, 2)) - diag.sum(1)) / (15 * 14)
        ax.plot(np.arange(len(diag)) + k * 0.1, diag.mean(1) - off, "o", ms=3, label=f"{CONDS[a]}-{CONDS[b]}")
    ax.axhline(0, color="k", lw=.5)
    ax.set(title="per subject: same video - other videos", xlabel="subject index", ylabel="r")
    ax.legend(fontsize=6)
    axs.flat[7].axis("off")
    fig.suptitle("Video mapping: EEG of one subject (run with video i) vs mean EEG of the other subjects "
                 "(video j), 1-8 Hz, mean over channels", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "mapping.png", dpi=110)
    plt.close(fig)
    summ["mapping"] = out


def main():
    work, figs = Path(sys.argv[1]), Path(sys.argv[2])
    figs.mkdir(parents=True, exist_ok=True)
    c0 = np.load(next((work / "cache").glob("sub-*.npz")))
    pos, names = c0["pos"], list(c0["ch_names"])
    inf = info(names, pos)
    summ = {}
    fig_onset(work, figs, pos, inf, summ)
    fig_trf(work, figs, pos, inf, summ)
    fig_signatures(work, figs, summ)
    fig_isc_topo(work, figs, pos, inf, summ)
    fig_mapping(work, figs, summ)
    (work / "summary.json").write_text(json.dumps(summ, indent=1))
    print(work / "summary.json")


if __name__ == "__main__":
    main()
