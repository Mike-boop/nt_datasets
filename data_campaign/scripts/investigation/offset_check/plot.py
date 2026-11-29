"""Figures and the summary table of analyse.py (tmp/review/phase_offsets/*.png, table.md)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analyse import HW, KNOWN  # noqa: E402
from phase_lib import C, CANON, FIT_LAGS, KINDS, R, STEP, _G, _grid  # noqa: E402

FC = ["Fz", "FCz", "Cz", "FC1", "FC2"]
LAGS = _G * STEP


def load():
    out = []
    for band in ("1-15", "0.5-8"):
        p = R / f"results_{band}.json"
        if p.exists():
            out += json.loads(p.read_text())
    return out


def label(r):
    return f"{r['band']} {r['kind']} {r['mode']}"


def metrics(r):
    lo = r["loso"]["pooled"]
    lodo = r["lodo_pooled_hw"]
    boot = [v["median_ci_width_ms"] for ds, v in r["boot"].items() if ds in HW]
    fj = [v["mean_frac_jump"] for ds, v in r["boot"].items() if ds in HW and v["mean_frac_jump"] is not None]
    sh = [v["corr_at0"] for ds, v in r["split_half"].items() if ds in HW]
    pairs = list(r["template_pairs"].values())
    rec = [v["robust_sd_ms"] for ds in r["recovery"].values() for v in ds.values() if v["robust_sd_ms"] is not None]
    recj = [v["jump_rate"] for ds in r["recovery"].values() for v in ds.values()]
    das = r["lodo"].get("das2019", {})
    li = r["lodo"].get("li2022", {})
    return {
        "LOSO |err| med (ms)": lo["median_abs_ms"], "LOSO jumps": lo["jump_rate"],
        "LODO |err| med (ms)": lodo["median_abs_ms"], "LODO jumps": lodo["jump_rate"],
        "pooled LODO |err| max HW (ms)": max(abs(r["lodo"][d]["pooled_ms"]) if r["lodo"][d]["pooled_ms"] is not None
                                             else np.inf for d in HW if d in r["lodo"]),
        "boot CI width med (ms)": float(np.nanmedian(boot)), "boot jumps": float(np.mean(fj)) if fj else None,
        "split-half r(0)": float(np.mean(sh)), "template pair r": float(np.mean([p["corr"] for p in pairs])),
        "template pair |lag| (ms)": float(np.mean([abs(p["lag_ms"]) if p["lag_ms"] is not None else 300
                                                   for p in pairs])),
        "secondary/main": float(np.nanmedian([r["lodo"][d]["secondary_ratio"] for d in HW if d in r["lodo"]])),
        "recovery jumps": float(np.mean(recj)) if recj else None,
        "das2019 pooled (ms)": das.get("pooled_ms"), "das2019 CI": das.get("ci95_ms"),
        "das2019 median subj": das.get("median_subject_ms"),
        "li2022 pooled (ms)": li.get("pooled_ms"), "li2022 CI": li.get("ci95_ms"),
    }


def fmt(v, ms=False):
    if v is None:
        return "n/a"
    if isinstance(v, list):
        return "[" + ", ".join("n/a" if x is None else f"{x:+.0f}" for x in v) + "]"
    if not np.isfinite(v):
        return "edge"
    return f"{v:.1f}" if ms else f"{v:.2f}"


def table(results):
    rows = [(label(r), metrics(r)) for r in results]
    keys = list(rows[0][1])
    lines = ["| method | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    lines += [f"| {lab} | " + " | ".join(fmt(m[k], "ms" in k or "subj" in k) for k in keys) + " |" for lab, m in rows]
    per = ["", "| method | dataset | n | LOSO med abs | LOSO jumps | LODO med abs | LODO jumps | pooled LODO (ms) | CI |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for ds, v in r["lodo"].items():
            lo = r["loso"]["per_dataset"].get(ds, {})
            e = v["subject_err"]
            per.append(f"| {label(r)} | {ds} | {e['n']} | {fmt(lo.get('median_abs_ms'), True)} | {fmt(lo.get('jump_rate'))} "
                       f"| {fmt(e['median_abs_ms'], True)} | {fmt(e['jump_rate'])} | {fmt(v['pooled_ms'], True)} | "
                       f"{fmt(v['ci95_ms'])} |")
    (R / "table.md").write_text("\n".join(lines + per) + "\n")
    return rows


def fig_templates(band):
    fig, axs = plt.subplots(len(KINDS), 2, figsize=(11, 2.6 * len(KINDS)), sharex=True)
    for i, kind in enumerate(KINDS):
        p = R / f"templates_{band}_{kind}_multi.npz"
        if not p.exists():
            continue
        T = np.load(p)
        for j, ds in enumerate([d for d in T.files]):
            t = T[ds]
            idx = [CANON.index(c) for c in FC if np.isfinite(t[CANON.index(c)]).all()]
            if not idx:
                continue
            y = t[idx].mean(0)
            g = np.sqrt(np.nanmean(t[np.isfinite(t).all(1)] ** 2, 0))
            kw = dict(color=C[j % len(C)], lw=2 if ds in HW else 1, ls="-" if ds in HW else "--", label=ds)
            axs[i, 0].plot(1e3 * LAGS, y / np.abs(y).max(), **kw)
            axs[i, 1].plot(1e3 * LAGS, g / g.max(), **kw)
        for ax in axs[i]:
            ax.axvline(0, color="#8a8a8a", lw=0.8)
            ax.axhline(0, color="#8a8a8a", lw=0.5)
            ax.set_xlim(-200, 600)
        axs[i, 0].set_title(f"{band} Hz, {kind}: fronto-central TRF ({'+'.join(FC)}), normalised", fontsize=9,
                            loc="left")
        axs[i, 1].set_title(f"{band} Hz, {kind}: GFP, normalised", fontsize=9, loc="left")
    axs[0, 1].legend(fontsize=6, frameon=False)
    for ax in axs[-1]:
        ax.set_xlabel("lag (ms)")
    fig.tight_layout()
    fig.savefig(R / f"templates_{band}.png", dpi=130)
    plt.close(fig)


def fig_metrics(rows):
    keys = ["LOSO |err| med (ms)", "LOSO jumps", "LODO |err| med (ms)", "LODO jumps", "boot CI width med (ms)",
            "boot jumps", "split-half r(0)", "template pair r", "secondary/main", "recovery jumps"]
    fig, axs = plt.subplots(2, 5, figsize=(17, 6.5))
    labs = [lab for lab, _ in rows]
    col = [C[["env", "phase", "psd"].index(lab.split()[1])] for lab in labs]
    for ax, k in zip(axs.ravel(), keys):
        v = [np.nan if m[k] is None else m[k] for _, m in rows]
        for y, (lab, val) in enumerate(zip(labs, v)):
            ax.barh(y, val, color=col[y], alpha=1.0 if "multi" in lab else 0.4)
        ax.set_yticks(np.arange(len(v)), labs if ax in axs[:, 0] else [], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(k, fontsize=9, loc="left")
    fig.suptitle("offset reliability per method (band, regressor, matcher; pale = GFP matcher = current validator "
                 f"statistic). Template / test sets (truth 0): {', '.join(HW)}", fontsize=9)
    fig.tight_layout()
    fig.savefig(R / "metrics.png", dpi=130)
    plt.close(fig)


def fig_curves(results):
    sel = [r for r in results if r["mode"] == "multi"] + [r for r in results if r["mode"] == "gfp"]
    sets = list(sel[0]["lodo"])
    fig, axs = plt.subplots(2, len(sel) // 2, figsize=(3.4 * len(sel) // 2, 6.5), sharey=True)
    d = _grid()[1]
    for ax, r in zip(axs.ravel(), sel):
        for j, ds in enumerate(sets):
            c = np.array(r["lodo"][ds]["mean_curve"], float)
            ax.plot(1e3 * d, c, color=C[j % len(C)], lw=1.8 if ds in HW else 1.2, ls="-" if ds in HW else "--",
                    label=f"{ds} ({r['lodo'][ds]['pooled_ms'] or np.nan:+.0f})")
        ax.axvline(0, color="#8a8a8a", lw=0.8)
        ax.set_title(label(r), fontsize=8, loc="left")
        ax.set_xlabel("shift (ms)")
        ax.legend(fontsize=5, frameon=False)
    axs[0, 0].set_ylabel("corr with leave-one-dataset-out HW template\n(subject-mean TRF)")
    fig.tight_layout()
    fig.savefig(R / "match_curves.png", dpi=130)
    plt.close(fig)


def fig_known(results):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, ds in zip(axs, KNOWN):
        for i, r in enumerate(results):
            v = r["lodo"].get(ds)
            if v is None:
                continue
            s = np.array([x if x is not None else np.nan for x in v["subjects_ms"].values()], float)
            ax.plot(s, np.full(len(s), i) + np.linspace(-0.25, 0.25, len(s)), ".", color=C[KINDS.index(r["kind"])],
                    alpha=0.6, ms=4)
            if v["pooled_ms"] is not None:
                ci = [np.nan if c is None else c for c in v["ci95_ms"]]
                ax.errorbar(v["pooled_ms"], i, xerr=[[v["pooled_ms"] - ci[0]], [ci[1] - v["pooled_ms"]]], fmt="D",
                            color="k", ms=5, lw=1.5)
        ax.axvline(1e3 * KNOWN[ds], color=C[3], lw=1.5, label=f"DNN reference {1e3 * KNOWN[ds]:+.1f} ms")
        ax.axvline(0, color="#8a8a8a", lw=0.8)
        ax.set_yticks(range(len(results)), [label(r) for r in results] if ds == "das2019" else [], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("offset (ms; + = response later than the HW template)")
        ax.set_title(f"{ds}: subjects (dots) and subject-mean with bootstrap 95% CI (black)", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(R / "known_offsets.png", dpi=130)
    plt.close(fig)


def fig_recovery(results):
    sel = [r for r in results if r["recovery"]]
    sets = sorted({ds for r in sel for ds in r["recovery"]})
    fig, axs = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, sets):
        for r in sel:
            rec = r["recovery"].get(ds)
            if not rec:
                continue
            dl = sorted(rec, key=float)
            y = [rec[k]["jump_rate"] for k in dl]
            ax.plot([1e3 * float(k) for k in dl], y, "-o", ms=3, color=C[KINDS.index(r["kind"])],
                    ls="-" if r["mode"] == "multi" else ":", alpha=1 if r["band"] == "1-15" else 0.45,
                    label=label(r))
        ax.set_xlabel("stimulus delay applied (ms)")
        ax.set_title(f"{ds}: fraction of subjects off by > 50 ms (or at the edge)", fontsize=9, loc="left")
    axs[0].set_ylabel("jump rate (LOSO template)")
    axs[-1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(R / "recovery.png", dpi=130)
    plt.close(fig)


def main():
    results = load()
    rows = table(results)
    for band in ("1-15", "0.5-8"):
        fig_templates(band)
    fig_metrics(rows)
    fig_curves(results)
    fig_known(results)
    fig_recovery(results)
    print((R / "table.md").read_text().split("\n\n")[0])


if __name__ == "__main__":
    main()
