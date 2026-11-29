"""Utility study of the 'trf' (1-15 Hz multichannel, template eeg_hw) offset: table + figures.

Reads phase_offsets/utility/<d>/validation.json (copies updated with --update-offset) and, for the template
datasets, phase_offsets/validator/<d>/validation.json (earlier study; in the template: circular). Old offset = the
run-2 0.5-8 Hz GFP offset vs accou2023 (summary.pre_offset_update or the run-2 validation). Sign: + = response
later than the reference (stated onsets early). DNN offsets (dnn_offsets/*.json) use the opposite sign.
Usage: utility_analyse.py  (writes utility/table.md, utility/results.json, utility/*.png)
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (../paths.py: the repository on sys.path, the scratch root paths.R)

R = paths.R
P = R / "phase_offsets"
U = P / "utility"
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"

GROUP = {  # group, truth (ms, our sign) or None, truth source
    "accou2023": ("template", 0.0, "hardware (in template)"),
    "fuglsang2018": ("template", 0.0, "hardware (in template)"),
    "etard2019": ("template", 0.0, "hardware (in template)"),
    "weissbart2019": ("control", 0.0, "hardware (grade good); DNN -3"),
    "brennan2018": ("control", 0.0, "hardware (grade good)"),
    "jehn2025_nh": ("control", 0.0, "hardware (grade good); DNN -2"),
    "jehn2025_ci": ("control/hard", 0.0, "hardware (grade good), CI users; DNN +7"),
    "broderick2019_natural_openneuro": ("control", 0.0, "triggers (grade medium); DNN -5"),
    "fuglsang2020": ("control", 0.0, "triggers (grade medium; same lab as fuglsang2018)"),
    "diliberto2020": ("control/hard", 0.0, "triggers (grade medium); music"),
    "das2019": ("known", 81.5, "DNN (independent model) +81.5; hardware-free"),
    "wang2025": ("known", None, "DNN per section, subject medians (circularity: same EEG)"),
    "peng2026": ("known", 27.0, "DNN +25 (markers) / +32 (log); TRF match vs fuglsang2018 +23"),
    "hassan2026": ("known", 0.0, "DNN +718 ms already applied -> ~0 (circular: DNN on same EEG)"),
    "li2022": ("known", 0.0, "DNN-corrected onset -> ~0 (circular: DNN on same EEG)"),
    "zhang2025": ("weak", None, "no offset known, weak signal"),
    "zhang2023": ("weak", None, "per-pair misalignment (no single truth)"),
    "diliberto2023": ("hard", None, "infants + adults, 50 Hz"),
}
ORDER = list(GROUP)
NOT_ESTIMABLE = {}
SPLITS = {"diliberto2023": [("diliberto2023 adults", lambda k: int(k) > 100),
                            ("diliberto2023 infants", lambda k: int(k) < 100)]}


def dnn(name):
    f = R / "dnn_offsets" / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def subject_truth(d, keys):
    """{subject key: truth ms} where per-subject truth exists."""
    if d == "das2019":
        v = dnn("das2019")["subject_offsets_ms"]
        return {k: -x for k, x in zip(sorted(keys, key=int), v)}
    if d == "wang2025":
        v = json.loads((R / "wang2025/investigation/match_vs_dnn.json").read_text())["dnn_subject_median_ms"]
        return dict(zip(sorted(keys, key=lambda s: int(re.sub(r"\D", "", s) or 0)), v))
    if GROUP[d][1] == 0.0 and GROUP[d][0] in ("control", "control/hard", "template"):
        return {k: 0.0 for k in keys}
    return {}


def run2_row(d):
    with open(R / "run2_summary.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["dataset"] == d:
                m = re.search(r"low:pass ([\d.]+)", row["checks"])
                return dict(low_r=float(row["low_r"]), low_frac=float(m.group(1)) if m else np.nan,
                            subjects=int(row["subjects"]))
    return dict(low_r=np.nan, low_frac=np.nan, subjects=0)


def old_offset(res, d):
    s = res["summary"].get("pre_offset_update") or {}
    if not s:
        s = json.loads((R / d / "run2/validation/validation.json").read_text())["summary"]["offset"]
    o = s.get("eeg", {}).get("accou2023", {}).get("low") or {}
    return o.get("pooled_ms"), o.get("ci95_ms") or [None, None], o.get("median_subject_ms")


def load(d):
    f = U / d / "validation.json"
    if not f.exists():
        f = P / "validator" / d / "validation.json"
    if not f.exists():
        return None
    res = json.loads(f.read_text())
    if "validator" in str(f):  # earlier-study run: recompute against the current templates (in-template: circular)
        from cnsp_datasets.validate import offset
        res["summary"]["offset"] = offset.offsets(res["subjects"])
    if "validator" not in str(f) and "offset_update" not in res["config"]:
        return None  # copy not updated yet
    t = res["summary"]["offset"]["eeg"].get("eeg_hw", {}).get("trf")
    if not t:
        errs = {(s.get("offset_trf") or {}).get("error", "no offset_trf") for s in res["subjects"]}
        NOT_ESTIMABLE[d] = "; ".join(sorted(errs))
        return None
    chans = [len(s["offset_trf"]["channels"]) for s in res["subjects"] if (s.get("offset_trf") or {}).get("trf")]
    fs = [s["offset_trf"]["fs"] for s in res["subjects"] if (s.get("offset_trf") or {}).get("trf")]
    return res, t, int(np.median(chans)), fs[0] if fs else None


def main():
    rows, per = [], {}
    for d in ORDER:
        x = load(d)
        if x is None:
            print("missing", d, file=sys.stderr)
            continue
        res, t, nch, fs = x
        o, oci, omed = old_offset(res, d)
        info = run2_row(d)
        sub = {k: v for k, v in t["subjects_ms"].items()}
        sr = t["subjects_r"]
        sec = t["subjects_secondary"]
        truth = GROUP[d][1]
        st = subject_truth(d, list(sub))
        if d == "wang2025":
            truth = float(np.median(list(st.values())))
        v = np.array([x for x in sub.values() if x is not None], float)
        ci = t["ci95_ms"]
        rows.append(dict(
            dataset=d, group=GROUP[d][0], truth_ms=truth, truth_src=GROUP[d][2], n=t["n_subjects"],
            n_est=t["n_estimated"], channels=nch, fs=fs, low_r=info["low_r"], low_frac=info["low_frac"],
            new_ms=t["pooled_ms"], new_ci=ci, new_r=t["pooled_r"], new_median_subj=t["median_subject_ms"],
            subj_iqr=float(np.subtract(*np.percentile(v, [75, 25]))) if len(v) > 1 else np.nan,
            frac_jump=t["frac_boot_jump"], secondary=t["secondary_ratio"],
            subj_r_med=float(np.nanmedian([x for x in sr.values() if x is not None])),
            old_ms=o, old_ci=oci, old_median_subj=omed,
            new_err=None if truth is None or t["pooled_ms"] is None else t["pooled_ms"] - truth,
            old_err=None if truth is None or o is None else o - truth,
        ))
        per[d] = dict(subjects_ms=sub, subjects_r=sr, subjects_secondary=sec, truth=st)
        for name, sel in SPLITS.get(d, []):
            from cnsp_datasets.validate import offset
            t2 = offset.trf_offsets([q for q in res["subjects"] if sel(str(q["subject"]))],
                                    offset.load_templates()["eeg_hw"]["trf"])
            v2 = np.array([x for x in t2["subjects_ms"].values() if x is not None], float)
            rows.append(dict(rows[-1], dataset=name, n=t2["n_subjects"], n_est=t2["n_estimated"],
                             new_ms=t2["pooled_ms"], new_ci=t2["ci95_ms"], new_r=t2["pooled_r"],
                             new_median_subj=t2["median_subject_ms"],
                             subj_iqr=float(np.subtract(*np.percentile(v2, [75, 25]))),
                             frac_jump=t2["frac_boot_jump"], secondary=t2["secondary_ratio"],
                             subj_r_med=float(np.nanmedian([x for x in t2["subjects_r"].values() if x is not None])),
                             old_ms=None, old_ci=[None, None], old_median_subj=None))
    (U / "results.json").write_text(json.dumps(dict(rows=rows, per_subject=per), indent=1, default=float))
    table(rows)
    overview(rows)
    subjects_fig(per, rows)
    calibration(per, rows)


def f(x, fmt="{:+.0f}"):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def table(rows):
    h = ("| dataset | group | n | ch | fs | low r (frac) | new pooled [CI] | match r | subj r med | subj IQR | "
         "boot jump | 2nd/main | old 0.5-8 [CI] | truth | new err | old err |")
    lines = [h, "|" + "---|" * h.count("|")[:-1] if False else "|" + "---|" * (h.count("|") - 1)]
    for r in rows:
        lines.append("| " + " | ".join([
            r["dataset"], r["group"], f"{r['n_est']}/{r['n']}", str(r["channels"]), f(r["fs"], "{:.0f}"),
            f"{r['low_r']:.4f} ({r['low_frac']:.2f})", f"{f(r['new_ms'])} [{f(r['new_ci'][0])}, {f(r['new_ci'][1])}]",
            f(r["new_r"], "{:.2f}"), f(r["subj_r_med"], "{:.2f}"), f(r["subj_iqr"], "{:.0f}"),
            f(r["frac_jump"], "{:.2f}"), f(r["secondary"], "{:.2f}"),
            f"{f(r['old_ms'])} [{f(r['old_ci'][0])}, {f(r['old_ci'][1])}]", f(r["truth_ms"]),
            f(r["new_err"]), f(r["old_err"])]) + " |")
    lines += ["", "Not estimable: " + "; ".join(f"{k} ({v})" for k, v in NOT_ESTIMABLE.items())]
    (U / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _num(x):
    return np.nan if x is None else float(x)


def overview(rows):
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9, 0.42 * n + 1.4))
    for i, r in enumerate(rows):
        y = n - 1 - i
        for val, ci, col, dy, lab in ((r["old_ms"], r["old_ci"], ORANGE, -0.17, "old 0.5-8 Hz GFP vs accou2023"),
                                      (r["new_ms"], r["new_ci"], BLUE, 0.17, "new 1-15 Hz multichannel vs eeg_hw")):
            lo, hi = _num(ci[0]), _num(ci[1])
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [y + dy] * 2, color=col, lw=2, solid_capstyle="round")
            v = _num(val)
            if np.isfinite(v):
                ax.plot(v, y + dy, "o", color=col, ms=7, mec="white", mew=1.5, label=lab if i == 0 else None)
            else:
                ax.text(-330, y + dy, "edge", color=GREY, fontsize=7, va="center")
        if r["truth_ms"] is not None:
            ax.plot(r["truth_ms"], y, "D", color=INK, ms=6, mfc="none", mew=1.5,
                    label="independent / expected" if not any(q["truth_ms"] is not None for q in rows[:i]) else None)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{r['dataset']} ({r['group']}, n={r['n_est']})" for r in rows][::-1], fontsize=8)
    ax.axvline(0, color=GREY, lw=0.8, zorder=0)
    ax.set_xlim(-340, 340)
    ax.set_xlabel("offset (ms; + = response later than reference = stated onsets early)")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title("Pooled offset per dataset, 95 % bootstrap CI over subjects", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(U / "overview.png", dpi=130)
    plt.close(fig)


def subjects_fig(per, rows):
    names = [d for d in ("das2019", "wang2025", "peng2026", "hassan2026", "li2022", "zhang2023", "zhang2025")
             if d in per]
    byd = {r["dataset"]: r for r in rows}
    fig, axes = plt.subplots(1, len(names), figsize=(2.3 * len(names) + 0.6, 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, names):
        p = per[d]
        ks = list(p["subjects_ms"])
        v = np.array([_num(p["subjects_ms"][k]) for k in ks])
        rr = np.array([_num(p["subjects_r"][k]) for k in ks])
        x = np.random.default_rng(0).uniform(-0.25, 0.25, len(v))
        sc = ax.scatter(x, np.where(np.isfinite(v), v, 300), c=rr, cmap="Blues", vmin=0, vmax=0.8, s=30,
                        edgecolor=INK, linewidth=0.4, zorder=3)
        if p["truth"]:
            tv = np.array([_num(p["truth"].get(k)) for k in ks])
            ax.scatter(x + 0.45, tv, marker="D", s=18, facecolor="none", edgecolor=INK, lw=0.8, zorder=3)
            for a, b, c in zip(x, v, tv):
                if np.isfinite(b) and np.isfinite(c):
                    ax.plot([a, a + 0.45], [b, c], color=GREY, lw=0.4, zorder=2)
        r = byd[d]
        ax.axhline(_num(r["new_ms"]), color=BLUE, lw=1.5, label="new pooled")
        if r["old_ms"] is not None:
            ax.axhline(r["old_ms"], color=ORANGE, lw=1.5, ls="--", label="old 0.5-8 Hz pooled")
        if r["truth_ms"] is not None:
            ax.axhline(r["truth_ms"], color=INK, lw=1, ls=":", label="truth / expected")
        ax.axhline(0, color="#cccccc", lw=0.6, zorder=0)
        ax.set_xticks([])
        ax.set_title(f"{d}\nn={len(v)}", fontsize=9)
        ax.set_ylim(-320, 320)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("per-subject offset (ms); edge/NaN drawn at +300")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.colorbar(sc, ax=axes, shrink=0.6, label="subject match r")
    fig.suptitle("Per-subject 'trf' offsets (dots, colour = match r); diamonds = per-subject DNN truth", fontsize=10,
                 y=1.05)
    fig.savefig(U / "subjects_known.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def calibration(per, rows):
    """Per-subject |error| vs match r, for subjects with a per-subject truth."""
    pts = []
    for d, p in per.items():
        for k, t in p["truth"].items():
            v, r = _num(p["subjects_ms"].get(k)), _num(p["subjects_r"].get(k))
            pts.append((d, r, abs(v - t) if np.isfinite(v) else 300.0, _num(p["subjects_secondary"].get(k))))
    if not pts:
        return
    # bins: controls + das2019 only (template subjects are in the template; wang2025's per-subject DNN truth has
    # a within-subject SD of ~55 ms, so it is drawn but not binned)
    use = np.array([GROUP[q[0]][0] != "template" and q[0] != "wang2025" for q in pts])
    allr = np.array([q[1] for q in pts])
    alle = np.array([q[2] for q in pts])
    r, e = allr[use], alle[use]
    bins = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
    stats = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum():
            stats.append(dict(r_lo=lo, r_hi=hi, n=int(m.sum()), med_abs_err=float(np.median(e[m])),
                              frac_gt50=float(np.mean(e[m] > 50)), frac_gt25=float(np.mean(e[m] > 25))))
    (U / "calibration.json").write_text(json.dumps(dict(bins=stats, n=int(use.sum()),
                                                        datasets=sorted({q[0] for q, u in zip(pts, use) if u})),
                                                   indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for m, col, lab in ((use, BLUE, "controls + das2019 (binned)"),
                        (np.array([GROUP[q[0]][0] == "template" for q in pts]), GREY, "template datasets (circular)"),
                        (np.array([q[0] == "wang2025" for q in pts]), ORANGE, "wang2025 vs per-subject DNN")):
        ax[0].scatter(allr[m], np.minimum(alle[m], 300), s=14, color=col, alpha=0.7, edgecolor="none", label=lab)
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].axhline(50, color=GREY, lw=0.8, ls="--")
    ax[0].set_xlabel("subject match r")
    ax[0].set_ylabel("|subject offset - truth| (ms)")
    ax[0].set_yscale("symlog", linthresh=10)
    ax[0].set_ylim(0, 400)
    ax[0].set_title(f"{len(pts)} subjects with per-subject truth (+300 = NaN/edge)", fontsize=9, loc="left")
    mid = [(s["r_lo"] + s["r_hi"]) / 2 for s in stats]
    ax[1].plot(mid, [s["frac_gt50"] for s in stats], "o-", color=BLUE, lw=2, label="> 50 ms (cycle jump)")
    ax[1].plot(mid, [s["frac_gt25"] for s in stats], "o-", color=ORANGE, lw=2, label="> 25 ms")
    for s, m in zip(stats, mid):
        ax[1].text(m, s["frac_gt25"] + 0.03, f"n={s['n']}", fontsize=7, ha="center", color=GREY)
    ax[1].set_xlabel("subject match r (bin centre)")
    ax[1].set_ylabel("fraction of subjects")
    ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=8, frameon=False)
    for a in ax:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(U / "calibration.png", dpi=130)
    plt.close(fig)
    # dataset level: |pooled error| vs indicators
    rr = [q for q in rows if q["new_err"] is not None]
    if rr:
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
        for a, key, lab in zip(axs, ("new_r", "low_r", "n_est"), ("pooled match r", "low-tier r (run 2)", "subjects")):
            a.scatter([q[key] for q in rr], [abs(q["new_err"]) for q in rr], color=BLUE, s=30, label="new")
            a.scatter([q[key] for q in rr], [min(abs(q["old_err"]), 300) if q["old_err"] is not None else 300
                                             for q in rr], color=ORANGE, s=22, marker="s", label="old")
            for q in rr:
                a.annotate(q["dataset"].split("_")[0], (q[key], abs(q["new_err"])), fontsize=6, color=GREY)
            a.set_xlabel(lab)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
        axs[0].set_ylabel("|pooled - truth| (ms)")
        axs[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(U / "dataset_error.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
