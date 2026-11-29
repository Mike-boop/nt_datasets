"""
Figures for the stimulus-free alignment check (isc_alignment.py results) of one dataset against a reference
dataset with hardware-precise onsets.

Expects in <results dir>, for each prefix P in (main, ref): P_1-8.json + P_1-8_curves.npz, P_1-15.json (optional),
P_inj<d>.json for each injected shift d, and P_<subset>.json for two disjoint condition subsets per dataset
(--halves: main A, main B, ref A, ref B). Writes isc_curves.png, isc_offsets.png, isc_trials.png,
isc_injection.png, isc_consistency.png and isc_numbers.json (the report numbers) to <fig dir>.

usage: python -I isc_figures.py <results dir> <fig dir> --main straet --ref etard [--labels A B]
       [--halves sit walk natural competing] [--inject 20 50 100]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY, TEXT = "#257de0", "#f47230", "#9c9c9c", "#191919"
COLORS = (BLUE, ORANGE)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT})


def load(d: Path, name: str) -> dict:
    """One isc_alignment.py result."""
    return json.loads((d / f"{name}.json").read_text())


def save(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def xerr(x, ci):
    """Asymmetric error bars from (n, 2) CI bounds."""
    ci = np.asarray(ci)
    return [x - ci[:, 0], ci[:, 1] - x]


def curves(d, prefixes, labels, out):
    """Pooled cross-correlation curves per subject, full lag range and zoom."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharey="row")
    for j, (p, lab, col) in enumerate(zip(prefixes, labels, COLORS)):
        z = np.load(d / f"{p}_1-8_curves.npz")
        s = load(d, f"{p}_1-8")["summary"]
        lags, c = z["lags_s"], z["curves"]
        for ax, lim in zip(axes[:, j], (2.0, 0.3)):
            ax.plot(lags, c.T, color=col, lw=0.6, alpha=0.35)
            ax.plot(lags, c.mean(0), color=TEXT, lw=1.6, label="mean over subjects")
            ax.axhline(s["null_mismatch_p95_median"], color=GREY, ls="--", lw=1,
                       label="mismatched-sound null, p95 (median subject)")
            ax.axvline(0, color=GREY, lw=0.6)
            ax.set_xlim(-lim, lim)
            ax.set_xlabel("lag (s); a peak at -x means the subject is x s later than the group")
        b, prm = s["params"]["band"], s["params"]
        axes[0, j].set_title(f"{lab}\n{len(c)} subjects, {b[0]:g}-{b[1]:g} Hz, CorrCA {prm['ncomp']} comp.")
    axes[0, 0].set_ylabel("cross-correlation r")
    axes[1, 0].set_ylabel("r (zoom)")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    save(fig, out)


def forest(d, prefixes, labels, out):
    """Per-subject offsets vs the group with 95% CIs, 1-8 and 1-15 Hz."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.5))
    for ax, p, lab, col in zip(axes, prefixes, labels, COLORS):
        for name, c, dy, tag in ((f"{p}_1-8", col, -0.15, "1-8 Hz"), (f"{p}_1-15", GREY, 0.15, "1-15 Hz")):
            if not (d / f"{name}.json").exists():
                continue
            subs = load(d, name)["subjects"]
            names = sorted(subs)
            off = np.array([subs[s]["offset_rel_ms"] for s in names])
            ax.errorbar(off, np.arange(len(names)) + dy, xerr=xerr(off, [subs[s]["ci_rel_ms"] for s in names]),
                        fmt="o", ms=4, color=c, lw=1, label=f"{tag} (SD {off.std(ddof=1):.1f} ms)")
            ax.set_yticks(np.arange(len(names)), names, fontsize=7)
        ax.axvline(0, color=GREY, lw=0.6)
        ax.set_xlabel("offset vs group (ms; > 0 = later), 95% CI")
        ax.set_title(lab)
        ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=7)
    save(fig, out)


def trials(d, prefixes, labels, out):
    """Single-trial offsets relative to the subject's pooled offset."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.5))
    for ax, p, lab, col in zip(axes, prefixes, labels, COLORS):
        res = load(d, f"{p}_1-8")
        subs = sorted(res["subjects"])
        conds = sorted({t["condition"] for t in res["trials"]})
        marks = dict(zip(conds, "os^vD<>"))
        for t in res["trials"]:
            base = res["subjects"][t["subject"]]["offset_ms"]
            y = subs.index(t["subject"]) + (conds.index(t["condition"]) - (len(conds) - 1) / 2) * 0.2
            x = t["offset_ms"] - base
            sharp = np.diff(t["ci_ms"])[0] < 100  # bootstrap CIs of ambiguous trials jump between side peaks
            err = xerr(np.array([x]), [[t["ci_ms"][0] - base, t["ci_ms"][1] - base]]) if sharp else None
            ax.errorbar(x, y, xerr=err,
                        fmt=marks[t["condition"]], ms=3.5, lw=0.6, alpha=0.8,
                        color=col if t["above_trial_null_p95"] else GREY, mfc=None if sharp else "none")
        for c in conds:
            ax.plot([], [], marks[c], color=TEXT, ms=4, label=c)
        ax.plot([], [], "o", color=GREY, ms=4, label="peak below trial null p95")
        ax.plot([], [], "o", color=TEXT, mfc="none", ms=4, label="CI wider than 100 ms (not drawn)")
        ax.axvline(0, color=GREY, lw=0.6)
        ax.set_xlim(-250, 250)
        ax.set_yticks(range(len(subs)), subs, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("trial offset minus the subject's pooled offset (ms), 95% CI")
        ax.set_title(f"{lab}: single trials")
        ax.legend(fontsize=7, loc="lower right", framealpha=0.9, edgecolor="none")
    save(fig, out)


def injection(d, prefixes, labels, shifts, out):
    """Recovered change in offset after delaying 25% of the subjects."""
    fig, ax = plt.subplots(figsize=(5, 4))
    rng = np.random.default_rng(0)
    for k, (p, lab, col) in enumerate(zip(prefixes, labels, COLORS)):
        base = load(d, f"{p}_1-8")["subjects"]
        for dms in shifts:
            for s, v in load(d, f"{p}_inj{dms}")["subjects"].items():
                x = dms + (k - 0.5) * 4 + rng.uniform(-1, 1)
                ax.plot(x, v["offset_rel_ms"] - base[s]["offset_rel_ms"], "o" if v["injected"] else ".",
                        color=col if v["injected"] else GREY, ms=4, alpha=0.8)
        ax.plot([], [], "o", color=col, label=f"{lab}: shifted subjects")
    ax.plot([], [], ".", color=GREY, label="unshifted subjects")
    ax.plot([0, max(shifts) * 1.05], [0, max(shifts) * 1.05], color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("injected delay (ms), 25% of subjects")
    ax.set_ylabel("recovered change in offset (ms)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, out)


def consistency(d, prefixes, labels, halves, out):
    """Offsets from two disjoint trial subsets, and second- minus first-half offsets (drift)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    ax = axes[0]
    for k, (p, lab, col) in enumerate(zip(prefixes, labels, COLORS)):
        a, b = load(d, f"{p}_{halves[2 * k]}")["subjects"], load(d, f"{p}_{halves[2 * k + 1]}")["subjects"]
        common = sorted(set(a) & set(b))
        xa = np.array([a[s]["offset_rel_ms"] for s in common])
        xb = np.array([b[s]["offset_rel_ms"] for s in common])
        r = np.corrcoef(xa, xb)[0, 1]
        ax.errorbar(xa, xb, xerr=xerr(xa, [a[s]["ci_rel_ms"] for s in common]),
                    yerr=xerr(xb, [b[s]["ci_rel_ms"] for s in common]), fmt="o", ms=4, lw=0.6, color=col,
                    label=f"{lab}: {halves[2 * k]} vs {halves[2 * k + 1]} (r = {r:.2f})")
    ax.plot([-60, 60], [-60, 60], color=GREY, lw=0.8, ls="--")
    ax.set_xlim(-60, 60)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("offset, first subset (ms)")
    ax.set_ylabel("offset, second subset (ms)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("same subject, disjoint trials (CIs clipped at +-60 ms)")
    ax = axes[1]
    for k, (p, lab, col) in enumerate(zip(prefixes, labels, COLORS)):
        subs = load(d, f"{p}_1-8")["subjects"]
        names = sorted(subs)
        diff = np.array([subs[s]["second_half"]["offset_ms"] - subs[s]["first_half"]["offset_ms"] for s in names])
        w1 = np.array([np.diff(subs[s]["first_half"]["ci_ms"])[0] / 2 for s in names])
        w2 = np.array([np.diff(subs[s]["second_half"]["ci_ms"])[0] / 2 for s in names])
        ax.errorbar(np.arange(len(names)) + (k - 0.5) * 0.3, diff, yerr=np.sqrt(w1 ** 2 + w2 ** 2), fmt="o", ms=4,
                    lw=0.6, color=col, label=f"{lab} (median {np.median(diff):+.1f} ms)")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylim(-80, 80)
    ax.set_xlabel("subject (index)")
    ax.set_ylabel("offset, 2nd minus 1st half of trials (ms)")
    ax.set_title("drift within trials")
    ax.legend(frameon=False, fontsize=7)
    save(fig, out)


def numbers(d, p, halves, shifts):
    """The report's numbers for one prefix."""
    r = load(d, f"{p}_1-8")
    subs = r["subjects"]
    off = np.array([v["offset_rel_ms"] for v in subs.values()])
    med, mad = np.median(off), 1.4826 * np.median(np.abs(off - np.median(off)))
    base = {s: v["offset_ms"] for s, v in subs.items()}
    good = [t for t in r["trials"] if t["above_trial_null_p95"] and np.diff(t["ci_ms"])[0] < 100]
    dev = np.array([t["offset_ms"] - base[t["subject"]] for t in good])
    drift = np.array([v["drift_ppm"] for v in subs.values()])
    a, b = load(d, f"{p}_{halves[0]}")["subjects"], load(d, f"{p}_{halves[1]}")["subjects"]
    common = sorted(set(a) & set(b))
    out = {"subject_offset_sd_ms": off.std(ddof=1), "subject_offset_mad_ms": mad,
           "subject_offset_range_ms": [off.min(), off.max()],
           "ci_width_median_ms": r["summary"]["ci_width_ms_median"],
           "subjects_ci_excludes_0": int(sum(v["ci_rel_ms"][0] > 0 or v["ci_rel_ms"][1] < 0 for v in subs.values())),
           "subjects_beyond_3mad": sorted(s for s, v in subs.items() if abs(v["offset_rel_ms"] - med) > 3 * mad),
           "z_mismatch_min": min(v["z_mismatch"] for v in subs.values()),
           "peak_r_median": r["summary"]["peak_r_median"], "null_p95_median": r["summary"]["null_mismatch_p95_median"],
           "trials": len(r["trials"]), "trials_above_null": sum(t["above_trial_null_p95"] for t in r["trials"]),
           "trials_well_determined": len(good), "trial_dev_mad_ms": 1.4826 * np.median(np.abs(dev - np.median(dev))),
           "trial_dev_beyond_50ms": [(t["subject"], t["key"], round(t["offset_ms"] - base[t["subject"]]))
                                     for t in good if abs(t["offset_ms"] - base[t["subject"]]) > 50],
           "trial_ci_width_median_ms": float(np.median([np.diff(t["ci_ms"])[0] for t in good])),
           "drift_ppm_median": np.median(drift), "drift_ppm_mad": 1.4826 * np.median(np.abs(drift - np.median(drift))),
           "subset_r": np.corrcoef([a[s]["offset_rel_ms"] for s in common],
                                   [b[s]["offset_rel_ms"] for s in common])[0, 1],
           "subset_diff_sd_ms": np.std([a[s]["offset_rel_ms"] - b[s]["offset_rel_ms"] for s in common], ddof=1)}
    for dms in shifts:
        inj = load(d, f"{p}_inj{dms}")["subjects"]
        rec = [v["offset_rel_ms"] - subs[s]["offset_rel_ms"] for s, v in inj.items() if v["injected"]]
        other = [v["offset_rel_ms"] - subs[s]["offset_rel_ms"] for s, v in inj.items() if not v["injected"]]
        out[f"inject_{dms}ms"] = {"recovered_mean": np.mean(rec), "recovered_sd": np.std(rec, ddof=1),
                                  "unshifted_change_sd": np.std(other, ddof=1),
                                  "flagged": int(sum(v["ci_rel_ms"][0] > 0 for s, v in inj.items() if v["injected"])),
                                  "n_shifted": len(rec)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("figs", type=Path)
    ap.add_argument("--main", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--labels", nargs=2)
    ap.add_argument("--halves", nargs=4, default=["sit", "walk", "natural", "competing"])
    ap.add_argument("--inject", type=int, nargs="+", default=[20, 50, 100])
    a = ap.parse_args()
    a.figs.mkdir(parents=True, exist_ok=True)
    prefixes = (a.main, a.ref)
    labels = a.labels or prefixes
    curves(a.results, prefixes, labels, a.figs / "isc_curves.png")
    forest(a.results, prefixes, labels, a.figs / "isc_offsets.png")
    trials(a.results, prefixes, labels, a.figs / "isc_trials.png")
    injection(a.results, prefixes, labels, a.inject, a.figs / "isc_injection.png")
    consistency(a.results, prefixes, labels, a.halves, a.figs / "isc_consistency.png")
    nums = {p: numbers(a.results, p, a.halves[2 * k:2 * k + 2], a.inject) for k, p in enumerate(prefixes)}
    text = json.dumps(nums, indent=1, default=float)
    (a.figs / "isc_numbers.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
