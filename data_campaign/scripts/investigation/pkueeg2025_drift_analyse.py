"""
Estimates B (DNN) and C (decoder, 30 s and 60 s windows) on the uncorrected data (drift 0), per subject-day, subject
and system; figures; results/estimates.json and results/estimates_subject_day.tsv.
Usage: analyse.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pkueeg2025_drift_estimate as E  # noqa: E402

R = f"{E.OUT}/results"
os.makedirs(R, exist_ok=True)
A = {"NeuroScan": (76.8, 68.7, 107.3), "Neuracle": (27.1, -4.6, 62.4)}
METHODS = ("B", "C30", "C60")
LABEL = {"B": "B: DNN (30 s blocks of 5 s windows)", "C30": "C: decoder, 30 s windows", "C60": "C: decoder, 60 s windows"}
COL = {"B": "tab:blue", "C30": "tab:orange", "C60": "tab:green"}


def units_of(keys, system):
    days = (1, 2) if system == "NeuroScan" else (3,)
    u = {}
    for s, d in keys:
        if d in days:
            u.setdefault(s, []).append((s, d))
    return u


def run_estimates(drift=0, figures=True):
    rng = np.random.default_rng(0)
    keys = E.available(drift)
    res = {m: {k: E.subject_day(*k, drift, m, rng) for k in keys} for m in METHODS}
    rows = []
    for m in METHODS:
        for (s, d), r in res[m].items():
            rows.append(dict(subject=s, day=d, method=m, ppm=r["ppm"], ci_lo=r["ci"][0], ci_hi=r["ci"][1],
                             story_median_ppm=r["story_median"], joint_ppm=r.get("joint_ppm", np.nan),
                             joint_se=r.get("joint_se", np.nan), centre_ms=r["centre_ms"]))
    tab = pd.DataFrame(rows)
    out = {}
    for system in ("NeuroScan", "Neuracle"):
        for scope, us in (("all", units_of(keys, system)),) + tuple(
                (f"day{d}", {s: [(s, d)] for s, dd in keys if dd == d}) for d in ((1, 2) if system == "NeuroScan" else ())):
            for m in METHODS:
                if not us:
                    continue
                p = E.system_pool(res[m], us, m, rng)
                key = f"{system}_{scope}_{m}"
                out[key] = dict(n_subjects=len(us), pooled_ppm=p["pooled_ppm"], pooled_ci=p["pooled_ci"].tolist(),
                                subject_median_ppm=p["subject_median"],
                                subject_median_ci=p["subject_median_ci"].tolist(),
                                subject_ppm={int(k): float(v) for k, v in p["subject_ppm"].items()})
                if scope == "all":
                    sd = tab[(tab.method == m) & tab.day.isin((1, 2) if system == "NeuroScan" else (3,))]
                    out[key]["story_median_of_subject_days"] = float(sd.story_median_ppm.median())
                    if m == "B":
                        out[key]["joint_median_of_subject_days"] = float(sd.joint_ppm.median())
    if figures:
        figure_estimates(res, out, keys, drift)
    return res, out, tab


def subject_ci(res_m, ks, m, rng, n=300):
    """Bootstrap (stories) CI of a subject's pooled estimate over its subject-days."""
    bl = {(k, s): v for k in ks for s, v in res_m[k]["bl"].items()}
    axis = res_m[ks[0]]["axis"]
    centre = float(np.median([res_m[k]["centre_ms"] for k in ks]))
    keys = list(bl)
    est = E.pooled_fit(bl, axis, m, centre)[0][0]
    boot = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        boot.append(E.pooled_fit({i: bl[keys[j]] for i, j in enumerate(pick)}, axis, m, centre)[0][0])
    return est, np.nanpercentile(boot, [2.5, 97.5])


def figure_estimates(res, out, keys, drift):
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, system in zip(axs, ("NeuroScan", "Neuracle")):
        us = units_of(keys, system)
        for j, m in enumerate(METHODS):
            for i, (u, ks) in enumerate(sorted(us.items())):
                est, ci = subject_ci(res[m], ks, m, rng)
                ax.errorbar(u + (j - 1) * 0.22, est, yerr=[[est - ci[0]], [ci[1] - est]], fmt="o", ms=4,
                            color=COL[m], capsize=2, label=LABEL[m] if i == 0 else None)
            o = out[f"{system}_all_{m}"]
            ax.axhspan(*o["pooled_ci"], color=COL[m], alpha=0.12)
            ax.axhline(o["pooled_ppm"], color=COL[m], lw=1.5, ls="--")
        a = A[system]
        ax.axhline(a[0], color="k", lw=2, label=f"A: markers {a[0]} ppm [{a[1]}, {a[2]}]")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(sorted(us))
        ax.set_xlabel("subject")
        ax.set_ylabel("drift (ppm; > 0: EEG clock fast)")
        ax.set_title(f"{system} ({'days 1+2' if system == 'NeuroScan' else 'day 3'}): per-subject estimates, "
                     "95% CI (story bootstrap);\ndashed + band: pooled over subjects (subject bootstrap)", fontsize=10)
        ax.set_ylim(-250, 350)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"pkueeg2025 drift re-estimation on uncorrected trials (applied drift {drift:g} ppm)")
    fig.savefig(f"{R}/drift_per_subject_estimates.png", dpi=90)
    plt.close(fig)
    for m in METHODS:
        fig, axs = plt.subplots(3, 5, figsize=(18, 10), layout="constrained")
        axs = axs.ravel()
        for i, sub in enumerate(range(1, 13)):
            ax = axs[i]
            for d, c in zip((1, 2, 3), ("tab:blue", "tab:purple", "tab:red")):
                r = res[m].get((sub, d))
                if r is None:
                    continue
                y = r["lags"] - np.median(r["lags"])
                ax.plot(r["tc"], y, "o-", ms=3, color=c, label=f"day {d}: {r['ppm']:+.0f} ppm")
                sgn = E.sign(m)
                tt = np.array([r["tc"][0], r["tc"][-1]])
                ax.plot(tt, sgn * r["ppm"] * 1e-3 * tt + (r["intercept_ms"] - np.median(r["lags"])), color=c, lw=1, alpha=0.6)
            ax.set_title(f"sub-{sub:02d}")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
            ax.set_ylim(-40, 40)
        for system, ax in zip(("NeuroScan", "Neuracle"), axs[12:14]):
            o = out[f"{system}_all_{m}"]
            v = list(o["subject_ppm"].values())
            ax.plot(list(o["subject_ppm"].keys()), v, "ko", ms=4)
            ax.axhline(o["pooled_ppm"], color="r", label=f"pooled {o['pooled_ppm']:+.0f} ppm")
            ax.axhline(A[system][0], color="k", ls="--", label=f"A {A[system][0]}")
            ax.set_ylim(-250, 350)
            ax.set_title(f"{system}: per-subject ppm", fontsize=9)
            ax.legend(fontsize=7)
        axs[14].axis("off")
        what = ("DNN best lag (ms, + = neural early; slope = -drift)" if m == "B"
                else "decoder best shift (ms, + = stimulus delayed; slope = +drift)")
        fig.supxlabel("time in story (s; block centre; blocks pooled over the day's stories)")
        fig.supylabel(f"{what}, minus subject-day median")
        fig.suptitle(f"pkueeg2025, uncorrected (applied {drift:g} ppm): {LABEL[m]}; lines = Theil-Sen")
        fig.savefig(f"{R}/lag_vs_time_{m}.png", dpi=80)
        plt.close(fig)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


if __name__ == "__main__":
    res, out, tab = run_estimates(0)
    tab.to_csv(f"{R}/estimates_subject_day.tsv", sep="\t", index=False, float_format="%.2f")
    json.dump(jsonable(out), open(f"{R}/estimates.json", "w"), indent=1)
    for k, v in out.items():
        print(f"{k:28s} n={v['n_subjects']:2d} pooled {v['pooled_ppm']:+7.1f} [{v['pooled_ci'][0]:+6.1f}, "
              f"{v['pooled_ci'][1]:+6.1f}]  subj median {v['subject_median_ppm']:+7.1f} "
              f"[{v['subject_median_ci'][0]:+6.1f}, {v['subject_median_ci'][1]:+6.1f}]"
              + (f"  story-median {v['story_median_of_subject_days']:+6.1f}" if "story_median_of_subject_days" in v else "")
              + (f"  joint {v['joint_median_of_subject_days']:+6.1f}" if "joint_median_of_subject_days" in v else ""))
