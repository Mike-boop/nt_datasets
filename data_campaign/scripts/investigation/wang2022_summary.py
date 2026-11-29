"""wang2022: summarise the caches of wang2022_validate.py into validation.json + figures; adapted from
yang2026_summary.py (helper functions parabolic_peak .. latency copied unchanged). One variant ("asis": the data as
shipped, already tSSS'd by the authors, no Maxwell filtering in the validation), one condition ("story"), unit =
subject. Additions: per-trial backward significance against each trial's own nulls, backward r per visit (session),
population summaries without sub-04 (known weak responder), MEG references habersetzer2025 / yang2026.
Usage: wang2022_summary.py <validation dir> <json>
"""
import glob
import json
import os
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.validate import checks, report  # noqa: E402

vdir, jpath = sys.argv[1:3]
V = "asis"
SUBSETS = ("all",)
COND = "story"
WEAK = 4
rng = np.random.default_rng(0)
N_BOOT = 2000


def parabolic_peak(x, y):
    i = int(np.clip(np.argmax(y), 1, len(y) - 2))
    a, b, c = y[i - 1:i + 2]
    d = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
    return float(x[i] + d * (x[1] - x[0]))


def local_peak(x, y, m):
    """Highest local maximum of y inside mask m (parabolic interpolation); None if y has no local maximum there."""
    idx = [i for i in np.flatnonzero(m) if 0 < i < len(y) - 1 and y[i] > y[i - 1] and y[i] >= y[i + 1]]
    if not idx:
        return None
    i = max(idx, key=lambda k: y[k])
    a, b, c = y[i - 1:i + 2]
    return float(x[i] + 0.5 * (a - c) / (a - 2 * b + c) * (x[1] - x[0]))


def gfp_peak(res, lo, hi):
    lags = np.array(res[0]["lags_s"])
    rel = np.mean([np.array(s["gfp"]) / np.array(s["null_gfp_50"]) for s in res], 0)
    m = (lags >= lo) & (lags <= hi)
    return float(lags[m][np.argmax(rel[m])]), float(rel[m].max())


def ripple(res, window, noise):
    lags = np.array(res[0]["lags_s"])
    rel = np.mean([np.array(s["gfp"]) / np.array(s["null_gfp_50"]) for s in res], 0)
    f = lambda w: float(rel[(lags >= w[0]) & (lags <= w[1])].mean())  # noqa: E731
    near0 = (lags >= -0.005) & (lags <= 0.005)
    return dict(window_gfp_rel=f(window), noise_gfp_rel=f(noise), lag0_gfp_rel_max=float(rel[near0].max()))


def summarise(subs, title, fig):
    summ = checks.group_summary(subs, checks.ALL_TIERS)
    for t, (lo, hi) in (("low", (0.0, 0.5)), ("mlr", (0.0, 0.075)), ("brainstem", (0.0, 0.075))):
        res = [s[t] for s in subs if t in s]
        if res and t in summ:
            key = "r" if t == "low" else "snr"
            summ[t]["median" + ("_r" if t == "low" else "_snr")] = float(np.median([x[key] for x in res]))
            summ[t]["n_subjects_sig"] = int(sum((x["p_circ"] if t == "low" else x["p"]) < checks.ALPHA for x in res))
            summ[t]["gfp_peak_s"], summ[t]["gfp_peak_rel"] = gfp_peak(res, lo, hi)
            if t != "low":
                summ[t].update(ripple(res, checks.TIERS[t]["window"]["meg"], checks.HF["noise"]))
                summ[t]["median_null_snr"] = float(np.median([np.median(x["null_snr"]) for x in res]))
                summ[t]["window_s"] = list(checks.TIERS[t]["window"]["meg"])
                summ[t]["noise_window_s"] = list(checks.HF["noise"])
                summ[t]["band_hz"] = list(checks.TIERS[t]["band"])
                summ[t]["subjects_not_sig"] = [s["subject"] for s in subs if t in s and s[t]["p"] >= checks.ALPHA]
            else:
                summ[t]["n_subjects_sig_mismatch"] = (None if all(x["p_mismatch"] is None for x in res) else
                                                      int(sum((x["p_mismatch"] or 1) < checks.ALPHA for x in res)))
                summ[t]["subjects_not_sig"] = [s["subject"] for s in subs if t in s and s[t]["p_circ"] >= checks.ALPHA]
    if fig:
        result = dict(config=dict(dataset=title, picks="mag", reference=None), summary=summ, subjects=subs)
        os.makedirs(f"{vdir}/figs", exist_ok=True)
        for s in subs:
            s["subject"] = s.get("unit", s["subject"])
        report.plot(result, f"{vdir}/figs/validation_{title.replace(' ', '_')}.png")
    return summ


def boot_null(nulls):
    if not all(len(n) for n in nulls):
        return None  # one stimulus per site: no mismatched-stimulus null
    return np.mean([np.asarray(n)[rng.integers(0, len(n), N_BOOT)] for n in nulls], 0)


def backward_summary(caches, cond):
    shifts = np.array(caches[0]["backward"]["shifts_s"])
    rows, sweeps, nc_all, nm_all = [], [], [], []
    for s in caches:
        b = s["backward"]
        sel = [j for j, c in enumerate(b["conditions"]) if cond is None or c == cond]
        if not sel:
            continue
        r = np.array(b["r"])[sel]
        nc = boot_null([b["null_circ"][j] for j in sel])
        nm = boot_null([b["null_mismatch"][j] for j in sel])
        sw = np.array([b["sweep"][j] for j in sel]).mean(0)
        rows.append(dict(subject=s["subject"], n_trials=len(sel), r=float(r.mean()),
                         r_trials=r.tolist(), p_circ=checks.p_value(r.mean(), nc),
                         p_mismatch=checks.p_value(r.mean(), nm) if nm is not None else None, sweep_peak_s=parabolic_peak(shifts, sw)))
        sweeps.append(sw); nc_all.append(nc); nm_all.append(nm)
    r = np.array([x["r"] for x in rows])
    sweeps = np.array(sweeps)
    gm = sweeps.mean(0)
    boot = [parabolic_peak(shifts, sweeps[rng.integers(0, len(sweeps), len(sweeps))].mean(0)) for _ in range(1000)]
    sp = np.array([x["sweep_peak_s"] for x in rows])
    return dict(
        n_subjects=len(rows), n_trials=int(sum(x["n_trials"] for x in rows)), mean_r=float(r.mean()),
        median_r=float(np.median(r)), min_r=float(r.min()),
        p_circ=checks.p_value(r.mean(), np.mean(nc_all, 0)),
        p_mismatch=checks.p_value(r.mean(), np.mean(nm_all, 0)) if nm_all[0] is not None else None,
        null_circ_mean_r=float(np.mean(nc_all)), null_circ_95_of_population_mean=float(np.percentile(np.mean(nc_all, 0), 95)),
        null_mismatch_mean_r=float(np.mean(nm_all)) if nm_all[0] is not None else None,
        wilcoxon_p_vs_circ_null_mean=float(wilcoxon(r, [x.mean() for x in nc_all], alternative="greater").pvalue),
        n_subjects_sig_circ=int(sum(x["p_circ"] < 0.05 for x in rows)),
        n_subjects_sig_mismatch=int(sum(x["p_mismatch"] < 0.05 for x in rows)) if nm_all[0] is not None else None,
        subjects_not_sig_circ=[x["subject"] for x in rows if x["p_circ"] >= 0.05],
        sweep_peak_s=parabolic_peak(shifts, gm),
        sweep_peak_boot95_s=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        sweep_tolerance_s=1 / 64,
        sweep_pass=bool(abs(parabolic_peak(shifts, gm)) <= 1 / 64),
        sweep_r_at_0=float(gm[np.argmin(np.abs(shifts))]), sweep_r_max=float(gm.max()),
        subject_sweep_peak_s=dict(median=float(np.median(sp)), min=float(sp.min()), max=float(sp.max()),
                                  n_within_1_sample=int(sum(abs(sp) <= 1 / 64))),
        per_subject=rows, grand_sweep=gm.tolist())


def latency(caches, cond):
    lags = np.array(caches[0]["latency_trf"]["lags_s"])
    g = [np.array(s["latency_trf"]["gfp"][cond]) for s in caches if cond in s["latency_trf"]["gfp"]]
    gm = np.mean(g, 0)
    m50, m100 = (lags >= 0.03) & (lags <= 0.08), (lags >= 0.08) & (lags <= 0.16)
    pk = lambda y, m: local_peak(lags, y, m)  # noqa: E731
    med = lambda v: float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else None  # noqa: E731
    return dict(n_subjects=len(g), grand_M50_s=pk(gm, m50), grand_M100_s=pk(gm, m100),
                grand_peak_0_300ms_s=pk(gm, (lags >= 0) & (lags <= 0.3)),
                subject_M50_median_s=med([pk(x, m50) for x in g]),
                n_subjects_M50_local_max=sum(pk(x, m50) is not None for x in g),
                subject_M100_median_s=med([pk(x, m100) for x in g]),
                n_subjects_M100_local_max=sum(pk(x, m100) is not None for x in g),
                subject_M100_iqr_s=[float(v) for v in np.percentile([x for x in (pk(y, m100) for y in g) if x is not None]
                                                                     or [np.nan], [25, 75])],
                grand_gfp=gm.tolist())




def tier_of(s):
    st = "none"
    if s.get("low", {}).get("p_circ", 1) < 0.05 and (s.get("low", {}).get("p_mismatch") or 0) < 0.05:
        st = "low"
        if s.get("mlr", {}).get("p", 1) < 0.05:
            st = "mlr"
            if s.get("brainstem", {}).get("p", 1) < 0.05:
                st = "brainstem"
    return st

BINS = [(-75, -20), (-20, -5), (-5, 5), (5, 18), (18, 28), (28, 45), (45, 75)]


def hf_profile(s):
    """Descriptive: TRF GFP / null median GFP per lag bin (ms) for an HF tier result (mean, max, lag of max)."""
    lg, g, n = np.array(s["lags_s"]) * 1e3, np.array(s["gfp"]), np.array(s["null_gfp_50"])
    o = {}
    for a, b in BINS:
        m = (lg >= a) & (lg <= b)
        q = g[m] / n[m]
        o[f"{a}..{b}ms"] = dict(mean=round(float(q.mean()), 3), max=round(float(q.max()), 3),
                                at_ms=float(lg[m][np.argmax(q)]))
    o["peak_ms_all_lags"] = float(lg[np.argmax(g / n)])
    return o



cs = [json.load(open(f)) for f in sorted(glob.glob(f"{vdir}/cache/{V}/S*.json"))]
for c in cs:
    c["subsets"]["all"]["unit"] = c["unit"]
out = dict(dataset="wang2022", modality="meg", picks="mag (102 magnetometers); no re-referencing",
           units="subject (all 60 stories of the 6 visits together)",
           preprocessing="standardised data as stored: tSSS by the authors (MaxFilter 2.2.15, tSSS 30 s / 0.98, per "
                         "FIF proc_history); no further Maxwell filtering, no notch, no ICA; info bads excluded "
                         "(none marked)",
           alignment="onset = STI101 code 1 + 39.5 ms (authors' sound-sensor delay), +500 ppm drift corrected",
           memory="per trial: pass 1 loads one trial (all channels) for sanity, keeps 64/128 Hz magnetometer "
                  "features; backward LOTO from per-trial X'X / X'y sums (exact); pass 2 repo "
                  "checks.validate_subject on all 60 trials of a subject with magnetometers picked before loading "
                  "(the validator keeps only 64 Hz data and summed HF cross-correlations), so no subsetting was "
                  "needed: every statistic is per subject over all 60 trials",
           scripts=[str(paths.R / "scripts/meg/wang2022_validate.py"),
                    str(paths.R / "scripts/meg/wang2022_summary.py"),
                    str(paths.R / "scripts/meg/wang2022_run.sh")],
           config=dict(LOW=checks.LOW, HF=checks.HF, TIERS=checks.TIERS, UNIT_RANGES=checks.UNIT_RANGES),
           n_subjects=len(cs))
subs = [c["subsets"]["all"] for c in cs]
out["repo_validator"] = summarise(subs, "wang2022 asis all", fig=True)
subs_nw = [c["subsets"]["all"] for c in cs if c["subject"] != WEAK]
if len(subs_nw) < len(subs):
    out["repo_validator_without_sub04"] = summarise(subs_nw, "wang2022 asis without sub-04", fig=False)
out["per_subject"] = [
    dict(subject=s["subject"], low_r=s.get("low", {}).get("r"), low_p_circ=s.get("low", {}).get("p_circ"),
         low_p_mismatch=s.get("low", {}).get("p_mismatch"), low_trf_peak_s=s.get("low", {}).get("peak_s"),
         low_null_circ_95=float(np.percentile(s["low"]["null_circ"], 95)) if "low" in s else None,
         low_null_mismatch_95=float(np.percentile(s["low"]["null_mismatch"], 95)) if s.get("low", {}).get("null_mismatch") else None,
         low_trial_offset_median_ms=1e3 * float(np.median(s["low"]["trial_offsets_s"])) if "low" in s else None,
         low_drift_ppm_median=float(np.median(s["low"]["drift_ppm"])) if "low" in s else None,
         mlr_snr=s.get("mlr", {}).get("snr"), mlr_p=s.get("mlr", {}).get("p"),
         mlr_null_snr_95=float(np.percentile(s["mlr"]["null_snr"], 95)) if "mlr" in s else None,
         brainstem_snr=s.get("brainstem", {}).get("snr"), brainstem_p=s.get("brainstem", {}).get("p"),
         brainstem_null_snr_95=float(np.percentile(s["brainstem"]["null_snr"], 95)) if "brainstem" in s else None,
         tier=tier_of(s),
         hf_gfp_rel_profile={t: hf_profile(s[t]) for t in ("mlr", "brainstem") if t in s})
    for s in subs]
for c in cs:
    c["subject_id"] = c["subject"]
    c["subject"] = c["unit"]
out["backward"] = dict(
    method="LOTO (all 60 trials of the subject) ridge backward decoder, 102 magnetometers, lags 0-250 ms, lambda "
           "0.1 x mean eigenvalue, 64 Hz, 0.5-8 Hz; nulls per held-out trial: 50 circular shifts (>= 5 s) and the 59 "
           "other stories' envelopes (mismatch, np.resize; 60 different stories, so a valid mismatch null); subject "
           "null = 2000 draws of one null value per trial; lag sweep +-1 s in 15.6 ms steps (positive = stimulus "
           "delayed), parabolic peak, subject bootstrap CI; tolerance 1 sample (15.6 ms)",
    all=backward_summary(cs, None))
nw = [c for c in cs if c["subject_id"] != WEAK]
if len(nw) < len(cs):
    out["backward"]["without_sub04"] = {k: x for k, x in backward_summary(nw, None).items()
                                        if k not in ("per_subject", "grand_sweep")}
# per trial: r against the trial's own nulls; per visit
ptr, visit = [], {}
for c in cs:
    b = c["backward"]
    for j, r in enumerate(b["r"]):
        q_c, q_m = np.percentile(b["null_circ"][j], 95), np.percentile(b["null_mismatch"][j], 95)
        ptr.append(dict(subject=c["subject_id"], session=b["sessions"][j], trial=b["trials"][j], r=r,
                        null_circ_95=float(q_c), null_mismatch_95=float(q_m),
                        sig_circ=bool(r > q_c), sig_mismatch=bool(r > q_m),
                        sweep_peak_s=parabolic_peak(np.array(b["shifts_s"]), np.array(b["sweep"][j]))))
        visit.setdefault((c["subject_id"], b["sessions"][j]), []).append(r)
out["backward"]["per_trial_counts"] = {
    f"sub-{s:02d}": dict(n=sum(t["subject"] == s for t in ptr),
                         n_sig_circ=sum(t["sig_circ"] for t in ptr if t["subject"] == s),
                         n_sig_mismatch=sum(t["sig_mismatch"] for t in ptr if t["subject"] == s),
                         r_min=float(min(t["r"] for t in ptr if t["subject"] == s)),
                         r_median=float(np.median([t["r"] for t in ptr if t["subject"] == s])),
                         trial_sweep_peak_ms_median=1e3 * float(np.median([t["sweep_peak_s"] for t in ptr if t["subject"] == s])),
                         n_trial_sweep_peak_outside_1_sample=sum(abs(t["sweep_peak_s"]) > 1 / 64 for t in ptr if t["subject"] == s))
    for s in sorted({t["subject"] for t in ptr})}
out["backward"]["per_trial"] = ptr
out["backward"]["per_visit_mean_r"] = {f"sub-{s:02d}": {f"ses-{v}": float(np.mean(visit[(s, v)]))
                                                         for (s2, v) in sorted(visit) if s2 == s}
                                       for s in sorted({k[0] for k in visit})}
out["latency_trf"] = dict(method="forward TRF Hilbert envelope -> 102 magnetometers, 128 Hz, 1-15 Hz, lags -200..600 ms, "
                                 "ridge alpha 1; GFP per subject, mean over subjects; M50 = GFP max 30-80 ms, M100 = GFP "
                                 "max 80-160 ms (highest local maximum in the window; None if none)",
                          lags_s=cs[0]["latency_trf"]["lags_s"], **{COND: latency(cs, COND)})
if len(nw) < len(cs):
    out["latency_trf"]["without_sub04"] = {k: x for k, x in latency(nw, COND).items() if k != "grand_gfp"}
lags_t = np.array(cs[0]["latency_trf"]["lags_s"])
out["latency_trf"]["per_subject"] = {
    c["unit"]: dict(M50_s=local_peak(lags_t, np.array(c["latency_trf"]["gfp"][COND]), (lags_t >= 0.03) & (lags_t <= 0.08)),
                    M100_s=local_peak(lags_t, np.array(c["latency_trf"]["gfp"][COND]), (lags_t >= 0.08) & (lags_t <= 0.16)))
    for c in cs}
pop = out["repo_validator"]["validation_tier"]
rows = []
for c in cs:
    st = tier_of(c["subsets"]["all"])
    for t in c["sanity"]:
        rows.append(dict(subject=c["subject_id"], session=t["session"], trial=t["trial"], tier_population=pop,
                         tier_subject=st))
out["trial_validation_tier"] = rows
out["trial_validation_tier_counts"] = dict(population=dict(Counter(t["tier_population"] for t in rows)),
                                           subject=dict(Counter(t["tier_subject"] for t in rows)))
trials = [t for c in cs for t in c["sanity"]]
dur = np.array([t["neural_s"] - t["stim_s"] for t in trials])
types = sorted({k for t in trials for k in t["median_std"]})
out["sanity"] = dict(
    n_trials=len(trials), n_flagged=int(sum(bool(t["flags"]) for t in trials)),
    flags=sorted({f for t in trials for f in t["flags"]}),
    flagged_trials=[dict(subject=c["subject_id"], trial=t["trial"], flags=t["flags"]) for c in cs for t in c["sanity"]
                    if t["flags"]],
    duration_diff_s=dict(min=float(dur.min()), max=float(dur.max()), median=float(np.median(dur))),
    hours=float(sum(t["neural_s"] for t in trials) / 3600),
    median_std_after_1Hz_HP={k: dict(min=float(min(t["median_std"][k] for t in trials)),
                                     median=float(np.median([t["median_std"][k] for t in trials])),
                                     max=float(max(t["median_std"][k] for t in trials))) for k in types},
    unit_ranges_checked=checks.UNIT_RANGES,
    n_flat_channels=int(sum(t["n_flat"] for t in trials)), n_nan_channels=int(sum(t["n_nan"] for t in trials)),
    n_bads=int(sum(len(t["bads"]) for c in cs for t in c["trial_info"])),
    note="flat = channel std < 1e-3 x median std over all channels (any type, incl. BIO001 misc); duration = neural - "
         "stimulus (64 Hz envelope length)")
out["validation_tier"] = pop

D = str(paths.REPO / "cnsp_datasets/datasets")
out["reference_datasets"] = {}
hz = json.load(open(f"{D}/habersetzer2025/validation.json"))
yz = json.load(open(f"{D}/yang2026_base/validation.json"))
pick = lambda d, ks: {k: d[k] for k in ks if k in d}  # noqa: E731
TK = ("n_subjects", "median_r", "median_snr", "p", "p_circ", "p_mismatch", "n_subjects_sig", "gfp_peak_s")
BK = ("median_r", "n_subjects_sig_circ", "p_circ", "sweep_peak_s", "sweep_peak_boot95_s")
LK = ("grand_M50_s", "grand_M100_s", "subject_M50_median_s", "subject_M100_median_s")
for v in ("tsss", "raw"):
    vv = hz["variants"][v]
    out["reference_datasets"][f"habersetzer2025_{v}"] = dict(
        source=f"{D}/habersetzer2025/validation.json", **{t: pick(vv["subsets"]["all"][t], TK) for t in ("low", "mlr", "brainstem")},
        backward=pick(vv["backward"]["all"], BK), latency={c: pick(vv["latency_trf"][c], LK) for c in ("audiobook1", "audiobook2")},
        validation_tier=vv["subsets"]["all"]["validation_tier"])
for site in ("en", "ru"):
    for v in ("tsss", "raw"):
        vv = yz["sites"][site]["variants"].get(v)
        if not vv:
            continue
        out["reference_datasets"][f"yang2026_{site}_{v}"] = dict(
            source=f"{D}/yang2026_base/validation.json", **{t: pick(vv["subsets"]["all"][t], TK) for t in ("low", "mlr", "brainstem")},
            backward=pick(vv["backward"]["all"], BK), latency=pick(vv["latency_trf"]["conversation"], LK),
            validation_tier=vv["subsets"]["all"]["validation_tier"])
json.dump(out, open(jpath, "w"), indent=1)

s = out["repo_validator"]
print(json.dumps({t: {k: x for k, x in s[t].items() if not isinstance(x, (list, dict))}
                  for t in ("low", "mlr", "brainstem") if t in s}), s["validation_tier"])
if "repo_validator_without_sub04" in out:
    s = out["repo_validator_without_sub04"]
    print("w/o sub-04", json.dumps({t: {k: x for k, x in s[t].items() if not isinstance(x, (list, dict))}
                                    for t in ("low", "mlr", "brainstem") if t in s}), s["validation_tier"])
for r in out["per_subject"]:
    print(r)
b = out["backward"]["all"]
print("backward", {k: x for k, x in b.items() if not isinstance(x, (list, dict))}, b["sweep_peak_boot95_s"], b["subject_sweep_peak_s"])
for r in b["per_subject"]:
    print("  ", {k: x for k, x in r.items() if k != "r_trials"})
print("backward w/o sub-04", out["backward"].get("without_sub04"))
print("per-trial", out["backward"]["per_trial_counts"])
print("per-visit", out["backward"]["per_visit_mean_r"])
print("latency", {k: x for k, x in out["latency_trf"][COND].items() if not isinstance(x, list)})
print("latency w/o sub-04", out["latency_trf"].get("without_sub04"))
print("latency per subject", out["latency_trf"]["per_subject"])
print("tiers", out["trial_validation_tier_counts"])
print("sanity", json.dumps({k: x for k, x in out["sanity"].items() if k != "flagged_trials"}))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
sh = np.array(cs[0]["backward"]["shifts_s"])
for c in cs:
    ax[0].plot(sh * 1e3, np.mean(c["backward"]["sweep"], 0), lw=0.8, label=c["unit"])
ax[0].plot(sh * 1e3, b["grand_sweep"], "k", lw=2, label=f"mean (peak {b['sweep_peak_s'] * 1e3:+.1f} ms)")
lt = out["latency_trf"]
for c in cs:
    ax[1].plot(lags_t * 1e3, c["latency_trf"]["gfp"][COND], lw=0.8, label=c["unit"])
ax[1].plot(lags_t * 1e3, lt[COND]["grand_gfp"], "k", lw=2, label="mean")
for c in cs:
    rr = c["backward"]["r"]
    ax[2].plot(np.arange(len(rr)), rr, ".", ms=4, label=c["unit"])
ax[0].set(xlabel="stimulus shift (ms)", ylabel="backward r", title="lag sweep per subject")
ax[1].set(xlabel="lag (ms)", ylabel="GFP (z units)", title="latency TRF GFP, 1-15 Hz, 102 mag")
ax[2].set(xlabel="trial (presentation order within subject)", ylabel="backward r", title="per-trial backward r")
for a in ax:
    a.legend(fontsize=7, frameon=False)
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{vdir}/figs/backward_sweep_latency.png", dpi=120)
