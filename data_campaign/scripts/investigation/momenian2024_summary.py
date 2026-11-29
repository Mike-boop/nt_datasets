"""momenian2024: summarise the caches of momenian2024_validate.py and momenian2024_backward.py (after
herrmann2025_summary.py).

Per subset (all, part1..part4): repo checks.group_summary + report.plot (figs/validation_<subset>.png), grand-mean
GFP/null peak lags, window/noise GFP ratios; flagged weak participants (HK037, HK042, HK023) vs the rest; backward
model pooled and per Part (r, nulls, p, lag-sweep peak + subject-bootstrap 95% CI); FC-cluster TRF P1/N1 per Part;
per-trial tier. Per-Part tiers: low from the backward decoder split by Part (population p_circ and p_mismatch
< 0.05; the repo low tier needs >= 2 trials per subject), mlr/brainstem from the repo validator on that Part alone;
cumulative. Reference numbers from herrmann2025's validation.json (incl. weissbart2019 same-method).
Usage: momenian2024_summary.py <validation dir> <json>
"""
import glob
import json
import os
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.validate import checks, report  # noqa: E402

vdir, jpath = sys.argv[1:3]
SUBSETS = ["all", "part1", "part2", "part3", "part4"]
rng = np.random.default_rng(0)


def gfp_rel(res):
    return np.array(res[0]["lags_s"]), np.mean([np.array(s["gfp"]) / np.array(s["null_gfp_50"]) for s in res], 0)


def gfp_peak(res, lo, hi):
    lags, rel = gfp_rel(res)
    m = (lags >= lo) & (lags <= hi)
    return float(lags[m][np.argmax(rel[m])]), float(rel[m].max())


def ripple(res, window, noise):
    lags, rel = gfp_rel(res)
    f = lambda w: float(rel[(lags >= w[0]) & (lags <= w[1])].mean())  # noqa: E731
    return dict(window_gfp_rel=f(window), noise_gfp_rel=f(noise))


def per_subject(subs):
    rows = []
    for s in subs:
        row = dict(subject=s["subject"], participant=s["participant"], flagged_weak=s["flagged_weak"],
                   n_trials=s["n_trials"])
        if "low" in s:
            row.update(low_r=s["low"]["r"], low_p_circ=s["low"]["p_circ"], low_p_mismatch=s["low"]["p_mismatch"],
                       low_peak_s=s["low"]["peak_s"])
        for t in ("mlr", "brainstem"):
            if t in s:
                row.update({f"{t}_snr": s[t]["snr"], f"{t}_p": s[t]["p"]})
        rows.append(row)
    return rows


def summarise(subs, name, tiers, fig=True):
    summ = checks.group_summary(subs, tiers)
    for t, (lo, hi) in (("low", (0.0, 0.5)), ("mlr", (0.0, 0.075)), ("brainstem", (0.0, 0.075))):
        res = [s[t] for s in subs if t in s]
        if res and t in summ:
            summ[t]["median"] = float(np.median([x["r" if t == "low" else "snr"] for x in res]))
            summ[t]["n_subjects_sig"] = int(sum((x["p_circ"] if t == "low" else x["p"]) < checks.ALPHA for x in res))
            summ[t]["gfp_peak_s"], summ[t]["gfp_peak_rel"] = gfp_peak(res, lo, hi)
            if t != "low":
                summ[t].update(ripple(res, checks.TIERS[t]["window"]["eeg"], checks.HF["noise"]))
                summ[t]["median_null_snr"] = float(np.median([np.median(x["null_snr"]) for x in res]))
    if "low" in summ:
        summ["low"]["n_subjects_sig_mismatch"] = int(sum((s["low"]["p_mismatch"] or 1) < checks.ALPHA
                                                         for s in subs if "low" in s))
    if fig:
        result = dict(config=dict(dataset=f"momenian2024 {name}", reference="average"), summary=summ, subjects=subs)
        os.makedirs(f"{vdir}/figs", exist_ok=True)
        report.plot(result, f"{vdir}/figs/validation_{name}.png")
    return summ


out = dict(dataset="momenian2024", reference="average (62 scalp channels; M1/M2 misc, VEO/HEO eog, EKG/EMG excluded)",
           regressor="placed-sentence audio track HK<id>_part<p> (envelope / half-wave rectified)",
           flagged_weak=["HK037", "HK042", "HK023"], config=None, subsets={}, weak_vs_other={}, per_subject={})
caches = {}
for name in SUBSETS:
    subs = [json.load(open(f)) for f in sorted(glob.glob(f"{vdir}/run/cache/{name}/S*.json"))]
    if not subs:
        continue
    tiers = checks.ALL_TIERS if name == "all" else ("mlr", "brainstem")
    caches[name] = subs
    out["subsets"][name] = summarise(subs, name, tiers)
    out["subsets"][name]["n_subjects_total"] = len(subs)
    out["per_subject"][name] = per_subject(subs)
    weak = [s for s in subs if s["flagged_weak"]]
    other = [s for s in subs if not s["flagged_weak"]]
    w = dict(other=summarise(other, name + "_other", tiers, fig=False))
    for t, key in (("low", "r"), ("mlr", "snr"), ("brainstem", "snr")):
        a = [s[t][key] for s in weak if t in s]
        b = [s[t][key] for s in other if t in s]
        if len(a) and len(b):
            allv = np.sort(np.r_[a, b])
            w[f"{t}_mannwhitney_p_weak_lower"] = float(mannwhitneyu(a, b, alternative="less").pvalue)
            w[f"{t}_weak"] = {s["participant"]: dict(value=s[t][key], p=s[t]["p_circ" if t == "low" else "p"],
                                                     **({"p_mismatch": s[t]["p_mismatch"]} if t == "low" else {}),
                                                     rank_of_n=[int(np.searchsorted(allv, s[t][key])) + 1, len(allv)])
                              for s in weak if t in s}
    out["weak_vs_other"][name] = w
out["config"] = dict(LOW=checks.LOW, HF=checks.HF, TIERS=checks.TIERS, UNIT_RANGES=checks.UNIT_RANGES, picks="eeg",
                     reference="average")

trials = [dict(t, participant=s["participant"]) for s in caches.get("all", []) for t in s["trials"]]
if trials:
    dur = np.array([t["neural_s"] - t["stim_s"] for t in trials if "neural_s" in t])
    std = np.array([t["median_std"]["eeg"] for t in trials if "median_std" in t])
    out["sanity"] = dict(
        n_trials=len(trials), n_errors=int(sum("error" in t for t in trials)),
        errors=[(t["participant"], t["trial"], t["error"]) for t in trials if "error" in t],
        n_flagged=int(sum(bool(t.get("flags")) for t in trials)),
        flags=sorted({f"{t['participant']} t{t['trial']}: {f}" for t in trials for f in t.get("flags", [])}),
        duration_diff_s=dict(min=float(dur.min()), median=float(np.median(dur)), max=float(dur.max()),
                             note="neural - stimulus (64 Hz lengths); stimulus track ends at the last sentence end"),
        eeg_median_std_uV=dict(min=float(std.min() * 1e6), median=float(np.median(std) * 1e6),
                               max=float(std.max() * 1e6), note="1 Hz high-pass, 64 Hz, average reference"),
        n_flat_channels=int(sum(t.get("n_flat", 0) for t in trials)),
        n_nan_channels=int(sum(t.get("n_nan", 0) for t in trials)))

bw = [json.load(open(f)) for f in sorted(glob.glob(f"{vdir}/backward/S*.json"))]


def parabolic_peak(x, y):
    i = int(np.clip(np.argmax(y), 1, len(y) - 2))
    a, b, c = y[i - 1:i + 2]
    d = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
    return float(x[i] + d * (x[1] - x[0]))


N_BOOT = 2000


def boot_null(nulls):
    return np.mean([np.asarray(n)[rng.integers(0, len(n), N_BOOT)] for n in nulls], 0)


def backward_summary(group, sel_fn=lambda s: True):
    shifts = np.array(bw[0]["shifts_s"])
    rows, sweeps, nulls_c, nulls_m = [], [], [], []
    for s in bw:
        dec = s["clean_all"]
        if dec is None or not sel_fn(s):
            continue
        sel = [j for j, i in enumerate(dec["trial_index"]) if group is None or s["trials"][i]["group"] == group]
        if not sel:
            continue
        r = np.array(dec["r"])[sel]
        nc = boot_null([dec["null_circ"][j] for j in sel])
        nm = boot_null([dec["null_mismatch"][j] for j in sel])
        sw = np.array([dec["sweep"][j] for j in sel]).mean(0)
        rows.append(dict(participant=s["participant"], flagged_weak=s["flagged_weak"], n_trials=len(sel),
                         r=float(r.mean()), p_circ=checks.p_value(r.mean(), nc),
                         p_mismatch=checks.p_value(r.mean(), nm), sweep_peak_s=parabolic_peak(shifts, sw)))
        sweeps.append(sw); nulls_c.append(nc); nulls_m.append(nm)
    if not rows:
        return None
    r = np.array([x["r"] for x in rows])
    sweeps = np.array(sweeps)
    gm = sweeps.mean(0)
    boot = [parabolic_peak(shifts, sweeps[rng.integers(0, len(sweeps), len(sweeps))].mean(0)) for _ in range(1000)]
    weak = [x["r"] for x in rows if x["flagged_weak"]]
    oth = [x["r"] for x in rows if not x["flagged_weak"]]
    sp = np.array([x["sweep_peak_s"] for x in rows])
    res = dict(
        n_subjects=len(rows), n_trials=int(sum(x["n_trials"] for x in rows)), mean_r=float(r.mean()),
        median_r=float(np.median(r)), r_quartiles=[float(q) for q in np.percentile(r, [25, 75])],
        n_subjects_r_le_0=int((r <= 0).sum()),
        p_circ=checks.p_value(r.mean(), np.mean(nulls_c, 0)),
        p_mismatch=checks.p_value(r.mean(), np.mean(nulls_m, 0)),
        median_null_circ_mean=float(np.median([x.mean() for x in nulls_c])),
        wilcoxon_p_vs_circ_null_mean=float(wilcoxon(r, [x.mean() for x in nulls_c], alternative="greater").pvalue)
        if len(r) > 5 else None,
        n_subjects_sig_circ=int(sum(x["p_circ"] < 0.05 for x in rows)),
        n_subjects_sig_mismatch=int(sum(x["p_mismatch"] < 0.05 for x in rows)),
        sweep_peak_s=parabolic_peak(shifts, gm),
        sweep_peak_boot95_s=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        sweep_tolerance_s=1 / 64,
        sweep_r_at_0=float(gm[np.argmin(np.abs(shifts))]), sweep_r_max=float(gm.max()),
        subject_sweep_peak_s=dict(median=float(np.median(sp)), iqr=[float(q) for q in np.percentile(sp, [25, 75])],
                                  n_within_1_sample=int(sum(abs(sp) <= 1 / 64)),
                                  n_within_50ms=int(sum(abs(sp) <= 0.05)),
                                  outside_50ms={x["participant"]: x["sweep_peak_s"] for x in rows
                                                if abs(x["sweep_peak_s"]) > 0.05}),
        weak_median_r=float(np.median(weak)) if weak else None, other_median_r=float(np.median(oth)) if oth else None,
        weak_mannwhitney_p_lower=float(mannwhitneyu(weak, oth, alternative="less").pvalue) if weak and oth else None,
        per_subject=rows, grand_sweep=gm.tolist())
    res["pass"] = bool(res["p_circ"] < 0.05 and res["p_mismatch"] < 0.05)
    return res


P1W, N1W = (0.02, 0.09), (0.07, 0.2)


def latency(trfs, lags):
    p1m, n1m = (lags >= P1W[0]) & (lags <= P1W[1]), (lags >= N1W[0]) & (lags <= N1W[1])
    pk = lambda y, m, sgn: parabolic_peak(lags[m], sgn * y[m])  # noqa: E731
    gm = np.mean(trfs, 0)
    return dict(n_subjects=len(trfs), grand_P1_s=pk(gm, p1m, 1), grand_N1_s=pk(gm, n1m, -1),
                subject_P1_median_s=float(np.median([pk(t, p1m, 1) for t in trfs])),
                subject_N1_median_s=float(np.median([pk(t, n1m, -1) for t in trfs])),
                subject_N1_iqr_s=[float(x) for x in np.percentile([pk(t, n1m, -1) for t in trfs], [25, 75])],
                grand_trf=gm.tolist())


if bw:
    out["backward"] = dict(
        method="LOTO (leave-one-Part-out) ridge backward decoder, 62 ch, lags 0-250 ms, lambda 0.1 x mean eigenvalue,"
               " 64 Hz, 0.5-8 Hz, avg ref; nulls: 50 circular shifts (>= 5 s) and the other Parts' envelopes (<= 3) "
               "per held-out trial (subject null: 2000 draws of one null value per trial; population: mean of the "
               "subject nulls); lag sweep +-1 s in 1-sample (15.6 ms) steps, parabolic peak, subject-bootstrap CI; "
               "subjects with one Part (HK044) have no decoder",
        pooled={g: backward_summary(None if g == "all" else g) for g in SUBSETS},
        pooled_excluding_flagged=backward_summary(None, lambda s: not s["flagged_weak"]))
    lags = np.array(bw[0]["trf_lags_s"])
    out["latency_trf_fc"] = dict(
        method="forward TRF of the envelope, 128 Hz, 1-15 Hz, FC mean (FZ CZ F3 F4 C3 C4), avg ref (62 ch); "
               "P1 = max 20-90 ms, N1 = min 70-200 ms (same code as herrmann2025)", lags_s=lags.tolist(),
        **{g: latency([np.array(s["trf_fc"][g]) for s in bw if g in s["trf_fc"]], lags) for g in SUBSETS})

# tiers per Part (see docstring) and per trial
tiers_part = {}
for p in SUBSETS[1:]:
    seq = [("low", (out.get("backward", {}).get("pooled", {}).get(p) or {}).get("pass", False)),
           ("mlr", out["subsets"].get(p, {}).get("mlr", {}).get("pass", False)),
           ("brainstem", out["subsets"].get(p, {}).get("brainstem", {}).get("pass", False))]
    tier = "none"
    for t, ok in seq:
        if not ok:
            break
        tier = t
    tiers_part[p] = dict(tier=tier, **{f"{t}_pass": ok for t, ok in seq})
out["validation_tier_pooled"] = out["subsets"].get("all", {}).get("validation_tier")
out["validation_tier_per_part"] = tiers_part
out["trial_validation_tier"] = []
for s in bw:
    for t in s["trials"]:
        out["trial_validation_tier"].append(dict(participant=s["participant"], trial=t["trial"], part=t["part"],
                                                 tier=tiers_part.get(t["group"], {}).get("tier")))
out["trial_validation_tier_counts"] = dict(Counter(t["tier"] for t in out["trial_validation_tier"]))

# reference numbers (herrmann2025 validation.json: its own and the collected reference datasets)
H = str(paths.REPO / "cnsp_datasets/datasets/herrmann2025/validation.json")
h = json.load(open(H))
ref = {k: v for k, v in h["reference_datasets"].items() if k != "weissbart2019_same_method_16ch"}
wb = h["reference_datasets"].get("weissbart2019_same_method_16ch")
if wb:
    ref["weissbart2019_same_method_16ch"] = dict(
        note=wb["note"], backward={k: v for k, v in wb["backward"].items() if not isinstance(v, (list, dict))},
        latency={k: v for k, v in wb["latency"].items() if k != "grand_trf"})
hb = h["backward"]["clean_all_trials_decoder"]["clear"]
ref["herrmann2025_clear_same_method_16ch"] = dict(
    backward={k: v for k, v in hb.items() if not isinstance(v, (list, dict))},
    latency={k: v for k, v in h["latency_trf_fc"]["clear"].items() if k != "grand_trf"},
    validator={t: {k: v for k, v in h["subsets"]["clear"][t].items() if not isinstance(v, (list, dict))}
               for t in ("low", "mlr", "brainstem")})
ref["note"] = ("backward r here uses 62 channels vs 16 in herrmann2025/weissbart2019-16ch, so r magnitudes are not "
               "directly comparable; lag-sweep peak and TRF latencies are")
out["reference_datasets"] = ref
json.dump(out, open(jpath, "w"), indent=1)
print(json.dumps({k: {t: {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}
                      for t, v in s.items() if isinstance(v, dict)} for k, s in out["subsets"].items()}, indent=1))
