"""
Offset and drift estimates from a validation result (docs/VALIDATION.md, "Offset and drift").

Offset relative to a reference dataset. Each subject's TRF is collapsed over channels into a curve of lag:
- 'low': the 0.5-8 Hz envelope TRF's GFP (RMS over channels) divided by the subject's median null GFP;
- 'brainstem': the 30-250 Hz TRF's Hilbert-envelope GFP (RMS over channels of the analytic-signal magnitude)
  divided by its median null; smooth enough to cross-correlate at sub-ms precision (only subjects whose
  high-frequency rate is >= MIN_FS_HF = 500 Hz).
The lag d that maximises the Pearson correlation between the template (over its window) and the curve read at
template lag + d (cubic spline, band-limited enough for smooth GFP curves) is the offset: d > 0 means the
dataset's response comes d s later than the reference's (same sign as the validator's trial offsets). Peaks at the
edge of the search range give NaN. Estimated per subject and on the subject-mean curve ('pooled'), with a bootstrap
CI over subjects (percentile, OFFSET n_boot resamples of the subject-mean curve).

Templates (templates.json, made by make_templates.py from validation.json files): accou2023 (EEG, hardware-aligned,
average reference, grade good) and schueller2024 (MEG magnetometers, hardware-verified onsets with the stated 6 ms
tube delay). Each dataset is compared with every template, per modality; an EEG template applied to MEG (or the
reverse) is indicative only, because MEG and EEG see different generators with different latencies and the
collapsed curves differ in shape. The offset measures response latency relative to the reference, not only timing
error: speech in noise, children, attention or other stimuli shift it too.

Drift. Per subject, from the low tier's per-trial offsets:
- 'within': the median over trials of the per-trial drift (offset of the second half minus the first, over half the
  trial length; low drift_ppm), with SE 1.2533 * SD / sqrt(n); estimable with >= DRIFT min_trials finite values;
- 'trend': the slope of the per-trial offsets over elapsed time within each session (session-demeaned least
  squares), with its SE; elapsed time is the cumulative trial duration in (session, trial) order, so gaps between
  trials are ignored (the slope is an upper bound on |drift| if trials are separated) and trials must be sorted in
  presentation order. A trend measures drift only where onsets were not re-synchronised every trial; with per-trial
  hardware onsets, 'within' is the drift and 'trend' shows latency changes. Estimable with >= DRIFT min_trend_trials
  finite offsets spanning >= DRIFT min_span_s.
Pooled: median over estimable subjects with a bootstrap CI.
"""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

TEMPLATES = Path(__file__).with_name("templates.json")
OFFSET = dict(
    low=dict(window=(-0.04, 0.25), max_shift=0.1, step=0.001),
    brainstem=dict(window=(-0.005, 0.045), max_shift=0.02, step=0.0001),
    n_boot=1000, seed=0,
)
MIN_FS_HF = 500  # 'brainstem' offsets only from data at >= this rate (lower rates cannot resolve the response)
DRIFT = dict(min_trials=3, min_trend_trials=4, min_span_s=300.0, n_boot=1000, seed=0)
CURVES = {"low": ("gfp", "null_gfp_50"), "brainstem": ("env", "null_env_50")}


def subject_curve(res, tier):
    """(lags_s, collapsed curve) of one subject's tier result, or None if the keys are missing (older runs)."""
    key, null = CURVES[tier]
    if key not in res or null not in res:
        return None
    return np.asarray(res["lags_s"], float), np.asarray(res[key], float) / np.asarray(res[null], float)


def estimate_lag(lags, curve, t_lags, template, cfg):
    """
    Lag (s) maximising corr(template(t), curve(t + d)) over the template window, |d| <= max_shift; NaN at the
    search edge or if the curve does not cover window + shifts. Returns (lag, peak correlation).
    """
    t = np.arange(cfg["window"][0], cfg["window"][1] + 1e-9, cfg["step"])
    d = np.arange(-cfg["max_shift"], cfg["max_shift"] + 1e-9, cfg["step"])
    d = d[(t[0] + d >= lags[0] - 1e-9) & (t[-1] + d <= lags[-1] + 1e-9)]  # shifts the curve covers
    if len(d) < 3 or not np.all(np.isfinite(curve)):
        return np.nan, np.nan
    tm = np.interp(t, t_lags, template)
    tm = (tm - tm.mean()) / np.linalg.norm(tm - tm.mean())
    y = CubicSpline(lags, curve)(t[None, :] + d[:, None])
    y = y - y.mean(1, keepdims=True)
    r = (y @ tm) / np.linalg.norm(y, axis=1)
    i = int(np.argmax(r))
    if i in (0, len(d) - 1):
        return np.nan, float(r[i])
    a, b, c = r[i - 1:i + 2]
    frac = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
    return float(d[i] + frac * cfg["step"]), float(b)


def mean_curve(curves, cfg):
    """
    Mean of subjects' curves (lags, curve) on a regular grid (cfg step) over the lags all of them cover, within the
    template window +- max_shift; returns (grid, mean, per-subject curves on the grid) or None.
    """
    lo = max(cfg["window"][0] - cfg["max_shift"], max(c[0][0] for c in curves))
    hi = min(cfg["window"][1] + cfg["max_shift"], min(c[0][-1] for c in curves))
    if hi <= lo:
        return None
    g = np.arange(np.ceil(lo / cfg["step"] - 1e-6) * cfg["step"], hi + 1e-9, cfg["step"])
    ok = [CubicSpline(lags, c)(g) for lags, c in curves]
    return g, np.mean(ok, 0), ok


def load_templates(path=TEMPLATES):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def _ci(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 1 else [np.nan, np.nan]


def offsets(subjects, templates=None, cfg=OFFSET):
    """
    Offsets of each modality's subjects against every template, per tier: per subject, pooled (subject-mean curve)
    with a bootstrap CI over subjects, and the median of the per-subject lags. JSON-ready (NaN -> None).
    """
    templates = load_templates() if templates is None else templates
    out = {}
    for modality in sorted({s.get("modality", "eeg") for s in subjects}):
        subs = [s for s in subjects if s.get("modality", "eeg") == modality]
        out[modality] = {}
        for name, tpl in templates.items():
            res = dict(template_modality=tpl["modality"], indicative=tpl["modality"] != modality)
            for tier in CURVES:
                if tier not in tpl:
                    continue
                t_lags, template = np.asarray(tpl[tier]["lags_s"]), np.asarray(tpl[tier]["curve"])
                curves = {s["subject"]: subject_curve(s[tier], tier) for s in subs if tier in s
                          and (tier == "low" or s.get("fs_hf", 0) >= MIN_FS_HF)}
                curves = {k: v for k, v in curves.items() if v is not None}
                if not curves:
                    continue
                per = {str(k): estimate_lag(*v, t_lags, template, cfg[tier]) for k, v in curves.items()}
                m = mean_curve(list(curves.values()), cfg[tier])
                pooled, r_pooled, boot = np.nan, np.nan, []
                if m is not None:
                    g, mean, ok = m
                    pooled, r_pooled = estimate_lag(g, mean, t_lags, template, cfg[tier])
                    rng = np.random.default_rng(cfg["seed"])
                    ok = np.array(ok)
                    boot = [estimate_lag(g, ok[rng.integers(0, len(ok), len(ok))].mean(0), t_lags, template,
                                         cfg[tier])[0] for _ in range(cfg["n_boot"] if len(ok) > 1 else 0)]
                lags = np.array([v[0] for v in per.values()])
                res[tier] = _clean(dict(
                    n_subjects=len(per), n_estimated=int(np.isfinite(lags).sum()),
                    pooled_ms=1e3 * pooled, pooled_r=r_pooled, ci95_ms=[1e3 * v for v in _ci(boot)],
                    n_boot_at_edge=int(np.sum(~np.isfinite(boot))) if len(boot) else 0,
                    median_subject_ms=1e3 * np.nanmedian(lags) if np.isfinite(lags).any() else np.nan,
                    subjects_ms={k: 1e3 * v[0] for k, v in per.items()},
                    subjects_r={k: v[1] for k, v in per.items()},
                ))
            out[modality][name] = res
    return out


def _clean(x):
    """NaN -> None, numpy scalars -> float, recursively (valid JSON)."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x


def _slope(t, y, groups):
    """Least-squares slope of y on t with a separate intercept per group, and its SE."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    tc, yc = t.copy(), y.copy()
    for g in set(groups):
        m = np.array([gi == g for gi in groups])
        tc[m] -= t[m].mean()
        yc[m] -= y[m].mean()
    sxx = (tc ** 2).sum()
    if sxx <= 0:
        return np.nan, np.nan
    b = (tc * yc).sum() / sxx
    dof = len(y) - 1 - len(set(groups))
    se = np.sqrt(((yc - b * tc) ** 2).sum() / dof / sxx) if dof > 0 else np.nan
    return b, se


def subject_drift(sub, cfg=DRIFT):
    """Within-trial and across-trial (trend) drift of one subject (ppm), with SEs and estimability flags."""
    low = sub.get("low", {})
    within = np.array([d for d in low.get("drift_ppm", []) if d is not None], float)
    out = dict(within_ppm=np.nan, within_se_ppm=np.nan, within_n=len(within), within_estimable=False,
               trend_ppm=np.nan, trend_se_ppm=np.nan, trend_n=0, trend_span_s=0.0, trend_estimable=False)
    if len(within) >= cfg["min_trials"]:
        out.update(within_ppm=float(np.median(within)),
                   within_se_ppm=float(1.2533 * within.std(ddof=1) / np.sqrt(len(within))), within_estimable=True)
    t, y, g, elapsed = [], [], [], {}
    for trial in sub.get("trials", []):
        if "neural_s" not in trial:
            continue
        ses = trial.get("session")
        start = elapsed.get(ses, 0.0)
        elapsed[ses] = start + trial["neural_s"]
        if trial.get("offset_s") is not None:
            t.append(start + trial["neural_s"] / 2)
            y.append(trial["offset_s"])
            g.append(ses)
    if t:
        span = max(np.ptp([ti for ti, gi in zip(t, g) if gi == s]) for s in set(g))
        out.update(trend_n=len(t), trend_span_s=float(span))
        if len(t) >= cfg["min_trend_trials"] and span >= cfg["min_span_s"]:
            b, se = _slope(t, y, g)
            if np.isfinite(b):
                out.update(trend_ppm=float(1e6 * b), trend_se_ppm=float(1e6 * se), trend_estimable=True)
    return out


def drift(subjects, cfg=DRIFT):
    """Per-subject drift (subject_drift) and, per kind, the median over estimable subjects with a bootstrap CI."""
    per = {str(s["subject"]): subject_drift(s, cfg) for s in subjects if "low" in s}
    out = dict(subjects=per)
    rng = np.random.default_rng(cfg["seed"])
    for kind in ("within", "trend"):
        v = np.array([d[f"{kind}_ppm"] for d in per.values() if d[f"{kind}_estimable"]])
        res = dict(n_estimable=len(v), median_ppm=np.nan, ci95_ppm=[np.nan, np.nan])
        if len(v):
            res["median_ppm"] = float(np.median(v))
            if len(v) > 1:
                res["ci95_ppm"] = _ci([np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(cfg["n_boot"])])
        res["note"] = "estimable" if len(v) else "not estimable (too few trials or offsets, or too short a span)"
        out[kind] = res
    return _clean(out)


def main(argv=None):
    """Recompute offset and drift for an existing validation.json (summary keys offset, drift); optionally redraw."""
    import argparse
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("json")
    p.add_argument("--templates", default=str(TEMPLATES))
    p.add_argument("--write", action="store_true", help="write the keys back into the json")
    p.add_argument("--fig-dir", help="also redraw the validation figure into this directory")
    p.add_argument("--retier", action="store_true",
                   help="also recompute the mlr/brainstem summaries and the tier with the current rules (checks.retier)")
    args = p.parse_args(argv)
    result = json.loads(Path(args.json).read_text())
    if args.retier:
        from cnsp_datasets.validate.checks import retier
        retier(result)
    summary = result["summary"]
    summary["offset"] = offsets(result["subjects"], load_templates(args.templates))
    summary["drift"] = drift(result["subjects"])
    if args.write:
        Path(args.json).write_text(json.dumps(result, indent=1))
    if args.fig_dir:
        from cnsp_datasets.validate.report import plot
        Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
        plot(result, Path(args.fig_dir) / "validation.png")
    brief = {m: {t: {k: v.get("pooled_ms") for k, v in r.items() if isinstance(v, dict)} for t, r in d.items()}
             for m, d in summary["offset"].items()}
    print(json.dumps(dict(offset_pooled_ms=brief, drift={k: summary["drift"][k] for k in ("within", "trend")}),
                     indent=1))


if __name__ == "__main__":
    main()
