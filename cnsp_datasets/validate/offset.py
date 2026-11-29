"""
Offset and drift estimates from a validation result (docs/VALIDATION.md, "Offset and drift").

Offset relative to a reference dataset.
- 'trf' (EEG): the subject's 1-15 Hz envelope TRF (channels x lags, on the BioSemi 64 names) matched as a whole
  against a multichannel template (eeg_hw: accou2023 + fuglsang2018 + etard2019); see TRF and trf_offsets. Replaces
  the 0.5-8 Hz GFP offset for EEG, which is cycle-ambiguous (the TRF rings at ~5 Hz).
Otherwise each subject's TRF is collapsed over channels into a curve of lag:
- 'low' (MEG only, LOW_GFP_MODALITIES): the 0.5-8 Hz envelope TRF's GFP (RMS over channels) divided by the subject's
  median null GFP;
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
import warnings
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfreqz

TEMPLATES = Path(__file__).with_name("templates.json")
OFFSET = dict(
    low=dict(window=(-0.04, 0.25), max_shift=0.1, step=0.001),  # MEG only (LOW_GFP_MODALITIES)
    brainstem=dict(window=(-0.005, 0.045), max_shift=0.02, step=0.0001),
    n_boot=1000, seed=0,
)
MIN_FS_HF = 500  # 'brainstem' offsets only from data at >= this rate (lower rates cannot resolve the response)
DRIFT = dict(min_trials=3, min_trend_trials=4, min_span_s=300.0, n_boot=1000, seed=0)
CURVES = {"low": ("gfp", "null_gfp_50"), "brainstem": ("env", "null_env_50")}
# the 0.5-8 Hz GFP offset ('low') is cycle-ambiguous (the TRF rings at ~5 Hz; das2019's +97 ms was the search edge):
# for EEG it is replaced by the multichannel 1-15 Hz 'trf' offset; kept for MEG until a MEG 'trf' template exists
LOW_GFP_MODALITIES = {"meg"}
# 'trf' offset (EEG): the subject's 1-15 Hz envelope TRF (channels x lags, fitted over `lags`, stored over `keep`)
# matched as a whole (channels x lags) against a multichannel template over `window`, |d| <= max_shift, on a `step`
# grid. Channels are mapped onto the 64 BioSemi 10-20 names (by name, else the nearest electrode within max_deg after a
# sphere fit), so templates and datasets with other montages compare. regressor: 'env' (band-passed envelope), or
# 'phase' / 'psd' (spectrally whitened; whiten()). Chosen by docs/investigations/offset_check/report.md (study).
TRF = dict(fs=128, min_fs=40, band=(1.0, 15.0), lags=(-0.5, 0.9), keep=(-0.4, 0.75), alpha=1.0, regressor="env",
           window=(-0.05, 0.35), max_shift=0.3, step=0.002, min_channels=8, max_deg=15.0, psd_smooth_hz=0.5,
           jump_s=0.05, n_boot=1000, seed=0)
# Trust rule of the 'trf' offset (trust()), from the 2026-11-29 utility study (docs/investigations/offset_check/
# report.md): on 15 EEG datasets, every estimate passing min_r, max_ci_ms and max_jump was within 15 ms of its
# truth or expectation, and none of 8 hardware-aligned controls exceeded flag_ms (their resolution is about +-15 ms,
# so a trusted |offset| <= flag_ms means "no evidence of an offset", not 0). A secondary match peak > max_secondary
# x the main one warns of cycle ambiguity (jehn2025_ci 0.74, diliberto2023 0.72). Subjects with a match r below
# min_subject_r are untrusted (with r >= 0.5, 0 of 105 control/das2019 subjects were > 50 ms off; below, 21-56 %).
TRUST = dict(min_r=0.6, max_ci_ms=30.0, max_jump=0.05, flag_ms=20.0, max_secondary=0.65, min_subject_r=0.5)
MONTAGE_ERROR = "not estimable: montage"  # prefix of a subject's offset_trf error when too few channels map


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
            if "trf" in tpl and modality == "eeg":
                r = trf_offsets(subs, tpl["trf"], cfg.get("trf", TRF))
                if r is not None:
                    res["trf"] = r
            for tier in CURVES:
                if tier not in tpl or (tier == "low" and modality not in LOW_GFP_MODALITIES):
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


# ---------------------------------------------------------------- multichannel 1-15 Hz TRF offset (EEG, 'trf')

def _biosemi64():
    import mne
    m = mne.channels.make_standard_montage("biosemi64")
    return list(m.ch_names), m.get_positions()["ch_pos"]


def _unit(pos):
    """Names and unit vectors (sphere fit) of the finite, non-zero positions in pos {name: xyz}."""
    names = [n for n, p in pos.items() if np.isfinite(p).all() and np.abs(p).sum() > 0]
    if len(names) < 4:
        return [], np.zeros((0, 3))
    P = np.array([pos[n] for n in names], float)
    c = np.linalg.lstsq(np.c_[2 * P, np.ones(len(P))], (P ** 2).sum(1), rcond=None)[0][:3]
    U = P - c
    return names, U / np.linalg.norm(U, axis=1, keepdims=True)


def canonical_map(ch_names, pos, max_deg=TRF["max_deg"]):
    """
    {canonical (BioSemi 64) name: index into ch_names}: by name (case-insensitive), else the nearest electrode within
    max_deg degrees (sphere-fitted positions, pos {name: xyz}); each channel is used at most once.
    """
    canon, cpos = _biosemi64()
    cn, cu = _unit(cpos)
    lower = {c.lower(): i for i, c in enumerate(ch_names)}
    out = {c: lower[c.lower()] for c in canon if c.lower() in lower}
    names, U = _unit({n: pos[n] for n in ch_names if n in pos and ch_names.index(n) not in out.values()})
    for c in canon:
        if c in out or not names:
            continue
        ang = np.degrees(np.arccos(np.clip(U @ cu[cn.index(c)], -1, 1)))
        j = int(np.argmin(ang))
        if ang[j] <= max_deg and ch_names.index(names[j]) not in out.values():
            out[c] = ch_names.index(names[j])
    return out


def montage_error(ch_names, pos, cfg=TRF):
    """
    None if at least cfg min_channels of ch_names map onto the template's BioSemi 64 names (canonical_map), else
    the 'not estimable: montage' reason (e.g. around-ear cEEGrid montages); decides before the TRF is computed.
    """
    n = len(canonical_map(list(ch_names), pos, cfg["max_deg"]))
    if n >= cfg["min_channels"]:
        return None
    return (f"{MONTAGE_ERROR} ({n} of {len(ch_names)} EEG channels map onto the BioSemi 64 template channels by "
            f"name or within {cfg['max_deg']:g} deg; {cfg['min_channels']} needed)")


def whiten(s, band, fs, kind="env", smooth_hz=TRF["psd_smooth_hz"]):
    """
    Regressor of envelope s for the 'trf' offset: 'env' = s band-passed (zero-phase Butterworth, as the neural data);
    'phase' = every in-band frequency bin set to magnitude one (phase only; |X| floored at 1e-3 of its in-band
    median) and weighted by the band-pass's |H|^2, so the band edges taper as the neural data's; 'psd' = divided by
    the square root of the periodogram smoothed over smooth_hz instead. z-scored.
    """
    from cnsp_datasets.validate.load import bandpass
    if kind == "env":
        y = bandpass(s, band, fs)
    else:
        n = len(s)
        X = rfft(s - s.mean())
        f = rfftfreq(n, 1 / fs)
        sos = butter(4, [band[0], min(band[1], 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
        G = np.abs(sosfreqz(sos, worN=f, fs=fs)[1]) ** 2
        if kind == "phase":
            mag = np.abs(X)
        elif kind == "psd":
            mag = np.sqrt(uniform_filter1d(np.abs(X) ** 2, max(1, int(round(smooth_hz * n / fs))), mode="nearest"))
        else:
            raise ValueError(f"regressor must be env, phase or psd, not {kind!r}")
        inb = (f >= band[0]) & (f <= band[1])
        y = irfft(G * X / np.maximum(mag, 1e-3 * np.median(mag[inb])), n)
    return (y - y.mean()) / y.std()


def trf_record(trf, lags_s, ch_names, pos, cfg=TRF):
    """
    The subject's 'trf' offset entry: its TRF (channels x lags) on the canonical channels it maps onto, over
    cfg keep lags (rounded, JSON-ready); None if fewer than cfg min_channels map.
    """
    cmap = canonical_map(list(ch_names), pos, cfg["max_deg"])
    if len(cmap) < cfg["min_channels"]:
        return None
    keep = (lags_s >= cfg["keep"][0] - 1e-9) & (lags_s <= cfg["keep"][1] + 1e-9)
    return dict(channels=list(cmap), source_channels=[ch_names[i] for i in cmap.values()],
                lags_s=np.round(lags_s[keep], 6).tolist(),
                trf=np.round(trf[list(cmap.values())][:, keep], 6).tolist(),
                band=list(cfg["band"]), regressor=cfg["regressor"], fs=cfg["fs"])


def _on_grid(rec, names, grid):
    """(len(names), len(grid)) TRF of an entry (dict channels/lags_s/trf) on a lag grid; NaN rows for absent ones."""
    T = np.asarray(rec["trf"], float)
    y = CubicSpline(np.asarray(rec["lags_s"], float), T, axis=1)(grid)
    out = np.full((len(names), len(grid)), np.nan)
    idx = {c: i for i, c in enumerate(rec["channels"])}
    for k, c in enumerate(names):
        if c in idx:
            out[k] = y[idx[c]]
    return out


def match_trf(F, Tm, d_steps, nt, j0, cfg=TRF):
    """
    corr(d) between the template window Tm (ch, nt) and the curve F (ch, G) read from grid index j0 + j (j = shift
    index) for nt samples, over the channels finite in both; (shifts, corr) with NaN if < min_channels.
    """
    ch = np.isfinite(F).all(1) & np.isfinite(Tm).all(1)
    if ch.sum() < cfg["min_channels"]:
        return np.full(len(d_steps), np.nan)
    Tm = Tm[ch] - Tm[ch].mean()
    W = np.lib.stride_tricks.sliding_window_view(F[ch], nt, axis=1)[:, j0:j0 + len(d_steps)]
    n = Tm.size
    sy = W.sum((0, 2))
    vy = np.einsum("cdt,cdt->d", W, W) - sy ** 2 / n
    return np.einsum("cdt,ct->d", W, Tm) / np.sqrt(np.clip(vy, 1e-300, None)) / np.linalg.norm(Tm)


def _peak(d, r):
    """Parabolic-refined lag of the maximum (NaN at the search edge or all NaN) and the peak value."""
    if not np.isfinite(r).any():
        return np.nan, np.nan
    i = int(np.nanargmax(r))
    if i in (0, len(r) - 1):
        return np.nan, float(r[i])
    a, b, c = r[i - 1:i + 2]
    den = a - 2 * b + c
    return float(d[i] + (0.5 * (a - c) / den if den < 0 else 0.0) * (d[1] - d[0])), float(b)


def _secondary(d, r, min_sep=0.06):
    """Height of the highest other local maximum >= min_sep s from the main one, relative to it (cycle ambiguity)."""
    if not np.isfinite(r).any() or np.nanmax(r) <= 0:
        return np.nan
    i = int(np.nanargmax(r))
    loc = [r[j] for j in range(1, len(r) - 1) if r[j] >= r[j - 1] and r[j] >= r[j + 1] and abs(d[j] - d[i]) >= min_sep]
    return float(max(loc) / r[i]) if loc else np.nan


def trf_offsets(subjects, tpl, cfg=TRF):
    """
    'trf' offset of EEG subjects (their 'offset_trf' entries) against a multichannel template (tpl channels /
    lags_s / trf): per subject (lag, peak r, secondary-peak ratio), on the subject-mean TRF (channels that at least
    half of the subjects have) with a bootstrap CI over subjects and the fraction of resamples > jump_s from it.
    """
    names = list(tpl["channels"])
    step = cfg["step"]
    G = np.arange(np.ceil(cfg["keep"][0] / step), np.floor(cfg["keep"][1] / step) + 1) * step
    t = np.arange(round(cfg["window"][0] / step), round(cfg["window"][1] / step) + 1) * step
    d = np.arange(-round(cfg["max_shift"] / step), round(cfg["max_shift"] / step) + 1) * step
    i0 = int(np.argmin(np.abs(G - t[0])))
    j0 = int(np.argmin(np.abs(G - (t[0] - cfg["max_shift"]))))
    if j0 + len(d) + len(t) - 1 > len(G) or G[0] > t[0] - cfg["max_shift"] + 1e-9:
        raise ValueError("TRF keep lags do not cover the template window +- max_shift")
    Tm = _on_grid(tpl, names, G)[:, i0:i0 + len(t)]
    recs = {str(s["subject"]): s["offset_trf"] for s in subjects if (s.get("offset_trf") or {}).get("trf")}
    if not recs:
        errors = [s["offset_trf"]["error"] for s in subjects if (s.get("offset_trf") or {}).get("error")]
        if not errors:
            return None  # validated before the 'trf' offset
        note = max(set(errors), key=errors.count)
        return dict(n_subjects=len(errors), n_estimated=0, pooled_ms=None, label="not estimable",
                    note=note if note.startswith(MONTAGE_ERROR) else f"{MONTAGE_ERROR}: {note}")  # older jsons
    F = {k: _on_grid(v, names, G) for k, v in recs.items()}
    per = {}
    for k, f in F.items():
        r = match_trf(f, Tm, d, len(t), j0, cfg)
        per[k] = (*_peak(d, r), _secondary(d, r))

    def mean(fs):
        a = np.array(fs)
        with warnings.catch_warnings():  # channels no subject has: NaN, dropped below
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(a, 0)
        m[np.isfinite(a).all(-1).sum(0) < len(a) / 2] = np.nan
        return m

    keys = list(F)
    r = match_trf(mean([F[k] for k in keys]), Tm, d, len(t), j0, cfg)
    pooled, r_pooled = _peak(d, r)
    rng = np.random.default_rng(cfg["seed"])
    boot = np.array([_peak(d, match_trf(mean([F[keys[i]] for i in rng.integers(0, len(keys), len(keys))]), Tm, d,
                                        len(t), j0, cfg))[0] for _ in range(cfg["n_boot"] if len(keys) > 1 else 0)])
    lags = np.array([v[0] for v in per.values()])
    return trust(_clean(dict(
        n_subjects=len(per), n_estimated=int(np.isfinite(lags).sum()), pooled_ms=1e3 * pooled, pooled_r=r_pooled,
        secondary_ratio=_secondary(d, r), ci95_ms=[1e3 * v for v in _ci(boot)],
        n_boot_at_edge=int(np.sum(~np.isfinite(boot))),
        frac_boot_jump=float(np.mean(~np.isfinite(boot) | (np.abs(boot - pooled) > cfg["jump_s"])))
        if len(boot) and np.isfinite(pooled) else None,
        median_subject_ms=1e3 * np.nanmedian(lags) if np.isfinite(lags).any() else np.nan,
        subjects_ms={k: 1e3 * v[0] for k, v in per.items()}, subjects_r={k: v[1] for k, v in per.items()},
        subjects_secondary={k: v[2] for k, v in per.items()},
        regressor=cfg["regressor"], band=list(cfg["band"]), window_ms=[1e3 * w for w in cfg["window"]],
        max_shift_ms=1e3 * cfg["max_shift"],
    )))


def trust(res, cfg=TRUST):
    """
    Add the trust rule's verdict to a 'trf' offset result (JSON-ready, as trf_offsets returns it): label 'trusted'
    if pooled_r >= min_r, the 95 % CI is at most max_ci_ms wide and frac_boot_jump <= max_jump, else 'inconclusive'
    (reasons in label_reasons); flag_offset if trusted and |pooled_ms| > flag_ms; warnings (secondary match peak >
    max_secondary x the main one: cycle ambiguity); subjects_untrusted (match r < min_subject_r, or none).
    """
    r, jump, p = res.get("pooled_r"), res.get("frac_boot_jump"), res.get("pooled_ms")
    lo, hi = res.get("ci95_ms") or [None, None]
    width = None if lo is None or hi is None else hi - lo
    reasons = []
    if p is None:
        reasons.append("pooled match at the search edge")
    if r is None or r < cfg["min_r"]:
        reasons.append(f"r {'n/a' if r is None else f'{r:.2f}'} < {cfg['min_r']:g}")
    if width is None or width > cfg["max_ci_ms"]:
        reasons.append(f"CI {'n/a' if width is None else f'{width:.0f} ms'} > {cfg['max_ci_ms']:g} ms")
    if jump is None or jump > cfg["max_jump"]:
        reasons.append(f"jump {'n/a' if jump is None else f'{jump:.2f}'} > {cfg['max_jump']:g}")
    sec = res.get("secondary_ratio")
    warn = [f"secondary/main match peak {sec:.2f} > {cfg['max_secondary']:g}: cycle ambiguity"] \
        if sec is not None and sec > cfg["max_secondary"] else []
    sub_r = res.get("subjects_r", {})
    untrusted = sorted(k for k, v in sub_r.items() if v is None or v < cfg["min_subject_r"])
    label = "inconclusive" if reasons else "trusted"
    return dict(res, label=label, label_reasons=reasons, flag_offset=label == "trusted" and abs(p) > cfg["flag_ms"],
                warnings=warn, subjects_untrusted=untrusted, n_subjects_trusted=len(sub_r) - len(untrusted))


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
    if "OFFSET_TRF" not in result["config"]:  # validated before the 'trf' offset: keep the 0.5-8 Hz GFP estimates
        summary.setdefault("pre_offset_update", summary.get("offset"))
    summary["offset"] = offsets(result["subjects"], load_templates(args.templates))
    result["config"]["OFFSET_TRUST"] = TRUST
    if not any((s.get("offset_trf") or {}).get("trf") for s in result["subjects"]):
        summary["offset_note"] = ("no subject has an offset_trf: run `python -m cnsp_datasets.validate <dataset> "
                                     "... --json <this file> --update-offset` on the data for the 1-15 Hz 'trf' offset")
    summary["drift"] = drift(result["subjects"])
    if args.write:
        Path(args.json).write_text(json.dumps(result, indent=1))
    if args.fig_dir:
        from cnsp_datasets.validate.report import plot
        Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
        plot(result, Path(args.fig_dir) / "validation.png")
    brief = {m: {t: {k: dict(pooled_ms=v.get("pooled_ms"), label=v.get("label"))
                     for k, v in r.items() if isinstance(v, dict)} for t, r in d.items()}
             for m, d in summary["offset"].items()}
    print(json.dumps(dict(offset_pooled_ms=brief, drift={k: summary["drift"][k] for k in ("within", "trend")}),
                     indent=1))


if __name__ == "__main__":
    main()
