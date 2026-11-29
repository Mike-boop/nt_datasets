"""Summary JSON and diagnostic figure for a validation run."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cnsp_datasets.validate.checks import COH, COH_HF, HF, LOW, TIERS  # noqa: E402

TRUE, NULL, INK, MLR = "#2a78d6", "#a3a29c", "#52514e", "#d9822b"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def _rel(res, key, lags):
    """Mean over subjects of a per-lag statistic relative to that subject's median null GFP (noise level = 1)."""
    return np.mean([np.interp(lags, np.array(s["lags_s"]) * 1e3, np.array(s[key]) / np.array(s["null_gfp_50"]))
                    for s in res], 0)


def _score_panel(ax, subjects, key, value, null):
    """Per-subject value (dot) against the 5-95 % range of its nulls (bar)."""
    for i, s in enumerate(subjects):
        lo, hi = np.percentile(s[key][null], [5, 95])
        ax.plot([i, i], [lo, hi], color=NULL, linewidth=4, solid_capstyle="round")
        ax.plot(i, s[key][value], "o", color=TRUE, markersize=6)
    ax.set_xticks(range(len(subjects)), [s["subject"] for s in subjects], fontsize=7,
                  rotation=90 if len(subjects) > 25 else 0)


def _butterfly_panel(ax, grand, band):
    """Grand-average 0.5-8 Hz TRF per channel (butterfly) and its GFP on the same axes."""
    if grand:
        lags = np.array(grand["lags_s"]) * 1e3
        trf = np.array(grand["trf"])
        ax.plot(lags, trf.T, color=NULL, linewidth=0.6, alpha=0.6)
        ax.plot(lags, np.sqrt((trf ** 2).mean(0)), color=TRUE, linewidth=2, label="GFP")
        ax.plot([], [], color=NULL, linewidth=0.8, label=f"channels ({len(trf)})")
        ax.axhline(0, color=INK, linewidth=0.5)
        ax.axvline(0, color=INK, linewidth=0.5, linestyle=":")
        ax.legend(frameon=False, fontsize=8)
        band += f", grand average of {grand['n_subjects']} subjects"
    _style(ax, f"Forward TRF {band}", "lag (ms)", "TRF (z-scored envelope to z-scored channel)")


def _hf_gfp_panel(ax, subjects):
    """30-60 Hz and 30-250 Hz TRF GFP (mean over subjects of GFP / median null GFP) on the same axes."""
    any_res = False
    for (tier, cfg), color in zip(TIERS.items(), (MLR, TRUE)):
        res = [s[tier] for s in subjects if tier in s]
        if not res:
            continue
        any_res = True
        lags = np.array(max((s["lags_s"] for s in res), key=len)) * 1e3  # finest grid (mixed rates)
        modality = next(s["modality"] for s in subjects if tier in s)
        w = cfg["window"][modality]
        ax.axvspan(w[0] * 1e3, w[1] * 1e3, color=color, alpha=0.08, linewidth=0)
        ax.fill_between(lags, 1, _rel(res, "null_gfp_95", lags), color=color, alpha=0.15, linewidth=0)
        ax.plot(lags, _rel(res, "gfp", lags), color=color, linewidth=1.6,
                label=f"{cfg['band'][0]}-{cfg['band'][1]} Hz ({tier}; shaded: null 50-95%, window)")
    if any_res:
        ax.axvspan(HF["noise"][0] * 1e3, HF["noise"][1] * 1e3, color=NULL, alpha=0.12, linewidth=0,
                   label="noise window")
        ax.axhline(1, color=NULL, linewidth=1)
        ax.legend(frameon=False, fontsize=7)
    else:
        ax.text(0.5, 0.5, "not available (data rate or stimulus)", transform=ax.transAxes, ha="center", color=INK)
    _style(ax, "Forward TRF GFP, 30-60 Hz and 30-250 Hz", "lag (ms)", "GFP / median null GFP")


def _coherence_panel(ax, spectrum, title, band, xlabel=True, legend=True):
    """Mean over subjects of the channel-mean |coherency| (and the complex mean over subjects) against nulls."""
    if spectrum:
        f = np.array(spectrum["freqs"])
        ax.axvspan(*band, color=TRUE, alpha=0.08, linewidth=0, label="summary band")
        m = spectrum["mean"]
        ax.fill_between(f, m["null_50"], m["null_95"], color=NULL, alpha=0.35, linewidth=0,
                        label="null median to 95th percentile")
        ax.plot(f, m["coh"], color=TRUE, linewidth=1.4, label="mean over subjects")
        if "pooled" in spectrum:
            p = spectrum["pooled"]
            ax.plot(f, p["null_95"], color=INK, linewidth=0.8, linestyle=":", label="pooled null 95th percentile")
            ax.plot(f, p["coh"], color=INK, linewidth=1.0, label="complex mean over subjects")
        ax.set_yscale("log")
        if legend:
            ax.legend(frameon=False, fontsize=6, loc="lower left", ncol=2)
    else:
        ax.text(0.5, 0.5, "not available (data rate or stimulus)", transform=ax.transAxes, ha="center", color=INK)
    _style(ax, title, "frequency (Hz)" if xlabel else "", "|coherency|")


def _fmt_ci(r):
    """' [lo, hi]' of an offset result's 95% CI (ms), or ''."""
    ci = r.get("ci95_ms") or [None, None]
    return f" [{ci[0]:+.1f}, {ci[1]:+.1f}]" if None not in ci else ""


def _fmt_trf(r):
    """The 'trf' offset: pooled value, 95% CI, trust label (offset.trust), its reasons and warnings."""
    if r.get("label") == "not estimable":
        return f"trf {r.get('note') or 'not estimable'}"
    value = "edge" if r.get("pooled_ms") is None else f"{r['pooled_ms']:+.1f}{_fmt_ci(r)} ms"
    out = f"trf {value} ({r['n_estimated']} subj)"
    if r.get("label"):
        out += f" {r['label']}" + (" -> OFFSET" if r.get("flag_offset") else "")
        out += f" ({', '.join(r['label_reasons'])})" if r.get("label_reasons") else ""
    return out + "".join(f"; warning: {w}" for w in r.get("warnings", []))


def _fmt_offset(summary):
    """
    One line per modality: offset vs each template (pooled, 95% CI): trf (EEG, 1-15 Hz, with its trust label), low
    (MEG) and brainstem.
    """
    lines = []
    for modality, by_tpl in summary.get("offset", {}).items():
        for name, res in by_tpl.items():
            parts = []
            for tier in ("trf", "low", "brainstem"):
                r = res.get(tier)
                if tier == "trf" and r:
                    parts.append(_fmt_trf(r))
                elif r and r.get("pooled_ms") is not None:
                    parts.append(f"{tier} {r['pooled_ms']:+.1f}{_fmt_ci(r)} ms ({r['n_estimated']} subj)")
            if parts:
                star = " (other modality: indicative)" if res.get("indicative") else ""
                lines.append(f"{modality.upper()} offset vs {name}{star}: " + "; ".join(parts))
    d = summary.get("drift", {})
    dl = []
    for kind in ("within", "trend"):
        r = d.get(kind, {})
        if r.get("median_ppm") is not None:
            ci = r.get("ci95_ppm") or [None, None]
            ci = f" [{ci[0]:+.0f}, {ci[1]:+.0f}]" if None not in ci else ""
            dl.append(f"{kind} {r['median_ppm']:+.0f}{ci} ppm (n={r['n_estimable']})")
        elif r:
            dl.append(f"{kind}: not estimable")
    if dl:
        lines.append("drift: " + "; ".join(dl))
    return "\n".join(lines)


def plot(result, path):
    """
    Four panels: top left, 0.5-8 Hz forward-model scores vs circular-shift nulls per subject; top right, the
    grand-average 0.5-8 Hz TRF as a butterfly plot with its GFP; bottom left, 30-60 Hz and 30-250 Hz TRF GFPs on the
    same axes; bottom right, two stacked panels with a shared (log) frequency axis: the 128 Hz envelope coherence
    and, where the data rate allows, the 500 Hz high-frequency coherence, each with its null band. The title holds
    the tier, the offset against the reference templates (* = other modality, indicative) and the drift.
    """
    subjects = result["subjects"]
    summary = result["summary"]
    fig = plt.figure(figsize=(12, 9.5), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    band = f"{LOW['band'][0]}-{LOW['band'][1]} Hz"

    low = [s for s in subjects if "low" in s]
    ax = fig.add_subplot(gs[0, 0])
    _score_panel(ax, low, "low", "r", "null_circ")
    ax.plot([], [], color=NULL, linewidth=4, label="circular-shift null (5-95%)")
    ax.plot([], [], "o", color=TRUE, label="cross-validated r")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, f"Forward model {band}: prediction score", "subject", "r (mean over channels)")

    _butterfly_panel(fig.add_subplot(gs[0, 1]), summary.get("low", {}).get("grand_trf"), band)
    _hf_gfp_panel(fig.add_subplot(gs[1, 0]), subjects)

    sub = gs[1, 1].subgridspec(2, 1)
    ax_lo = fig.add_subplot(sub[0])
    ax_hi = fig.add_subplot(sub[1], sharex=ax_lo)
    cfg = result["config"]
    lo_cfg, hi_cfg = cfg.get("COH", COH), cfg.get("COH_HF", COH_HF)
    _coherence_panel(ax_lo, summary.get("coherence", {}).get("spectrum"),
                     f"Envelope coherence ({lo_cfg['fs']} Hz, {lo_cfg['window']:g} s windows)", lo_cfg["band"],
                     xlabel=False)
    _coherence_panel(ax_hi, summary.get("coherence_hf", {}).get("spectrum"),
                     f"High-frequency coherence (rectified waveform, {hi_cfg['fs']} Hz, {hi_cfg['window']:g} s)",
                     hi_cfg["band"], legend=summary.get("coherence", {}).get("spectrum") is None)
    ax_lo.set_xscale("log")
    ax_lo.set_xlim(0.2, hi_cfg["fs"] / 2)
    plt.setp(ax_lo.get_xticklabels(), visible=False)

    title = f"{cfg.get('dataset', '')}  validation tier: {summary['validation_tier']}  (reference: {cfg.get('reference')})"
    extra = _fmt_offset(summary)
    fig.suptitle(title + ("\n" + extra if extra else ""), x=0.01, ha="left", fontsize=10)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_arrays(subjects, path):
    """
    Per-subject arrays in one npz, keys '<subject>/<name>': channels; low, mlr, brainstem (true TRF, channels x
    lags, over the scored lags) with <tier>_lags_s; coherence (pooled complex coherency, frequencies x channels)
    with coherence_freqs. The low TRF maps the z-scored envelope to z-scored channels; the mlr and brainstem TRFs map
    the z-scored feature to the band-passed data in SI units (V, T, T/m).
    """
    arrays = {f"{s['subject']}/{k}": v for s in subjects for k, v in s.get("arrays", {}).items()}
    np.savez_compressed(path, **arrays)


def save(result, json_path, fig_dir=None):
    """
    Write the full result to json_path and, if fig_dir is given, the diagnostic figure. Subjects' arrays (validate
    with save_trfs) go to '<json stem>_trfs.npz' next to json_path.
    """
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    subjects = result["subjects"]
    for s in subjects:
        for k in ("_coherence", "_coherence_hf", "_low_trf"):  # kept by validate_subject for pooling
            s.pop(k, None)
    if any("arrays" in s for s in subjects):
        save_arrays(subjects, Path(json_path).with_name(Path(json_path).stem + "_trfs.npz"))
    plain = dict(result, subjects=[{k: v for k, v in s.items() if k != "arrays"} for s in subjects])
    Path(json_path).write_text(json.dumps(plain, indent=1))
    if fig_dir is not None:
        Path(fig_dir).mkdir(parents=True, exist_ok=True)
        plot(plain, Path(fig_dir) / "validation.png")
