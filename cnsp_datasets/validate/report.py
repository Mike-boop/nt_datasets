"""Summary JSON and diagnostic figure for a validation run."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cnsp_datasets.validate.checks import COH, HF, LOW, TIERS  # noqa: E402

TRUE, NULL, INK = "#2a78d6", "#a3a29c", "#52514e"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def _trf_panel(ax, res, title, window=None, noise=None):
    """Mean over subjects of the TRF GFP relative to that subject's median null GFP at each lag (noise level = 1)."""
    if res:
        lags = np.array(max((s["lags_s"] for s in res), key=len)) * 1e3  # finest grid (mixed rates)
        if window is not None:
            ax.axvspan(window[0] * 1e3, window[1] * 1e3, color=TRUE, alpha=0.1, linewidth=0, label="latency window")
        if noise is not None:
            ax.axvspan(noise[0] * 1e3, noise[1] * 1e3, color=NULL, alpha=0.15, linewidth=0, label="noise window")
        rel = lambda key: np.mean([np.interp(lags, np.array(s["lags_s"]) * 1e3,  # noqa: E731
                                             np.array(s[key]) / np.array(s["null_gfp_50"])) for s in res], 0)
        ax.fill_between(lags, 1, rel("null_gfp_95"), color=NULL, alpha=0.3, linewidth=0,
                        label="null median to 95th percentile")
        ax.axhline(1, color=NULL, linewidth=1)
        ax.plot(lags, rel("gfp"), color=TRUE, linewidth=2, label="TRF")
        ax.legend(frameon=False, fontsize=8)
    _style(ax, title, "lag (ms)", "GFP / median null GFP")


def _score_panel(ax, subjects, key, value, null):
    """Per-subject value (dot) against the 5-95 % range of its nulls (bar)."""
    for i, s in enumerate(subjects):
        lo, hi = np.percentile(s[key][null], [5, 95])
        ax.plot([i, i], [lo, hi], color=NULL, linewidth=4, solid_capstyle="round")
        ax.plot(i, s[key][value], "o", color=TRUE, markersize=6)
    ax.set_xticks(range(len(subjects)), [s["subject"] for s in subjects], fontsize=7)


def _coherence_panel(ax, spectrum):
    """Mean over subjects of the channel-mean |coherency| (and the complex mean over subjects) against nulls."""
    if spectrum:
        f = np.array(spectrum["freqs"])
        ax.axvspan(*COH["band"], color=TRUE, alpha=0.08, linewidth=0, label="summary band")
        m = spectrum["mean"]
        ax.fill_between(f, m["null_50"], m["null_95"], color=NULL, alpha=0.35, linewidth=0,
                        label="null median to 95th percentile")
        ax.plot(f, m["coh"], color=TRUE, linewidth=1.6, label="mean over subjects")
        if "pooled" in spectrum:
            p = spectrum["pooled"]
            ax.plot(f, p["null_95"], color=INK, linewidth=0.8, linestyle=":", label="pooled null 95th percentile")
            ax.plot(f, p["coh"], color=INK, linewidth=1.2, label="complex mean over subjects")
        ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=8)
    _style(ax, f"Envelope coherence ({COH['window']:g} s windows)", "frequency (Hz)", "channel-mean |coherency|")


def plot(result, path):
    """
    Six panels: 0.5-8 Hz encoding scores vs nulls and TRF GFP; MLR and brainstem TRF GFPs; envelope coherence
    spectrum and per-subject band coherence vs nulls.
    """
    subjects = result["subjects"]
    fig, axs = plt.subplots(3, 2, figsize=(11, 10.5), layout="constrained")
    band = f"{LOW['band'][0]}-{LOW['band'][1]} Hz"

    low = [s for s in subjects if "low" in s]
    ax = axs[0, 0]
    _score_panel(ax, low, "low", "r", "null_circ")
    ax.plot([], [], color=NULL, linewidth=4, label="circular-shift null (5-95%)")
    ax.plot([], [], "o", color=TRUE, label="cross-validated r")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, f"Forward model {band}: encoding score", "subject", "r (mean over channels)")

    _trf_panel(axs[0, 1], [s["low"] for s in low], f"Forward TRF {band} (envelope)")
    for ax, (tier, cfg) in zip(axs[1], TIERS.items()):
        res = [s for s in subjects if tier in s]
        window = cfg["window"][res[0]["modality"]] if res else None
        _trf_panel(ax, [s[tier] for s in res], f"Forward TRF {cfg['band'][0]}-{cfg['band'][1]} Hz ({tier})",
                   window, HF["noise"])

    _coherence_panel(axs[2, 0], result["summary"].get("coherence", {}).get("spectrum"))
    coh = [s for s in subjects if "coherence" in s]
    ax = axs[2, 1]
    _score_panel(ax, coh, "coherence", "band_coh", "null_band")
    if coh:
        ax.plot([], [], color=NULL, linewidth=4, label="global-shift null (5-95%)")
        ax.plot([], [], "o", color=TRUE, label="coherence")
        ax.legend(frameon=False, fontsize=8)
    _style(ax, f"Envelope coherence {COH['band'][0]}-{COH['band'][1]} Hz", "subject", "channel-mean |coherency|")

    title = result["config"].get("dataset", "")
    fig.suptitle(f"{title}  validation tier: {result['summary']['validation_tier']}", x=0.01, ha="left", fontsize=12)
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
        s.pop("_coherence", None)  # null coherency kept by validate_subject for pooling
    if any("arrays" in s for s in subjects):
        save_arrays(subjects, Path(json_path).with_name(Path(json_path).stem + "_trfs.npz"))
    plain = dict(result, subjects=[{k: v for k, v in s.items() if k != "arrays"} for s in subjects])
    Path(json_path).write_text(json.dumps(plain, indent=1))
    if fig_dir is not None:
        Path(fig_dir).mkdir(parents=True, exist_ok=True)
        plot(plain, Path(fig_dir) / "validation.png")
