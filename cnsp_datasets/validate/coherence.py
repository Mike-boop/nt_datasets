"""
Stimulus-response coherence: Welch complex coherency between the stimulus envelope and every channel, pooled over a
subject's trials (weighted by duration), against global circular-shift nulls.

Adapted from eeg-envelope-coherence-neuroimage (`src/coherence/coherence.py`: windowed_fft, shifted_cross_spectrum;
`scripts/coherence/get_pooled_coherence.py`: duration-weighted pooling of complex coherency over trials and
global-shift nulls; unpublished, commit 70de408). Same estimator: periodic Hann windows, constant detrend per window,
coherency C = Sxy / sqrt(Sxx Syy); the density scaling and one-sided folding cancel in that ratio and are left out.
Nulls shift the neural windows against the stimulus windows by a random number of frames per trial and draw, at
least min_shift apart (the shift preserves the overlap correlation of neighbouring windows).

Outlier-window rejection (2026-11-27, user-approved). Per trial, windows whose neural power (mean over channels and
the frequencies in reject_band, i.e. 0.5 Hz to Nyquist by default) exceeds reject_neural x the trial's median
window, and windows whose stimulus power exceeds reject_stim x its median, are left out. Why: on accou2023
(tmp/review/accou2023/anm/hf_edge_check, results.json and robust_heatmaps.png) whole-run coherence with the
rectified audio was dominated by a handful of windows where the stimulus is loud non-speech (music jingles at 3-5x
the speech RMS) and the EEG has large transients: a few windows dominate both auto-spectra and the cross-spectrum,
so coherence far exceeded the frame-shift null in a narrow band (150-250 Hz). The frame-shift null does not catch
this, since a shift keeps each outlier window in the sum but separates the two kinds of outlier. Dropping EEG windows
above 5x and stimulus windows above 20x the median removed the artefact while genuine responses stayed or grew.
Rejection is by window, not by pair, and identical for the true and the null coherency: a rejected stimulus window
t and a rejected neural window j never enter any sum, so a null draw pairs S[t] with X[t - k] only when both are kept,
and its cross- and auto-spectra are summed over exactly those pairs (per-shift denominators, so |coherency| <= 1 and
a shift never brings a rejected window back). The pooling weight is the number of kept true pairs. With the
defaults, speech envelopes at 128 Hz never reach 20x (diliberto2020: max 3.8x; accou2023 audiobooks: max 15x, the
jingles), so the stimulus criterion only guards against extreme events (it matters for high-rate features such as
the rectified waveform); the neural criterion drops ~1-5 % of windows (transients). Set reject_neural /
reject_stim to None to disable either.
"""
import numpy as np
from scipy.fft import fft, ifft, rfft, rfftfreq

from cnsp_datasets.validate.models import p_value

COH = dict(fs=128, window=5.0, overlap=0.8, n_null=100, min_shift=30.0, band=(0.5, 8.0),
           reject_neural=5.0, reject_stim=20.0, reject_band=(0.5, None))
# high-frequency coherence (alongside the 30-60 / 30-250 Hz tiers, data at >= fs only): the half-wave-rectified
# waveform (or a shipped envelope at >= fs) against every channel at 500 Hz, 1 s windows; neural outlier power is
# measured from 30 Hz (slow drifts would otherwise decide the rejection)
COH_HF = dict(fs=500, window=1.0, overlap=0.5, n_null=100, min_shift=30.0, band=(30.0, 200.0),
              reject_neural=5.0, reject_stim=20.0, reject_band=(30.0, None))
MAX_SEGMENT_VALUES = 2e7  # windowed samples held at once (channels x windows x window length)


def windowed_fft(x, nperseg, hop):
    """Per-window spectra (F, n_frames, C) of x (C, n): constant detrend, periodic Hann taper, rfft."""
    n_frames = 1 + (x.shape[-1] - nperseg) // hop
    idx = np.arange(nperseg)[None, :] + hop * np.arange(n_frames)[:, None]
    seg = x[:, idx]  # (C, n_frames, nperseg)
    seg = seg - seg.mean(-1, keepdims=True)
    seg *= 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nperseg) / nperseg)
    return np.ascontiguousarray(rfft(seg, axis=-1).transpose(2, 1, 0))


def shifted_cross(S, X, shift):
    """
    Cross-spectrum (F, C) of the stimulus S (F, n_frames) with the neural windows X (F, n_frames, C) moved by shift
    (X[t - shift] paired with S[t]; the source's shifted_cross_spectrum, unscaled). Reference for all_shifts.
    """
    n = X.shape[1]
    shift %= n
    Sc = np.conj(S)
    return (np.matmul(Sc[:, None, :shift], X[:, n - shift:]) + np.matmul(Sc[:, None, shift:], X[:, :n - shift]))[:, 0]


def all_shifts(S, X):
    """
    shifted_cross for every shift at once, (F, n_frames, C): per frequency a circular cross-correlation along the
    windows, sum_t conj(S[t]) X[t - k] = ifft(fft(conj S)[w] fft(X)[-w])[k], so all nulls cost a few FFTs.
    """
    n = X.shape[1]
    B = fft(X, axis=1)[:, -np.arange(n) % n]
    return ifft(fft(np.conj(S), axis=1)[:, :, None] * B, axis=1)


def keep_windows(power, factor):
    """Windows whose power is at most factor x the median window (all of them if factor is None or the median is 0)."""
    med = np.median(power)
    if factor is None or not med > 0:
        return np.ones(len(power), bool)
    return power <= factor * med


def masked_shifted_coherency(S, X, keep_s, keep_x, shift):
    """
    Reference for trial_coherency with rejection: coherency (F, C) over the pairs (S[t], X[t - shift]) whose stimulus
    and neural windows are both kept.
    """
    n = X.shape[1]
    idx = (np.arange(n) - shift) % n
    pair = keep_s & keep_x[idx]
    Xs = X[:, idx][:, pair]
    Ss = S[:, pair]
    cross = np.einsum("ft,ftc->fc", np.conj(Ss), Xs)
    return cross / np.sqrt((np.abs(Ss) ** 2).sum(1)[:, None] * (np.abs(Xs) ** 2).sum(1))


def trial_coherency(stim, x, fs, rng, cfg=COH):
    """
    Complex coherency (F, C) of one trial and its n_null global-shift nulls (n_null, F, C), with the frequencies, the
    number of kept windows (the pooling weight) and the rejection counts; None if the trial is too short for windows
    and nulls. Outlier windows are rejected identically for the true and the null coherency (module docstring).
    """
    nperseg = int(round(cfg["window"] * fs))
    hop = nperseg - int(round(cfg["overlap"] * nperseg))
    n = min(len(stim), x.shape[-1])
    n_frames = 1 + (n - nperseg) // hop if n >= nperseg else 0
    # shorter trials shift by at least a quarter of their windows instead (as the low tier)
    m = min(int(np.ceil(cfg["min_shift"] * fs / hop)), n_frames // 4)
    if m < 1:
        return None
    freqs = rfftfreq(nperseg, 1 / fs)
    lo, hi = cfg.get("reject_band", (0.5, None))
    in_band = (freqs >= lo) & (freqs <= (hi if hi is not None else fs / 2))
    S = windowed_fft(stim[None, :n], nperseg, hop)[..., 0]  # (F, n_frames)
    block = max(1, int(MAX_SEGMENT_VALUES // (n_frames * nperseg)))  # channels per block: bounded memory
    blocks = range(0, x.shape[0], block)
    X0 = windowed_fft(x[:block, :n], nperseg, hop)

    keep_s = keep_windows((np.abs(S[in_band]) ** 2).mean(0), cfg.get("reject_stim"))
    keep_x = np.ones(n_frames, bool)
    if cfg.get("reject_neural") is not None:
        power = (np.abs(X0[in_band]) ** 2).sum((0, 2))
        for c in blocks[1:]:  # an extra pass over the channels: the median needs every channel's power
            power += (np.abs(windowed_fft(x[c:c + block, :n], nperseg, hop)[in_band]) ** 2).sum((0, 2))
        keep_x = keep_windows(power, cfg["reject_neural"])
    masked = not (keep_s.all() and keep_x.all())

    shifts = np.concatenate([[0], rng.integers(m, n_frames - m + 1, cfg["n_null"])])
    out = np.empty((len(shifts), len(S), x.shape[0]), np.complex64)  # precision of the source's null draws
    Sk = S * keep_s
    Pss = (np.abs(S) ** 2).sum(1)[:, None, None]
    if masked:
        # stimulus power summed over the pairs kept at each shift: sum_t keep_s[t] |S[t]|^2 keep_x[t - k]
        Pss = all_shifts(np.abs(Sk) ** 2, np.broadcast_to(keep_x[None, :, None], (len(S), n_frames, 1)))
        Pss = Pss.real[:, shifts]  # (F, n_shifts, 1)
    for c in blocks:
        X = X0 if c == 0 else windowed_fft(x[c:c + block, :n], nperseg, hop)  # (F, n_frames, C)
        Xk = X * keep_x[None, :, None]
        cross = all_shifts(Sk, Xk)[:, shifts]  # (F, n_shifts, C)
        if masked:
            # neural power over the same pairs: sum_t keep_s[t] |X[t - k]|^2 keep_x[t - k]
            Pxx = all_shifts(np.broadcast_to(keep_s.astype(float), S.shape), np.abs(Xk) ** 2).real[:, shifts]
        else:
            Pxx = (np.abs(X) ** 2).sum(1)[:, None]
        denom = np.sqrt(np.clip(Pss * Pxx, 0, None))
        # flat channels and DC (removed by the detrend); with rejection also shifts that keep no pair (FFT round-off)
        denom[denom <= (1e-12 * denom.max() if masked else 0)] = np.nan
        out[..., c:c + block] = (cross / denom).transpose(1, 0, 2)
    n_kept = int((keep_s & keep_x).sum())
    return dict(freqs=freqs[1:], weight=n_kept, coh=out[0, 1:], null=out[1:, 1:], n_windows=n_frames,
                n_rejected_neural=int((~keep_x).sum()), n_rejected_stim=int((~keep_s).sum()),
                n_rejected=n_frames - n_kept)


def pool_trials(trials):
    """Duration-weighted (kept windows) mean of complex coherency (and of each null draw) over a subject's trials."""
    w = np.array([t["weight"] for t in trials], dtype=float)
    coh = sum(wi * t["coh"] for wi, t in zip(w, trials)) / w.sum()
    null = sum(wi * t["null"] for wi, t in zip(w, trials)) / w.sum()
    return coh, null


def rejection_summary(trials):
    """Fractions of a subject's windows rejected (neural, stimulus, either), and the window count."""
    n = sum(t["n_windows"] for t in trials)
    return dict(n_windows=n, **{f"frac_rejected{k}": sum(t[f"n_rejected{k}"] for t in trials) / n
                                for k in ("", "_neural", "_stim")})


def spectrum_stats(coh, null, freqs, band):
    """
    Channel-mean |coherency| per frequency against its nulls: the spectrum, null median and 95th percentile,
    per-frequency p-values, and the band mean with its null distribution.
    """
    true = np.nanmean(np.abs(coh), -1)
    nulls = np.nanmean(np.abs(null), -1)  # (n_null, F)
    b = (freqs >= band[0]) & (freqs <= band[1])
    return dict(
        coh=true.tolist(), null_50=np.median(nulls, 0).tolist(), null_95=np.percentile(nulls, 95, 0).tolist(),
        p=[p_value(t, nl) for t, nl in zip(true, nulls.T)],
        band_coh=float(true[b].mean()), null_band=nulls[:, b].mean(1).tolist(),
        p_band=p_value(true[b].mean(), nulls[:, b].mean(1)),
    )
