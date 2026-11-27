"""
Stimulus-response coherence: Welch complex coherency between the stimulus envelope and every channel, pooled over a
subject's trials (weighted by duration), against global circular-shift nulls.

Adapted from eeg-envelope-coherence-neuroimage (`src/coherence/coherence.py`: windowed_fft, shifted_cross_spectrum;
`scripts/coherence/get_pooled_coherence.py`: duration-weighted pooling of complex coherency over trials and
global-shift nulls; unpublished, commit 70de408). Same estimator: periodic Hann windows, constant detrend per window,
coherency C = Sxy / sqrt(Sxx Syy); the density scaling and one-sided folding cancel in that ratio and are left out.
Nulls shift the neural windows against the stimulus windows by a random number of frames per trial and draw, at
least min_shift apart (the shift preserves the overlap correlation of neighbouring windows).
"""
import numpy as np
from scipy.fft import fft, ifft, rfft, rfftfreq

from cnsp_datasets.validate.models import p_value

COH = dict(fs=128, window=5.0, overlap=0.8, n_null=100, min_shift=30.0, band=(0.5, 8.0))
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


def trial_coherency(stim, x, fs, rng, cfg=COH):
    """
    Complex coherency (F, C) of one trial and its n_null global-shift nulls (n_null, F, C), with the frequencies and
    the number of windows (the pooling weight); None if the trial is too short for windows and nulls.
    """
    nperseg = int(round(cfg["window"] * fs))
    hop = nperseg - int(round(cfg["overlap"] * nperseg))
    n = min(len(stim), x.shape[-1])
    n_frames = 1 + (n - nperseg) // hop if n >= nperseg else 0
    # shorter trials shift by at least a quarter of their windows instead (as the low tier)
    m = min(int(np.ceil(cfg["min_shift"] * fs / hop)), n_frames // 4)
    if m < 1:
        return None
    S = windowed_fft(stim[None, :n], nperseg, hop)[..., 0]  # (F, n_frames)
    Pss = (np.abs(S) ** 2).sum(1)[:, None]
    shifts = np.concatenate([[0], rng.integers(m, n_frames - m + 1, cfg["n_null"])])
    out = np.empty((len(shifts), len(S), x.shape[0]), np.complex64)  # precision of the source's null draws
    block = max(1, int(MAX_SEGMENT_VALUES // (n_frames * nperseg)))  # channels per block: bounded memory
    for c in range(0, x.shape[0], block):
        X = windowed_fft(x[c:c + block, :n], nperseg, hop)  # (F, n_frames, C)
        denom = np.sqrt(Pss * (np.abs(X) ** 2).sum(1))
        denom[denom == 0] = np.nan  # flat channels, and DC (removed by the detrend)
        out[..., c:c + block] = all_shifts(S, X)[:, shifts].transpose(1, 0, 2) / denom
    return dict(freqs=rfftfreq(nperseg, 1 / fs)[1:], weight=n_frames, coh=out[0, 1:], null=out[1:, 1:])


def pool_trials(trials):
    """Duration-weighted mean of complex coherency (and of each null draw) over a subject's trials."""
    w = np.array([t["weight"] for t in trials], dtype=float)
    coh = sum(wi * t["coh"] for wi, t in zip(w, trials)) / w.sum()
    null = sum(wi * t["null"] for wi, t in zip(w, trials)) / w.sum()
    return coh, null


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
