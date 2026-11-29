"""
Forward TRF models for validation: a single stimulus feature predicting every channel.

Solved directly from circular (per-trial) correlations, so circularly shifted stimulus nulls are index shifts of one
cross-correlation. Regularisation is relative: lambda = alpha * stimulus variance (the mean eigenvalue of the lagged
stimulus covariance, the convention of trf-toolkit).

Held-out scores are computed from sufficient statistics (cross-correlations and the stimulus autocorrelation) instead
of predictions, as in trf-toolkit's exact cross-validation (`trf_toolkit.models.fourier._score_exact`, here for
circular statistics), so every null variant costs a dot product rather than a convolution.

The PCG solver is adapted from trf-toolkit (`trf_toolkit.models.fourier.pcg_ridge` and `_pcg`; unpublished,
commit 5ae3059), reduced to one stimulus feature and circular statistics (no edge rows): Toeplitz products by FFT
and a Hann-tapered circulant preconditioner.
"""
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.linalg import toeplitz

# solver='auto' switches to PCG above this many lags (trf-toolkit's AUTO_PCG_P_SINGLE, one alpha). A single-feature
# forward model shares one L x L system across all channels and nulls, so the direct solve wins at the sizes used here
AUTO_PCG_LAGS = 5000


def p_value(true, null):
    """One-sided permutation p-value of true against null samples; 1 for a NaN statistic (never a pass)."""
    if not np.isfinite(true):  # harshaiyahav2025 (2026-11-28): a NaN SNR counted as p 0.0099, a pass
        return 1.0
    return float((1 + np.sum(np.asarray(null) >= true)) / (1 + len(null)))


def corr(a, b):
    """Column-wise Pearson correlation of two (n, V) arrays."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))


def _fft_len(n):
    """FFT length for circular correlations of length n: n if it is fast, else a fast length >= 2 n (folded back)."""
    return n if next_fast_len(n, real=True) == n else next_fast_len(2 * n, real=True)


def circular_xcorr(x, s, S=None):
    """
    Full circular cross-correlation g[..., k] = sum_t x[..., t] s[t - k], k = 0 .. n - 1.

    Trial lengths are arbitrary and FFTs of lengths with large prime factors are several times slower, so these are
    zero-padded to a fast length >= 2 n (the linear correlation) and folded back: circ[k] = lin[k] + lin[k - n].
    S: conj(rfft(s, _fft_len(n))) if already computed.
    """
    n = x.shape[-1]
    N = _fft_len(n)
    S = np.conj(rfft(s, N)) if S is None else S
    g = irfft(rfft(x, N, axis=-1) * S, n=N, axis=-1)
    return g if N == n else g[..., :n] + g[..., N - n:]


def autocorr(s, n_lags):
    """Circular autocorrelation of s at lags 0 .. n_lags - 1."""
    return circular_xcorr(s, s)[:n_lags]


def xcorr(x, s, lags, shifts, block=8):
    """
    Circular cross-correlation g[c, k] = sum_t x[c, t] s[t - k] at k = lags + shift, for each shift.

    Shift 0 is the given alignment; shift k equals using np.roll(s, k), so circular-shift nulls cost nothing extra.
    Computed for block channels at a time (the padded FFTs of all channels at 1 kHz take GBs).
    Returns (len(shifts), channels, len(lags)).
    """
    n = x.shape[-1]
    S = np.conj(rfft(s, _fft_len(n)))
    idx = (np.asarray(shifts)[:, None] + lags[None, :]) % n
    out = np.empty((len(idx), x.shape[0], len(lags)))
    for c in range(0, x.shape[0], block):
        out[:, c:c + block] = circular_xcorr(x[c:c + block], s, S)[:, idx].transpose(1, 0, 2)
    return out


def convolve(s, trf, lags, n):
    """Circular prediction sum_k trf[..., k] s(t - lags[k]) for s (n,) and trf (..., C, L); returns (..., C, n)."""
    k = np.zeros(trf.shape[:-1] + (n,))
    k[..., np.asarray(lags) % n] = trf
    return irfft(rfft(k, axis=-1) * rfft(s), n=n, axis=-1)


def peak_shift(x, pred, max_shift):
    """
    Shift d (samples; sub-sample by parabolic interpolation) maximising sum_c sum_t x_c(t) pred_c(t - d),
    for |d| <= max_shift; NaN if the maximum is at the search edge (no peak within the range).

    Positive d: x fits best with the prediction delayed by d.
    """
    n = x.shape[-1]
    g = irfft((rfft(x, axis=-1) * np.conj(rfft(pred, axis=-1))).sum(0), n=n)
    d = np.arange(-max_shift, max_shift + 1)
    y = g[d % n]
    i = int(np.argmax(y))
    if i in (0, len(y) - 1):
        return np.nan
    a, b, c = y[i - 1:i + 2]  # b is the maximum, so the vertex lies within half a sample of d[i]
    return float(d[i] + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0))


def score(trf, xc, acorr, sum_s, sum_x, sum_xx, n):
    """
    Pearson r between each channel and its circular prediction, from sufficient statistics (no prediction).

    trf, xc: (..., C, L) TRFs and the test trial's cross-correlations at the same lags; acorr: (L,) circular
    autocorrelation of the test stimulus; sum_s: sum of the test stimulus; sum_x, sum_xx: (C,) sums of x and x^2;
    n: samples. The circular prediction p = trf * s has sum(p) = sum(trf) sum_s, sum(p x) = trf . xc and
    sum(p^2) = trf' Toeplitz(acorr) trf, so r equals corr(convolve(s, trf, lags, n), x) up to rounding.
    """
    sp = trf.sum(-1) * sum_s
    cov = (trf * xc).sum(-1) - sp * sum_x / n
    vp = ((trf @ toeplitz(acorr)) * trf).sum(-1) - sp ** 2 / n
    vx = sum_xx - sum_x ** 2 / n
    return cov / np.sqrt(np.clip(vp * vx, 1e-300, None))


def _pcg(matvec, precond, B, tol=1e-8, max_iter=1000):
    """
    Preconditioned conjugate gradients for an SPD operator, with independent right-hand sides in the rows of B (K, L)
    sharing the operator calls (each row has its own step sizes). Returns (X, n_iterations).
    """
    X = np.zeros_like(B)
    R = B.copy()
    Z = precond(R)
    P = Z.copy()
    rz = (R * Z).sum(-1, keepdims=True)
    bnorm = np.sqrt((B * B).sum(-1, keepdims=True))
    bnorm = np.where(bnorm > 0, bnorm, 1.0)
    for it in range(1, max_iter + 1):
        AP = matvec(P)
        pap = (P * AP).sum(-1, keepdims=True)
        step = np.divide(rz, pap, out=np.zeros_like(rz), where=pap > 0)
        X += step * P
        R -= step * AP
        if np.all(np.sqrt((R * R).sum(-1, keepdims=True)) <= tol * bnorm):
            return X, it
        Z = precond(R)
        rz_new = (R * Z).sum(-1, keepdims=True)
        beta = np.divide(rz_new, rz, out=np.zeros_like(rz), where=rz > 0)
        P = Z + beta * P
        rz = rz_new
    return X, max_iter


def pcg_toeplitz(acorr, B, lam, tol=1e-8, max_iter=1000):
    """
    Solve (Toeplitz(acorr) + lam I) w = b for every row b of B (K, L) by PCG, never forming the L x L matrix.

    Toeplitz products by FFT on a 2 L grid (exact); preconditioner: the circulant of the Hann-tapered
    autocorrelation on a 2 L grid (trf-toolkit's default), inverted per frequency bin. Returns (W, n_iterations).
    """
    L = len(acorr)
    c = np.concatenate([acorr[:0:-1], acorr])  # lags -(L - 1) .. L - 1
    d = np.arange(-(L - 1), L)
    N = next_fast_len(2 * L, real=True)
    grid = np.zeros(N)
    grid[d % N] = c
    symbol = rfft(grid)
    grid = np.zeros(N)
    np.add.at(grid, d % N, c * np.hanning(2 * L - 1))
    e = np.clip(rfft(grid).real, 0, None) + lam

    def matvec(V):
        return irfft(rfft(V, N, axis=-1) * symbol, N, axis=-1)[..., :L] + lam * V

    def precond(R):
        return irfft(rfft(R, N, axis=-1) / e, N, axis=-1)[..., :L]

    return _pcg(matvec, precond, B, tol, max_iter)


def forward_trf(acorr, xc, alpha=1.0, solver="auto"):
    """
    Ridge forward TRFs (..., channels, lags) from summed autocorrelation and cross-correlations.

    solver: 'direct' (one L x L inverse shared by all channels and nulls), 'pcg' (trf-toolkit's preconditioned
    conjugate gradients) or 'auto' (PCG above AUTO_PCG_LAGS lags). Both give the same TRFs (PCG up to tol 1e-8).
    """
    lam = alpha * acorr[0]
    if solver == "auto":
        solver = "pcg" if len(acorr) > AUTO_PCG_LAGS else "direct"
    if solver == "direct":
        return xc @ np.linalg.inv(toeplitz(acorr) + lam * np.eye(len(acorr)))
    if solver != "pcg":
        raise ValueError(f"solver must be 'auto', 'direct' or 'pcg', got {solver!r}")
    xc = np.asarray(xc)
    return pcg_toeplitz(acorr, xc.reshape(-1, xc.shape[-1]), lam)[0].reshape(xc.shape)
