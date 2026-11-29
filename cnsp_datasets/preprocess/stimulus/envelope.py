import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import hilbert, resample_poly, sosfilt, zpk2sos

from cnsp_datasets.preprocess.base import StimulusData, StimulusPreprocStep, get_stim_array


class HilbertEnvelope(StimulusPreprocStep):
    """
    Extracts the amplitude envelope of a stimulus via the Hilbert transform.

    output_feature_name defaults to "envelope", so applying this step to an
    "audio" stimulus will replace it with feature_name="envelope".
    """

    on = "audio"

    def __init__(self, output_feature_name: str = "envelope"):
        self.output_feature_name = output_feature_name

    def run(self, data: StimulusData) -> StimulusData:
        # zero-padded to a fast FFT length: scipy caches a plan per length (several GB for awkward long ones)
        x = get_stim_array(data)
        n = x.shape[-1]
        envelope = np.abs(hilbert(x, N=next_fast_len(n), axis=-1))[..., :n]
        return {"fs": data["fs"], "data": envelope}



class HalfWaveRectify(StimulusPreprocStep):
    """Half-wave rectified stimulus waveform (negative half set to zero)."""

    def run(self, data: StimulusData) -> StimulusData:
        return {"fs": data["fs"], "data": np.maximum(get_stim_array(data), 0.0)}

    def __repr__(self) -> str:
        return "HalfWaveRectify()"


# --- ERB helpers (Slaney) ---
def _hz_to_erb_rate(f):
    return 21.4 * np.log10(4.37e-3 * f + 1.0)


def _erb_rate_to_hz(er):
    return (10 ** (er / 21.4) - 1.0) / 4.37e-3


def _erb_width(f):
    return 24.7 * (4.37e-3 * f + 1.0)


def _crop_convolution(full: np.ndarray, n1: int, n2: int, mode: str) -> np.ndarray:
    """Crop a 'full' linear convolution (length n1+n2-1) to the requested mode."""
    if mode == "full":
        return full
    elif mode == "same":
        start = (n2 - 1) // 2
        return full[..., start:start + n1]
    elif mode == "valid":
        valid_len = max(n1, n2) - min(n1, n2) + 1
        start = min(n1, n2) - 1
        return full[..., start:start + valid_len]
    else:
        raise ValueError("mode must be 'full', 'same', or 'valid'.")


def _eulerian(m: int) -> np.ndarray:
    """Eulerian numbers A(m, k), k = 0..m-1: sum_n n^m w^n = w * sum_k A(m, k) w^k / (1 - w)^(m + 1), m >= 1."""
    row = np.array([1.0])
    for j in range(2, m + 1):
        k = np.arange(j)
        row = (k + 1) * np.r_[row, 0.0] + (j - k) * np.r_[0.0, row]
    return row


def gammatone_sos(fc: float, bandwidth: float, sr: float, order: int, scale: float = 1.0) -> tuple[np.ndarray, int]:
    """
    Exact (impulse-invariant) IIR form of the sampled real gammatone
    scale * t^(order-1) exp(-2 pi bandwidth t) cos(2 pi fc t), t = n / sr, n >= 0, untruncated.

    The complex gammatone has the z-transform w A(w) / (1 - w)^order with w = a z^-1,
    a = exp((-2 pi bandwidth + 2j pi fc) / sr) and A the Eulerian polynomial of degree order - 2; the real part
    combines it with its conjugate (2 * order real poles, as order identical resonator pairs). Returns the
    second-order sections and an integer delay in samples to apply after sosfilt (zpk2sos pads the missing
    zeros at the origin, which removes the leading z^-1 of the response).
    """
    a = np.exp((-2.0 * np.pi * bandwidth + 2j * np.pi * fc) / sr)
    m = order - 1
    num = (np.r_[0.0, _eulerian(m) * a ** np.arange(1, m + 1)] if m else np.array([1.0 + 0j])) / sr ** m
    den = np.poly([a] * order)
    num_real = (np.convolve(num, np.conj(den)) + np.convolve(np.conj(num), den)).real / 2.0
    delay = int(np.argmax(num_real != 0))
    num_real = num_real[delay:]
    zeros = np.roots(num_real)
    poles = np.array([a, np.conj(a)] * order)
    return zpk2sos(zeros, poles, num_real[0] * scale), delay


class GammatoneEnvelope(StimulusPreprocStep):
    """
    Extracts per-channel amplitude envelopes from a gammatone filterbank.

    Filters the stimulus with a bank of ERB-rate spaced gammatone filters,
    half-wave rectifies and compresses each subband, then resamples to
    target_fs. Replaces the (1, time) input with an (n_channels, time) array.

    output_feature_name defaults to "gammatone_envelope", so applying this
    step to an "audio" stimulus will replace it with
    feature_name="gammatone_envelope".

    Filters are causal by default (mode="causal", since 2026-11-27): output
    sample k depends only on input samples <= k, the output has the input's
    length and t=0 is the input's t=0 (the "full" convolution truncated to
    the first n samples). Before, the default was mode="same", which centres
    each ~100 ms impulse response and so shifts the envelope ~ir_duration/2
    (50 ms) EARLY relative to the sound; "same" is still available as an
    explicit, non-causal opt-in (as are "full" and "valid"), always with the
    FIR (FFT) implementation. Note that the final resample_poly to target_fs
    is zero-phase (no delay) but its anti-alias kernel spreads each sample
    over a few output samples on both sides.

    method selects the causal implementation:
    - "iir" (default): each filter as an exact impulse-invariant IIR filter
      (second-order sections, scipy sosfilt; see gammatone_sos). It equals
      the sampled gammatone without the ir_duration truncation (the tail
      beyond 100 ms is < 1e-4 of the peak at f_min = 50 Hz): per-channel
      correlation with the FIR reference > 0.99999999, max error ~1e-5 of
      the channel peak. Gains are normalised exactly as the FIR's (peak or
      l2 over the first ir_duration of the impulse response). ~3x faster
      than the FFT for 32 channels of 44.1 kHz audio; `workers` > 1 filters
      channels in parallel threads (sosfilt releases the GIL).
    - "fft": the truncated FIR (length ir_duration) by FFT convolution. A
      single rfft of the (long) stimulus is reused for every channel; `workers`
      is the scipy.fft thread count, and channels are processed in batches of
      `channel_batch_size` to bound memory (None: all at once, O(n_channels *
      n_samples) memory, tens of GB for multi-minute audio).

    Keep workers at 1 (default) when records are already parallelized across
    processes (e.g. preprocess_dataset's n_jobs > 1).
    """

    on = "audio"

    def __init__(
        self,
        target_fs: int,
        n_channels: int = 64,
        f_min: float = 50.0,
        f_max: float | None = 8000,
        order: int = 4,
        ir_duration: float = 0.100,
        mode: str = "causal",
        normalize: str = "peak",
        compression: float = 0.6,
        dtype: type = np.float32,
        workers: int = 1,
        channel_batch_size: int | None = 8,
        output_feature_name: str = "gammatone_envelope",
        method: str = "iir",
    ):
        if mode not in ("causal", "same", "full", "valid"):
            raise ValueError("mode must be 'causal', 'same', 'full' or 'valid'.")
        if method not in ("iir", "fft"):
            raise ValueError("method must be 'iir' or 'fft'.")
        if normalize not in ("peak", "l2"):
            raise ValueError("normalize must be 'peak' or 'l2'.")
        self.target_fs = target_fs
        self.n_channels = n_channels
        self.f_min = f_min
        self.f_max = f_max
        self.order = order
        self.ir_duration = ir_duration
        self.mode = mode
        self.normalize = normalize
        self.compression = compression
        self.dtype = dtype
        self.workers = workers
        self.channel_batch_size = channel_batch_size
        self.output_feature_name = output_feature_name
        self.method = method

    def __repr__(self) -> str:
        return (f"GammatoneEnvelope(target_fs={self.target_fs}, n_channels={self.n_channels}, f_min={self.f_min}, "
                f"f_max={self.f_max}, order={self.order}, mode={self.mode!r}, method={self.method!r}, "
                f"normalize={self.normalize!r}, compression={self.compression})")

    @staticmethod
    def get_center_freqs(n_channels: int, f_min: float, f_max: float | None) -> np.ndarray:
        """Return the center frequencies of a gammatone filterbank."""
        f_max = f_max if f_max is not None else 0.95 * (44100 / 2.0)
        er_lo = _hz_to_erb_rate(f_min)
        er_hi = _hz_to_erb_rate(f_max)
        erb_rates = np.linspace(er_lo, er_hi, n_channels)
        return _erb_rate_to_hz(erb_rates)

    def filters(self, sr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Centre frequencies, bandwidths (1.019 ERB) and the normalised FIR impulse responses (channels x taps)."""
        f_max = self.f_max if self.f_max is not None else 0.95 * (sr / 2.0)
        erb_rates = np.linspace(_hz_to_erb_rate(self.f_min), _hz_to_erb_rate(f_max), self.n_channels)
        center_freqs = _erb_rate_to_hz(erb_rates)
        ir_len = int(np.round(self.ir_duration * sr))
        if ir_len < 2:
            raise ValueError("ir_duration is too short for the given sample rate.")
        t = np.arange(ir_len) / sr
        # h(t) = t^(order-1) * exp(-2π*b*t) * cos(2π*f_c*t), b = 1.019 * ERB(f_c)
        b = 1.019 * _erb_width(center_freqs)
        env = (t[None, :] ** (self.order - 1)) * np.exp(-2.0 * np.pi * b[:, None] * t[None, :])
        h = env * np.cos(2.0 * np.pi * center_freqs[:, None] * t[None, :])
        if self.normalize == "l2":
            h = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-12)
        else:
            h = h / (np.max(np.abs(h), axis=1, keepdims=True) + 1e-12)
        return center_freqs, b, h

    def subbands(self, x: np.ndarray, sr: float) -> np.ndarray:
        """Filterbank outputs (channels x time) before rectification, compression and resampling."""
        center_freqs, bandwidths, h = self.filters(sr)
        if self.mode == "causal" and self.method == "iir":
            return self._iir(x, sr, center_freqs, bandwidths, h)
        return self._fft(x, h.astype(self.dtype))

    def _iir(self, x, sr, center_freqs, bandwidths, h) -> np.ndarray:
        # gain from the FIR normalisation: h = scale * raw gammatone
        t = np.arange(h.shape[1]) / sr
        raw = (t ** (self.order - 1)) * np.exp(-2.0 * np.pi * bandwidths[:, None] * t) \
            * np.cos(2.0 * np.pi * center_freqs[:, None] * t)
        scales = np.max(np.abs(h), axis=1) / np.max(np.abs(raw), axis=1)
        x64 = np.asarray(x, dtype=np.float64)
        out = np.zeros((self.n_channels, x.shape[-1]), dtype=self.dtype)

        def one(i):
            sos, delay = gammatone_sos(center_freqs[i], bandwidths[i], sr, self.order, scales[i])
            y = sosfilt(sos, x64)
            out[i, delay:] = y[: y.shape[-1] - delay]

        if self.workers == 1:
            for i in range(self.n_channels):
                one(i)
        else:
            n = os.cpu_count() if self.workers in (None, -1) else self.workers
            with ThreadPoolExecutor(max_workers=n) as pool:
                list(pool.map(one, range(self.n_channels)))
        return out

    def _fft(self, x, h) -> np.ndarray:
        # rfft the stimulus once and reuse it for every channel; channels in batches (see docstring)
        n1, n2 = x.shape[-1], h.shape[-1]
        nfft = next_fast_len(n1 + n2 - 1, real=True)
        X = rfft(x, nfft, workers=self.workers)
        mode = "full" if self.mode == "causal" else self.mode
        out_len = {"full": n1 + n2 - 1, "same": n1, "valid": max(n1, n2) - min(n1, n2) + 1}[mode]
        if self.mode == "causal":
            out_len = n1
        batch_size = self.channel_batch_size or self.n_channels
        subbands = np.empty((self.n_channels, out_len), dtype=self.dtype)
        for start in range(0, self.n_channels, batch_size):
            H = rfft(h[start:start + batch_size], nfft, axis=-1, workers=self.workers)
            full = irfft(X[None, :] * H, nfft, axis=-1, workers=self.workers)[:, : n1 + n2 - 1]
            subbands[start:start + batch_size] = (full[:, :n1] if self.mode == "causal"
                                                  else _crop_convolution(full, n1, n2, mode))
        return subbands

    def run(self, data: StimulusData) -> StimulusData:
        x = np.asarray(get_stim_array(data), dtype=self.dtype).squeeze()
        if x.ndim != 1:
            raise ValueError("GammatoneEnvelope expects a mono stimulus.")
        sr = data["fs"]
        subbands = self.subbands(x, sr)
        subbands[subbands < 0] = 0
        subbands = np.power(subbands, self.compression)
        envelope = resample_poly(subbands, self.target_fs, sr, axis=-1)
        return {"fs": self.target_fs, "data": envelope}
