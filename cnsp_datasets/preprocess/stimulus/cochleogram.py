"""
Gammatone cochleogram: a causal auditory front-end for stimulus encoders (match-mismatch decoders, TRFs).

Definition (Cochleogram.run), per band b with centre frequency CF_b:
1. gammatone filter (order 4, bandwidth 1.019 ERB(CF_b), Glasberg & Moore ERB rate spacing between f_min and
   f_max), as the exact causal IIR of envelope.gammatone_sos, scaled to 0 dB gain at CF_b;
2. half-wave rectification;
3. compression: power `compression` (default 0.3) applied to the rectified signal, before smoothing (as
   GammatoneEnvelope and Biesmans et al. 2017 do, so the smoothing filter's ringing stays linear in the compressed
   domain), or "log": log10(max(envelope, log_floor)) after smoothing, or None (linear);
4. smoothing and sampling at `fs` with the same zero-phase anti-alias resampler as the neural data
   (pipeline.resample_array: flat to 0.4 fs, >= 80 dB down from fs / 2).

Timing: frame k is the band envelope at t_k = k / fs seconds after the first audio sample, i.e. after the stimulus
onset, which is t = 0 of the trial's neural data too (events.tsv onset 0). Steps 1-3 are causal (frame k depends
on audio up to t_k plus the symmetric smoothing kernel), so the only delay is the gammatone's own (its group delay,
~3 ms at 1 kHz, ~10 ms at 100 Hz, like the cochlea's); step 4 adds none but spreads an abrupt onset over about
+-1 / fs (it rings by a few % before it). n_frames = ceil(n_audio * fs / fs_audio).

Delay compensation (option `compensate_delay`, default None = causal as above): each band is advanced by its
gammatone delay, measured on the actual filter at the audio rate (rounded to whole audio samples) before
rectification: "group" = the group delay at CF (-dphase/domega of the SOS filter, = order / (2 pi b) for the
continuous gammatone: the delay of slow envelope modulations at CF), "peak" = the peak of the impulse response's
Hilbert envelope (= (order - 1) / (2 pi b)). The band envelopes then line up across bands (frame k at t_k for
every band, not t_k + delay_b); the output is no longer causal by the delay. The delays are in `delays_s`.
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import hilbert, sosfilt, sosfreqz

from cnsp_datasets.preprocess.base import StimulusData, StimulusPreprocStep, get_stim_array
from cnsp_datasets.preprocess.pipeline import ATTEN_DB, PASS_RATIO, _rate_ratio, resample_array
from cnsp_datasets.preprocess.stimulus.envelope import _erb_rate_to_hz, _erb_width, _hz_to_erb_rate, gammatone_sos

log = logging.getLogger(__name__)

DELAYS = (None, "group", "peak")


def erb_space(n_bands: int, f_min: float, f_max: float) -> np.ndarray:
    """n_bands centre frequencies equally spaced on the ERB-rate scale from f_min to f_max (Hz)."""
    return _erb_rate_to_hz(np.linspace(_hz_to_erb_rate(f_min), _hz_to_erb_rate(f_max), n_bands))


class Cochleogram(StimulusPreprocStep):
    """
    Audio -> (n_bands, n_frames) gammatone cochleogram at fs (module docstring). Output keys: fs, data,
    center_freqs, bandwidths (Hz), band_valid (False: CF above max_cf_ratio * audio rate, band set to 0),
    t0 (0.0: frame k at t0 + k / fs from the stimulus start), compression, delay_compensation and delays_s
    (per band, seconds; 0 without compensation). Multichannel audio is averaged
    (identical channels: the first one). workers > 1 filters bands in threads (sosfilt releases the GIL);
    memory is a few copies of the audio per thread, never n_bands x n_samples.
    """

    on = "audio"

    def __init__(self, fs: float = 100, n_bands: int = 64, f_min: float = 80.0, f_max: float = 8000.0,
                 order: int = 4, compression: float | str | None = 0.3, log_floor: float = 1e-6,
                 pass_ratio: float = PASS_RATIO, atten_db: float = ATTEN_DB, max_cf_ratio: float = 0.45,
                 workers: int = 1, output_feature_name: str = "cochleogram", compensate_delay: str | None = None):
        if not (compression is None or compression == "log" or float(compression) > 0):
            raise ValueError("compression must be a power > 0, 'log' or None")
        if not 0 < f_min < f_max:
            raise ValueError("need 0 < f_min < f_max")
        if compensate_delay not in DELAYS:
            raise ValueError(f"compensate_delay must be one of {DELAYS}")
        self.fs, self.n_bands, self.f_min, self.f_max, self.order = fs, n_bands, f_min, f_max, order
        self.compression, self.log_floor = compression, log_floor
        self.pass_ratio, self.atten_db, self.max_cf_ratio = pass_ratio, atten_db, max_cf_ratio
        self.workers, self.output_feature_name = workers, output_feature_name
        self.compensate_delay = compensate_delay

    def __repr__(self) -> str:
        return (f"Cochleogram(fs={self.fs}, n_bands={self.n_bands}, f_min={self.f_min}, f_max={self.f_max}, "
                f"order={self.order}, compression={self.compression!r}, pass_ratio={self.pass_ratio}, "
                f"atten_db={self.atten_db}" + (f", compensate_delay={self.compensate_delay!r}"
                                                if self.compensate_delay else "") + ")")

    def center_freqs(self) -> np.ndarray:
        return erb_space(self.n_bands, self.f_min, self.f_max)

    def bandwidths(self) -> np.ndarray:
        return 1.019 * _erb_width(self.center_freqs())

    def band_filter(self, cf: float, bw: float, sr: float) -> tuple[np.ndarray, int]:
        """Second-order sections and delay (samples) of one gammatone, 0 dB at cf."""
        sos, delay = gammatone_sos(cf, bw, sr, self.order)
        gain = np.abs(sosfreqz(sos, worN=[cf], fs=sr)[1][0])
        sos = sos.copy()
        sos[0, :3] /= gain
        return sos, delay

    def group_delay(self, band: int, sr: float) -> float:
        """Group delay (s) of one band's filter at its CF: -dphase/domega of the SOS filter + its integer delay."""
        cf, bw = self.center_freqs()[band], self.bandwidths()[band]
        sos, delay = self.band_filter(cf, bw, sr)
        df = 1e-3 * bw
        h = sosfreqz(sos, worN=[cf - df, cf + df], fs=sr)[1]
        return float(-np.angle(h[1] / h[0]) / (2 * np.pi * 2 * df) + delay / sr)

    def envelope_peak(self, band: int, sr: float) -> float:
        """Time (s) of the peak of the Hilbert envelope of one band's impulse response (parabolic interpolation)."""
        bw = self.bandwidths()[band]
        n = int(np.ceil(sr * 12 * self.order / (2 * np.pi * bw)))
        impulse = np.zeros(n)
        impulse[0] = 1.0
        e = np.abs(hilbert(self.subband(impulse, sr, band)))
        k = int(np.argmax(e))
        a, b, c = e[k - 1], e[k], e[k + 1]
        return float((k + 0.5 * (a - c) / (a - 2 * b + c)) / sr)

    def delays(self, sr: float, kind: str | None = None) -> np.ndarray:
        """Per-band delays (s) at audio rate sr: kind "group" or "peak" (default: compensate_delay; None: 0)."""
        kind = kind or self.compensate_delay
        if kind is None:
            return np.zeros(self.n_bands)
        fn = self.group_delay if kind == "group" else self.envelope_peak
        return np.array([fn(b, sr) for b in range(self.n_bands)])

    def subband(self, x: np.ndarray, sr: float, band: int) -> np.ndarray:
        """Causal gammatone output of one band (float64, the input's length): y[k] depends on x[:k + 1] only."""
        sos, delay = self.band_filter(self.center_freqs()[band], self.bandwidths()[band], sr)
        y = np.zeros(len(x))
        y[delay:] = sosfilt(sos, x)[: len(x) - delay]
        return y

    def _envelope(self, x: np.ndarray, sr: float, band: int, shift: int = 0) -> np.ndarray:
        y = self.subband(x, sr, band)
        if shift:  # advance by the band's delay (whole audio samples), zeros at the end
            y = np.r_[y[shift:], np.zeros(min(shift, len(y)))]
        y = np.maximum(y, 0.0)
        if self.compression not in (None, "log"):
            y **= float(self.compression)
        e = resample_array(y, sr, self.fs, pass_ratio=self.pass_ratio, atten_db=self.atten_db)
        if self.compression == "log":
            e = np.log10(np.maximum(e, self.log_floor))
        return e

    @staticmethod
    def _mono(data: StimulusData) -> tuple[np.ndarray, str]:
        x = np.atleast_2d(np.asarray(get_stim_array(data), dtype=np.float64))
        if x.shape[0] == 1 or np.array_equal(x, np.broadcast_to(x[:1], x.shape)):
            return x[0], "mono" if x.shape[0] == 1 else f"first of {x.shape[0]} identical channels"
        log.warning("cochleogram of %d-channel audio: channels averaged", x.shape[0])
        return x.mean(0), f"mean of {x.shape[0]} channels"

    def run(self, data: StimulusData) -> StimulusData:
        x, channels = self._mono(data)
        sr = float(data["fs"])
        if self.fs > sr:
            raise ValueError(f"cochleogram rate {self.fs} Hz above the audio rate {sr} Hz")
        cfs, valid = self.center_freqs(), self.center_freqs() < self.max_cf_ratio * sr
        if not valid.all():
            log.warning("audio at %s Hz: %d bands with CF > %.0f Hz set to 0 (band_valid False)", sr,
                        (~valid).sum(), self.max_cf_ratio * sr)
        ratio = _rate_ratio(sr, self.fs)
        n_frames = -(-len(x) * ratio.numerator // ratio.denominator)
        out = np.zeros((self.n_bands, n_frames), dtype=np.float32)
        floor = np.log10(self.log_floor) if self.compression == "log" else 0.0
        delays = np.where(valid, self.delays(sr), 0.0)
        shifts = np.round(delays * sr).astype(int)

        def one(b):
            out[b] = self._envelope(x, sr, b, shifts[b])[:n_frames] if valid[b] else floor

        n = os.cpu_count() if self.workers in (None, -1) else self.workers
        if n == 1:
            for b in range(self.n_bands):
                one(b)
        else:
            with ThreadPoolExecutor(max_workers=n) as pool:
                list(pool.map(one, range(self.n_bands)))
        return {"fs": self.fs, "data": out, "center_freqs": cfs, "bandwidths": self.bandwidths(),
                "band_valid": valid, "t0": 0.0, "compression": str(self.compression), "audio_channels": channels,
                "delay_compensation": str(self.compensate_delay), "delays_s": shifts / sr}
