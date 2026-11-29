"""
Trigger parsing and click timing of the NMED raw files (EGI Net Station exports to .mat: X, fs, DIN_1).

DIN_1 is a 4 x n cell array: row 1 the event code as text ('DI21', 'D128', 'DIN9'), row 2 its onset in samples of
the 1 kHz acquisition (also in the 125 Hz NMED-H files). Trigger 128 is a click on the second audio channel (not
played), wired to the amplifier's digital input: 1 s into the audio and every 60 s after (READMEs). It is a
hardware time stamp of the sound card's output, so the first click after a trial trigger gives the audio onset
(click - 1 s) and the later clicks the audio-vs-EEG clock drift.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import h5py
import numpy as np
from scipy.io import loadmat, whosmat

log = logging.getLogger(__name__)

CLICK = 128
CLICK_FIRST_S = 1.0  # first click, s into the audio
CLICK_PERIOD_S = 60.0  # then every 60 s
DIN_FS = 1000.0  # DIN onsets are in ms
MAX_CLICK_DELAY_S = 5.0  # first click after the trial trigger (observed ~1.06-1.08 s: 1 s + the trigger's lead)
MAX_CLICK_RESIDUAL_MS = 20.0  # a click further than this (plus MAX_DRIFT) from the 60 s grid is an error
MAX_DRIFT = 500e-6
MAX_CLICK_OUTLIER_MS = 3.0  # a later click this far off the line through the others is dropped (a DIN glitch)


def is_hdf5(path: str) -> bool:
    """MATLAB v7.3 files are HDF5 (NMED-T); the other releases are v5."""
    return h5py.is_hdf5(path)


def read_vars(path: str, names: list[str]) -> dict[str, np.ndarray]:
    """Numeric variables of a .mat file (v5 or v7.3), in MATLAB orientation (e.g. X: channels x time)."""
    if not is_hdf5(path):
        return {k: v for k, v in loadmat(path, variable_names=names).items() if k in names}
    with h5py.File(path, "r") as f:
        return {k: f[k][()].T for k in names if k in f}


def var_shape(path: str, name: str) -> tuple[int, ...]:
    """Shape of a variable (MATLAB orientation) without reading it."""
    if not is_hdf5(path):
        return {n: shape for n, shape, _ in whosmat(path)}[name]
    with h5py.File(path, "r") as f:
        return f[name].shape[::-1]


def read_din(path: str) -> list[tuple[int, int]]:
    """(code, onset in ms) of every DIN event of a raw file, in time order."""
    if is_hdf5(path):
        with h5py.File(path, "r") as f:
            din = f["DIN_1"]  # n x 4 references (MATLAB 4 x n, transposed)
            cells = [(f[din[j, 0]][()], f[din[j, 1]][()]) for j in range(din.shape[0])]
        raw = [("".join(map(chr, np.ravel(code))), np.ravel(t)[0]) for code, t in cells]
    else:
        din = loadmat(path, variable_names=["DIN_1"])["DIN_1"]
        raw = [(str(np.squeeze(din[0, j])), np.squeeze(din[1, j])) for j in range(din.shape[1])]
    events = [(int(re.sub(r"\D", "", code)), int(round(float(t)))) for code, t in raw]
    return sorted(events, key=lambda e: e[1])


@dataclass(frozen=True)
class Presentation:
    """One stimulus presentation: its trial trigger and the clicks that follow it (ms on the EEG clock)."""
    code: int
    trigger_ms: int
    clicks_ms: tuple[int, ...]
    click_index: tuple[int, ...]  # k of each click (audio time 1 + 60 k s)
    dropped_ms: tuple[int, ...] = ()  # clicks off the line through the others by > MAX_CLICK_OUTLIER_MS
    gaps: tuple[tuple[float, float], ...] = ()  # ((audio s of the last click before, extra ms),): playback stalled

    @property
    def audio_s(self) -> np.ndarray:
        """Audio time (s) of each click."""
        return CLICK_FIRST_S + CLICK_PERIOD_S * np.asarray(self.click_index, float)

    def fit(self) -> tuple[float | None, float | None, float | None]:
        """(drift_ppm, intercept_ms, residual SD ms) of clicks_ms = intercept + audio_s * 1000 (1 + drift); None
        where too few clicks (drift: 2, SD: 3)."""
        if len(self.clicks_ms) < 2:
            return None, None, None
        slope, intercept = np.polyfit(self.audio_s, np.asarray(self.clicks_ms, float), 1)
        resid = np.asarray(self.clicks_ms) - (intercept + slope * self.audio_s)
        sd = float(resid.std(ddof=2)) if len(resid) > 2 else None
        return float((slope / DIN_FS - 1) * 1e6), float(intercept), sd

    def onset_ms(self, drift: float = 0.0) -> float:
        """Audio onset (ms on the EEG clock): first click - its audio time (1 s unless the first click is missing),
        on the EEG clock if drift (ratio)."""
        return self.clicks_ms[0] - self.audio_s[0] * DIN_FS * (1 + drift)

    @property
    def trigger_lead_ms(self) -> float:
        """Audio onset minus the trial trigger (ms): the software trigger's lead on the sound."""
        return self.onset_ms() - self.trigger_ms


def presentations(events: list[tuple[int, int]], trial_codes: set[int], label: str = "recording"
                  ) -> list[Presentation]:
    """
    One Presentation per trial trigger (code in trial_codes) with the clicks after it up to the next trial trigger
    (other events, e.g. a key press, may come in between). Raises if a trial trigger has no click within
    MAX_CLICK_DELAY_S of a 60 s grid point, or a click is off the 60 s grid. A click off the line through the
    others by more than MAX_CLICK_OUTLIER_MS is dropped (kept in dropped_ms); the onset comes from the first click
    kept.
    """
    out = []
    for i, (code, t) in enumerate(events):
        if code not in trial_codes:
            continue
        clicks = []
        for c, tc in events[i + 1:]:
            if c in trial_codes:
                break
            if c == CLICK:
                clicks.append(tc)
        # index of the first click: 0 (1 s into the audio), or k if the first ones are missing (dauer2021 S11)
        k0 = round((clicks[0] - t - CLICK_FIRST_S * DIN_FS) / (CLICK_PERIOD_S * DIN_FS)) if clicks else 0
        if not clicks or not 0 < clicks[0] - t - k0 * CLICK_PERIOD_S * DIN_FS <= MAX_CLICK_DELAY_S * DIN_FS:
            raise ValueError(f"{label}: trigger {code} at {t} ms has no click within {MAX_CLICK_DELAY_S} s of a "
                             "60 s grid point")
        if k0:
            log.warning("%s: trigger %s at %s ms: first click %s ms later, taken as click %s (%s s into the audio)",
                        label, code, t, clicks[0] - t, k0, CLICK_FIRST_S + CLICK_PERIOD_S * k0)
        try:
            clicks, gaps = _split_at_gaps(clicks, k0)
        except ValueError as err:
            raise ValueError(f"{label}: trigger {code} at {t} ms: {err}") from None
        k = k0 + np.round((np.asarray(clicks) - clicks[0]) / (CLICK_PERIOD_S * DIN_FS)).astype(int)
        resid = np.asarray(clicks) - clicks[0] - (k - k0) * CLICK_PERIOD_S * DIN_FS
        if np.any(np.abs(resid) > MAX_CLICK_RESIDUAL_MS + MAX_DRIFT * k * CLICK_PERIOD_S * DIN_FS) or \
                len(set(k)) != len(k):
            raise ValueError(f"{label}: clicks after trigger {code} at {t} ms are off the 60 s grid: {clicks}")
        keep = _inliers(np.asarray(clicks, float), CLICK_FIRST_S + CLICK_PERIOD_S * k)
        if not keep[0]:  # the onset then comes from the next click (dauer2021 S13: first click 4 ms off)
            log.warning("%s: first click after trigger %s at %s ms is off the line of the others; dropped",
                        label, code, t)
        out.append(Presentation(code, t, tuple(c for c, ok in zip(clicks, keep) if ok),
                                tuple(int(x) for x, ok in zip(k, keep) if ok),
                                tuple(c for c, ok in zip(clicks, keep) if not ok), gaps))
    return out


def _split_at_gaps(clicks: list[int], k0: int = 0) -> tuple[list[int], tuple[tuple[float, float], ...]]:
    """
    Clicks up to the first interval that is not a multiple of 60 s (within MAX_CLICK_RESIDUAL_MS + MAX_DRIFT): the
    audio output stalled there (or skipped). Returns those clicks and ((audio s of the last click before the
    interval, extra ms on the EEG clock),); later clicks are left out of the timing. Raises on a repeated click.
    k0: index of the first click.
    """
    k = k0
    for i, (a, b) in enumerate(zip(clicks[:-1], clicks[1:])):
        n = round((b - a) / (CLICK_PERIOD_S * DIN_FS))
        if n == 0:
            raise ValueError(f"clicks {a} and {b} ms are less than {CLICK_PERIOD_S / 2} s apart")
        extra = b - a - n * CLICK_PERIOD_S * DIN_FS
        if abs(extra) > MAX_CLICK_RESIDUAL_MS + MAX_DRIFT * n * CLICK_PERIOD_S * DIN_FS:
            return clicks[:i + 1], ((CLICK_FIRST_S + CLICK_PERIOD_S * k, float(extra)),)
        k += n
    return clicks, ()


def _inliers(t_ms: np.ndarray, audio_s: np.ndarray) -> np.ndarray:
    """Mask of the clicks kept: the click furthest (> MAX_CLICK_OUTLIER_MS) from the line through the other kept
    clicks is dropped, repeatedly, while at least 4 remain."""
    keep = np.ones(len(t_ms), bool)
    while keep.sum() >= 4:
        idx = np.flatnonzero(keep)
        off = []
        for j in idx:
            others = idx[idx != j]
            slope, intercept = np.polyfit(audio_s[others], t_ms[others], 1)
            off.append(abs(t_ms[j] - intercept - slope * audio_s[j]))
        if max(off) <= MAX_CLICK_OUTLIER_MS:
            break
        keep[idx[int(np.argmax(off))]] = False
    return keep


def pooled_drift(pres: list[Presentation]) -> float | None:
    """Drift (ppm) of one recording: common slope of all its presentations' clicks (one intercept each); None
    without any presentation with >= 2 clicks."""
    sxy = sxx = 0.0
    for p in pres:
        if len(p.clicks_ms) < 2:
            continue
        x = p.audio_s - p.audio_s.mean()
        y = np.asarray(p.clicks_ms, float) - np.mean(p.clicks_ms)
        sxy += float(x @ y)
        sxx += float(x @ x)
    return None if sxx == 0 else (sxy / sxx / DIN_FS - 1) * 1e6
