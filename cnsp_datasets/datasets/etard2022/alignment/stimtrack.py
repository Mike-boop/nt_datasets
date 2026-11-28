"""
Onset and drift of every EEG file from its `Sound` (StimTrak) channel (stimtrack.csv, read by the adaptor).

    python -m cnsp_datasets.datasets.etard2022.alignment.stimtrack <extracted download> [out.csv]

The played stimulus (CI: the guitar + piano tracks of processedInventions/invent_zv_1.25_PG_<part>.mat; SI: the first
half of one track; vibrato notes are zeroed in these tracks) is resampled to 5 kHz and cross-correlated with the
Sound channel in 10-s windows (50 % overlap, +-20 ms, positive peak, parabolic interpolation); the window lags are
fitted with a Theil-Sen line lag(t) = onset + drift * t, t from the shipped `stimBegin`. onset_ms: where the sound
starts relative to stimBegin (ms; the authors put stimBegin 1 ms after it to allow for the earphone tubes); drift_ppm:
> 0 when the EEG clock counts more samples than the sound card. Files with fewer than 4 usable windows (here the
31 files whose Sound channel carries no stimulus: EBIP12, 7 of EBIP02) get NaN; the adaptor then uses the S 1
trigger.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache

import mne
import numpy as np
import pandas as pd
from scipy.signal import correlate, resample_poly
from scipy.stats import theilslopes

from cnsp_datasets.datasets.etard2022.adaptor import FILE, _read_mat
from cnsp_datasets.standardise.adaptor import BaseAdaptor

FS = 5000
WIN, MAXLAG = 10 * FS, 100
MIN_R = 0.3  # windows whose normalised peak correlation is below this are not used


@lru_cache(maxsize=2)
def tracks(root: str, part: int) -> dict:
    """Guitar and piano tracks of one invention at 5 kHz."""
    d = _read_mat(os.path.join(root, "stimuli", "processedInventions", f"invent_zv_1.25_PG_{part}.mat"))
    return {k: resample_poly(d[k], 50, 441) for k in ("guitar", "piano")}


def window_lags(snd: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(window centre s, lag ms, peak r) per window; snd starts MAXLAG samples before ref."""
    out = []
    for a in range(0, len(ref) - WIN + 1, WIN // 2):
        r, s = ref[a:a + WIN], snd[a:a + WIN + 2 * MAXLAG]
        if np.std(r) == 0 or len(s) < WIN + 2 * MAXLAG:
            continue
        c = correlate(s, r, mode="valid")
        k = int(np.argmax(c))
        if 0 < k < len(c) - 1:
            y0, y1, y2 = c[k - 1:k + 2]
            k = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        out.append(((a + WIN / 2) / FS, (k - MAXLAG) / FS * 1e3, c.max() / np.sqrt((r ** 2).sum() * (s ** 2).sum())))
    return np.array(out).reshape(-1, 3)


def measure(root: str) -> pd.DataFrame:
    """One row per noProc file (the adaptor's file list): onset, drift and fit quality."""
    rows = []
    for path in BaseAdaptor.sorted_glob(root, "**/noProc/EBIP*/*.set"):
        sub, cond, part = FILE.search(path).groups()
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
        ann = {a["description"]: a["onset"] for a in raw.annotations}
        begin, end = (int(round(ann[k] * FS)) for k in ("stimBegin", "stimEnd"))
        snd = raw.get_data(picks="Sound")[0]
        st = tracks(root, int(part))
        n = end - begin
        ref = st["guitar" if cond[1] == "G" else "piano"][:n] if cond[2] == "s" else st["guitar"][:n] + st["piano"][:n]
        wl = window_lags(snd[begin - MAXLAG:] - snd.mean(), ref)
        good = wl[:, 2] > MIN_R
        onset = drift = np.nan
        if good.sum() > 3:
            slope, onset, *_ = theilslopes(wl[good, 1], wl[good, 0])
            drift = slope * 1e3  # ms/s -> ppm
        rows.append(dict(sub=sub, cond=cond, part=int(part), onset_ms=round(onset, 4), drift_ppm=round(drift, 3),
                         lag_sd_ms=round(float(np.std(wl[good, 1])), 4) if good.sum() > 1 else np.nan,
                         r_med=round(float(np.median(wl[:, 2])), 3), n_win=int(good.sum()),
                         s1_ms=round((ann["S  1"] - ann["stimBegin"]) * 1e3, 2)))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "stimtrack.csv")
    measure(sys.argv[1]).to_csv(out, index=False)
