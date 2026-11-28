"""
Locate each instrument's solo track inside every shipped mixture (stems.csv, read by the adaptor).

    python -m cnsp_datasets.datasets.cantisani2019.alignment.stems <stimuli dir> [out.csv]

The release ships the played mixtures and the solo tracks of every instrument (`*_solo_<inst>_<theme>_mono_<rep>.wav`)
but not the mixing: a mixture is a weighted sum of its instruments' solo tracks, mostly of the same theme and
repetition at lag 0, but some tracks sit 127-128 samples (2.9 ms at 44.1 kHz) early or late, and some mixtures use the
other theme's solo (e.g. pop_mixtape_duo_BsDr_theme2_*: theme1 solos). For every mixture file and instrument this
picks the solo track (either theme, same repetition) and the lag (within +-MAX_LAG samples) with the largest
|cross-correlation|, then fits the gains by least squares on the shifted tracks and reports the residual (fraction of
the mixture's RMS left over). Every mixture file is fitted, the copies for different target instruments included: some
copies of one mixture differ by a 128-sample shift.
A stereo mixture's shipped file is one loudspeaker channel only, from which an instrument panned to the other side can
be (nearly) absent, so each instrument's best match in the mono version of the same mixture is a second candidate
(the lags can differ between the two versions): the combination of candidates with the smallest residual wins.
"""
from __future__ import annotations

import itertools
import os
import re
import sys

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import correlate

MIX = re.compile(r"(?P<base>(?P<genre>[a-z]+)_(?P<song>[a-z0-9]+)_(?:duo|trio)_(?P<ins>[A-Za-z]+)_(?P<theme>theme\d)_"
                 r"(?:mono|stereo_lcr))_(?P<target>[A-Z][a-z])_(?P<rep>\d)\.wav$")


MAX_LAG = 300  # samples (6.8 ms); observed lags of audible tracks: 0, +-1..5, +-127..128


def shift(x: np.ndarray, lag: int, n: int) -> np.ndarray:
    """x delayed by lag samples (zero-padded or cropped at the start) and cut or zero-padded to n samples."""
    y = np.concatenate([np.zeros(lag), x]) if lag >= 0 else x[-lag:]
    return np.pad(y[:n], (0, max(0, n - len(y))))


def locate(stim_dir: str) -> pd.DataFrame:
    rows = []
    for name in sorted(os.listdir(stim_dir)):
        m = MIX.match(name)
        if not m:
            continue
        mix = sf.read(os.path.join(stim_dir, name), dtype="float64")[0]
        refs = [mix]
        mono = os.path.join(stim_dir, name.replace("stereo_lcr", "mono"))
        if mono != os.path.join(stim_dir, name) and os.path.exists(mono):
            refs.append(sf.read(mono, dtype="float64")[0])
        cands = []
        for inst in (m["ins"][k:k + 2] for k in range(0, len(m["ins"]), 2)):
            per_ref = []
            for ref in refs:
                best = None
                for theme in ("theme1", "theme2"):
                    solo = f"{m['genre']}_{m['song']}_solo_{inst}_{theme}_mono_{m['rep']}.wav"
                    path = os.path.join(stim_dir, solo)
                    if not os.path.exists(path):
                        continue
                    s = sf.read(path, dtype="float64")[0]
                    c = correlate(ref, s, mode="full", method="fft")[len(s) - 1 - MAX_LAG:len(s) + MAX_LAG]
                    j = int(np.argmax(np.abs(c)))
                    r = c[j] / np.sqrt((ref ** 2).sum() * (s ** 2).sum())
                    if best is None or abs(r) > abs(best[3]):
                        best = (inst, solo, j - MAX_LAG, r, s)
                if best[:3] not in [b[:3] for b in per_ref]:
                    per_ref.append(best)
            cands.append(per_ref)
        fits = []
        for cols in itertools.product(*cands):
            A = np.stack([shift(s, lag, len(mix)) for *_, lag, _, s in cols], 1)
            gains = np.linalg.lstsq(A, mix, rcond=None)[0]
            fits.append((float(np.std(mix - A @ gains) / np.std(mix)), cols, gains))
        resid, cols, gains = min(fits, key=lambda f: f[0])
        for (inst, solo, lag, r, _), g in zip(cols, gains):
            rows.append(dict(mixture=name[:-4], instrument=inst, solo=solo, lag=lag, r=round(r, 4),
                             gain=round(float(g), 4), resid=round(resid, 4)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "stems.csv")
    df = locate(sys.argv[1])
    df.to_csv(out, index=False)
    print(df.groupby("mixture").resid.first().describe())
