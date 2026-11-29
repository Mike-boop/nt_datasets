"""Exploration lag sweep for hassan2026 (not the validator): backward model, attended envelope, global shift.

Onset = align.anchor_unix - eeg.first_sample_unix. Shift s > 0: the sound is assumed s later than the anchor.
EEG (fixed window T0-T1 s after the onset): authors' bads + mastoids dropped, average reference, 0.5-8 Hz, 64 Hz,
decoder lags 0-250 ms. Target: attended envelope (|hilbert|, 8 Hz low-pass, 64 Hz) at t - s. Ridge, 5-fold CV over
trials, one solve per fold for all shifts. Output: csv of r per subject x group x shift.
"""
import os
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft, signal

R = Path(os.environ.get("CNSP_REVIEW", "/data_storage/gu08wuvu/datasets/tmp/review")) / "hassan2026"
DL = R / "download/maestro-eeg-dataset"
FS, EEG_FS = 64, 500
T0, T1 = 2.1, 29.0
SHIFTS = np.arange(-64, 129)  # samples at 64 Hz, -1 to +2 s
LAGS = np.arange(0, 17)  # 0-250 ms
CACHE = R / "explore/lag_sweep_cache"
GROUPS = [("all", {1, 2, 3, 4}), ("dev1", {1, 2}), ("dev2", {3, 4})]


def envelope(trial, fname):
    path = CACHE / f"{trial}_{fname}.npy"
    if path.exists():
        return np.load(path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(DL / f"media/audio/{trial}/{fname}"), "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(float)
    e = np.abs(signal.hilbert(x, fft.next_fast_len(len(x)))[:len(x)])
    e = signal.resample_poly(e, 1, 250)
    e = signal.sosfiltfilt(signal.butter(4, 8, fs=FS, output="sos"), e)
    CACHE.mkdir(exist_ok=True)
    np.save(path, e)
    return e


def eeg_design(subject, trial, bads, onset_s):
    df = pd.read_parquet(DL / f"data/eeg/subject={subject}/trial={trial}.parquet")
    ch = [c for c in df if c.startswith("ch_") and c[3:] not in bads | {"M1", "M2"}]
    x = df[ch].to_numpy(float, copy=True)
    x -= x.mean(1, keepdims=True)
    x = signal.sosfiltfilt(signal.butter(2, [0.5, 8], "bandpass", fs=EEG_FS, output="sos"), x, axis=0)
    x = signal.resample_poly(x, 16, 125, axis=0)
    idx = round(onset_s * FS) + np.arange(round(T0 * FS), round(T1 * FS))
    return np.concatenate([x[idx + lag] for lag in LAGS], axis=1)


def targets(env):
    t = np.arange(round(T0 * FS), round(T1 * FS))
    return np.stack([env[t - s] for s in SHIFTS], axis=1)  # (time, shift)


def cv_r(X, Y, folds=5, lam=1e2):
    k = np.arange(len(X)) % folds
    r = np.zeros((len(X), len(SHIFTS)))
    for f in range(folds):
        tr = np.flatnonzero(k != f)
        Xa, Ya = np.concatenate([X[i] for i in tr]), np.concatenate([Y[i] for i in tr])
        mu, sd = Xa.mean(0), Xa.std(0)
        Xa = (Xa - mu) / sd
        C = Xa.T @ Xa
        W = np.linalg.solve(C + lam * np.trace(C) / len(C) * np.eye(len(C)), Xa.T @ (Ya - Ya.mean(0)))
        for i in np.flatnonzero(k == f):
            P, Yi = ((X[i] - mu) / sd) @ W, Y[i]
            P, Yi = P - P.mean(0), Yi - Yi.mean(0)
            r[i] = (P * Yi).sum(0) / np.sqrt((P ** 2).sum(0) * (Yi ** 2).sum(0))
    return r.mean(0)


def main(out, subjects):
    timing = pd.read_csv(R / "explore/timing.csv").set_index(["subject", "trial"])
    trials = pd.read_csv(DL / "metadata/trials.csv").set_index("trial_id")
    manifest = json.loads((DL / "metadata/audio_manifest.json").read_text())
    bad_df = pd.read_csv(DL / "metadata/bad_channels.csv").fillna("")
    bads = {r.subject_id: set(filter(None, r.bad_channels.split(";"))) for r in bad_df.itertuples()}
    rows = []
    if Path(out).exists():
        rows = list(pd.read_csv(out).itertuples(index=False, name=None))
    done = {r[0] for r in rows}
    for s in subjects:
        if s in done:
            continue
        data = []
        for t in [t for t in trials.index if t.startswith("eval_")]:
            tm, att = timing.loc[(s, t)], int(trials.loc[t, "attended_speaker"])
            data.append((eeg_design(s, t, bads[s], tm.anchor - tm.eeg_first),
                         targets(envelope(t, manifest[t][str(att)])), att))
        for group, keep in GROUPS:
            sel = [d for d in data if d[2] in keep]
            r = cv_r([d[0] for d in sel], [d[1] for d in sel])
            rows += [(s, group, sh / FS, ri) for sh, ri in zip(SHIFTS, r)]
            print(s, group, "peak shift ms", round(1e3 * SHIFTS[np.argmax(r)] / FS), "r", round(r.max(), 3), flush=True)
        pd.DataFrame(rows, columns=["subject", "group", "shift_s", "r"]).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
