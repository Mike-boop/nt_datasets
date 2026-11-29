"""cEEGrid-only timing checks on the raw ds004015 files (shipped StartTrigger / Beep markers, no correction).

Per subject: average reference over the 18 cEEGrid channels.
- beep ERP: 1-15 Hz, epochs -0.2..0.6 s at the 20 `beep` markers, baseline -0.2..0, per channel + GFP.
- backward decoder (64 Hz, 0.5-8 Hz, lags 0-250 ms, ridge 0.1 x mean eigenvalue), leave-one-block-out, attended
  and ignored story (Hilbert envelope of the wav channel, 64 Hz); lag sweep +-0.5 s (target shift, 1 sample);
  identity matrix r(held-out reconstruction of block k, attended story of block m) at lag 0.
Blocks: StartTriggers inside the file, block 6 (Jaeger, no stimulus) dropped.
Usage: ceegrid_raw_check.py <ds004015 sub number> ...; output R/holtze2021_v2/ceegrid_raw/sub-0NN.json
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import mne  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt  # noqa: E402
from scipy.stats import zscore  # noqa: E402

R = str(paths.R / "holtze2021_v2")
OUT = f"{R}/ceegrid_raw"
FS = 64
LAGS = np.arange(0, 17)
SHIFTS = np.arange(-32, 33)
sos = butter(4, [0.5, 8], "bandpass", fs=FS, output="sos")


def envelopes():
    cf = f"{R}/env64.npz"
    if not os.path.exists(cf):
        env = {}
        for b in range(1, 6):
            fs, x = wavfile.read(f"{R}/download_ds003516/stimuli_v1.1.1/stimuli/Block_{b}_32k.wav")
            for s in (1, 2):
                env[f"{s}_{b}"] = resample_poly(np.abs(hilbert(x[:, s - 1] / 32768.0)), 1, 500)  # 32 kHz -> 64 Hz
        np.savez(cf, **env)
    return dict(np.load(cf))


def lagged(x, lags):
    n, c = x.shape
    X = np.zeros((n, c * len(lags)))
    for i, l in enumerate(lags):
        X[: n - l, i * c:(i + 1) * c] = x[l:]
    return X


def fit(Xs, ys, lam=0.1):
    XtX = sum(X.T @ X for X in Xs)
    Xty = sum(X.T @ y for X, y in zip(Xs, ys))
    return np.linalg.solve(XtX + lam * np.trace(XtX) / XtX.shape[0] * np.eye(XtX.shape[0]), Xty)


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def run(j, env, part):
    cf = f"{OUT}/sub-{j:03d}.json"
    if os.path.exists(cf):
        return
    sub = f"sub-{j:03d}"
    raw = mne.io.read_raw_eeglab(f"{R}/download_ds004015/{sub}/eeg/{sub}_task-AttendedSpeakerParadigmcEEGridAttention_eeg.set",
                                 preload=True, verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")
    a = raw.annotations
    st = a.onset[a.description == "StartTrigger"][:5]
    beeps = a.onset[a.description == "beep"]
    x = raw.get_data()
    sfreq = raw.info["sfreq"]
    # beep ERP
    xb = mne.filter.filter_data(x, sfreq, 1, 15, verbose="ERROR")
    t = np.arange(-100, 301)
    ep = np.stack([xb[:, int(round(o * sfreq)) + t] for o in beeps])
    ep -= ep[:, :, :100].mean(-1, keepdims=True)
    erp = ep.mean(0)
    # decoder
    side = part[sub]["attended_ch"]
    sa, si = (1, 2) if side == "left" else (2, 1)
    x64 = resample_poly(x, 16, 125, axis=1)  # 500 -> 64 Hz
    x64 = sosfiltfilt(sos, x64, axis=1)
    eeg, att, ign = [], [], []
    for b, o in enumerate(st, 1):
        ea, ei = env[f"{sa}_{b}"], env[f"{si}_{b}"]
        i0 = int(round(o * FS))
        n = min(len(ea), x64.shape[1] - i0)
        eeg.append(zscore(x64[:, i0:i0 + n], axis=1).T)
        att.append(zscore(sosfiltfilt(sos, ea)[:n]))
        ign.append(zscore(sosfiltfilt(sos, ei)[:n]))
    Xs = [lagged(e, LAGS) for e in eeg]
    K = len(Xs)
    res = dict(sub=sub, side=side, study=part[sub]["orig_study"], n_blocks=K, erp_t_s=(t / sfreq).tolist(),
               erp=erp.tolist(), erp_gfp=np.sqrt((erp ** 2).mean(0)).tolist(), ch=raw.ch_names,
               shifts_s=(SHIFTS / FS).tolist())
    for role, ys in (("att", att), ("ign", ign)):
        rr = dict(r=[], sweep=[], r_other=[], ident=[])
        for k in range(K):
            w = fit([Xs[i] for i in range(K) if i != k], [ys[i] for i in range(K) if i != k])
            p, y = Xs[k] @ w, ys[k]
            rr["r"].append(r(p, y))
            rr["r_other"].append(r(p, (ign if role == "att" else att)[k]))
            rr["sweep"].append([r(p[40:-40], np.roll(y, s)[40:-40]) for s in SHIFTS])
            rr["ident"].append([r(p[:min(len(p), len(z))], z[:min(len(p), len(z))]) for z in
                                [zscore(sosfiltfilt(sos, env[f"{(sa if role == 'att' else si)}_{m}"])) for m in range(1, 6)]])
        res[role] = rr
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(cf + ".tmp", "w"))
    os.replace(cf + ".tmp", cf)
    print(sub, res["study"], K, "r_att", np.round(res["att"]["r"], 3), "r_ign", np.round(res["ign"]["r"], 3), flush=True)


if __name__ == "__main__":
    part = {p["participant_id"]: p for p in csv.DictReader(open(f"{R}/download_ds004015/participants.tsv"), delimiter="\t")}
    env = envelopes()
    for j in sys.argv[1:]:
        run(int(j), env, part)
