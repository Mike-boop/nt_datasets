"""Where were the shipped epochs cut, and do the 1-s buffer-pulse stalls show in the EEG? Leave-one-subject-out
backward decoder (64 ch average reference, 1-9 Hz, EEG lags 0..250 ms, ridge) trained on the attended envelope of
clean trials (no deviating pulse interval, stalls.json). For every trial, lag curve r(reconstruction, attended
envelope delayed by s), s = -300..300 ms at 1/1024 s (both signals band-limited-upsampled x8), over audio seconds
2..599 (or a window given per trial). Prediction if the epoch was cut at the first trigger: peak at the first-interval
deviation. Writes dec_cut.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json
import numpy as np
from pymatreader import read_mat
from scipy.signal import butter, sosfiltfilt, resample_poly, correlate

FS, UP, NL = 128, 8, 33
R = f"{paths.R}/rotaru2024/"
SOS = butter(4, [1, 9], "bandpass", fs=FS, output="sos")
MAXS = int(0.3 * FS * UP)
st = {(r["sub"], r["i"]): r for r in json.load(open(R + "stalls.json"))}


def clean(k):
    return not any(abs(v) > 1 for _, v in st[k]["dev"] if True) or all(
        abs(sum(v for kk, v in st[k]["dev"] if kk >= a)) <= 1 for a, _ in st[k]["dev"])  # only +-x pairs


def prep(x, e):
    Y = np.asarray(x, float)[:, :64]; Y = Y - Y.mean(1, keepdims=True)
    Y = sosfiltfilt(SOS, Y, axis=0); Y = (Y - Y.mean(0)) / Y.std(0)
    e = sosfiltfilt(SOS, np.asarray(e, float))[:len(Y)]
    return Y, (e - e.mean()) / e.std()


def lagged(Y):
    n, c = Y.shape; X = np.zeros((n, c * NL))
    for L in range(NL):
        X[:n - L, L * c:(L + 1) * c] = Y[L:]
    return X


def lag_curve(rec, env, a, b):
    m = slice(a * FS, b * FS)
    r_, e_ = resample_poly(rec[m], UP, 1), resample_poly(env[m], UP, 1)
    r_ = (r_ - r_.mean()) / r_.std(); e_ = (e_ - e_.mean()) / e_.std()
    c = correlate(r_, e_, mode="full", method="fft") / len(r_)
    mid = len(e_) - 1  # c[mid + k] = sum r[n + k] e[n]: envelope delayed by k
    cur = c[mid - MAXS:mid + MAXS + 1]
    j = int(np.argmax(cur))
    return (j - MAXS) / (FS * UP) * 1e3, float(cur[j]), float(cur[MAXS]), cur


files = sorted(glob.glob(R + "download/*.mat"))
A, B, D = {}, {}, {}
for f in files:
    d = read_mat(f); s = d["subjID"][-5:]
    A[s] = 0; B[s] = 0
    for i, x in enumerate(d["data"]):
        Y, e = prep(x, d["stimulus"]["attendedEnvelopes"][i])
        D[(s, i)] = (Y.astype(np.float32), e, np.asarray(d["stimulus"]["unattendedEnvelopes"][i], float), d["conditionID"][i])
        if clean((s, i)):
            X = lagged(Y); A[s] = A[s] + X.T @ X; B[s] = B[s] + X.T @ e
    print(s, "loaded", flush=True)
rows = []
for s in A:
    Atr = sum(A[t] for t in A if t != s); Btr = sum(B[t] for t in B if t != s)
    w = np.linalg.solve(Atr + 1e-2 * np.trace(Atr) / len(Atr) * np.eye(len(Atr)), Btr).reshape(NL, 64)
    for (ss, i), (Y, e, u, cond) in D.items():
        if ss != s:
            continue
        rec = sum(np.r_[Y[L:] @ w[L], np.zeros(L)] for L in range(NL))
        dev = st[(s, i)]["dev"]; first = next((v for kk, v in dev if kk == 1), 0)
        windows = [(2, 599)]
        mid = [kk for kk, v in dev if kk > 1 and abs(sum(vv for k2, vv in dev if k2 >= kk)) > 1]
        if mid:  # net stall mid-trial: also before / after
            windows += [(2, min(mid) - 1), (max(mid) + 1, 599)]
        for a, b in windows:
            lag, rp, r0, cur = lag_curve(rec, e, a, b)
            _, _, ru0, _ = lag_curve(rec, sosfiltfilt(SOS, u)[:len(rec)], a, b)
            rows.append(dict(sub=s, i=i, cond=cond, win=[a, b], first_dev_ms=first / 8.192, net_mid=mid,
                             peak_ms=lag, r_peak=rp, r0=r0, r0_unatt=ru0, clean=clean((s, i)),
                             curve=cur[::8].round(4).tolist()))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "curve"}, flush=True)
json.dump(rows, open(R + "dec_cut.json", "w"))
