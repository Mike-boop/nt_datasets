"""Where were the shipped epochs cut? Backward decoder per subject (64 ch avg ref, 1-9 Hz, lags 0..250 ms, ridge),
trained on the subject's on-grid trials except the test trial (attended + unattended envelopes stacked as two
targets is not needed: attended only). For each trial, r(reconstruction, attended envelope shifted by s) for s in
-200..+200 ms (fractional shifts, linear interpolation at 128 Hz after 1-9 Hz filtering). Peak lag vs the
first-trigger offset (grid.json). Writes dec_lag.json, dec_lag.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json
import numpy as np
from pymatreader import read_mat
from scipy.signal import butter, sosfiltfilt

FS = 128
R = f"{paths.R}/rotaru2024/"
SOS = butter(4, [1, 9], "bandpass", fs=FS, output="sos")
NL = 33  # lags 0..250 ms
SH = np.arange(-200, 200.1, 2.0)  # ms


def lagged(Y):
    n, c = Y.shape
    X = np.zeros((n, c * NL), np.float32)
    for L in range(NL):
        X[L:, L * c:(L + 1) * c] = Y[:n - L] if L else Y  # EEG at t + L predicts envelope at t -> use future EEG
    return X


def lagged_future(Y):
    n, c = Y.shape
    X = np.zeros((n, c * NL), np.float32)
    for L in range(NL):
        X[:n - L, L * c:(L + 1) * c] = Y[L:]
    return X


def first_off_ms(g):
    o = g["first_off_samples"]
    return 0.0 if abs(o) < 8 else (o + 8192) / 8192 * 1e3


grid = {(g["sub"], g["i"]): g for g in json.load(open(R + "grid.json"))}
rows = []
for f in sorted(glob.glob(R + "download/*.mat")):
    d = read_mat(f); s = d["subjID"][-5:]
    XtX, Xty, env = {}, {}, {}
    Xs = {}
    for i, x in enumerate(d["data"]):
        Y = np.asarray(x, float)[:, :64]; Y = Y - Y.mean(1, keepdims=True)
        Y = sosfiltfilt(SOS, Y, axis=0); Y = ((Y - Y.mean(0)) / Y.std(0)).astype(np.float32)
        e = sosfiltfilt(SOS, np.asarray(d["stimulus"]["attendedEnvelopes"][i], float))
        e = (e - e[:len(Y)].mean()) / e[:len(Y)].std()
        X = lagged_future(Y)
        XtX[i] = X.T.astype(np.float64) @ X; Xty[i] = X.T.astype(np.float64) @ e[:len(Y)]
        Xs[i] = X; env[i] = e
    ongrid = [i for i in Xs if abs(first_off_ms(grid[(s, i)])) < 1e-9]
    for i in Xs:
        train = [j for j in ongrid if j != i]
        A = sum(XtX[j] for j in train); b = sum(Xty[j] for j in train)
        lam = 1e-1 * np.trace(A) / A.shape[0]
        w = np.linalg.solve(A + lam * np.eye(A.shape[0]), b)
        rec = Xs[i] @ w
        t = np.arange(len(rec))
        rs = []
        for sh in SH:
            es = np.interp(t - sh / 1e3 * FS, np.arange(len(env[i])), env[i])  # envelope delayed by sh
            m = slice(40, len(rec) - 40)
            rs.append(np.corrcoef(rec[m], es[m])[0, 1])
        rs = np.array(rs); j = int(np.argmax(rs))
        frac = 0.0 if j in (0, len(rs) - 1) else 0.5 * (rs[j - 1] - rs[j + 1]) / (rs[j - 1] - 2 * rs[j] + rs[j + 1])
        fo = first_off_ms(grid[(s, i)])
        h1 = int(np.argmin(np.abs(SH - (-fo))))
        rows.append(dict(sub=s, i=i, cond=d["conditionID"][i], n_train=len(train), first_off_ms=fo,
                         peak_lag_ms=float(SH[j] + frac * 2), r_peak=float(rs[j]), r0=float(rs[len(SH) // 2]),
                         r_h1=float(rs[h1]), curve=rs.round(4).tolist()))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "curve"}, flush=True)
json.dump(rows, open(R + "dec_lag.json", "w"))
