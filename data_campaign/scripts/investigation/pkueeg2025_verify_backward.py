"""Leave-one-trial-out backward model (1-8 Hz, 64 Hz, lags 0-400 ms, average reference) on standardised trials of
selected (subject, day) sessions: mean r and the lag of the best r over +-1 s. usage: verify_backward.py sub day ..."""
import sys, glob
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import paths  # noqa: E402
import numpy as np
import mne
from scipy.signal import resample_poly, butter, sosfiltfilt

R = str(paths.R / "pkueeg2025/standardised")
FS, LAGS = 64, np.arange(27)
sos = butter(4, [1, 8], "bandpass", fs=FS, output="sos")
for sub, day in zip(sys.argv[1::2], sys.argv[2::2]):
    X, E = [], []
    for f in sorted(glob.glob(f"{R}/eeg/sub-{int(sub):03d}_-_ses-{int(day):03d}_-_*.fif")):
        raw = mne.io.read_raw_fif(f, preload=True, verbose="ERROR").pick("eeg", exclude="bads")
        y = raw.get_data()
        y = sosfiltfilt(sos, resample_poly(y - y.mean(0), 8, 125, axis=1), axis=1)
        y /= np.median(y.std(1))
        name = f.split("audio01-")[1].split("_-_")[0]
        with np.load(f"{R}/audio/{name}_-_audio.npz") as z:
            e = sosfiltfilt(sos, resample_poly(np.abs(z["data"][0]), 1, 750))
        n = min(len(e), y.shape[1])
        X.append(y[:, :n]); E.append((e[:n] - e[:n].mean()) / e[:n].std())

    def lagged(y, n, shift):
        out = np.zeros((len(LAGS) * y.shape[0], n))
        for j, l in enumerate(LAGS):
            a = l + shift
            src = y[:, max(a, 0): a + n]
            out[j * y.shape[0]:(j + 1) * y.shape[0], max(-a, 0): max(-a, 0) + src.shape[1]] = src
        return out
    shifts = np.arange(-64, 65, 4)
    res = []
    for sh in shifts:
        L = [lagged(y, len(e), sh) for y, e in zip(X, E)]
        XX = [l @ l.T for l in L]; Xy = [l @ e for l, e in zip(L, E)]
        sXX, sXy = sum(XX), sum(Xy)
        rs = []
        for i in range(len(L)):
            A, b = sXX - XX[i], sXy - Xy[i]
            w = np.linalg.solve(A + 1e-2 * np.trace(A) / len(A) * np.eye(len(A)), b)
            rs.append(np.corrcoef(w @ L[i], E[i])[0, 1])
        res.append(np.mean(rs))
        if sh == 0:
            r0 = rs
    k = int(np.argmax(res))
    print(f"sub-{int(sub):02d} day{day}: mean r at 0 {np.mean(r0):.3f} (trials {min(r0):.3f}-{max(r0):.3f}); "
          f"best {res[k]:.3f} at {shifts[k] / FS * 1000:+.0f} ms", flush=True)
