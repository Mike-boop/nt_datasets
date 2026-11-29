"""stim_raw vs the wav envelope (abs -> 1024 Hz) per second: lag, correlation, per-second gain ratio (dB)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import numpy as np, scipy.io as sio
from scipy.io import wavfile
from scipy.signal import resample_poly, hilbert, butter, sosfiltfilt
E = f"{paths.R}/rotaru2026/extracted/"
for f in sys.argv[1:]:
    d = sio.loadmat(E + "eeg/" + f, squeeze_me=True, struct_as_record=False)
    p = d["params_randomization"]; s = d["stim_raw"].data
    print(f, p.id_condition, "min", s.min(), "max", s.max(), "segdur", d["segment_duration"])
    for ch in range(2):
        st = s[:, :, ch].reshape(-1).astype(float)
        fs, w = wavfile.read(E + "stimuli/" + p.speakers[ch].strip())
        env = np.abs(hilbert(w / 32768.0))
        env = resample_poly(env, 1024 * 8, fs * 8 // 1) if False else resample_poly(env, 1024, fs)
        sos = butter(4, 8 / 512, output="sos")
        a, b = sosfiltfilt(sos, st), sosfiltfilt(sos, env)
        n = min(len(a), len(b)) - 2048
        lags = np.arange(-2048, 2049, 8)
        cc = [np.corrcoef(a[2048:n], b[2048 + l:n + l])[0, 1] for l in lags]
        i = int(np.argmax(cc)); L = lags[i]
        print(f"  ch{ch} best lag {L} samples ({L/1.024:.0f} ms) r={cc[i]:.3f}")
        sa, sb = st[2048:n], env[2048 + L:n + L]
        r = 20 * np.log10([np.sqrt(np.mean(sa[k:k + 1024] ** 2)) / np.sqrt(np.mean(sb[k:k + 1024] ** 2) + 1e-12)
                           for k in range(0, len(sa) - 1024, 1024)])
        print(f"   gain dB median {np.median(r):.2f} sd {np.std(r):.2f}; first 15:", np.round(r[:15], 1))
