"""Quick signal-quality summary of a session (raw download): 1-40 Hz SD, inter-channel correlation, PSD peaks,
EOG/ECG SD, on a 300 s segment starting at the first story marker. usage: session_quality.py sub day [...]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import paths  # noqa: E402
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch, butter, sosfiltfilt

D = str(paths.R / "pkueeg2025/download")
for sub, day in zip(sys.argv[1::2], sys.argv[2::2]):
    base = f"{D}/sub-{int(sub):02d}/ses-day{day}/eeg/sub-{int(sub):02d}_ses-day{day}_task-audio"
    raw = mne.io.read_raw_brainvision(base + "_eeg.vhdr", preload=False, verbose="ERROR")
    ch = pd.read_csv(base + "_channels.tsv", sep="\t")
    ev = pd.read_csv(base + "_events.tsv", sep="\t")
    s0 = int(ev[ev.trial_type == "speech"]["sample"].iloc[0])
    x = raw.get_data(start=s0, stop=s0 + 300000)
    eeg = (ch.type == "EEG").to_numpy()
    y = sosfiltfilt(butter(4, [1, 40], "bandpass", fs=1000, output="sos"), x, axis=1)
    ye = y[eeg] - y[eeg].mean(0)
    f, p = welch(ye, 1000, nperseg=4000)
    pm = np.median(p, 0)
    alpha = pm[(f >= 8) & (f <= 12)].max() / np.median(pm[(f >= 4) & (f <= 20)])
    c = np.corrcoef(y[eeg])
    print(f"sub-{int(sub):02d} day{day}: EEG 1-40 Hz SD median {np.median(y[eeg].std(1)) * 1e6:.1f} uV "
          f"(avg-ref {np.median(ye.std(1)) * 1e6:.1f}); mean inter-channel r {c[np.triu_indices_from(c, 1)].mean():.2f};"
          f" alpha peak/4-20 Hz median {alpha:.1f} at {f[(f >= 8) & (f <= 12)][np.argmax(pm[(f >= 8) & (f <= 12)])]:.2f} Hz;"
          f" non-EEG SD (uV) {dict(zip(ch.name[~eeg], np.round(y[~eeg].std(1) * 1e6, 1)))}", flush=True)
