"""
lin2024 (no stimulus audio) into an isc_alignment.py cache: every subject heard trials 1-20 in the same order, so
trial k is one shared stimulus (key "trialKK"). The released per-trial .fif files are 1 Hz high-passed and cut from
the software markers trail<k>S to trail<k>E; the ECG channel (typed eeg) is dropped.
usage: python -I lin2024_isc.py <folder with S0NN/E1/*.fif> <cache dir>
then:  python -I isc_alignment.py <cache dir> <out.json> --exclude Fp1,Fp2 [--inject-ms 20] [--curves c.npz]
"""
import re
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from isc_alignment import prepare  # noqa: E402

ECG = "ECG"  # channel 31, an ECG typed eeg


def main(root, cache):
    """Write one npz per trial in the isc_cache.py layout."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(root).glob("S*/E1/S*_E1_Trial*_raw.fif")):
        subject, k = re.match(r"(S\d+)_E1_Trial(\d+)_raw", f.stem).groups()
        out = cache / f"{subject}_trial{int(k):02d}.npz"
        if out.exists():
            continue
        raw = mne.io.read_raw_fif(f, preload=True, verbose="error")
        raw.drop_channels([c for c in raw.ch_names if c == ECG])
        x, fs, names = prepare(raw)
        np.savez(out, data=x.astype(np.float32), ch_names=np.array(names), fs=fs, subject=subject,
                 key=f"trial{int(k):02d}", condition="")


if __name__ == "__main__":
    main(*sys.argv[1:3])
