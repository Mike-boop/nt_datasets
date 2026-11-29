"""pkueeg2025 report figure: subject-independent decoder r vs EEG-marker lag (pkueeg2025_decoder_scan.py output) for
the two offset sessions (sub-01, sub-11 day 3) and a control (sub-13 day 3); mean over trials and each trial's peak.

    python -I pkueeg2025_session_offset_plot.py <out.png>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = paths.R / "pkueeg2025/scratch"
fig, ax = plt.subplots(2, 3, figsize=(14, 6), sharex="col")
for j, (sub, label) in enumerate([(11, "sub-11 day 3"), (1, "sub-01 day 3"), (13, "sub-13 day 3 (control)")]):
    d = np.load(S / f"decoder_scan_sub-{sub:02d}_day3.npz")
    lags, r = d["lags"], d["r"]
    peak = lags[np.argmax(r.mean(0))]
    ax[0, j].plot(lags, r.mean(0), lw=0.7, color="k")
    ax[0, j].axvline(0, color="C0", lw=0.6)
    ax[0, j].set(title=f"{label}: pooled peak {peak:+.3f} s", ylabel="decoder r (mean over 17 trials)")
    ax[1, j].plot(lags[np.argmax(r, axis=1)], np.arange(1, len(r) + 1), "o", color="C3")
    ax[1, j].axvline(0, color="C0", lw=0.6)
    ax[1, j].set(xlabel="lag of the EEG re the marker (s)", ylabel="trial (presentation order)")
fig.suptitle("pkueeg2025 day 3: decoder trained on other subjects, applied across +-60 s (blue: marker alignment)")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
