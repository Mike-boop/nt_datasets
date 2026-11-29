"""Word-onset evoked field (gradiometer GFP) from the events' timemeg, vs random onsets: is timemeg on the MEG clock?

usage: libribrain_wordERF.py <fif or split list (|)> <events.tsv> [sfreq of an h5 instead]
"""
import sys, warnings
import numpy as np
import pandas as pd
import mne
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.datasets.libribrain100.adaptor import _read

path, ev = sys.argv[1], sys.argv[2]
ref = str(paths.R / "libribrain100/download/LibriBrain/Sherlock1/sub-0/ses-1/meg/sub-0_ses-1_task-Sherlock1_run-1_meg.fif")
raw = _read(path, ref).copy().pick("grad").load_data().filter(1, 20, verbose="ERROR")
sf = raw.info["sfreq"]
e = pd.read_csv(ev, sep="\t")
words = e[e.kind == "word"].timemeg.values
words = words[(words > 1) & (words < raw.times[-1] - 1)]
x = raw.get_data()
x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
t = np.arange(int(-0.2 * sf), int(0.6 * sf))


def gfp(onsets):
    idx = (onsets[:, None] * sf).astype(int) + t[None, :]
    ep = x[:, idx]  # ch x ev x t
    ep = ep - ep[:, :, (t < 0)].mean(2, keepdims=True)
    return ep.mean(1).std(0)


g = gfp(words)
rng = np.random.default_rng(0)
null = np.array([gfp(rng.uniform(1, raw.times[-1] - 1, len(words))) for _ in range(5)])
k = int(np.argmax(g))
print(f"{len(words)} words; GFP peak {g[k]:.4f} at {t[k] / sf * 1000:.0f} ms; null max {null.max():.4f}; "
      f"GFP at 0-300 ms: " + " ".join(f"{t[i] / sf * 1000:.0f}:{g[i]:.3f}" for i in range(0, len(t), max(1, int(0.04 * sf)))))
