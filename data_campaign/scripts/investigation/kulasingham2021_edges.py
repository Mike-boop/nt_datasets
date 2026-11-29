"""Evoked GFP at trial start and end (all subjects), and the first/last sound sample of each wav (kulasingham2021)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob, os, sys
import mne
import numpy as np
from scipy.io import wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mne.set_log_level("ERROR")
root, fig = sys.argv[1], sys.argv[2]
on, off = [], []
for f in sorted(glob.glob(os.path.join(root, "stimuli", "*", "*", "*.wav"))):
    fs, x = wavfile.read(f)
    a = np.abs(x.astype(float)); thr = 0.01 * a.max()
    nz = np.where(a > thr)[0]
    on.append(nz[0] / fs); off.append(nz[-1] / fs)
print("wav first sample > 1%% peak: %.4f-%.4f s; last %.4f-%.4f s" % (min(on), max(on), min(off), max(off)))
gfp = {}
for c in ["single_speaker", "cocktail_party"]:
    g = []
    for d in sorted(glob.glob(os.path.join(root, "subject_data", "R*"))):
        s = os.path.basename(d)
        e = mne.read_epochs(os.path.join(d, f"{s}_{c}_meg-epo.fif"), preload=True)
        e.info["bads"] = sorted(set(e.info["bads"]))
        ev = e.average(picks=mne.pick_types(e.info, meg="mag", exclude="bads")).data
        g.append(ev.std(0))
    gfp[c] = np.mean(g, 0)
t = np.arange(4000) / 200
fig_, ax = plt.subplots(2, 2, figsize=(11, 6), sharey="row")
for i, c in enumerate(gfp):
    for j, (a, b) in enumerate([(0, 1.5), (17, 20)]):
        m = (t >= a) & (t < b)
        ax[i, j].plot(t[m], gfp[c][m] * 1e15)
        for k in np.arange(0, 20, 0.36 if False else 0.375):
            pass
        ax[i, j].axvline(18 if j else 0, color="k", ls="--")
        ax[i, j].set_title(f"{c}, {a}-{b} s"); ax[i, j].set_xlabel("time in epoch (s)")
    ax[i, 0].set_ylabel("GFP of evoked (fT), mean of 22")
    m = (t > 0) & (t < 0.5); print(c, "GFP peak in 0-0.5 s at %.3f s" % t[m][np.argmax(gfp[c][m])],
          "| 18-18.5 s peak at %.3f s" % t[(t > 18) & (t < 18.5)][np.argmax(gfp[c][(t > 18) & (t < 18.5)])])
fig_.tight_layout(); fig_.savefig(fig, dpi=110)
np.savez(fig.replace(".png", ".npz"), t=t, **gfp)
