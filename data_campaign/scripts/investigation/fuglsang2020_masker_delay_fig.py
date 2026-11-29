"""Figure: per-subject masker (distractor) delays re target onset (= shipped masker t[0] = trigger interval), and one
masker segment heard by all 44 listeners, shown on the trial time axis (delay built in) and content-aligned.
Usage: fuglsang2020_masker_delay_fig.py <canonical.csv> <stimuli dir> <out.png>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymatreader import read_mat

can, sd, out = sys.argv[1:4]
c = pd.read_csv(can)
m = c[c.role == "masker"]
fig, ax = plt.subplots(3, 1, figsize=(11, 10), gridspec_kw=dict(height_ratios=[1.2, 1, 1]))
subs = sorted(m["sub"].unique())
for i, s in enumerate(subs):
    v = m[m["sub"] == s].t0.values
    ax[0].plot(np.full(len(v), i) + np.random.default_rng(i).uniform(-.2, .2, len(v)), v, ".", ms=3, color="C0")
ax[0].set_xticks(range(len(subs))); ax[0].set_xticklabels([s[4:] for s in subs], fontsize=7)
ax[0].set_ylabel("masker onset re target (s)"); ax[0].set_xlabel("participant")
ax[0].set_title("Distractor delay per participant and trial (32 two-talker trials each): uniform 3-5 s")
n = m.groupby("segment")["sub"].nunique()
seg = n[n == 44].index[0]
g = m[m.segment == seg].sort_values("t0")
for k, (_, r) in enumerate(g.iterrows()):
    f = os.path.join(sd, r["sub"].replace("-", ""), "masker", f"m{r.trial:03d}woa.mat")
    f = f if os.path.exists(f) else f.replace("woa.mat", ".mat")
    x = np.ravel(read_mat(f)["dat"]["feat"])[:512 * 12]
    x = (x - x.min()) / (x.max() - x.min())
    t = np.arange(len(x)) / 512
    ax[1].plot(t + r.t0, x * 0.9 + k, lw=.4, color="k")
    ax[2].plot(t, x * 0.9 + k, lw=.4, color="k")
ax[1].set_title(f"One masker segment heard by all 44 (first 12 s), on the trial axis: delay differs per listener")
ax[2].set_title("Same envelopes aligned on their own first sample: content identical (lag 0 +- 1 sample)")
for a in ax[1:]:
    a.set_yticks([]); a.set_ylabel("listeners (sorted by delay)")
ax[1].set_xlabel("time re target onset (s)"); ax[2].set_xlabel("time re masker onset (s)")
plt.tight_layout(); plt.savefig(out, dpi=110)
print("segment", seg, "delays", g.t0.min(), g.t0.max())
