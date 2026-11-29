"""Per trial: trigger samples (target, masker, trial end) vs shipped envelope lengths and masker t0.
Usage: fuglsang2020_timing_table.py <ds-eeg-snhl root> <out.csv>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, os
import numpy as np
import pandas as pd
from pymatreader import read_mat

root, out = sys.argv[1:3]
rows = []
for ev in sorted(glob.glob(os.path.join(root, "sub-*/eeg/*selectiveattention*_events.tsv"))):
    run = "run-2" if "run-2" in ev else "run-1"
    sub = os.path.basename(ev)[:7]
    d = pd.read_csv(ev, sep="\t", dtype=str)
    d = d[d.type == "STATUS"].reset_index(drop=True)
    for i in np.flatnonzero(d.trigger_type == "targetonset"):
        t = d.loc[i]
        nxt = d.loc[i + 1:]
        m = nxt[nxt.trigger_type.isin(["maskeronset", "targetonset"])]
        m = m.iloc[0] if len(m) and m.iloc[0].trigger_type == "maskeronset" else None
        e = nxt[nxt.trigger_type.isin(["trialend", "targetonset"])]
        e = e.iloc[0] if len(e) and e.iloc[0].trigger_type == "trialend" else None
        tr = int(os.path.basename(t.stim_file)[1:4])
        r = dict(sub=sub, run=run, trial=tr, code=int(t.value), cond=t.single_talker_two_talker,
                 att_lr=t.attend_left_right, att_mf=t.attend_male_female, s_target=int(t["sample"]),
                 d_masker=(int(m["sample"]) - int(t["sample"])) / 512 if m is not None else np.nan,
                 d_end=(int(e["sample"]) - int(t["sample"])) / 512 if e is not None else np.nan)
        sd = os.path.join(root, "derivatives/stimuli", sub.replace("-", ""))
        for role, f, key in (("target", t.stim_file_without_cambridge_eq, "t"),
                             ("masker", m.stim_file_without_cambridge_eq if m is not None else None, "m")):
            if f is None:
                continue
            p = os.path.join(root, "derivatives/stimuli", f.replace(".wav", ".mat"))
            if not os.path.exists(p):
                r[f"{key}_missing"] = f
                continue
            x = read_mat(p)["dat"]
            r[f"{key}_len"] = len(np.ravel(x["feat"])) / float(x["fs"])
            r[f"{key}_t0"] = float(np.ravel(x["t"])[0])
            r[f"{key}_fs"] = float(x["fs"])
        rows.append(r)
pd.DataFrame(rows).to_csv(out, index=False)
