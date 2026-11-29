"""Check per-trial labels: conditionID / randomization / BDF name; initAttention vs first_attended_side vs video;
which shipped envelope (left/right) equals attended in each half."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob
import numpy as np
from pymatreader import read_mat

D = f"{paths.R}/rotaru2024/download/"
H = 300 * 128
for f in sorted(glob.glob(D + "*.mat")):
    d = read_mat(f); st = d["stimulus"]
    for i in range(len(d["data"])):
        r = d["randomization"][i]
        task = d["metadata"][i]["FileHeader"]["FileName"].split("task-")[1].split("_eeg")[0]
        att, una, L, R = (np.asarray(st[k][i], float) for k in
                          ("attendedEnvelopes", "unattendedEnvelopes", "leftEnvelopes", "rightEnvelopes"))
        def side(a, b):
            return "L" if np.allclose(a, b[0]) else "R" if np.allclose(a, b[1]) else "?"
        h1 = side(att[:H], (L[:H], R[:H])); h2 = side(att[H:], (L[H:], R[H:]))
        vid = r["visuals"].replace(".mp4", ".wav") if isinstance(r.get("visuals"), str) else None
        vside = "L" if vid == r["left"] else "R" if vid == r["right"] else "-"
        # do left/right envelopes swap content at 300 s? correlate L second half with R first half shapes is n/a;
        flag = "" if (d["conditionID"][i] == r["conditionID"] == task and r["first_attended_side"] == h1 and
                      d["initAttention"][i][0].upper() == h1) else "  <-- check"
        print(d["subjID"][-5:], i, d["conditionID"][i], r["conditionID"], task, "init", d["initAttention"][i],
              "first", r["first_attended_side"], "att=env", h1, h2, "video", vside, flag)
