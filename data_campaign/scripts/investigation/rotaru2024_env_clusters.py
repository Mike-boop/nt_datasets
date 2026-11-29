"""Cluster all shipped envelopes (attended + unattended of every trial) by identity (r > 0.999), ignoring names;
list the randomization names in each cluster. Writes env_clusters.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json
import numpy as np
from pymatreader import read_mat

R = f"{paths.R}/rotaru2024/"
E, meta = [], []
for f in sorted(glob.glob(R + "download/*.mat")):
    d = read_mat(f); s = d["subjID"][-5:]; st = d["stimulus"]
    for i in range(len(d["data"])):
        r = d["randomization"][i]; side = r["first_attended_side"]
        names = {"att": r["left"] if side == "L" else r["right"], "una": r["right"] if side == "L" else r["left"]}
        for k, key in (("att", "attendedEnvelopes"), ("una", "unattendedEnvelopes")):
            E.append(np.asarray(st[key][i], float)); meta.append(dict(sub=s, i=i, role=k, name=names[k][:-4],
                                                                        cond=d["conditionID"][i], vis=r.get("visuals")))
E = np.array(E); Z = (E - E.mean(1, keepdims=True)) / E.std(1, keepdims=True)
C = Z @ Z.T / E.shape[1]
lab = -np.ones(len(E), int); n = 0
for a in range(len(E)):
    if lab[a] < 0:
        lab[(C[a] > 0.999) & (lab < 0)] = n; n += 1
print("clusters", n, "envelopes", len(E))
out = []
for c in range(n):
    m = [meta[j] for j in np.flatnonzero(lab == c)]
    names = sorted(set(x["name"] for x in m))
    out.append(dict(cluster=c, n=len(m), names=names, members=m))
    print(c, len(m), names if len(names) > 1 else names[0][:50])
off = C[~np.eye(len(E), dtype=bool)]
print("max r between clusters", max(C[a, b] for a in range(len(E)) for b in range(len(E)) if lab[a] != lab[b]))
json.dump(out, open(R + "env_clusters.json", "w"), indent=1)
