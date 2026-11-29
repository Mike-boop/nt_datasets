"""Re-map randomization rows to trials by conditionID (rows are not in data order) and check that every podcast name
then maps to one envelope cluster, and initAttention == first_attended_side. Writes names_by_cond.json:
(sub, trial) -> attended/unattended name, initial side, visuals, randomization row."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json, collections
import numpy as np
from pymatreader import read_mat

R = f"{paths.R}/rotaru2024/"
cl = json.load(open(R + "env_clusters.json"))
clus = {(m["sub"], m["i"], m["role"]): c["cluster"] for c in cl for m in c["members"]}
out, byname = {}, collections.defaultdict(set)
for f in sorted(glob.glob(R + "download/*.mat")):
    d = read_mat(f); s = d["subjID"][-5:]
    rows = {r["conditionID"]: (j, r) for j, r in enumerate(d["randomization"])}
    assert len(rows) == len(d["randomization"]) and set(d["conditionID"]) <= set(rows), s
    print(s, "rows", len(rows), "trials", len(d["data"]), sorted(set(rows) - set(d["conditionID"])))
    for i, cond in enumerate(d["conditionID"]):
        j, r = rows[cond]
        side = r["first_attended_side"]
        att, una = (r["left"], r["right"]) if side == "L" else (r["right"], r["left"])
        if d["initAttention"][i][0].upper() != side:
            print("INIT MISMATCH", s, i, cond)
        out[f"{s}:{i}"] = dict(cond=cond, row=j, att=att, una=una, first=side, visuals=r.get("visuals"),
                               switch=r["switch_times"], left=r["left"], right=r["right"])
        byname[att].add(clus[(s, i, "att")]); byname[una].add(clus[(s, i, "una")])
bad = {k: v for k, v in byname.items() if len(v) != 1}
print("names", len(byname), "with >1 cluster:", bad)
print("clusters covered", len(set().union(*byname.values())))
json.dump(out, open(R + "names_by_cond.json", "w"), indent=1)
