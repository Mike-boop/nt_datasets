"""Estimators B, C30, C60 on weissbart2019 (true drift ~1 ppm) with 0 and +50 ppm injected; subject bootstrap."""
import glob
import json
import re

import numpy as np

import pkueeg2025_drift_estimate as E

D = f"{E.OUT}/refcheck/cache"
rng = np.random.default_rng(0)
res = {}
for inj in (0, 50):
    files = [f for f in sorted(glob.glob(f"{D}/sub-*_inj-{inj}.npz")) if len(np.load(f)["stories"])]
    for m in ("B", "C30", "C60"):
        per = {}
        for f in files:
            z = np.load(f)
            bl, axis = E.blocks(z, m)
            allc = np.mean([cur.mean(0) for _, cur in bl.values()], 0)
            sel = np.abs(axis) <= 100
            centre = float(axis[sel][np.argmax(allc[sel])])
            per[int(re.findall(r"sub-(\d+)", f)[0])] = (bl, axis, centre)
        subj = {s: E.pooled_fit(bl, axis, m, c)[0][0] for s, (bl, axis, c) in per.items()}

        def pooled(keys):
            bl = {(s, k): v for s in keys for k, v in per[s][0].items()}
            return E.pooled_fit(bl, per[keys[0]][1], m, float(np.median([per[s][2] for s in keys])))[0][0]
        keys = list(per)
        boot = [pooled(list(rng.choice(keys, len(keys)))) for _ in range(500)]
        sv = np.array(list(subj.values()))
        res[f"inj{inj}_{m}"] = dict(n=len(keys), pooled=pooled(keys), ci=np.percentile(boot, [2.5, 97.5]).tolist(),
                                    subject_median=float(np.median(sv)), subjects=subj,
                                    centre_ms=float(np.median([per[s][2] for s in keys])))
        r = res[f"inj{inj}_{m}"]
        print(f"inject {inj:3d} ppm {m:4s} n={r['n']} pooled {r['pooled']:+6.1f} [{r['ci'][0]:+6.1f}, {r['ci'][1]:+6.1f}]"
              f" subject median {r['subject_median']:+6.1f}  centre {r['centre_ms']:+.0f} ms")
json.dump(res, open(f"{E.OUT}/results/refcheck_weissbart2019.json", "w"), indent=1, default=float)
