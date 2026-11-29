"""holtze2021 v2: repo validator (checks.validate_subject) per montage, stream and subset; cache per subject.

Usage: validate.py <standardised> <out> <ns_type> [subset,...] [tiers]
ns_type: eeg (scalp, average reference over the 47 eeg channels) or around-ear-eeg (cEEGrid, average reference over
the 18 channels minus the union of the subject's bads over its trials). Subsets: att_all, ign_all (all trials), att_<cond> for cond in omni-noname, omni, beam,
freefield (attended stream, that condition's trials only; the low tier needs >= 2 trials).
Feature: the dry-narrative `audio` (Hilbert envelope at 64 Hz for low; hwr audio at 500 Hz for mlr/brainstem).
"""
import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate import checks, group_by_subject  # noqa: E402

std, out, ns = sys.argv[1:4]
SUBSETS = ["att_all", "ign_all", "att_omni-noname", "att_omni", "att_beam", "att_freefield"]
only = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else SUBSETS
tiers_req = sys.argv[5].split(",") if len(sys.argv) > 5 else list(checks.ALL_TIERS)


def cond_of(rec):
    return rec.condition.split("-", 2)[2]


def subset(recs, name):
    stream, cond = name.split("_", 1)
    res = []
    for r in recs:
        if cond != "all" and cond_of(r) != cond:
            continue
        r = copy.copy(r)
        r.stimulus = [copy.copy(s) for s in r.stimulus if s.is_attended == (stream == "att") and s.feature_name == "audio"]
        assert len(r.stimulus) == 1, r.stimulus
        res.append(r)
    return res


def union_bads(recs):
    """Mark each subject's bads of any trial as bad in all its trials (the models need one channel set)."""
    bads = set().union(*(r.neural_data_fn().info["bads"] for r in recs))
    for r in recs:
        def fn(f=r.neural_data_fn):
            raw = f()
            raw.info["bads"] = sorted(set(raw.info["bads"]) | bads)
            return raw
        r.neural_data_fn = fn
    return sorted(bads)


recs = [r for r in open_source(std, assume_first_attended=True).iter_trials() if r.ns_type == ns]
subjects = group_by_subject(recs)
bads_used = {sub: union_bads(rs) for sub, rs in subjects.items()}
os.makedirs(out, exist_ok=True)
for name in only:
    cdir = f"{out}/cache/{name}"
    os.makedirs(cdir, exist_ok=True)
    cache = {}
    for sub, rs_all in subjects.items():
        cf = f"{cdir}/S{sub:03d}.json"
        if os.path.exists(cf):
            continue
        rs = subset(rs_all, name)
        if len(rs) < 2:
            continue
        print(f"=== {ns} {name} sub {sub}: {len(rs)} trials", flush=True)
        res = checks.validate_subject(rs, "eeg", "average", cache, sub, tiers_req)
        d = json.loads(rs[0].neural_data_fn().info["description"])
        res.update(n_trials=len(rs), conditions=[cond_of(r) for r in rs], half="jaeger" if sub >= 100 else "holtze", bads_used=bads_used[sub],
                   original_id=d.get("original_id"), incl=d.get("incl"))
        json.dump(res, open(cf + ".tmp", "w"))
        os.replace(cf + ".tmp", cf)
print("=== done", flush=True)
