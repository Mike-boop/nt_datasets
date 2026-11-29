"""pkueeg2025: repo validator (checks.validate_subject), one subject x one subset per process, cached.

Adapted from momenian2024_validate.py. Never a whole subject at once: every subset lies within one session (day).
Picks: the 57 scalp channels common to both systems (NeuroScan days 1-2 and Neuracle day 3; CPz, P1, P2, I1, I2
and AF7, AF8 dropped), minus the session's bad channels (info['bads'], authors' list); average reference over these.
Subsets (records filtered in memory; data unchanged):
  ses1, ses2, ses3          one day (system), all tiers
  ses2_female, ses2_male    day 2 split by voice (the only day with both voices), all tiers
Usage: pkueeg2025_validate.py <standardised> <out> <subject> <comma-separated subsets>
"""
import json
import os
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import paths  # noqa: E402  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.standardise.legacy_flat import FlatSourceV1  # noqa: E402
from cnsp_datasets.validate import checks, group_by_subject  # noqa: E402

COMMON = ["Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "FT7", "FC5",
          "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
          "TP7", "CP5", "CP3", "CP1", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "Pz", "P4", "P6", "P8", "PO7",
          "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "O1", "Oz", "O2"]
assert len(COMMON) == 57


def subset_records(recs, name):
    ses = int(name[3])
    rs = [r for r in recs if r.session == ses]
    if "_" in name:
        rs = [r for r in rs if r.condition == name.split("_")[1]]
    return rs


def picks_for(rs):
    bads = set()
    for r in rs:
        bads |= set(r.neural_data_fn().info["bads"])
    return [c for c in COMMON if c not in bads], sorted(bads)


if __name__ == "__main__":
    std, out, sub, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
    subjects = group_by_subject(FlatSourceV1(std, assume_first_attended=True).iter_trials())
    recs = subjects[sub]
    for name in names:
        cdir = f"{out}/cache/{name}"
        os.makedirs(cdir, exist_ok=True)
        cf = f"{cdir}/S{sub:03d}.json"
        if os.path.exists(cf):
            continue
        rs = subset_records(recs, name)
        if len(rs) < 2:
            continue
        picks, bads = picks_for(rs)
        print(f"=== {name} sub {sub}: {len(rs)} trials, {len(picks)} channels (bads {bads})", flush=True)
        res = checks.validate_subject(rs, picks, "average", {}, sub * 10 + int(name[3]), checks.ALL_TIERS)
        res.update(n_trials=len(rs), picks=picks, bads=bads, session=int(name[3]),
                   conditions=sorted({r.condition for r in rs}),
                   trial_conditions=[r.condition for r in rs])
        json.dump(res, open(cf + ".tmp", "w"))
        os.replace(cf + ".tmp", cf)
    print("=== done", flush=True)
