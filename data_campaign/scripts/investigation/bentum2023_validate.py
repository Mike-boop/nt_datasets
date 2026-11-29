"""
bentum2023: validate each condition on a subject subset, without and with per-recording drift correction.

Records come straight from the adaptor (no standardised copy). EEG re-referenced to the right mastoid (A2): the cap
covers only the upper head, so an average reference would cancel much of a brainstem response.
Usage: bentum_validate.py <download_dir> <out_dir> <n_subjects> <conditions,...> <modes,...>
"""
import json
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.datasets.bentum2023.adaptor import ADAPTOR
from cnsp_datasets.validate import group_by_subject, report, validate

root, out, n_sub = sys.argv[1], sys.argv[2], int(sys.argv[3])
conditions, modes = sys.argv[4].split(","), sys.argv[5].split(",")

for mode in modes:
    adaptor = ADAPTOR(root, drift_correction=None if mode == "none" else mode)
    records = list(adaptor.parse())
    for cond in conditions:
        recs = [r for r in records if r.condition == cond]
        subjects = group_by_subject(recs, n_sub, seed=0)
        print(f"=== {cond} drift={mode}: {sum(map(len, subjects.values()))} trials, subjects {list(subjects)}",
              flush=True)
        res = validate(subjects, picks="eeg", reference=["A2"], n_jobs=4)
        res["config"]["dataset"] = f"bentum2023 {cond} (drift: {mode})"
        report.save(res, f"{out}/validation_{cond}_{mode}.json", None)
        report.plot(res, f"{out}/validation_{cond}_{mode}.png")
        print(f"=== {cond} drift={mode} summary: {json.dumps(res['summary'])}", flush=True)
