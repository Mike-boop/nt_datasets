"""Validate the standardised fuglsang2020 data: one ns_type, one condition, the attended or the ignored stream.

Usage: fuglsang2020_validate_fug.py <standardised_dir> <out_dir> <ns_type> <all|single-talker|two-talker> <attended|ignored>
                       <tiers> [n_jobs]
Average reference over the picked `eeg` channels (bads excluded). Stimulus: the target `envelope` (stored first) or,
for `ignored`, the masker `envelope` (per listener and trial, delay built in; two-talker trials only).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json
import os

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate import group_by_subject, report, validate  # noqa: E402

std, out, ns_type, cond, stream, tiers = sys.argv[1:7]
n_jobs = int(sys.argv[7]) if len(sys.argv) > 7 else 2
records = [r for r in open_source(std, assume_first_attended=True).iter_trials()
           if r.ns_type == ns_type and cond in ("all", r.condition)]
if stream == "ignored":
    records = [r for r in records if r.condition == "two-talker"]
    for r in records:
        r.stimulus = [s for s in r.stimulus if "-masker-" in s.name and s.feature_name == "envelope"]
        r.stimulus[0].is_attended = True
print(len(records), "trials", flush=True)
os.makedirs(out, exist_ok=True)
res = validate(group_by_subject(records, None, 0), "eeg", "average", n_jobs, 0, tiers.split(","))
res["config"].update(dataset="fuglsang2020", ns_type=ns_type, condition=cond, stream=stream)
report.save(res, f"{out}/validation.json", out)
print(json.dumps(res["summary"], indent=1))
