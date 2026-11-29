"""Cocktail party: validation on the ignored story (selected by name), and attended - ignored encoding per subject."""
import json
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.standardise.legacy_flat import FlatSourceV1  # noqa: E402
from cnsp_datasets.validate import group_by_subject, report, validate  # noqa: E402

std, out = sys.argv[1], sys.argv[2]
records = list(FlatSourceV1(std, assume_first_attended=True).iter_trials())
for r in records:
    attended = next(s.name for s in r.stimulus if s.is_attended)
    r.stimulus = [s for s in r.stimulus if s.feature_name == "envelope" and s.name != attended][:1]
res = validate(group_by_subject(records), picks="eeg", reference="average", n_jobs=4, tiers=["low"])
report.save(res, f"{out}/validation_unattended.json")
att = {s["subject"]: s["low"]["r"] for s in json.load(open(f"{out}/validation.json"))["subjects"] if "low" in s}
un = {s["subject"]: s["low"]["r"] for s in res["subjects"] if "low" in s}
diff = {k: round(att[k] - un[k], 4) for k in sorted(att) if k in un}
print(f"=== attended - ignored encoding r per subject: {diff}", flush=True)
print(f"=== attended > ignored in {sum(v > 0 for v in diff.values())} of {len(diff)} subjects", flush=True)
