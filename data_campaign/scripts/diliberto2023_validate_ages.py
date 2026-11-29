"""Low-tier validation per age group (condition) of standardised diliberto2023, average reference.

usage: diliberto2023_validate_ages.py <standardised dir> <out dir> [n_jobs]
Writes <out dir>/validation_<age>/validation.json (+ figure); finished groups are skipped.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnsp_datasets.standardise.flat_sink import FlatSourceV1  # noqa: E402
from cnsp_datasets.validate import group_by_subject, report, validate  # noqa: E402

AGES = ("4mo", "7mo", "11mo", "adults")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="standardised diliberto2023 directory")
    parser.add_argument("out", help="output directory")
    parser.add_argument("n_jobs", nargs="?", type=int, default=4)
    args = parser.parse_args()

    todo = [a for a in AGES if not (Path(args.out) / f"validation_{a}" / "validation.json").exists()]
    by_age = {a: [] for a in todo}
    for r in FlatSourceV1(args.src).iter_trials():
        if r.condition in by_age:
            by_age[r.condition].append(r)
    for age, records in by_age.items():
        path = f"{args.out}/validation_{age}"
        print(age, len(records), "trials", flush=True)
        res = validate(group_by_subject(records, None, 0), "eeg", "average", args.n_jobs, 0, ["low"])
        res["config"].update(dataset="diliberto2023", condition=age)
        report.save(res, f"{path}/validation.json", path)
        print(age, json.dumps(res["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
