"""
Build isc_offsets.csv: per-subject inter-subject offsets (ms, > 0 = later than the group; documented, not applied)
from the leave-one-out CorrCA cross-correlation of investigation/report.md (1-8 Hz, Fp1/Fp2 excluded). A subject
whose shared response is not above the mismatched-trial null (z < 3; S002) gets no offset. Commands:

    python -I data_campaign/scripts/investigation/lin2024_isc.py <download dir> <cache>
    python -I data_campaign/scripts/investigation/isc_alignment.py <cache> lin_1-8.json --exclude Fp1,Fp2
    python -m cnsp_datasets.datasets.lin2024.alignment.isc_offsets lin_1-8.json
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

CSV = os.path.join(os.path.dirname(__file__), "isc_offsets.csv")
MIN_Z = 3.0


def main(results: str) -> None:
    with open(results) as f:
        subjects = json.load(f)["subjects"]
    rows = []
    for sub, v in sorted(subjects.items()):
        shared = v["z_mismatch"] >= MIN_Z
        lo, hi = v["ci_rel_ms"]
        rows.append(dict(participant=sub, shared_response=shared, z_mismatch=round(v["z_mismatch"], 1),
                         offset_ms=round(v["offset_rel_ms"], 1) if shared else None,
                         ci_low_ms=round(lo, 1) if shared else None, ci_high_ms=round(hi, 1) if shared else None))
    pd.DataFrame(rows).to_csv(CSV, index=False)


if __name__ == "__main__":
    main(sys.argv[1])
