"""
Build onsets.csv: one row per participant and section position (1-4) with the group, condition, onset (s, 0-based
from the recording start) and onset source, read by the adaptor (notes.md sections 3, 6 and 7). Run on a download
(only the .vmrk marker files are read):

    python -m cnsp_datasets.datasets.wang2025.alignment.onsets <download dir> [--decoding classify.json] [--out CSV]

Rules (notes.md section 6):
- p1 = first marker (S 11 or S 31);
- p2 / p3 = S 32 / S 33 where present, else first marker + 735.07 / 1470.14 s (615.06 / 1230.12 s for the
  short-pause sessions sub-16 and sub-18);
- p4 = first marker + 2192.2 s (group A) or 2196.2 s (group B; also used for sub-15, group unknown), 1832.2 /
  1836.2 s for sub-18 / sub-16; S 34 (~0.95 s late) is ignored.
- Conditions: p1-p2 `mixed`, p3-p4 `single_m`, `single_f` (group A) or `single_f`, `single_m` (B); sub-15 is
  truncated upstream within p1, so p2-p4 are `n/a` and its group is `-`.

The group of each participant (GROUPS) is a judgement from the explorer's EEG analysis (which talker each single
section tracks, and the p4 timing; notes.md section 3), not derivable from the shipped files. The r_f / r_m columns
(backward-model r of the female / male envelope per section at the best shift) are informational only, the adaptor
does not read them: they are copied from that analysis's per-section decoding table (`--decoding`, the explorer's
classify.json: {sub: {"rows": [{"pos", "f", "m", ...} or null, ...]}}); without it they are left empty.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import pandas as pd

from cnsp_datasets.datasets.wang2025.adaptor import ONSETS, SHORT_PAUSE, TRUNCATED

GROUPS = {  # notes.md section 3 (EEG envelope tracking); A: p3 single_m, p4 single_f; B: p3 single_f, p4 single_m
    "A": (1, 2, 4, 5, 6, 10, 11, 12, 13, 14, 17, 18, 21, 23, 24, 25, 26),
    "B": (3, 7, 8, 9, 16, 19, 20, 22),
}
FS = 500
OFFSETS = (735.07, 1470.14)  # p2, p3 after the first marker: S 31-S 33 timeline (notes.md section 7)
OFFSETS_SHORT = (615.06, 1230.12)  # short-pause sessions (authors' derivative epochs)
P4 = {"A": 2192.2, "B": 2196.2}  # EEG-estimated sound onset of section 4 by group (S 34 is late)
P4_SHORT = {"A": 1832.2, "B": 1836.2}
ORDER = {"A": ("single_m", "single_f"), "B": ("single_f", "single_m")}


def markers(vmrk: str) -> dict[str, float]:
    """{code: time in s} of the S 11 / S 31-S 33 markers (first of each), 0-based (vmrk positions are 1-based)."""
    out: dict[str, float] = {}
    with open(vmrk, encoding="utf-8") as f:
        for code, pos in re.findall(r"Stimulus,S (11|31|32|33),(\d+),", f.read()):
            out.setdefault(f"S{code}", (int(pos) - 1) / FS)
    return out


def group_of(subject: int) -> str:
    return next((g for g, subs in GROUPS.items() if subject in subs), "-")


def subject_rows(subject: int, mk: dict[str, float], decoding: dict | None = None) -> list[dict]:
    first_code = "S11" if "S11" in mk else "S31"
    t0, group = mk[first_code], group_of(subject)
    short = subject in SHORT_PAUSE
    p4 = (P4_SHORT if short else P4)["A" if group == "A" else "B"]
    onsets = [(t0, first_code)]
    for code, offset in zip(("S32", "S33"), OFFSETS_SHORT if short else OFFSETS):
        onsets.append((mk[code], code) if code in mk else (t0 + offset, "timeline"))
    onsets.append((t0 + p4, "timeline"))
    if subject in TRUNCATED:
        conditions = ("mixed", "n/a", "n/a", "n/a")
    else:
        conditions = ("mixed", "mixed") + ORDER[group]
    sub = f"sub-{subject:02d}"
    decoded = (decoding or {}).get(sub, {}).get("rows", [None] * 4)
    rows = []
    for pos, ((onset, source), condition, dec) in enumerate(zip(onsets, conditions, decoded), 1):
        has_r = dec is not None and condition != "n/a"
        rows.append(dict(sub=sub, pos=pos, group=group, condition=condition, onset_s=round(onset, 3), source=source,
                         r_f=round(dec["f"], 3) if has_r else None, r_m=round(dec["m"], 3) if has_r else None))
    return rows


def build(download_dir: str, decoding: dict | None = None) -> pd.DataFrame:
    rows = []
    for subject in sorted(s for subs in GROUPS.values() for s in subs) + sorted(TRUNCATED):
        sub = f"sub-{subject:02d}"
        rows += subject_rows(subject, markers(os.path.join(download_dir, sub, "eeg",
                                                           f"{sub}_task-multitalker_eeg.vmrk")), decoding)
    return pd.DataFrame(rows).sort_values(["sub", "pos"], kind="stable")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("download_dir")
    ap.add_argument("--decoding", help="per-section decoding table (classify.json) for the r_f / r_m columns")
    ap.add_argument("--out", default=ONSETS)
    args = ap.parse_args()
    decoding = json.load(open(args.decoding, encoding="utf-8")) if args.decoding else None
    build(args.download_dir, decoding).to_csv(args.out, index=False, lineterminator="\r\n")  # as shipped (csv module)


if __name__ == "__main__":
    main()
