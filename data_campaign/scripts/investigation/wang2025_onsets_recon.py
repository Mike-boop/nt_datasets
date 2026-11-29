"""Rebuild wang2025 alignment/onsets.csv from the .vmrk markers (headers.txt) and the explorer's timeline rules
(notes.md section 6); report the per-row difference. Writes investigation/onsets_recon.csv."""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402

R = paths.R / "wang2025"
CSV = paths.REPO / "cnsp_datasets/datasets/wang2025/alignment/onsets.csv"
marks = {}
for line in (R / "headers.txt").read_text().splitlines():
    m = re.match(r"(sub-\d+) 500\.0", line)
    if m:
        marks[m.group(1)] = {k: float(v) for k, v in re.findall(r"Stimulus/(S \d+)'\), np\.float64\(([\d.]+)\)", line)}
marks["sub-26"] = {"S 11": 24.83}
rows = list(csv.DictReader(open(CSV)))
group = {r["sub"]: r["group"] for r in rows}
out, worst = [], 0
for r in rows:
    s, p = r["sub"], int(r["pos"])
    if r["group"] not in "AB" and p > 1:
        continue
    mk = marks[s]
    first = mk.get("S 11", mk.get("S 31"))
    short = s in ("sub-16", "sub-18")
    if p == 1:
        on, src = first, "S11" if "S 11" in mk else "S31"
    elif p in (2, 3) and f"S 3{p}" in mk:
        on, src = mk[f"S 3{p}"], f"S3{p}"
    elif p in (2, 3):
        on, src = first + ((615.06, 1230.12) if short else (735.07, 1470.14))[p - 2], "timeline"
    else:
        on = first + {("A", False): 2192.2, ("B", False): 2196.2, ("A", True): 1832.2, ("B", True): 1836.2}[(group[s], short)]
        src = "timeline"
    d = 1e3 * (on - float(r["onset_s"]))
    worst = max(worst, abs(d))
    out.append(dict(sub=s, pos=p, group=group[s], onsets_csv=r["onset_s"], recon=round(on, 3), diff_ms=round(d, 1),
                    src_csv=r["source"], src_recon=src))
with open(R / "investigation/onsets_recon.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(f"{len(out)} rows, max |diff| {worst:.1f} ms; rows with |diff| > 1 ms:")
for o in out:
    if abs(o["diff_ms"]) > 1 or o["src_csv"] != o["src_recon"]:
        print(o)
