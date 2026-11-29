"""
Size gate for the queues without a full-tree `du` (one pass over tmp took ~2 h on this NFS and slowed everything).

Each dataset's run folder is measured once, when a stage ends (`record`: after the fetch, the standardisation, the
prune), into `<review>/<dataset>/run2/size_gb.txt`. The gate sums those small files and adds a manual baseline (what
tmp holds outside run folders: `set-baseline`). A manual override (env CNSP_TMP_USED_GB or `<review>/GATE_OVERRIDE_GB`)
replaces the sum. `scan` re-measures every run folder one at a time at idle I/O priority with a pause in between.

usage: sizes.py record <dataset> | total | gate --limit GB | set-baseline GB | scan [--pause S] [dataset ...]
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402


def size_file(run: Path) -> Path:
    return run / "size_gb.txt"


def measure_gb(path: Path) -> float:
    """du of one folder (not the whole tree), niced."""
    cmd = ["nice", "-n", "19"] + (["ionice", "-c3"] if shutil.which("ionice") else []) + ["du", "-s", "-B1M", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.split()
    return int(out[0]) / 1024 if out else 0.0


def record(review, dataset) -> float:
    run = runlib.run_dir(review, dataset)
    gb = measure_gb(run) if run.exists() else 0.0
    size_file(run).write_text(f"{gb:.2f} {int(time.time())}\n")
    return gb


def _read_gb(path: Path) -> float | None:
    try:
        return float(path.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def used_gb(review) -> tuple:
    """(GB, source): the override if set, else baseline + the recorded run-folder sizes."""
    review = Path(review)
    override = os.environ.get("CNSP_TMP_USED_GB") or None
    if override is None:
        v = _read_gb(review / "GATE_OVERRIDE_GB")
        override = None if v is None else str(v)
    if override is not None:
        return float(override), "override"
    base = _read_gb(review / "GATE_BASELINE_GB") or 0.0
    runs = [_read_gb(f) or 0.0 for f in review.glob(f"*/{runlib.RUN}/size_gb.txt")]
    return base + sum(runs), f"baseline {base:.0f} + {len(runs)} recorded folders"


def scan(review, datasets=None, pause=30.0) -> None:
    for run in sorted(Path(review).glob(f"*/{runlib.RUN}")):
        d = run.parent.name
        if datasets and d not in datasets:
            continue
        print(f"{d}: {record(review, d):.1f} GB", flush=True)
        time.sleep(pause)


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("total")
    g = sub.add_parser("gate")
    g.add_argument("--limit", type=float, required=True)
    sub.add_parser("set-baseline").add_argument("gb", type=float)
    sub.add_parser("record").add_argument("dataset")
    s = sub.add_parser("scan")
    s.add_argument("--pause", type=float, default=30.0)
    s.add_argument("datasets", nargs="*")
    a = p.parse_args(argv)
    review = Path(runlib.settings()["CNSP_REVIEW"])
    if a.cmd == "record":
        print(f"{a.dataset}: {record(review, a.dataset):.1f} GB")
    elif a.cmd == "total":
        gb, src = used_gb(review)
        print(f"{gb:.0f} GB ({src})")
    elif a.cmd == "gate":
        gb, src = used_gb(review)
        print(f"tmp {gb:.0f} GB ({src}), limit {a.limit:.0f}")
        return 0 if gb <= a.limit else 1
    elif a.cmd == "set-baseline":
        (review / "GATE_BASELINE_GB").write_text(f"{a.gb}\n")
    elif a.cmd == "scan":
        scan(review, a.datasets, a.pause)
    return 0


if __name__ == "__main__":
    sys.exit(main())
