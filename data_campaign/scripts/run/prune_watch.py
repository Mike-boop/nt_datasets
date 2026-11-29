"""
Prune raw downloads once everything that uses them has settled. Groups the spec entries by download dir, so a download
shared by several datasets (the four Broderick datasets) is pruned only after ALL of them validated (every montage).
Datasets not in the given specs but recorded in `<review>/<d>/run2/DOWNLOAD_DIR` (written by stdq.sh) with the same
dir count too: pass every spec file of the run.

A group is pruned when each member validation has validation.json and nothing failed; if anything failed (fetch,
standardisation, validation) the raw data is kept for investigation and the group is reported once. Pruned or small
(< --min-gb) groups get a PRUNED marker in each member's run folder. Downloads outside the review root (a user's copy)
are never touched.

usage: prune_watch.py <spec> [<spec> ...] [--min-gb 2] [--poll 600] [--once] [--dry-run]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prune as prune_mod  # noqa: E402
import runlib  # noqa: E402
import sizes  # noqa: E402


def marker_members(review, download: Path, known) -> list:
    """Datasets (not in `known`) whose DOWNLOAD_DIR marker names this download dir."""
    out = []
    for f in sorted(Path(review).glob(f"*/{runlib.RUN}/DOWNLOAD_DIR")):
        d = f.parent.parent.name
        try:
            same = Path(f.read_text().strip()) == download
        except OSError:
            continue
        if same and d not in known:
            out.append(d)
    return out


def group_state(review, download, entries) -> str:
    """'settled' (all validated), 'failed' (settled but something failed), or 'waiting'."""
    jobs = [j for e in entries for j in e.jobs(review)]
    states = [runlib.job_state(j) for j in jobs]
    for d in marker_members(review, download, {e.dataset for e in entries}):
        run = runlib.run_dir(review, d)
        v = run / "validation" / "validation.json"
        states.append("done" if v.exists() else
                      "blocked" if runlib.dataset_state(run).startswith("failed") else "waiting")
    if any(s in ("waiting", "ready", "claimed") for s in states):
        return "waiting"
    return "settled" if all(s == "done" for s in states) else "failed"


def sweep(groups, review, args, reported, out=print) -> int:
    """One pass: prune the settled groups. Returns the number of groups still waiting."""
    waiting = 0
    for download, entries in groups.items():
        members = [e.dataset for e in entries]
        runs = [runlib.run_dir(review, d) for d in members]
        if all((r / "PRUNED").exists() for r in runs):
            continue
        state = group_state(review, download, entries)
        if state == "waiting":
            waiting += 1
            continue
        if state == "failed":
            if download not in reported:
                out(f"=== {download}: not pruned, a dataset sharing it failed ({', '.join(members)}) {time.ctime()}")
                reported.add(download)
            continue
        if not download.exists():
            out(f"=== {download}: missing, nothing to prune")
            continue
        gb = prune_mod.size(download) / 1e9
        if gb < args.min_gb:
            out(f"=== {members}: raw {gb:.1f} GB: not pruned")
        elif args.dry_run:
            prune_mod.prune(download, _rule(members), go=False, review=review, out=out)
            continue
        else:
            out(f"=== pruning {download} (datasets {', '.join(members)}) {time.ctime()}")
            try:
                prune_mod.prune(download, _rule(members), go=True, review=review, out=out)
            except (SystemExit, FileNotFoundError) as e:
                out(f"=== {download}: prune refused: {e}")
                continue
        if not args.dry_run:
            for d, r in zip(members, runs):
                (r / "PRUNED").touch()
                sizes.record(review, d)
    return waiting


def _rule(members):
    """The first member with an entry in PRUNE_RULES, else the generic rule."""
    return next((prune_mod.PRUNE_RULES[d] for d in members if d in prune_mod.PRUNE_RULES), None)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("specs", nargs="+")
    p.add_argument("--min-gb", type=float, default=2)
    p.add_argument("--poll", type=float, default=600)
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    review = Path(runlib.settings()["CNSP_REVIEW"])
    groups = runlib.groups_by_download(runlib.read_specs(a.specs, review))
    reported: set = set()
    while True:
        waiting = sweep(groups, review, a, reported)
        if a.once or a.dry_run or not waiting:
            break
        time.sleep(a.poll)
    print(f"=== prune watch done {time.ctime()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
