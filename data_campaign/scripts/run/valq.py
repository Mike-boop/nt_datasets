"""
Validation dispatcher. Reads one or more spec files (README.md) and starts one validation per dataset and montage as
soon as that dataset is ready, whatever the spec order: STANDARDISED.ok present, a free slot (fewer than --max-val
validator processes) and enough MemAvailable. A dataset whose fetch or standardisation failed (FAILED_fetch.txt /
FAILED_standardise.txt) is dropped, so it never blocks the others. A validator that exits non-zero leaves
FAILED_validate.txt (log tail) in its output folder; `validation.json` means done. Each validation is claimed
(`<out>/CLAIMED`, pid of the validator), so two dispatchers never run the same one.

usage: valq.py <spec> [<spec> ...] [--max-val 4] [--min-gb 12] [--settle 120] [--poll 60] [--retry-failed] [--dry-run]
Stop launching: touch $CNSP_REVIEW/STOP_QUEUES (running validators finish). Resume: rerun the same command.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402

PATTERN = "nt_datasets.validate"  # in every validator's command line (validate_one.sh)


def log(msg):
    print(f"=== {msg} {time.strftime('%F %T')}", flush=True)


def next_ready(pending, retry_failed=False):
    """(job to start or None, jobs still pending, [(job, state) dropped]): first ready job in spec order."""
    keep, dropped, pick = [], [], None
    for job in pending:
        state = runlib.job_state(job, retry_failed)
        if state in ("done", "failed", "blocked", "claimed"):
            dropped.append((job, state))
        elif state == "ready" and pick is None:
            pick = job
        else:
            keep.append(job)
    return pick, keep, dropped


def launch(job, here=runlib.HERE):
    """Start validate_one.sh in the background and claim the validation for it; None if someone else claimed it."""
    if not runlib.claim(job.out / "CLAIMED", note="valq"):
        return None
    job.out.mkdir(parents=True, exist_ok=True)
    (job.out / "FAILED_validate.txt").unlink(missing_ok=True)
    with open(job.out / "run2.log", "w") as fh:
        proc = subprocess.Popen([str(here / "validate_one.sh"), job.dataset, str(job.std), str(job.out), *job.args],
                                stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    runlib.retarget(job.out / "CLAIMED", proc.pid)
    return proc


def finish(job, proc):
    """Called when a validator exited: marker on failure, claim released."""
    rc = proc.returncode
    if rc != 0 or not (job.out / "validation.json").exists():
        tail = (job.out / "run2.log").read_text(errors="replace").splitlines()[-40:]
        (job.out / "FAILED_validate.txt").write_text("\n".join(tail) + "\n")
        log(f"{job.dataset} {job.ns or ''} validation FAILED (exit {rc})")
    else:
        log(f"{job.dataset} {job.ns or ''} validated")
    runlib.release(job.out / "CLAIMED")


def dispatch(pending, running, args, sleep=time.sleep, now=time.time, launcher=launch, load=None):
    """The dispatcher loop; `launcher`, `sleep` and `load` (-> (validators, GB available)) are injectable for tests."""
    load = load or (lambda: (runlib.count_processes(PATTERN, exclude=("valq",)), runlib.mem_available_gb()))
    review = Path(runlib.settings()["CNSP_REVIEW"])
    last_start = -1e9
    while pending or running:
        for job, proc in list(running):
            if proc.poll() is not None:
                running.remove((job, proc))
                finish(job, proc)
        if (review / "STOP_QUEUES").exists() and pending:
            log("STOP_QUEUES present: not starting more")
            pending = []
        job, pending, dropped = next_ready(pending, args.retry_failed)
        for j, state in dropped:
            log(f"{j.dataset} {j.ns or ''} {state}: not started")
        if job:
            n, gb = load()
            if n < args.max_val and gb >= args.min_gb and now() - last_start >= args.settle:
                proc = launcher(job)
                if proc is None:
                    log(f"{job.dataset} {job.ns or ''} claimed elsewhere: skipped")
                else:
                    log(f"{job.dataset} {job.ns or ''} validate start (validators {n}, MemAvailable {gb} GB)")
                    running.append((job, proc))
                    last_start = now()
            else:
                pending.insert(0, job)  # still the first ready job: the slot or memory is not free yet
        if pending or running:
            sleep(args.poll)
    return pending


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("specs", nargs="+")
    p.add_argument("--max-val", type=int, default=4)
    p.add_argument("--min-gb", type=int, default=12)
    p.add_argument("--settle", type=float, default=120, help="seconds between starts (let a validator load its data)")
    p.add_argument("--poll", type=float, default=60)
    p.add_argument("--retry-failed", action="store_true", help="rerun validations that left FAILED_validate.txt")
    p.add_argument("--dry-run", action="store_true", help="print what would start; start nothing")
    a = p.parse_args(argv)
    review = runlib.settings()["CNSP_REVIEW"]
    jobs = [j for e in runlib.read_specs(a.specs, review) for j in e.jobs(review)]
    seen = set()
    pending = [j for j in jobs if not (j.out in seen or seen.add(j.out))]  # a dataset listed twice: once
    log(f"dispatcher start: {len(pending)} validations")
    if a.dry_run:
        for j in pending:
            print(f"{j.dataset:28s} {j.ns or '-':16s} {runlib.job_state(j, a.retry_failed):8s} {j.out}")
        return 0
    dispatch(pending, [], a)
    log("dispatcher done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
