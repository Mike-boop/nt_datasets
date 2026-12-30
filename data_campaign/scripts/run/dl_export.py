"""
Numpy export queue (DL pilot, 2026-11-30): per dataset, get a standardised copy (reuse one, or fetch + standardise
with stdq.sh in its own run folder), export it with nt_datasets.export.npy, move the export to woody (rsync,
verified by file count, sizes and sha256 there) and delete the local export copy. One resumable driver; state in
marker files under <out>/<dataset>/ and a status table.

usage: dl_export.py run <plan> [--out DIR] [--poll 30]     the driver (launch detached; resumable: rerun it)
       dl_export.py status [--out DIR]                    print the status table
       dl_export.py transfer <dataset> [--out DIR]        move one export to woody (used by the driver)
       dl_export.py cleanup <plan> [--watch 300]          delete raw downloads once standardised, standardised
                                                          copies once exported to woody (infos kept), tmp only

Plan lines (`#` comments): `dataset | source | spec | est_gb | n_jobs`
- source: a standardised dir to reuse, or `stdq`: standardise into <review>/<d>/<CNSP_RUN>/standardised with
  stdq.sh, `spec` being its spec line without the dataset (download dir | validator args | fetch | options).
- est_gb: tmp space the fetch + standardisation needs. A stdq job starts only while tmp (the storage hook's du
  cache) + est_gb stays under the tmp limit (env CNSP_TMP_LIMIT_GB, else tmp/TMP_LIMIT_GB, else 1000 GB).
- n_jobs: exporter worker processes (default 2).

Markers in <out>/<d>/: EXPORTED, TRANSFERRED (transfer.json), CLEANED, FAILED_<stage>.txt (export: retried once).
Stop: touch <out>/STOP (no new jobs; running ones finish). Settings: runlib (CNSP_REPO, CNSP_PY, CNSP_REVIEW),
DL_WOODY_HOST (csnhr.nhr.fau.de), DL_WOODY_ROOT (/home/woody/iwpm/iwpm104h/dl_export), DL_WOODY_BUDGET_GB (250).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402

HERE = Path(__file__).resolve().parent
S = runlib.settings()
REVIEW = Path(S["CNSP_REVIEW"])
TMP = Path(S["CNSP_TMP"])
RUN = os.environ.get("CNSP_RUN") or "dlexp"
WOODY_HOST = os.environ.get("DL_WOODY_HOST") or "csnhr.nhr.fau.de"
WOODY_ROOT = os.environ.get("DL_WOODY_ROOT") or "/home/woody/iwpm/iwpm104h/dl_export"
BUDGET_GB = float(os.environ.get("DL_WOODY_BUDGET_GB") or 250)
SSH = ["ssh", "-4", "-o", "BatchMode=yes", "-o", "ConnectTimeout=60"]
THREADS = {k: "2" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
STD_SLOTS = int(os.environ.get("DL_STD_SLOTS") or 2)  # parallel stdq.sh jobs (a download overlaps a local one)
MIN_MEM_GB = float(os.environ.get("DL_MIN_MEM_GB") or 25)  # MemAvailable needed to start a stdq job


def mem_available_gb() -> float:
    return runlib.mem_available_kib() / 1e6


def parse_plan(path) -> list:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = [x.strip() for x in line.split("|")]  # dataset | source | spec (4 fields) | est_gb | n_jobs
        if len(f) != 8:
            raise ValueError(f"plan line needs 8 '|'-separated fields: {line}")
        d, source, spec, est, n_jobs = f[0], f[1], "|".join(f[2:6]), f[6], f[7]
        rows.append({"dataset": d, "source": source, "spec": spec, "est_gb": float(est or 0),
                     "n_jobs": int(n_jobs or 2)})
    return rows


def std_dir(row) -> Path:
    return REVIEW / row["dataset"] / RUN / "standardised" if row["source"] == "stdq" else Path(row["source"])


def std_ready(row) -> bool:
    if row["source"] == "stdq":
        return runlib.dataset_state(REVIEW / row["dataset"] / RUN) == "standardised"
    return (Path(row["source"]) / "dataset_description.json").exists()


def std_failed(row) -> str | None:
    run = REVIEW / row["dataset"] / RUN
    for name in ("FAILED_fetch.txt", "FAILED_standardise.txt"):
        if (run / name).exists():
            return name
    return None


def tmp_gate(est_gb: float) -> tuple[bool, str]:
    """(ok, text): the storage hook's cached tmp size + est_gb against the tmp limit."""
    try:
        used = json.loads((TMP / ".storage_guard_du.json").read_text())["gb"]
    except (OSError, ValueError, KeyError):
        return False, "no tmp size cache"
    limit = os.environ.get("CNSP_TMP_LIMIT_GB")
    if not limit and (TMP / "TMP_LIMIT_GB").exists():
        limit = (TMP / "TMP_LIMIT_GB").read_text().split()[0]
    limit = float(limit or 1000)
    return used + est_gb <= limit, f"tmp {used} GB + {est_gb:g} GB vs limit {limit:g} GB"


def refresh_du() -> None:
    """Ask the storage hook to re-measure tmp in the background when its cache is over 30 min old."""
    cache = TMP / ".storage_guard_du.json"
    age = time.time() - cache.stat().st_mtime if cache.exists() else 1e9
    hook = Path(S["CNSP_REPO"]) / ".claude/hooks/storage_guard.py"
    if age > 1800 and hook.exists():
        subprocess.Popen([S["CNSP_PY"], "-I", str(hook), "--refresh"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)


def status_grade(dataset: str) -> dict:
    """Alignment grade and notes of the dataset's row in data_campaign/STATUS.md ("Done" table)."""
    path = Path(S["CNSP_REPO"]) / "data_campaign/STATUS.md"
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        names = [n.strip() for n in cells[0].split("/")]  # "yang2026_en / _ru"
        names = [names[0]] + [names[0].rsplit("_", 1)[0] + n if n.startswith("_") else n for n in names[1:]]
        if len(cells) == 7 and dataset in names:
            return {"alignment_grade": cells[4], "status_tier": cells[3], "status_notes": cells[6]}
    return {"alignment_grade": None}


def _tail(path: Path, n=40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:]) + "\n"
    except OSError:
        return ""


class Driver:
    def __init__(self, plan, out: Path, poll: float):
        self.plan, self.out, self.poll = plan, out, poll
        self.jobs = {}  # slot -> (dataset, Popen, log path)
        self.notes = {}

    def mark(self, d, name) -> Path:
        return self.out / d / name

    def launch(self, slot, d, cmd, log, env=None):
        log.parent.mkdir(parents=True, exist_ok=True)
        fh = open(log, "a")
        fh.write(f"=== {time.strftime('%F %T')} {' '.join(map(str, cmd))}\n")
        fh.flush()
        p = subprocess.Popen(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, **THREADS, "MNE_DONTWRITE_HOME": "true", **(env or {})})
        self.jobs[slot] = (d, p, log)

    def reap(self):
        for slot, (d, p, log) in list(self.jobs.items()):
            rc = p.poll()
            if rc is None:
                continue
            del self.jobs[slot]
            if slot == "export":
                if rc == 0:
                    self.mark(d, "EXPORTED").touch()
                else:
                    n = int(self.attempts(d)) + 1
                    self.mark(d, "attempts_export").write_text(str(n))
                    if n >= 2:
                        self.mark(d, "FAILED_export.txt").write_text(_tail(log))
            elif slot == "transfer" and rc != 0:
                self.mark(d, "FAILED_transfer.txt").write_text(_tail(log))
            elif slot.startswith("std") and rc != 0:
                # Queue errors (claims, disk accounting) can precede any per-run failure marker.
                marker = self.mark(d, "FAILED_stdq.txt")
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(_tail(log))

    def attempts(self, d) -> str:
        p = self.mark(d, "attempts_export")
        return p.read_text().strip() if p.exists() else "0"

    def stage(self, row) -> str:
        d = row["dataset"]
        m = lambda name: self.mark(d, name).exists()  # noqa: E731
        running = [s for s, (dd, _, _) in self.jobs.items() if dd == d]
        if running:
            return f"running:{running[0]}"
        for name in ("FAILED_stdq.txt", "FAILED_export.txt", "FAILED_transfer.txt"):
            if m(name):
                return name.split(".")[0]
        if m("CLEANED"):
            return "done"
        if m("TRANSFERRED"):
            return "transferred"
        if m("EXPORTED"):
            return "exported"
        if std_ready(row):
            return "std_ready"
        if row["source"] != "stdq":
            return "FAILED_missing_source"
        failed = std_failed(row)
        return f"FAILED_std:{failed}" if failed else "needs_std"

    def tick(self) -> bool:
        """One round: reap, launch what can run; False when every dataset is settled and nothing runs."""
        self.reap()
        stop = (self.out / "STOP").exists()
        stages = {r["dataset"]: self.stage(r) for r in self.plan}
        for slot in [f"std{i}" for i in range(STD_SLOTS)]:
            if stop or slot in self.jobs or mem_available_gb() < MIN_MEM_GB:
                continue
            for r in self.plan:
                if stages[r["dataset"]] != "needs_std":
                    continue
                ok, text = tmp_gate(r["est_gb"])
                self.notes[r["dataset"]] = text
                if ok:
                    spec = self.out / "specs" / f"{r['dataset']}.txt"
                    spec.parent.mkdir(parents=True, exist_ok=True)
                    spec.write_text(f"{r['dataset']}|{r['spec']}\n")
                    self.launch(slot, r["dataset"], ["bash", HERE / "stdq.sh", spec],
                                self.out / "logs" / f"stdq_{r['dataset']}.log",
                                env={"CNSP_RUN": RUN, "LIMIT_GB": "100000"})
                    stages[r["dataset"]] = "running:std"
                break  # in plan order: the first that needs it
        if not stop and "export" not in self.jobs and not self.notes.get("_quota"):
            for r in self.plan:
                d = r["dataset"]
                if stages[d] == "std_ready":
                    extra = json.dumps({**status_grade(d), "plan_source": r["source"]})
                    self.launch("export", d, [S["CNSP_PY"], "-I", "-u", "-c", RUNPY, S["CNSP_REPO"],
                                              "nt_datasets.export.npy", std_dir(r), self.out / d / "export",
                                              "--n-jobs", r["n_jobs"], "--extra", extra],
                                self.out / d / "export.log")
                    stages[d] = "running:export"
                    break
        if not stop and "transfer" not in self.jobs:
            for r in self.plan:
                if stages[r["dataset"]] == "exported":
                    self.launch("transfer", r["dataset"], [S["CNSP_PY"], "-I", "-u", __file__, "transfer",
                                                           r["dataset"], "--out", self.out],
                                self.out / r["dataset"] / "transfer.log")
                    stages[r["dataset"]] = "running:transfer"
                    break
        self.write_status(stages)
        if self.mark("", "QUOTA_STOP").exists():
            self.notes["_quota"] = "woody budget reached: see QUOTA_STOP"
        settled = all(s == "done" or s.startswith("FAILED") or (s == "needs_std" and stop) for s in stages.values())
        return bool(self.jobs) or not (settled or stop)

    def write_status(self, stages):
        lines = [f"# {time.strftime('%F %T')} driver pid {os.getpid()}"
                 + ("  STOP requested" if (self.out / "STOP").exists() else "")
                 + (f"  {self.notes['_quota']}" if self.notes.get("_quota") else "")]
        for r in self.plan:
            d = r["dataset"]
            tj = self.mark(d, "transfer.json")
            moved = json.loads(tj.read_text()) if tj.exists() else {}
            lines.append("\t".join([d, stages[d], self.notes.get(d, "") if stages[d] == "needs_std" else "",
                                    f"{moved.get('gb', '')}", str(std_dir(r))]))
        tmp = self.out / "status.tsv.part"
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, self.out / "status.tsv")

    def run(self):
        while self.tick():
            refresh_du()
            time.sleep(self.poll)
        self.write_status({r["dataset"]: self.stage(r) for r in self.plan})


RUNPY = ('import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); m = sys.argv.pop(1); '
         'runpy.run_module(m, run_name="__main__", alter_sys=True)')


# --- transfer -------------------------------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def woody_used_gb() -> float:
    out = subprocess.run(SSH + [WOODY_HOST, f"mkdir -p {WOODY_ROOT} && du -sk {WOODY_ROOT}"], capture_output=True,
                         text=True, check=True).stdout
    return int(out.split()[0]) / 1e6


def transfer(dataset: str, out: Path) -> None:
    """rsync <out>/<d>/export to woody, verify count, sizes and sha256 there, then delete the local export."""
    src = (out / dataset / "export").resolve()
    if not (src / "dataset.json").exists() or src.parent.parent != out.resolve():
        raise SystemExit(f"no export at {src}")
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    size = sum(p.stat().st_size for p in files)
    used = woody_used_gb()
    print(f"{dataset}: {len(files)} files, {size / 1e9:.2f} GB; woody {WOODY_ROOT} holds {used:.1f} GB", flush=True)
    if used + size / 1e9 > BUDGET_GB:
        (out / "QUOTA_STOP").write_text(f"{dataset}: {used:.1f} + {size / 1e9:.1f} GB > budget {BUDGET_GB} GB\n")
        raise SystemExit("woody budget exceeded: stopped")
    manifest = "".join(f"{_sha256(p)}  {p.relative_to(src)}\n" for p in files)
    (src / "MANIFEST.sha256").write_text(manifest)
    dest = f"{WOODY_ROOT}/{dataset}/"
    subprocess.run(SSH + [WOODY_HOST, f"mkdir -p {dest}"], check=True)
    subprocess.run(["rsync", "-a", "--partial", "-e", " ".join(SSH[:-2] + ["-o", "ConnectTimeout=60"]),
                    f"{src}/", f"{WOODY_HOST}:{dest}"], check=True)
    check = (f"cd {dest} && sha256sum -c --quiet MANIFEST.sha256 && find . -type f ! -name MANIFEST.sha256 | wc -l"
             " && find . -type f ! -name MANIFEST.sha256 -printf '%s\\n' | awk '{s+=$1} END {print s}'")
    res = subprocess.run(SSH + [WOODY_HOST, check], capture_output=True, text=True)
    lines = res.stdout.split()
    if res.returncode != 0 or len(lines) < 2 or int(lines[-2]) != len(files) or int(lines[-1]) != size:
        raise SystemExit(f"verification failed on woody: rc {res.returncode}, {res.stdout[-500:]} {res.stderr[-500:]}")
    info = {"dataset": dataset, "dest": f"{WOODY_HOST}:{dest}", "n_files": len(files), "bytes": size,
            "gb": round(size / 1e9, 3), "verified": "sha256 + count + bytes", "time": time.strftime("%F %T")}
    (out / dataset / "transfer.json").write_text(json.dumps(info, indent=1) + "\n")
    (out / dataset / "TRANSFERRED").touch()
    shutil.copy(src / "export_report.json", out / dataset / "export_report.json")
    shutil.copy(src / "dataset.json", out / dataset / "dataset.json")
    shutil.rmtree(src)  # our own export, verified on woody (user, 2026-11-30)
    (out / dataset / "CLEANED").touch()
    print(json.dumps(info), flush=True)


# --- cleanup (user, 2026-11-30: "delete files to control storage") ----------------------------------------------------

def _in_review(path: Path) -> bool:
    """True for a real directory inside the review root (never a user copy, never the root itself)."""
    p = Path(path)
    return p.is_dir() and not p.is_symlink() and REVIEW.resolve() in p.resolve().parents


def download_dir(row) -> Path:
    first = row["spec"].split("|")[0].strip()
    return Path(first.replace("{review}", str(REVIEW))) if first and first != "x" \
        else REVIEW / row["dataset"] / RUN / "download"


def save_infos(std: Path, dest: Path) -> int:
    """One measurement-info file per distinct sensor set / head position of a standardised copy (headers only), and
    files.tsv mapping each neural file to it: what the forward models need once the data are gone."""
    import hashlib as _h

    import mne
    import numpy as np
    from nt_datasets.reader import read_dataset
    dest.mkdir(parents=True, exist_ok=True)
    paths = sorted(set(read_dataset(std)["trial", "neural_path"].dropna()))
    rows, seen = [], set()
    for p in paths:
        info = mne.io.read_raw(p, preload=False, verbose="error").info
        locs = np.array([c["loc"] for c in info["chs"]]).round(6)
        dht = info["dev_head_t"]["trans"].round(6) if info["dev_head_t"] is not None else np.zeros(0)
        key = _h.sha1(("|".join(info["ch_names"])).encode() + locs.tobytes() + dht.tobytes()).hexdigest()[:12]
        if key not in seen:
            mne.io.write_info(dest / f"{key}-info.fif", info)
            seen.add(key)
        rows.append(f"{Path(p).relative_to(std)}\t{key}")
    (dest / "files.tsv").write_text("file\tinfo\n" + "\n".join(rows) + "\n")
    return len(seen)


def cleanup(plan, out: Path) -> None:
    """Delete what the export no longer needs, in tmp only: a dataset's raw download once standardised (stdq), its
    standardised copy once the export is verified on woody (after saving its infos). Markers RAW_DELETED,
    STD_DELETED; deletions logged to <out>/deletions.tsv."""
    log = out / "deletions.tsv"
    for row in plan:
        d, mark = row["dataset"], lambda name: out / row["dataset"] / name  # noqa: E731
        mark("").mkdir(parents=True, exist_ok=True)
        todo = []
        if row["source"] == "stdq" and std_ready(row) and not mark("RAW_DELETED").exists():
            todo.append(("RAW_DELETED", download_dir(row), "raw download"))
        if mark("CLEANED").exists() and not mark("STD_DELETED").exists():
            todo.append(("STD_DELETED", std_dir(row), "standardised copy"))
        for name, path, what in todo:
            if what.startswith("standardised") and _in_review(path):
                n = save_infos(path, out / d / "infos")
                print(f"{d}: saved {n} info files", flush=True)
            if _in_review(path):
                shutil.rmtree(path)
                with open(log, "a") as f:
                    f.write(f"{time.strftime('%F %T')}\t{path}\t{d} {what}\n")
                print(f"{time.strftime('%F %T')} {d}: deleted {what} {path}", flush=True)
            mark(name).touch()


def live_driver(lock: Path) -> int | None:
    """Read the driver's PID once and ignore missing, incomplete or stale markers."""
    try:
        pid = int(lock.read_text())
    except (FileNotFoundError, ValueError):
        return None
    return pid if 0 < pid < 2**31 and runlib.pid_start(pid) is not None else None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("plan")
    r.add_argument("--poll", type=float, default=30)
    t = sub.add_parser("transfer")
    t.add_argument("dataset")
    st = sub.add_parser("status")
    c = sub.add_parser("cleanup")
    c.add_argument("plan")
    c.add_argument("--watch", type=float, default=0, help="repeat every N s until the driver has stopped")
    for s in (r, t, st, c):
        s.add_argument("--out", type=Path, default=REVIEW / "dl_export")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "status":
        print((a.out / "status.tsv").read_text() if (a.out / "status.tsv").exists() else "no status yet")
        return 0
    if a.cmd == "transfer":
        transfer(a.dataset, a.out)
        return 0
    lock = a.out / "DRIVER.pid"
    if a.cmd == "cleanup":
        while True:
            cleanup(parse_plan(a.plan), a.out)
            if not a.watch or live_driver(lock) is None:
                return 0
            time.sleep(a.watch)
    pid = live_driver(lock)
    if pid is not None and pid != os.getpid():
        print(f"driver already running (pid {pid})", file=sys.stderr)
        return 1
    lock.write_text(str(os.getpid()))
    print(f"=== {time.strftime('%F %T')} driver start, repo {S['CNSP_REPO']}, run folder {RUN}", flush=True)
    Driver(parse_plan(a.plan), a.out, a.poll).run()
    print(f"=== {time.strftime('%F %T')} driver done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
