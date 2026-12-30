"""
Run tooling: settings, spec lines, per-dataset markers and claims (see README.md in this folder).

Pure functions plus a small CLI used by the bash queues: `python -I runlib.py env | spec-lines | claim | release |
state | dep-state`. Nothing here touches data beyond marker files under `<review root>/<dataset>/run2/`.
"""
from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_DEFAULT = HERE.parents[2]
# Documented defaults for this server (data_campaign/LOCAL_PATHS.md); every one is overridable.
DEFAULT_REVIEW = "/data_storage/gu08wuvu/datasets/tmp/review"
DEFAULT_WOODY_HOST = "csnhr.nhr.fau.de"
DEFAULT_WOODY_ROOT = "/home/woody/iwpm/iwpm104h/zenodo"

RUN = os.environ.get("CNSP_RUN") or "run2"  # per-dataset run folder under <review>/<dataset>/ (env CNSP_RUN)
US = "\x1f"  # field separator of `spec-lines` output (not whitespace, so empty fields survive `read`)


# --- settings -------------------------------------------------------------------------------------------------------

def settings(env=None) -> dict:
    """Repo checkout, review root, python, validator repo, woody host/root: env var, else paths.json, else default."""
    env = os.environ if env is None else env
    repo = Path(env.get("CNSP_REPO") or REPO_DEFAULT)
    sys.path.insert(0, str(repo))
    try:
        from nt_datasets.config import get_path
    except Exception:  # noqa: BLE001 - settings must work without a full install (tests, bootstrap)
        def get_path(name, required=False):
            return None

    def pick(name, default):
        value = env.get(name)
        if value:
            return value
        configured = get_path(name) if env is os.environ else None
        return str(configured) if configured else default

    review = pick("CNSP_REVIEW", DEFAULT_REVIEW)
    py = env.get("CNSP_PY") or (str(repo / ".venv/bin/python") if (repo / ".venv/bin/python").exists() else sys.executable)
    return {
        "CNSP_REPO": str(repo),
        "CNSP_REVIEW": review,
        "CNSP_TMP": pick("CNSP_TMP", str(Path(review).parent)),
        "CNSP_PY": py,
        "CNSP_VALIDATOR_REPO": env.get("CNSP_VALIDATOR_REPO") or str(repo),
        "CNSP_WOODY_HOST": env.get("CNSP_WOODY_HOST") or DEFAULT_WOODY_HOST,
        "CNSP_WOODY_ROOT": pick("CNSP_WOODY_ROOT", DEFAULT_WOODY_ROOT),
        "CNSP_RUN": env.get("CNSP_RUN") or RUN,
    }


# --- spec lines -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Job:
    """One validation: a dataset (one montage / ns_type) into one output folder."""
    dataset: str
    ns: str | None
    out: Path
    std: Path
    args: tuple
    validate_only: bool = False

    @property
    def run(self) -> Path:
        return self.out.parent


@dataclass(frozen=True)
class Entry:
    """One spec line: dataset | download dir | validator args | fetch command | options."""
    dataset: str
    download: Path
    args: str
    fetch: str
    std: Path
    ns_types: tuple
    ns_args: dict = field(default_factory=dict)
    validate_only: bool = False
    spec: str = ""
    line_no: int = 0
    std_args: str = ""

    def jobs(self, review) -> list:
        """One job per ns_type (none given: one job without --ns-type). First: validation/, then validation_<ns>/."""
        run = Path(review) / self.dataset / RUN
        base = shlex.split(self.args)
        if not self.ns_types:
            return [Job(self.dataset, None, run / "validation", self.std, tuple(base), self.validate_only)]
        out = []
        for i, ns in enumerate(self.ns_types):
            args = base + ["--ns-type", ns] + shlex.split(self.ns_args.get(ns, ""))
            name = "validation" if i == 0 else f"validation_{ns}"
            out.append(Job(self.dataset, ns, run / name, self.std, tuple(args), self.validate_only))
        return out


OPTION_KEYS = {"ns_types", "std", "std_args", "validate_only"}


def parse_options(text: str) -> dict:
    """`ns_types=eeg,around-ear-eeg; std=/x; std_args=--layout continuous; args.around-ear-eeg=--tiers low` -> dict."""
    opts = {}
    for item in filter(None, (p.strip() for p in text.split(";"))):
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not (key in OPTION_KEYS or key.startswith("args.")):
            raise ValueError(f"bad spec option {item!r} (keys: {sorted(OPTION_KEYS)}, args.<ns_type>)")
        opts[key] = value.strip()
    return opts


def parse_spec_line(line: str, review, here=HERE, line_no=0, spec="") -> Entry | None:
    """Parse one spec line; None for blank and `#` lines. `{review}`, `{here}`, `{download}`, `{dataset}` expand."""
    line = line.rstrip("\n")
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    fields = [f.strip() for f in line.split("|")]
    if len(fields) > 5:
        raise ValueError(f"spec line {line_no}: more than 5 '|'-separated fields (a '|' in the fetch command? "
                         f"put the command in a script): {line!r}")
    fields += [""] * (5 - len(fields))
    d, download, args, fetch, options = fields
    if not d or any(c in d for c in " /\\"):
        raise ValueError(f"spec line {line_no}: bad dataset name {d!r}")
    review = str(review)
    expand = {"{review}": review, "{here}": str(here), "{dataset}": d}
    download = download if download not in ("", "x") else "{review}/{dataset}/" + RUN + "/download"
    for k, v in expand.items():
        download = download.replace(k, v)
    expand["{download}"] = download
    for k, v in expand.items():
        args, fetch = args.replace(k, v), fetch.replace(k, v)
    opts = parse_options(options)
    std = opts.get("std") or f"{review}/{d}/{RUN}/standardised"
    for k, v in expand.items():
        std = std.replace(k, v)
    ns_types = tuple(filter(None, (s.strip() for s in opts.get("ns_types", "").split(","))))
    ns_args = {k[5:]: v for k, v in opts.items() if k.startswith("args.")}
    unknown = set(ns_args) - set(ns_types)
    if unknown:
        raise ValueError(f"spec line {line_no}: args.<ns> for ns_types not listed: {sorted(unknown)}")
    std_args = opts.get("std_args", "")
    for k, v in expand.items():
        std_args = std_args.replace(k, v)
    return Entry(d, Path(download), args, fetch, Path(std), ns_types, ns_args,
                 opts.get("validate_only", "") not in ("", "0", "false"), spec, line_no, std_args)


def read_spec(path, review, here=HERE) -> list:
    entries = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        entry = parse_spec_line(line, review, here, i, str(path))
        if entry:
            entries.append(entry)
    return entries


def read_specs(paths, review, here=HERE) -> list:
    return [e for p in paths for e in read_spec(p, review, here)]


def groups_by_download(entries) -> dict:
    """{download dir: [entries]} in spec order; validate-only entries (no download of their own) are left out."""
    out: dict = {}
    for e in entries:
        if not e.validate_only:
            out.setdefault(e.download, []).append(e)
    return out


# --- markers --------------------------------------------------------------------------------------------------------

def run_dir(review, dataset) -> Path:
    return Path(review) / dataset / RUN


def dataset_state(run: Path) -> str:
    """'failed_fetch' | 'failed_standardise' | 'standardised' | 'pending' from the marker files in a run folder."""
    if (run / "FAILED_fetch.txt").exists():
        return "failed_fetch"
    if (run / "FAILED_standardise.txt").exists():
        return "failed_standardise"
    # On case-insensitive volumes the old marker name also resolves to the output directory.
    if (run / "STANDARDISED.ok").is_file() or (run / "STANDARDISED").is_file():
        return "standardised"
    return "pending"


def job_state(job: Job, retry_failed=False) -> str:
    """
    'done' (validation.json), 'failed' (FAILED_validate.txt, unless retry_failed), 'blocked' (fetch or standardisation
    failed: terminal), 'claimed' (another live process validates it), 'ready' or 'waiting'.
    """
    if (job.out / "validation.json").exists():
        return "done"
    if (job.out / "FAILED_validate.txt").exists() and not retry_failed:
        return "failed"
    state = dataset_state(job.run)
    if state in ("failed_fetch", "failed_standardise") and not job.validate_only:
        return "blocked"
    if claim_holder(job.out / "CLAIMED"):
        return "claimed"
    if state == "standardised" or (job.validate_only and job.std.exists()):
        return "ready"
    return "waiting"


def dep_state(entries, entry, review) -> str:
    """
    Fetch dependency of a spec entry on an earlier entry that fetches into the same download dir (shared downloads,
    e.g. the Broderick datasets): 'ready' (nothing to wait for / FETCHED), 'wait', or 'failed' (owner's FAILED_fetch).
    """
    if entry.fetch:
        return "ready"
    for e in entries:
        if e is entry:
            break
        if e.download == entry.download and e.fetch and not e.validate_only:
            run = run_dir(review, e.dataset)
            if (run / "FAILED_fetch.txt").exists():
                return "failed"
            return "ready" if (run / "FETCHED").exists() else "wait"
    return "ready"


# --- claims ---------------------------------------------------------------------------------------------------------

def pid_start(pid: int) -> str | None:
    """Identify the process across PID reuse, retaining Linux start ticks for existing claims."""
    if sys.platform != "linux":
        import psutil

        try:
            return str(psutil.Process(pid).create_time())
        except psutil.NoSuchProcess:
            return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return stat.rsplit(")", 1)[1].split()[19]


def _read_claim(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def claim_holder(path) -> dict | None:
    """The claim record if a live process (same host, same start time) or another host holds `path`, else None."""
    c = _read_claim(Path(path))
    if not c:
        return None
    if c.get("host") != socket.gethostname():
        return c  # cannot check a process on another host: treat as live (remove the file by hand if it is dead)
    now = pid_start(c["pid"])
    # Older non-Linux queues recorded no start time. Keep their claim while the PID is live.
    return c if now is not None and c.get("start") in (None, now) else None


def claim(path, pid: int | None = None, note="") -> bool:
    """Atomically take `path` (a CLAIMED file) for `pid` (default: this process); a stale claim is taken over."""
    path = Path(path)
    pid = os.getpid() if pid is None else pid
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"pid": pid, "start": pid_start(pid), "host": socket.gethostname(), "time": time.strftime("%F %T"),
           "note": note}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(rec))
    try:
        for _ in range(2):
            try:
                os.link(tmp, path)  # atomic create-if-absent, also on NFS
                return True
            except FileExistsError:
                if claim_holder(path):
                    return False
                try:
                    path.unlink()  # stale: its process is gone
                except FileNotFoundError:
                    pass
        return False
    finally:
        tmp.unlink()


def retarget(path, pid: int) -> None:
    """Hand a claim I hold to another process (the validator the dispatcher just started)."""
    c = _read_claim(Path(path)) or {}
    c.update(pid=pid, start=pid_start(pid), host=socket.gethostname())
    tmp = Path(path).with_name(f".{Path(path).name}.retarget")
    tmp.write_text(json.dumps(c))
    os.replace(tmp, path)  # atomic: a concurrent reader never sees a partial file


def release(path) -> None:
    Path(path).unlink(missing_ok=True)


# --- machine load ---------------------------------------------------------------------------------------------------

def mem_available_kib() -> int:
    """Available memory in KiB for the validation and export queues."""
    if sys.platform != "linux":
        import psutil

        return psutil.virtual_memory().available // 1024
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1])
    return 0


def mem_available_gb() -> int:
    return mem_available_kib() // 1048576


def count_processes(pattern: str, exclude=()) -> int:
    """Processes whose command line contains `pattern` (`ps`; the counter's own command is not counted)."""
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    return sum(1 for line in out.splitlines()
               if pattern in line and str(os.getpid()) != line.split()[0] and not any(x in line for x in exclude))


# --- CLI ------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env", help="print `export NAME=value` lines for the settings")
    s = sub.add_parser("spec-lines", help="spec entries, one line each, fields joined by \\x1f: dataset, download, "
                                          "fetch, std, validate_only, std_args")
    s.add_argument("spec")
    for name in ("claim", "release"):
        s = sub.add_parser(name, help=f"{name} <review>/<dataset>/run2/CLAIMED")
        s.add_argument("dataset")
        s.add_argument("--pid", type=int, default=None)
        s.add_argument("--name", default="CLAIMED")
    s = sub.add_parser("state", help="print the dataset's marker state")
    s.add_argument("dataset")
    s = sub.add_parser("dep-state", help="print ready|wait|failed for a spec line's fetch dependency")
    s.add_argument("spec")
    s.add_argument("dataset")
    a = p.parse_args(argv)
    st = settings()
    review = st["CNSP_REVIEW"]
    if a.cmd == "env":
        for k, v in st.items():
            print(f"export {k}={shlex.quote(v)}")
    elif a.cmd == "spec-lines":
        for e in read_spec(a.spec, review):
            print(US.join([e.dataset, str(e.download), e.fetch, str(e.std), "1" if e.validate_only else "0",
                           e.std_args]))
    elif a.cmd == "claim":
        if a.pid is None:
            p.error("claim needs --pid (the long-running process that holds it, e.g. the queue's $$)")
        # Distinguish a busy queue from a Python error (1) or an invalid invocation (2).
        return 0 if claim(run_dir(review, a.dataset) / a.name, a.pid) else 3
    elif a.cmd == "release":
        release(run_dir(review, a.dataset) / a.name)
    elif a.cmd == "state":
        print(dataset_state(run_dir(review, a.dataset)))
    elif a.cmd == "dep-state":
        entries = read_spec(a.spec, review)
        print(dep_state(entries, next(e for e in entries if e.dataset == a.dataset), review))
    return 0


if __name__ == "__main__":
    sys.exit(main())
