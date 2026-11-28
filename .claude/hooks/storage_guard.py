"""PreToolUse guard for the dataset storage area (see data_campaign/PLAN.md, "Storage").

- Downloaded datasets under ROOT are read-only; only ROOT/tmp may be written.
- Download/standardise commands are blocked while ROOT/tmp exceeds the limit: 1000 GB by default; a user-approved
  temporary window is set with the env var CNSP_TMP_LIMIT_GB or a file ROOT/tmp/TMP_LIMIT_GB holding the number
  (delete the file when the window ends). The size of ROOT/tmp comes from a cache (ROOT/tmp/.storage_guard_du.json)
  refreshed in the background by one detached du at most every 10 minutes; the hook never waits for du, so the
  limit can be overshot by what is written between measurements.

Exit code 2 blocks the tool call and shows stderr to Claude. The Bash checks are heuristic.
"""
import json
import os
import re
import shlex
import subprocess
import sys

ROOT = "/data_storage/gu08wuvu/datasets"
TMP = f"{ROOT}/tmp"
TMP_LIMIT_GB = 1000


def tmp_limit_gb():
    """Env var CNSP_TMP_LIMIT_GB, else TMP/TMP_LIMIT_GB (a user-approved window), else TMP_LIMIT_GB."""
    for source in (os.environ.get("CNSP_TMP_LIMIT_GB"), read_limit_file()):
        try:
            return float(source)
        except (TypeError, ValueError):
            continue
    return TMP_LIMIT_GB


def read_limit_file():
    try:
        with open(f"{TMP}/TMP_LIMIT_GB") as fh:
            return fh.read().strip()
    except OSError:
        return None

CACHE = f"{TMP}/.storage_guard_du.json"
CACHE_LOCK = f"{TMP}/.storage_guard_du.lock"
CACHE_MAX_AGE_S = 600


def _read_cache():
    try:
        with open(CACHE) as fh:
            c = json.load(fh)
        return float(c["time"]), int(c["gb"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _measure():
    out = subprocess.run(["du", "-s", "--block-size=1G", TMP], capture_output=True, text=True)
    return int(out.stdout.split()[0]) if out.returncode == 0 and out.stdout else None


def refresh_cache():
    """Measure TMP (one du at a time, under CACHE_LOCK) and write CACHE. Run detached by tmp_used_gb."""
    import fcntl
    import time
    with open(CACHE_LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return  # another refresh is running
        gb = _measure()
        if gb is None:
            return
        tmp_file = f"{CACHE}.{os.getpid()}"
        with open(tmp_file, "w") as fh:
            json.dump({"time": time.time(), "gb": gb}, fh)
        os.replace(tmp_file, CACHE)


def tmp_used_gb():
    """
    Size of TMP in GB from the cache, never blocking: du of the whole scratch area takes up to half an hour on
    NFS under load, and used to run inside every matching tool call, several at once. When the cache is older
    than CACHE_MAX_AGE_S (or missing), one detached refresh is started and the last value is used meanwhile
    (0 before the first measurement, so the very first check after a reset does not block).
    """
    import time
    cached = _read_cache()
    if not cached or time.time() - cached[0] >= CACHE_MAX_AGE_S:
        try:
            subprocess.Popen([sys.executable, os.path.abspath(__file__), "--refresh"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            pass
    return cached[1] if cached else 0


WRITE_VERBS = {"rm", "mv", "touch", "chmod", "chown", "truncate", "mkdir", "rmdir", "unlink"}
COPY_VERBS = {"cp", "rsync", "ln"}
HEAVY = re.compile(r"download|format_dataset|standardis|wget|curl|datalad|openneuro|aws s3")


def protected(path):
    path = path.rstrip("/")
    return (path == ROOT or path.startswith(ROOT + "/")) and not (path == TMP or path.startswith(TMP + "/"))


def block(msg):
    print(msg, file=sys.stderr)
    sys.exit(2)


def check_bash(cmd):
    for part in re.split(r"&&|\|\||;|\|", cmd):
        for target in re.findall(r">>?\s*(\S+)", part):
            if protected(target):
                block(f"Blocked: {target} is read-only (only {TMP} may be written).")
        try:
            tokens = shlex.split(part)
        except ValueError:
            tokens = part.split()
        if not tokens:
            continue
        verb, args = tokens[0].split("/")[-1], [t for t in tokens[1:] if not t.startswith("-")]
        targets = args if verb in WRITE_VERBS | {"tee", "sed"} and (verb != "sed" or "-i" in part) else []
        if verb in COPY_VERBS and args:
            targets = args[-1:]
        for t in targets:
            if protected(t):
                block(f"Blocked: {t} is read-only (only {TMP} may be written).")
    if HEAVY.search(cmd):
        used = tmp_used_gb()
        limit = tmp_limit_gb()
        if used > limit:
            block(f"Blocked: {TMP} uses {used} GB (> {limit:g} GB). Clean up before downloading/standardising.")


def main():
    event = json.load(sys.stdin)
    tool, inp = event.get("tool_name"), event.get("tool_input", {})
    if tool in ("Write", "Edit", "NotebookEdit"):
        path = inp.get("file_path") or inp.get("notebook_path") or ""
        if protected(path):
            block(f"Blocked: {path} is read-only (only {TMP} may be written).")
    elif tool == "Bash":
        check_bash(inp.get("command", ""))


if __name__ == "__main__":
    if sys.argv[1:] == ["--refresh"]:
        refresh_cache()
    else:
        main()
