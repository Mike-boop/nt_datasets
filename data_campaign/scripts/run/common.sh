#!/bin/bash
# Sourced by the run scripts: settings (repo checkout, review root, python, validator repo, woody) from the
# environment / paths.json / documented defaults (runlib.py env), plus small helpers. Do not run it directly.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CNSP_REPO:=$(cd "$HERE/../../.." && pwd)}"
export CNSP_REPO
: "${CNSP_PY:=$CNSP_REPO/.venv/bin/python}"
[ -x "$CNSP_PY" ] || CNSP_PY=$(command -v python3)
export CNSP_PY
eval "$("$CNSP_PY" -I "$HERE/runlib.py" env)"
R=$CNSP_REVIEW
RL() { "$CNSP_PY" -I "$HERE/runlib.py" "$@"; }
SZ() { "$CNSP_PY" -I "$HERE/sizes.py" "$@"; }
# run_module <repo> <module> [args]: python -I with <repo> first on sys.path (-I ignores the cwd and PYTHONPATH)
run_module() {
  CNSP_RUN_REPO=$1 "$CNSP_PY" -I -u -c 'import os, runpy, sys; sys.path.insert(0, os.environ["CNSP_RUN_REPO"]); m = sys.argv.pop(1); runpy.run_module(m, run_name="__main__", alter_sys=True)' "${@:2}"
}
stop_requested() { [ -f "$R/STOP_QUEUES" ]; }
