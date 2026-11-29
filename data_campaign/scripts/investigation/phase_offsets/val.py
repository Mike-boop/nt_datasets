"""Run python -m cnsp_datasets.validate from the phase-offsets worktree (python -I would import the main checkout)."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repository (study ran on branch phase-offsets)
import cnsp_datasets  # noqa: E402

sys.argv = ["cnsp_datasets.validate"] + sys.argv[1:]
runpy.run_module("cnsp_datasets.validate", run_name="__main__", alter_sys=True)
