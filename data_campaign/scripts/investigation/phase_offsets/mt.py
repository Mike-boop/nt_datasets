"""make_templates from the phase-offsets worktree."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repository (study ran on branch phase-offsets)
import cnsp_datasets  # noqa: E402

sys.argv = ["make_templates"] + sys.argv[1:]
runpy.run_module("cnsp_datasets.validate.make_templates", run_name="__main__", alter_sys=True)
