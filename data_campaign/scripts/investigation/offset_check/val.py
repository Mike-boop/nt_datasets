"""Run python -m cnsp_datasets.validate with this repository's package (python -I would import an installed copy)."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (../paths.py: the repository on sys.path, the scratch root paths.R)

sys.argv = ["cnsp_datasets.validate"] + sys.argv[1:]
runpy.run_module("cnsp_datasets.validate", run_name="__main__", alter_sys=True)
