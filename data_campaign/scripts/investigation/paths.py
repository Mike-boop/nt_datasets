"""Paths for the investigation scripts: the repository (put on sys.path) and the scratch root (env CNSP_REVIEW)."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
R = Path(os.environ.get("CNSP_REVIEW", "/data_storage/gu08wuvu/datasets/tmp/review"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
