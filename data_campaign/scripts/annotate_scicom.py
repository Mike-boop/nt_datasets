"""
The Scicom Whisper word-boundary aligner for annotate_benchmark.py. Moved into the package on 2026-11-29
(cnsp_datasets/annotate/scicom.py, the same code); this name is kept so the benchmark runs unchanged.
"""
from cnsp_datasets.annotate.scicom import Aligner as BoundaryAligner, units  # noqa: F401
