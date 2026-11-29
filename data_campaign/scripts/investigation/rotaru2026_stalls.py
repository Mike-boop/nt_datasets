"""Playback stalls: where the second run starts and how far its bursts jump off the first run's grid."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob
from cnsp_datasets.datasets.rotaru2026.adaptor import FS, _bursts, _runs
E = f"{paths.R}/rotaru2026/extracted/eeg/"
for f in sys.argv[1:]:
    bdf = glob.glob(E + "*/" + f)[0]
    runs = _runs(_bursts(bdf), 300 if "CAL" in f else 480)
    (k0, a, d0), *rest = runs
    for k1, b, d1 in rest:
        jump = b - (a + (k1 - k0) * FS * (1 + d0))
        print(f, f"run at audio s {k1}: jump {jump:+.1f} samples ({jump / FS * 1e3:+.1f} ms); drift {d0*1e6:.2f}/{d1*1e6:.2f} ppm")
