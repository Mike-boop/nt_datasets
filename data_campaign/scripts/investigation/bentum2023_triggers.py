"""
bentum2023 trigger reliability:
1) residual of each block's end-marker discrepancy after the drift model (inacc - c - drift_rec * duration): end-marker
   jitter on top of rounding;
2) delay between the 'prepare' marker (S x5) and the audio onset marker (S x0) in every .vmrk: how tightly the
   presentation software timed consecutive markers.
"""
import collections
import glob
import os
import re
import sys

import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.datasets.bentum2023.drift import estimate_drift, read_block_timings

root = sys.argv[1]
timings = read_block_timings(os.path.join(root, "XML_INFO"))
est = estimate_drift(timings)
res = np.array([t.inacc - est.marker_offset - est.by_recording[t.recording] * t.duration for t in timings])
print(f"blocks {len(timings)}, recordings {len(est.by_recording)}, marker offset c {est.marker_offset:+.2f} samples")
d = np.array(list(est.by_recording.values())) * 1e6
print(f"drift per recording: median {np.median(d):.1f} ppm, IQR {np.percentile(d, 25):.1f} .. {np.percentile(d, 75):.1f}, "
      f"range {d.min():.1f} .. {d.max():.1f}")
print(f"end-marker residual after the drift model: SD {res.std():.2f} samples, MAD-SD "
      f"{1.4826 * np.median(np.abs(res - np.median(res))):.2f}, |res| > 2 samples: {np.mean(np.abs(res) > 2):.3f}")

delays = collections.defaultdict(list)
for vmrk in sorted(glob.glob(os.path.join(root, "EEG", "*.vmrk"))):
    marks = re.findall(r"Mk\d+=Stimulus,S\s*(\d+),(\d+),", open(vmrk, encoding="utf-8", errors="replace").read())
    codes = [int(c) for c, _ in marks]
    pos = [int(p) for _, p in marks]
    for i in range(len(codes) - 1):
        if codes[i] % 10 == 5 and codes[i + 1] == codes[i] - 5:  # prepare (x5) followed by onset (x0)
            m = re.match(r"pp\d+_([a-z]+)", os.path.basename(vmrk))
            delays[m.group(1) if m else os.path.basename(vmrk)].append(pos[i + 1] - pos[i])
for cond, v in delays.items():
    v = np.array(v)
    print(f"prepare -> onset delay ({cond}): n {len(v)}, median {np.median(v):.0f} ms, SD {v.std():.2f} ms, "
          f"range {v.min()} .. {v.max()} ms, values {collections.Counter(v).most_common(4)}")
