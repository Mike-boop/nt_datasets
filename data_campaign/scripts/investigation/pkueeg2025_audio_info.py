"""Decode each mp3 with ffmpeg (gapless) and report exact length, channel identity, onset/offset of sound."""
import subprocess, sys, json, csv
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
out = Path(sys.argv[2])
rows = []
for f in sorted((root / 'stimuli' / 'audio').glob('story-*.mp3')):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(f), '-f', 'f32le', '-acodec', 'pcm_f32le', '-'],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype='<f4').reshape(-1, 2)
    n = len(x)
    same = float(np.max(np.abs(x[:, 0] - x[:, 1])))
    m = np.abs(x).max(1)
    thr = 10 ** (-50 / 20) * m.max()
    nz = np.flatnonzero(m > thr)
    # undecoded (no gapless trim) length
    raw2 = subprocess.run(['ffmpeg', '-v', 'error', '-flags2', 'skip_manual', '-i', str(f), '-f', 'f32le', '-acodec', 'pcm_f32le', '-ac', '1', '-'],
                          capture_output=True, check=True).stdout
    n2 = len(raw2) // 4
    rows.append(dict(story=f.stem, n=n, dur=n / 48000, n_skipmanual=n2, lr_maxdiff=same, peak=float(m.max()),
                     rms=float(np.sqrt(np.mean(x[:, 0] ** 2))), first_sound=nz[0] / 48000, last_sound=nz[-1] / 48000))
    print(rows[-1], flush=True)
with open(out, 'w', newline='') as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0]), delimiter='\t'); w.writeheader(); w.writerows(rows)
