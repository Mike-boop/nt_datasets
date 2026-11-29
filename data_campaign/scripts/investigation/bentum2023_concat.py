"""
bentum2023: how were multi-file stimuli built? For every block (all participants), compare the XML's nominal file
timing (fid_st/fid_et, EEG samples at 1 kHz) with the CGN/IFADV wav durations, and the gaps between files.
"""
import collections
import glob
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.io import wavfile

xml_root, cgn, ifadv = sys.argv[1:4]
index = {os.path.splitext(os.path.basename(p))[0]: p for d in (cgn, ifadv)
         for p in glob.glob(os.path.join(d, "**", "*.wav"), recursive=True)}
info = {}
for stem, p in index.items():
    fs, x = wavfile.read(p, mmap=True)
    info[stem] = (fs, len(x), x.ndim, x.dtype)
print("audio files:", len(index), "fs/ndim/dtype:", collections.Counter((v[0], v[2], str(v[3])) for v in info.values()))

layouts = collections.defaultdict(set)
dur_err, gaps, missing = [], collections.Counter(), set()
for path in sorted(glob.glob(os.path.join(xml_root, "PP*", "blocks.xml"))):
    for el in ET.parse(path).getroot():
        b = {c.tag: (c.text or "").strip() for c in el}
        fids = [f for f in b["fids"].split(",") if f]
        st = [int(v) for v in b["fid_st"].split(",") if v and v != "NA"]
        et = [int(v) for v in b["fid_et"].split(",") if v and v != "NA"]
        if len(st) != len(fids) or len(et) != len(fids):
            continue
        layouts[b["wav_filename"]].add((tuple(fids), tuple(np.array(st) - st[0]), tuple(np.array(et) - st[0])))
        for f, s, e in zip(fids, st, et):
            if f not in info:
                missing.add(f)
                continue
            fs, n = info[f][:2]
            dur_err.append((e - s) - n / fs * 1000)  # nominal ms vs wav ms
        gaps.update(int(s2 - e1) for e1, s2 in zip(et[:-1], st[1:]))

print("distinct blocks:", len(layouts), "; blocks whose file layout differs between participants:",
      [k for k, v in layouts.items() if len(v) > 1][:5])
print("missing audio:", sorted(missing)[:10], len(missing))
e = np.array(dur_err)
print(f"nominal - wav duration (ms) per file: median {np.median(e):+.3f}, range {e.min():+.3f} .. {e.max():+.3f}, "
      f"|err|<=1 ms: {np.mean(np.abs(e) <= 1):.3f}, n {len(e)}")
print("gaps between consecutive files (EEG samples):", gaps.most_common(6))
for k in sorted(layouts)[:3] + [k for k in sorted(layouts) if k.startswith("fn") and "_fn" in k][:2]:
    fids, st, et = next(iter(layouts[k]))
    print(k, "files:", len(fids), "starts:", st[:4], "ends:", et[:4])
