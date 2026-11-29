"""Map each piazza2025 EEG trial to a (story, register, part) by its length; compare with the stim file labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import json, collections
import numpy as np
S = json.load(open(str(paths.R / "piazza2025/survey.json")))
COND = {1: 'L2A', 2: 'NDS', 3: 'Slow_NDS'}
STORY = {1: 'HOLE', 2: 'Love', 3: 'Guerrilla'}
# canonical block lengths from the stim-file labels (checked consistent across files)
blocks = {}
for k, r in S.items():
    for i, (c, s, n) in enumerate(zip(r['cond'], r['stim'], r['env_len'])):
        key = (STORY[s], COND[c], i % 5 + 1)
        blocks.setdefault(key, set()).add(n)
for key in sorted(blocks): print(key, blocks[key])
lens = {key: min(v) for key, v in blocks.items()}
rows, off_all = [], []
for k, r in S.items():
    labelled = [(STORY[s], COND[c], i % 5 + 1) for i, (c, s) in enumerate(zip(r['cond'], r['stim']))]
    found = []
    for i, n in enumerate(r['eeg_len']):
        cands = [(key, n - L) for key, L in lens.items() if 85 <= n - L <= 110]
        found.append(cands)
    match_lab = []
    for i, c in enumerate(found):
        keys = [x[0] for x in c]
        match_lab.append(i < len(labelled) and labelled[i] in keys)
    summary = ['ok' if m else ('STUB' if r['eeg_len'][i] < 500 else 'X:' + '/'.join('%s-%s-%d(%d)' % (a[0][0], a[0][1], a[0][2], a[1]) for a in found[i]))
               for i, m in enumerate(match_lab)]
    for i, c in enumerate(found):
        if match_lab[i]: off_all.append(r['eeg_len'][i] - lens[labelled[i]])
    print(k, len(r['eeg_len']), ' '.join(summary))
print('offset (eeg - env) samples over matched trials:', collections.Counter(off_all))
