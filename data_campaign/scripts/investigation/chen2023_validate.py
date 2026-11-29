"""chen2023: repo validator (checks.validate_subject) per condition subset, clean vs rebuilt-vocoded stimuli.

Reads the standardised data (FlatSinkV1), magnetometers, no re-referencing. Subsets: all, original, vocoded (all five
levels), and each level (low tier only). Variants for vocoded trials: 'clean' (clean source wav, the standardised default) and
'rebuild' (cnsp_datasets.datasets.chen2023.vocoder with the adaptor's seeds). Original trials are identical in both.
Cache: <out>/cache/S0XX.json (resumable). Usage: chen2023_validate.py <standardised> <download> <out>
"""
import copy
import json
import os
import sys
from pathlib import Path
import time

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
N_CHANNELS = {"original": None, "7chan": 7, "5chan": 5, "3chan": 3, "2chan": 2, "1chan": 1}
from cnsp_datasets.datasets.chen2023.vocoder import vocode  # noqa: E402
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.standardise.trial_record import StimulusRecord  # noqa: E402
from cnsp_datasets.validate import checks, group_by_subject  # noqa: E402

std, ddir, out = sys.argv[1:4]
LEVELS = ["7chan", "5chan", "3chan", "2chan", "1chan"]
SUBSETS = {"all": None, "original": ["original"], "vocoded": LEVELS, **{c: [c] for c in LEVELS}}
KEEP = ("r", "p_circ", "p_mismatch", "peak_s", "lags_s", "gfp", "null_gfp_50", "trial_offsets_s", "drift_ppm",
        "null_circ", "null_mismatch", "snr", "null_snr", "p", "null_gfp_95")


def rebuilt(stim, n):
    def _loader():
        fs, x = wavfile.read(f"{ddir}/stimuli/{stim:02d}.wav")
        return {"fs": fs, "data": vocode(x[:, 0], fs, n, seed=100 * stim + n).astype(np.float32)[None, :]}
    return _loader


def slim(res):
    return {k: ({kk: v for kk, v in res[k].items() if kk in KEEP} if isinstance(res.get(k), dict) else res.get(k))
            for k in ("subject", "trials", "low", "mlr", "brainstem")}


os.makedirs(f"{out}/cache", exist_ok=True)
subjects = group_by_subject(open_source(std).iter_trials())
stim_cache = {}
for sub, recs in subjects.items():
    path = f"{out}/cache/S{sub:03d}.json"
    if os.path.exists(path):
        continue
    t0 = time.time()
    held = []
    for r in recs:
        raw = r.neural_data_fn()
        raw.load_data(verbose="ERROR")
        raw.pick("mag", exclude="bads")
        h = copy.copy(r)
        h.neural_data_fn = (lambda x: (lambda: x.copy()))(raw)
        held.append(h)
    res = dict(subject=sub, conditions=[r.condition for r in recs], trials=[r.trial for r in recs], subsets={})
    for variant in ("clean", "rebuild"):
        for name, conds in SUBSETS.items():
            if variant == "rebuild" and name == "original":
                continue  # identical to clean
            rs = []
            for h in held:
                if conds is not None and h.condition not in conds:
                    continue
                n = N_CHANNELS[h.condition]
                if variant == "rebuild" and n is not None:
                    h = copy.copy(h)
                    stim = int(h.stimulus[0].name[:2])
                    h.stimulus = [StimulusRecord("audio", f"{stim:02d}_{n}ch_rebuilt", rebuilt(stim, n), True, "audio")]
                rs.append(h)
            if len(rs) < 2:
                continue
            tiers = checks.ALL_TIERS if name in ("all", "original", "vocoded") else ("low",)
            res["subsets"][f"{variant}/{name}"] = slim(checks.validate_subject(rs, None, None, stim_cache, 0, tiers))
    json.dump(res, open(path, "w"))
    print(f"S{sub:03d} {len(recs)} trials {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
