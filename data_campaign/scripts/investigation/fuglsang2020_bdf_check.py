"""Per selective-attention BDF: rate, channels, Status triggers vs events.tsv, CMS/DRL dropouts inside trials,
amplitudes and bad-channel screen (1-40 Hz SD within trials: flat < 0.5 uV or > 5x the scalp median).
Resumable (one json per file). Usage: fuglsang2020_bdf_check.py <ds-eeg-snhl root> <out_dir> [file ...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json, os
import mne
import numpy as np
import pandas as pd

root, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
files = sys.argv[3:] or sorted(glob.glob(os.path.join(root, "sub-*/eeg/*selectiveattention*_eeg.bdf")))
for bdf in files:
    fn = os.path.join(out, os.path.basename(bdf).replace(".bdf", ".json"))
    if os.path.exists(fn):
        continue
    raw = mne.io.read_raw_bdf(bdf, preload=True, verbose="ERROR")
    fs = raw.info["sfreq"]
    status = raw.get_data(picks="Status")[0].astype(np.int64)
    trig = status & 0xFF
    on = np.flatnonzero(np.diff(trig) != 0) + 1
    on = on[trig[on] != 0]
    ev = pd.read_csv(bdf.replace("_eeg.bdf", "_events.tsv"), sep="\t", dtype=str)
    st = ev[ev.type == "STATUS"]
    tsv = list(zip(st["sample"].astype(int) - 1, st["value"].astype(int)))
    bdf_ev = list(zip(on.tolist(), trig[on].tolist()))
    tsv_set, bdf_set = set(tsv), set(bdf_ev)
    cms = ev[ev.type.isin(["CM_out_of_range", "CM_in_range", "Epoch"])][["type", "sample"]].values.tolist()
    starts = st[st.trigger_type == "targetonset"]["sample"].astype(int).values - 1
    ends = st[st.trigger_type == "trialend"]["sample"].astype(int).values - 1
    seg = [(s, ends[ends > s][0]) for s in starts if (ends > s).any()]
    scalp = raw.copy().pick([c for c in raw.ch_names if c != "Status"])
    scalp.filter(1, 40, verbose="ERROR", n_jobs=1)
    x = np.concatenate([scalp.get_data(start=a, stop=b) for a, b in seg], axis=1) * 1e6
    sd = x.std(1)
    names = scalp.ch_names
    med = np.median(sd[:64])
    zero_runs = int((np.abs(np.diff(raw.get_data(picks=names[:64]).sum(0))) == 0).sum())
    res = dict(file=os.path.relpath(bdf, root), fs=fs, n_times=raw.n_times, ch=names, sd_uv=np.round(sd, 2).tolist(),
               scalp_median_sd_uv=round(float(med), 2),
               flat=[n for n, v in zip(names, sd) if v < 0.5],
               noisy=[n for n, v in zip(names[:64], sd[:64]) if v > 5 * med],
               n_tsv=len(tsv), n_bdf=len(bdf_ev), tsv_not_in_bdf=sorted(tsv_set - bdf_set)[:20],
               bdf_not_in_tsv=sorted(bdf_set - tsv_set)[:20], cms_events=cms, n_trials=len(seg),
               trial_past_end=[int(b) for a, b in seg if b > raw.n_times], zero_diff_samples=zero_runs,
               status_high_bits=sorted(set((status >> 8 & 0xFFFF).tolist()))[:10])
    json.dump(res, open(fn, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(os.path.basename(bdf), "fs", fs, "med SD %.1f uV" % med, "flat", res["flat"], "noisy", res["noisy"],
          "tsv/bdf", len(tsv), len(bdf_ev), len(tsv_set - bdf_set), len(bdf_set - tsv_set), flush=True)
