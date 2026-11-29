"""Per-run STI101 trigger table for chen2023 (resumable; one json per run). Reads STI101 only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import csv, glob, json, os, sys
import io
import mne
D = str(paths.R / "chen2023/download")
OUT = str(paths.R / "chen2023/explore/events")
BASES = {50: "original", 80: "7chan", 110: "5chan", 140: "3chan", 170: "2chan", 200: "1chan"}
for fif in sorted(glob.glob(f"{D}/sub-*/ses-1/meg/*_meg.fif")):
    out = f"{OUT}/{os.path.basename(fif)[:-8]}.json"
    if os.path.exists(out):
        continue
    raw = mne.io.read_raw_fif(io.BytesIO(open(fif, "rb").read()), preload=True, verbose="error")  # one sequential read (NFS)
    ev = mne.find_events(raw, stim_channel="STI101", min_duration=0.002, consecutive=True, verbose="error")
    ev[:, 0] -= raw.first_samp
    tsv = list(csv.DictReader(open(fif.replace("_meg.fif", "_events.tsv")), delimiter="\t"))
    stims = []
    for s, _, c in ev:
        for b, cond in BASES.items():
            if b < c <= b + 24:
                stims.append({"sample": int(s), "code": int(c), "condition": cond, "stim": int(c - b)})
    tsv_stim = [r for r in tsv if r["trial_type"] in BASES.values()]
    rec = {"fif": os.path.relpath(fif, D), "first_samp": int(raw.first_samp), "n_times": int(raw.n_times),
           "meas_date": str(raw.info["meas_date"]), "events": ev.tolist(), "stims": stims,
           "tsv": [(float(r["onset"]), r["trial_type"]) for r in tsv]}
    rec["tsv_match"] = [(t[1], round(float(t[0]) * 1000 - s["sample"], 1), s["condition"])
                        for t, s in zip([(r["onset"], r["trial_type"]) for r in tsv_stim], stims)]
    rec["n_tsv_stim"], rec["n_stim"] = len(tsv_stim), len(stims)
    json.dump(rec, open(out, "w"))
    print(os.path.basename(out), len(stims), len(tsv_stim), flush=True)
print("DONE", flush=True)
