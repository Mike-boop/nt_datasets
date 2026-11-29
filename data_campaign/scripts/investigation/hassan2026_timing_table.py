"""Tabulate the per-trial timing anchors of hassan2026 into a csv."""
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1]) / "maestro-eeg-dataset" / "media" / "timing"
rows = []
for p in sorted(root.glob("subject=*/trial=*.json")):
    j = json.loads(p.read_text())
    e, a, t = j["eeg"], j["audio"], j["tobii"]
    r = dict(subject=j["subject_id"], trial=j["trial_id"], kind=j["kind"], sfreq=e["sfreq"], n=e["n_samples"],
             t0_internal=e["t0_internal_sec"], eeg_first=e["first_sample_unix"], eeg_end=e["end_unix"],
             tobii=t["recording_start_unix"], audio_t0=a["t0_unix"], audio_t1=a["t1_unix"],
             flac_dur=a["flac_dur_sec"], anchor=j["align"]["anchor_unix"], overlap=j["align"]["overlap_sec"],
             n_dev=len(a["devices"]))
    for i, d in enumerate(a["devices"], 1):
        r[f"dev{i}_raw"], r[f"dev{i}_start"], r[f"dev{i}_end"] = (d["device_id_raw"], d["playback_start_unix"],
                                                                 d["end_unix"])
    rows.append(r)
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
print(len(rows))
