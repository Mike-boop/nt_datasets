"""dnn_offsets.py for rotaru2026 OL-CAL trials (no switch: attended stream from initial_attended_ear)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # data_campaign/scripts (dnn_offsets)
import glob, json, os
import mne
import dnn_offsets as d
from cnsp_datasets.reader import open_source
S = f"{paths.R}/rotaru2026/standardised"


def olcal():
    ear = {}
    for f in glob.glob(f"{S}/eeg/*cond-OL-CAL*.fif"):
        x = json.loads(mne.io.read_info(f, verbose="ERROR")["description"])
        ear[(int(x["participant"][4:]), int(x["session_label"][4:]), os.path.basename(f))] = x
    recs = []
    for r in open_source(S).iter_trials():
        if r.condition != "OL-CAL":
            continue
        x = next(v for (s, ss, _), v in ear.items() if (s, ss) == (r.subject, r.session) and
                 v["file"].startswith(f"sub-{r.subject:02d}_ses-{r.session:02d}_trial{r.trial}_"))
        att = x["left_stimulus"] if x["initial_attended_ear"] == "left" else x["right_stimulus"]
        for s in r.stimulus:
            s.is_attended = s.name == att
        recs.append(r)
    return recs


d.MAX_TRIALS = 100
d.DATASETS = {"rotaru2026_OL-CAL": olcal}
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
res = [d.run(n, out) for n in d.DATASETS]
d.overview(res, out)
json.dump(res, open(f"{out}/offsets.json", "w"), indent=1)
