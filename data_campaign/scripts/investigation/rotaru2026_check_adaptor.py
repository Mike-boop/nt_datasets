"""Post-review check: parse all, load 3 trials, compare a single-run trial to the existing standardised fif."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import glob, json
import mne, numpy as np
from cnsp_datasets.datasets.rotaru2026.adaptor import Rotaru2026Adaptor
R = f"{paths.R}/rotaru2026/"
recs = list(Rotaru2026Adaptor(R + "extracted").parse())
print("records", len(recs))
for key in [(13, 1, 13), (6, 1, 2), (9, 1, 8)]:
    r = next(x for x in recs if (x.subject, x.session, x.trial) == key)
    raw = r.neural_data_fn(); d = json.loads(raw.info["description"])
    print(key, r.condition, raw.n_times / 1024, raw.info["sfreq"], d["drift_ppm"], d["jitter_ms"], d["n_playback_runs"],
          d["run_start_s"], d["onset_sample"], [(round(a["onset"], 2), a["description"]) for a in raw.annotations])
    if key == (13, 1, 13):
        f = glob.glob(R + "standardised/eeg/sub-013_-_ses-001_-_trial-013_*.fif")[0]
        old = mne.io.read_raw_fif(f, verbose="ERROR"); x, y = old.get_data(stop=20480), raw.get_data(stop=20480)
        print("  vs standardised: max abs diff %.3g V (signal sd %.3g)" % (np.abs(x - y).max(), x.std()),
              json.loads(old.info["description"])["drift_ppm"])
    s = r.stimulus[0].data_fn(); print("  stim", s["fs"], s["data"].shape, s["data"].dtype)
