"""
bentum2023: does the marker-based drift under-correct? (The DNN alignment of 40 dialogue blocks found ~13 ppm more
drift than the markers imply.) Shift every recording's marker drift by delta ppm and compare the high-frequency TRF
validation on dialogue blocks of a subject subset. If the markers under-correct, SNR should peak near +13 ppm.
Usage: bentum_drift_sweep.py <download_dir> <out_json> <n_subjects> <deltas,...>
"""
import json
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.datasets.bentum2023.adaptor import ADAPTOR
from cnsp_datasets.datasets.bentum2023.drift import DriftEstimate
from cnsp_datasets.validate import group_by_subject, report, validate

root, out, n_sub = sys.argv[1], sys.argv[2], int(sys.argv[3])
results = {}
for delta in [float(d) for d in sys.argv[4].split(",")]:
    adaptor = ADAPTOR(root, drift_correction="recording")
    # the marker estimate is cached and shared between adaptors: replace it, never modify it in place
    d = adaptor.drift
    adaptor.drift = DriftEstimate(d.marker_offset, {k: v + delta * 1e-6 for k, v in d.by_recording.items()},
                                  d.global_drift + delta * 1e-6)
    recs = [r for r in adaptor.parse() if r.condition == "spontaneous-dialogue"]
    res = validate(group_by_subject(recs, n_sub, seed=0), picks="eeg", reference=["A2"], n_jobs=3,
                   tiers=["mlr", "brainstem"])
    report.save(res, f"{sys.argv[5]}/marker_drift_{delta:+.0f}.json")  # full per-subject results
    results[delta] = {t: {k: res["summary"][t][k] for k in ("mean_snr", "p", "frac_subjects_sig")}
                      for t in ("mlr", "brainstem")}
    print(f"=== marker drift {delta:+.0f} ppm: {json.dumps(results[delta])}", flush=True)
    json.dump(results, open(out, "w"), indent=1)
