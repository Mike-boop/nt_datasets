"""Validate LibriBrain sub-0 trials after Maxwell filtering (tSSS) applied in the validation only.

usage: validate_sss.py <download dir> <out dir> <python filter on record r> [n_jobs]
Per trial: bad channels from find_bad_channels_maxwell (first 120 s), then maxwell_filter with the scanner's
fine-calibration and cross-talk files (LibriBrain/metadata/neo), tSSS 10 s, origin fitted to the head shape.
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
import mne
from cnsp_datasets.standardise.format_dataset import get_adaptor_class
from cnsp_datasets.validate import group_by_subject, report, validate

ddir, out, flt = sys.argv[1:4]
n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
NEO = f"{ddir}/LibriBrain/metadata/neo"


def with_sss(fn):
    def _loader():
        raw = fn()
        head = raw.copy().crop(0, min(120, raw.times[-1]))
        noisy, flat = mne.preprocessing.find_bad_channels_maxwell(
            head, calibration=f"{NEO}/sss_cal.dat", cross_talk=f"{NEO}/ct_sparse.fif", verbose="ERROR")[:2]
        raw.info["bads"] = noisy + flat
        print(f"  bads {raw.info['bads']}", flush=True)
        return mne.preprocessing.maxwell_filter(raw, calibration=f"{NEO}/sss_cal.dat",
                                                cross_talk=f"{NEO}/ct_sparse.fif", st_duration=10,
                                                origin="auto", coord_frame="head", verbose="ERROR")
    return _loader


records = [r for r in get_adaptor_class("libribrain100")(download_dir=ddir).parse()
           if eval(flt, {}, {"r": r}) and any(s.feature_name == "audio" for s in r.stimulus)]
for r in records:
    r.neural_data_fn = with_sss(r.neural_data_fn)
print(len(records), "trials", flush=True)
os.makedirs(out, exist_ok=True)
res = validate(group_by_subject(records, None, 0), "meg", None, n_jobs, 0, ["low", "mlr", "brainstem"])
res["config"].update(dataset="libribrain100", filter=flt, preprocessing="tSSS 10 s in the validation only")
report.save(res, f"{out}/validation.json", out)
print(json.dumps(res["summary"], indent=1))
