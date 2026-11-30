"""
Completeness check after a standardisation (the etard2019 bug class: trials silently lost). Compares the adaptor's
record count (parse(), nothing loaded beyond what the adaptor reads to list trials), the trials in the standardised
table, the neural files on disk (continuous layout: one per recording the records name), and the hours with
dataset.json listening_hours.
usage: check_counts.py <dataset> <download dir> <standardised dir>   (repo from env CNSP_REPO)
Prints one line ending in `-> OK`, or `-> SHORTFALL` (and ` HOURS<80%` when the hours are below 80% of the listed value).
"""
import glob
import inspect
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("CNSP_REPO") or str(Path(__file__).resolve().parents[3]))
from cnsp_datasets.reader import read_dataset  # noqa: E402
from cnsp_datasets.standardise.format_dataset import get_adaptor_class  # noqa: E402

name, dl, std = sys.argv[1:4]
cls = get_adaptor_class(name)
records = list(cls(download_dir=dl).parse())
n_rec = len(records)
df = read_dataset(std)
n_tab = len(df)
# MNE writes recordings over 2 GB as _split-NN_meg.fif files: count each recording once
n_files = len(glob.glob(os.path.join(std, "sub-*", "**", "*.vhdr"), recursive=True)) + \
    len({re.sub(r"_split-\d+", "", f) for f in glob.glob(os.path.join(std, "sub-*", "**", "*_meg.fif"), recursive=True)})
continuous = df.attrs.get("layout") == "continuous"
n_expected = len({(str(r.subject), r.session, r.ns_type, r.recording.key) for r in records}) if continuous else n_rec
hours = float(df.trial.duration_s.sum()) / 3600
meta_file = Path(inspect.getfile(cls)).parent / "dataset.json"  # also finds datasets of other packages (cnsp_datasets_fau)
lh = json.loads(meta_file.read_text()).get("listening_hours") if meta_file.exists() else None
flag = "OK" if n_rec == n_tab and n_files == n_expected else "SHORTFALL"
if lh and hours < 0.8 * float(lh):
    flag += " HOURS<80%"
files = f"neural files {n_files}" + (f" (recordings {n_expected})" if continuous else "")
print(f"{name}: records {n_rec}, table {n_tab}, {files}, hours {hours:.1f} "
      f"(dataset.json listening_hours {lh}) -> {flag}")
