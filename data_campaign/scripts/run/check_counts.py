"""
Completeness check after a standardisation (the etard2019 bug class: trials silently lost). Compares the adaptor's
record count (parse(), nothing loaded beyond what the adaptor reads to list trials), the trials in the standardised
table, the neural files on disk, and the hours with dataset.json listening_hours.
usage: check_counts.py <dataset> <download dir> <standardised dir>   (repo from env CNSP_REPO)
Prints one line ending in `-> OK`, or `-> SHORTFALL` (and ` HOURS<80%` when the hours are below 80% of the listed value).
"""
import glob
import inspect
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("CNSP_REPO") or str(Path(__file__).resolve().parents[3]))
from cnsp_datasets.reader import read_dataset  # noqa: E402
from cnsp_datasets.standardise.format_dataset import get_adaptor_class  # noqa: E402

name, dl, std = sys.argv[1:4]
cls = get_adaptor_class(name)
n_rec = sum(1 for _ in cls(download_dir=dl).parse())
df = read_dataset(std)
n_tab = len(df)
n_files = len(glob.glob(os.path.join(std, "sub-*", "**", "*.vhdr"), recursive=True)) + \
    len(glob.glob(os.path.join(std, "sub-*", "**", "*_meg.fif"), recursive=True))
hours = float(df.trial.duration_s.sum()) / 3600
meta_file = Path(inspect.getfile(cls)).parent / "dataset.json"  # also finds datasets of other packages (cnsp_datasets_fau)
lh = json.loads(meta_file.read_text()).get("listening_hours") if meta_file.exists() else None
flag = "OK" if n_rec == n_tab == n_files else "SHORTFALL"
if lh and hours < 0.8 * float(lh):
    flag += " HOURS<80%"
print(f"{name}: records {n_rec}, table {n_tab}, neural files {n_files}, hours {hours:.1f} "
      f"(dataset.json listening_hours {lh}) -> {flag}")
