"""
Cache per subject, for the phase-only-regressor study (2026-11-28): the validator's neural loading (EEG picks,
average reference, bads interpolated) resampled to 128 Hz but NOT band-passed (float32, V), the channel positions,
and the attended stimulus's Hilbert envelope at 128 Hz (validator steps). Any band is applied at analysis time.

    python -I extract_pw.py <dataset> <standardised dir | download dir> [--adaptor] [--n-subjects N] [--n-jobs J]

Writes tmp/review/phase_offsets/cache/<dataset>/sub-<s>.pkl (resumable: existing files are skipped).
"""
import argparse
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repository (study ran on branch phase-offsets)

import numpy as np  # noqa: E402

import cnsp_datasets  # noqa: E402
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.standardise.format_dataset import get_adaptor_class  # noqa: E402
from cnsp_datasets.validate.checks import _subject_bads  # noqa: E402
from cnsp_datasets.validate.load import group_by_subject, load_neural, pick_stimulus, resampled, stimulus_feature  # noqa: E402

OUT = Path(os.environ.get("CNSP_REVIEW", "/data_storage/gu08wuvu/datasets/tmp/review")) / "phase_offsets" / "cache"
FS = 128


def one_subject(subject, records, out, cache):
    path = out / f"sub-{subject}.pkl"
    if path.exists():
        return f"{subject}: cached"
    bads = _subject_bads(records)
    trials = []
    for rec in records:
        stim = pick_stimulus(rec)
        if stim is None:
            continue
        try:
            raw = load_neural(rec, "eeg", "average", subject_bads=bads)
            x, fs = resampled(raw, FS)
            env = stimulus_feature(stim, "low", fs, cache)
            pos = {c["ch_name"]: np.asarray(c["loc"][:3], float) for c in raw.info["chs"]}
            trials.append(dict(session=rec.session, trial=rec.trial, condition=rec.condition, ch_names=raw.ch_names,
                               pos=pos, fs=fs, x=x.astype(np.float32), env=env.astype(np.float32),
                               stim_name=stim.name))
        except Exception as e:  # noqa: BLE001
            print(f"{subject} trial {rec.trial}: {type(e).__name__}: {e}", flush=True)
    with open(path.with_suffix(".tmp"), "wb") as f:
        pickle.dump(dict(subject=subject, trials=trials), f)
    path.with_suffix(".tmp").rename(path)
    return f"{subject}: {len(trials)} trials"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("source")
    p.add_argument("--adaptor", action="store_true", help="source is a download dir for the dataset's adaptor")
    p.add_argument("--n-subjects", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=2)
    args = p.parse_args()
    out = OUT / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    if args.adaptor:
        records = get_adaptor_class(args.dataset)(download_dir=args.source).parse()
    else:
        records = open_source(args.source).iter_trials()
    records = (r for r in records if r.ns_type == "eeg")
    subjects = group_by_subject(records, args.n_subjects or None)
    print(args.dataset, "subjects", list(subjects), flush=True)
    cache = {}
    with ThreadPoolExecutor(args.n_jobs) as ex:
        for msg in ex.map(lambda kv: one_subject(kv[0], kv[1], out, cache), subjects.items()):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
