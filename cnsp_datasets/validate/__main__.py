"""
Validate a dataset straight from its adaptor or from a standardised (flat) directory.

    python -m cnsp_datasets.validate weissbart2019 --download-dir DIR --picks eeg --reference average \
        --json cnsp_datasets/datasets/weissbart2019/validation.json --fig-dir <tmp>/weissbart2019/validation
"""
import argparse
import json
import os

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")  # threads otherwise race on ~/.mne/mne-python.json

from cnsp_datasets.reader import ALIGN, open_source
from cnsp_datasets.standardise.format_dataset import get_adaptor_class
from cnsp_datasets.validate import group_by_subject, report, validate


def select(records, ns_type=None, sessions=None, conditions=None):
    """Records of one ns_type, of the given sessions and conditions (comma-separated strings; None: all)."""
    sessions = None if sessions is None else {str(x) for x in sessions.split(",")}
    conditions = None if conditions is None else set(conditions.split(","))
    for r in records:
        if ns_type is not None and r.ns_type != ns_type:
            continue
        if sessions is not None and str(r.session) not in sessions:
            continue
        if conditions is not None and r.condition not in conditions:
            continue
        yield r


def update_offset(old, new, path):
    """Merge the 'trf' offset TRFs of an offset-only run (new) into an existing result (old) and rewrite path."""
    from cnsp_datasets.validate import offset
    from cnsp_datasets.validate.checks import _commit
    by_sub = {str(s["subject"]): s.get("offset_trf") for s in new["subjects"]}
    for s in old["subjects"]:
        if by_sub.get(str(s["subject"])) is not None:
            s["offset_trf"] = by_sub[str(s["subject"])]
    summary = old["summary"]
    summary.setdefault("pre_offset_update", summary.get("offset"))
    summary["offset"] = offset.offsets(old["subjects"])
    old["config"].update(OFFSET_TRF=offset.TRF, OFFSET_TRUST=offset.TRUST)
    old["config"]["offset_update"] = dict(commit=_commit(), n_subjects=sum(v is not None for v in by_sub.values()))
    open(path, "w").write(json.dumps(old, indent=1))
    return old


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--download-dir", help="run the dataset's adaptor on this download")
    src.add_argument("--standardised-dir", help="read a standardised directory (default format, or the legacy flat one)")
    p.add_argument("--first-attended", action="store_true", help="legacy flat dir: first stimulus is attended")
    p.add_argument("--picks", default="eeg", help="channels passed to raw.pick(), e.g. eeg, meg, mag, or EP1,EP2")
    p.add_argument("--reference", default=None, help="'average' or comma-separated channel names")
    p.add_argument("--n-subjects", type=int, default=20, help="pilot size (0: all subjects)")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--tiers", default="low,mlr,brainstem,coherence,coherence_hf,offset",
                   help="comma-separated checks to run (tiers low, mlr, brainstem; and coherence, coherence_hf, "
                        "offset = the 1-15 Hz TRF for the 'trf' offset)")
    p.add_argument("--update-offset", action="store_true",
                   help="only compute the 'trf' offset TRFs (as --tiers offset) and merge them into the existing "
                        "--json (its subjects' offset_trf and summary.offset); nothing else is re-validated. "
                        "Montages with too few channels mapping onto the template (around-ear, cEEGrid) are "
                        "decided from the sidecars and give 'not estimable: montage' without reading the data")
    p.add_argument("--coh-reject-neural", type=float, default=5.0,
                   help="coherence (both): reject windows with neural power above this x the trial median (0: off)")
    p.add_argument("--coh-reject-stim", type=float, default=20.0,
                   help="coherence (both): reject windows with stimulus power above this x the trial median (0: off)")
    p.add_argument("--ns-type", help="only trials of this neural-signal type, e.g. eeg or ear-eeg (two montages per "
                   "subject in separate files are validated separately)")
    p.add_argument("--sessions", help="only these sessions (comma-separated), e.g. 1,2,3 (memory-bound datasets)")
    p.add_argument("--conditions", help="only these conditions (comma-separated), e.g. story")
    p.add_argument("--align", default="drift", choices=ALIGN,
                   help="continuous layout: how trials are sliced from the recordings (reader.ALIGN; default drift, "
                        "as the per-trial layout stores them, so results compare with per-trial validations)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", required=True)
    p.add_argument("--fig-dir")
    p.add_argument("--save-trfs", action="store_true",
                   help="also write each subject's TRFs and coherency to <json stem>_trfs.npz next to the json")
    args = p.parse_args(argv)

    if args.download_dir:
        records = get_adaptor_class(args.dataset)(download_dir=args.download_dir).parse()
    else:
        records = open_source(args.standardised_dir, assume_first_attended=args.first_attended,
                              align=args.align).iter_trials()
    records = select(records, args.ns_type, args.sessions, args.conditions)
    reference = args.reference.split(",") if args.reference and args.reference != "average" else args.reference

    subjects = group_by_subject(records, None if args.update_offset else args.n_subjects or None, args.seed)
    picks = args.picks.split(",") if "," in args.picks else args.picks  # channel lists, e.g. EP1,EP2
    coh = dict(reject_neural=args.coh_reject_neural or None, reject_stim=args.coh_reject_stim or None)
    if args.update_offset:
        old = json.loads(open(args.json).read())
        keep = {str(s["subject"]) for s in old["subjects"]}
        subjects = {k: v for k, v in subjects.items() if str(k) in keep}
        new = validate(subjects, picks, reference, args.n_jobs, args.seed, ["offset"])
        print(json.dumps(update_offset(old, new, args.json)["summary"]["offset"], indent=1)[:4000])
        return
    result = validate(subjects, picks, reference, args.n_jobs, args.seed, args.tiers.split(","), args.save_trfs, coh)
    result["config"].update(dataset=args.dataset, ns_type=args.ns_type, sessions=args.sessions, align=args.align,
                            conditions=args.conditions)
    report.save(result, args.json, args.fig_dir)
    summary = dict(result["summary"])
    for key in ("coherence", "coherence_hf"):  # the spectra are in the json file
        if key in summary:
            summary[key] = {k: v for k, v in summary[key].items() if k != "spectrum"}
    if "low" in summary:
        summary["low"] = {k: v for k, v in summary["low"].items() if k != "grand_trf"}
    if "offset" in summary:  # per-subject lags are in the json file
        summary["offset"] = {m: {t: {k: {x: y for x, y in v.items() if not x.startswith("subjects_")}
                                     if isinstance(v, dict) else v for k, v in r.items()} for t, r in d.items()}
                             for m, d in summary["offset"].items()}
    if "drift" in summary:
        summary["drift"] = {k: v for k, v in summary["drift"].items() if k != "subjects"}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
