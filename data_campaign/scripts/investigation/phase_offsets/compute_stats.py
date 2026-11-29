"""
Per-subject TRF statistics for every regressor kind and band (phase_lib.subject_stats), cached per subject:
tmp/review/phase_offsets/stats/<dataset>/<band>/sub-<s>.pkl. With --shifts, also the summed statistics for
stimulus delays (s) for the known-shift recovery test.

    python -I compute_stats.py <dataset> [--shifts] [--n-jobs 2]
"""
import argparse
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from phase_lib import BANDS, R, load_subjects, subject_stats  # noqa: E402

SHIFTS = (0.0, -0.15, -0.1, -0.05, -0.025, -0.01, 0.01, 0.025, 0.05, 0.085, 0.1, 0.15)


def one(sub, dataset, shifts):
    msgs = []
    for bname, band in BANDS.items():
        out = R / "stats" / dataset / bname / f"sub-{sub['subject']}.pkl"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        st, null = subject_stats(sub, band, shifts=shifts)
        res = dict(subject=sub["subject"], trials={k: st[k][0.0] for k in st}, null=null,
                   shift={k: {d: (v["A"].astype(float).sum(0), v["X"].astype(float).sum(0)) for d, v in st[k].items()}
                          for k in st} if len(shifts) > 1 else None,
                   conditions=[t["condition"] for t in sub["trials"]])
        with open(out.with_suffix(".tmp"), "wb") as f:
            pickle.dump(res, f)
        out.with_suffix(".tmp").rename(out)
        msgs.append(bname)
    return f"{sub['subject']}: {msgs}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--shifts", action="store_true")
    p.add_argument("--n-jobs", type=int, default=2)
    a = p.parse_args()
    shifts = SHIFTS if a.shifts else (0.0,)
    with ThreadPoolExecutor(a.n_jobs) as ex:
        for m in ex.map(lambda s: one(s, a.dataset, shifts), load_subjects(a.dataset)):
            print(m, flush=True)


if __name__ == "__main__":
    main()
