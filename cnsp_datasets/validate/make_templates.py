"""
Build the offset templates (templates.json) from reference validation runs (validate.offset).

    python -m cnsp_datasets.validate.make_templates \
        accou2023=<R>/accou2023/run2/validation/validation.json \
        schueller2024=<R>/schueller2024/run2/validation/validation.json

Each template is the subject-mean collapsed TRF curve (offset.subject_curve) of one modality, on a regular grid
(1 ms for 'low', 0.1 ms for 'brainstem') over the lags the validator keeps, with the run's reference and picks.
The runs must come from a validator that stores the Hilbert-envelope GFP ('env'), i.e. this version or later.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from cnsp_datasets.validate.offset import CURVES, OFFSET, TEMPLATES, subject_curve

NOTES = {
    "accou2023": "EEG, 64 ch BioSemi, average reference; onsets and drift from the hardware trigger/audio copy "
                 "(alignment grade good); 0.5-8 Hz and 30-250 Hz TRFs of all validated subjects",
    "schueller2024": "MEG magnetometers; hardware-verified onsets including the stated 6 ms tube delay (grade "
                     "good); used as the MEG template because EEG and MEG response latencies differ",
}


def build(path, name):
    result = json.loads(Path(path).read_text())
    subjects = result["subjects"]
    modality = max({s.get("modality", "eeg") for s in subjects},
                   key=lambda m: sum(s.get("modality", "eeg") == m for s in subjects))
    out = dict(modality=modality, source=str(path), made=str(date.today()), picks=result["config"].get("picks"),
               reference=result["config"].get("reference"), note=NOTES.get(name, ""))
    for tier in CURVES:
        curves = [c for s in subjects if s.get("modality", "eeg") == modality and tier in s
                  for c in [subject_curve(s[tier], tier)] if c is not None]
        if not curves:
            continue
        lo = max(c[0][0] for c in curves)
        hi = min(c[0][-1] for c in curves)
        step = OFFSET[tier]["step"]  # template grid: 1 ms / 0.1 ms
        grid = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
        mean = np.mean([CubicSpline(*c)(grid) for c in curves], 0)
        out[tier] = dict(n_subjects=len(curves), lags_s=np.round(grid, 6).tolist(),
                         curve=np.round(mean, 5).tolist())
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=path/to/validation.json")
    p.add_argument("--out", default=str(TEMPLATES))
    args = p.parse_args(argv)
    templates = {}
    for run in args.runs:
        name, path = run.split("=", 1)
        templates[name] = build(path, name)
    Path(args.out).write_text(json.dumps(templates, indent=1))
    for name, t in templates.items():
        print(name, t["modality"], {k: t[k]["n_subjects"] for k in CURVES if k in t})


if __name__ == "__main__":
    main()
