"""
Build the offset templates (templates.json) from reference validation runs (validate.offset).

    python -m cnsp_datasets.validate.make_templates \
        accou2023=<R>/accou2023/run2/validation/validation.json \
        schueller2024=<R>/schueller2024/run2/validation/validation.json

Each template is the subject-mean collapsed TRF curve (offset.subject_curve) of one modality, on a regular grid
(1 ms for 'low', 0.1 ms for 'brainstem') over the lags the validator keeps, with the run's reference and picks.
The runs must come from a validator that stores the Hilbert-envelope GFP ('env'), i.e. this version or later.

The multichannel 1-15 Hz EEG template ('trf', offset.trf_offsets) combines several hardware-aligned datasets:

    python -m cnsp_datasets.validate.make_templates --trf eeg_hw \
        accou2023=<json> fuglsang2018=<json> etard2019=<json> rotaru2026=<json>

Each run's subject-mean 'offset_trf' (canonical BioSemi 64 channels that at least half of its subjects have) is
scaled to unit RMS and the runs are averaged (channels that at least half of the runs have). With --trf, the other
entries of the existing templates.json are kept and only this template is (re)written.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from cnsp_datasets.validate.offset import CURVES, OFFSET, TEMPLATES, TRF, subject_curve

NOTES = {
    "accou2023": "EEG, 64 ch BioSemi, average reference; onsets and drift from the hardware trigger/audio copy "
                 "(alignment grade good); 0.5-8 Hz and 30-250 Hz TRFs of all validated subjects",
    "schueller2024": "MEG magnetometers; hardware-verified onsets including the stated 6 ms tube delay (grade "
                     "good); used as the MEG template because EEG and MEG response latencies differ",
    "eeg_hw": "EEG 1-15 Hz multichannel envelope TRF ('trf' offset), average reference, mean of the unit-RMS "
              "subject-mean TRFs of three hardware-aligned datasets: accou2023 (20-subject pilot; hardware trigger and "
              "audio copy, grade good), fuglsang2018 (hardware triggers) and etard2019 (grade good). Chosen over "
              "phase-only regressors and the 0.5-8 Hz GFP template by docs/investigations/offset_check (2026-11-29)",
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


def _half_mean(arrays):
    """nanmean over the first axis, NaN rows (channels) where fewer than half of the arrays have them."""
    a = np.array(arrays)
    m = np.nanmean(a, 0)
    m[np.isfinite(a).all(-1).sum(0) < len(a) / 2] = np.nan
    return m


def build_trf(runs, name):
    """Multichannel 'trf' template from {dataset: validation.json path} (see the module docstring)."""
    import mne
    canon = list(mne.channels.make_standard_montage("biosemi64").ch_names)
    means, sources, lags = [], {}, None
    for ds, path in runs.items():
        result = json.loads(Path(path).read_text())
        recs = [s["offset_trf"] for s in result["subjects"] if s.get("offset_trf", {}).get("trf")]
        if not recs:
            raise ValueError(f"{path}: no subject has an 'offset_trf' (run the validator with the offset check)")
        lags = recs[0]["lags_s"] if lags is None else lags
        if any(r["lags_s"] != lags or r["regressor"] != TRF["regressor"] or r["band"] != list(TRF["band"])
               for r in recs):
            raise ValueError(f"{path}: offset TRFs differ in lags, band or regressor from offset.TRF")
        subs = []
        for r in recs:
            a = np.full((len(canon), len(lags)), np.nan)
            for c, row in zip(r["channels"], r["trf"]):
                a[canon.index(c)] = row
            subs.append(a)
        m = _half_mean(subs)
        means.append(m / np.sqrt(np.nanmean(m ** 2)))
        sources[ds] = dict(path=str(path), n_subjects=len(recs), commit=result["config"].get("commit"))
    tpl = _half_mean(means)
    keep = np.isfinite(tpl).all(1)
    return dict(modality="eeg", made=str(date.today()), picks="eeg", reference="average",
                note=NOTES.get(name, ""), sources=sources,
                trf=dict(channels=[c for c, k in zip(canon, keep) if k], lags_s=lags,
                         trf=np.round(tpl[keep], 6).tolist(), band=list(TRF["band"]), regressor=TRF["regressor"],
                         n_datasets=len(runs)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=path/to/validation.json")
    p.add_argument("--out", default=str(TEMPLATES))
    p.add_argument("--trf", metavar="NAME",
                   help="build one multichannel 'trf' template NAME from all runs and merge it into the templates")
    args = p.parse_args(argv)
    if args.trf:
        out = Path(args.out)
        templates = json.loads(out.read_text()) if out.exists() else {}
        templates[args.trf] = build_trf(dict(r.split("=", 1) for r in args.runs), args.trf)
        out.write_text(json.dumps(templates, indent=1))
        print(args.trf, {k: v["n_subjects"] for k, v in templates[args.trf]["sources"].items()})
        return
    templates = {}
    for run in args.runs:
        name, path = run.split("=", 1)
        templates[name] = build(path, name)
    Path(args.out).write_text(json.dumps(templates, indent=1))
    for name, t in templates.items():
        print(name, t["modality"], {k: t[k]["n_subjects"] for k in CURVES if k in t})


if __name__ == "__main__":
    main()
