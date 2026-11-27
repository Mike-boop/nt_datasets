"""
Training data for stimulus-response models (e.g. match-mismatch decoders): a standardised dataset ->
a new default-format dataset with
- the neural data resampled safely to one rate (default 512 Hz; never upsampled),
- a gammatone cochleogram per stimulus (default 64 bands, 80 Hz - 8 kHz, 100 frames/s), frame k at k / fs from the
  stimulus onset, which is t = 0 of the trial's neural data,
- sensor positions with every neural file, and where they come from (digitised / template / none).

    python -m cnsp_datasets.preprocess.training <standardised_dir> <out_dir> --sfreq 512 --cochleogram-fs 100 \\
        --bands 64 [--audio-fs 16000] [--subjects 001 002] [--n-jobs 3]

    from cnsp_datasets.preprocess.training import TrainingConfig, prepare_training_dataset
    prepare_training_dataset(std_dir, out_dir, TrainingConfig(sfreq=512, cochleogram_fs=100), n_jobs=3)

The output reads with cnsp_datasets.reader.read_dataset; the cochleogram is the stimulus feature "cochleogram"
(npz: data (bands, frames), fs, center_freqs, bandwidths, band_valid, t0) of each stimulus slot (attended,
ignored, ...: one per stream). The configuration is CnspTraining in dataset_description.json; per-trial details
(resampling filter, sensor positions) are in the provenance; training_report.json and sensor_positions.tsv
summarise the run. Resumable (written trials are skipped). Details and choices: cnsp_datasets/preprocess/README.md.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from cnsp_datasets.preprocess.neural.sensors import SensorPositions
from cnsp_datasets.preprocess.pipeline import ATTEN_DB, PASS_RATIO, Pipeline, Resample, preprocess_dataset
from cnsp_datasets.preprocess.stimulus.cochleogram import Cochleogram
from cnsp_datasets.reader import DefaultSource, read_dataset
from cnsp_datasets.standardise.default_sink import subject_label

log = logging.getLogger(__name__)

NEURAL = ["eeg", "meg", "ieeg"]
TEXT_FEATURES = {"textgrid", "transcript", "text"}
BELOW = ("keep", "skip", "error")


@dataclasses.dataclass
class TrainingConfig:
    """
    sfreq: neural output rate. below_target: a recording below sfreq is kept at its native rate ("keep",
    recorded in its provenance), left out ("skip") or an error. pass_ratio / atten_db: the anti-alias filter of
    every resampling (flat to pass_ratio * new rate, >= atten_db down from the new Nyquist).
    cochleogram_fs: frames per second, or "neural" (= sfreq: band envelopes up to 0.4 * sfreq, e.g. F0 for
    brainstem responses). n_bands, f_min, f_max, compression (power, "log" or None): the cochleogram.
    audio_fs: also keep the audio, resampled to this rate (e.g. 16000 for waveform encoders); None drops it.
    templates: give scalp EEG without positions the matching standard montage (recorded as template).
    """
    sfreq: float = 512
    below_target: str = "keep"
    pass_ratio: float = PASS_RATIO
    atten_db: float = ATTEN_DB
    cochleogram_fs: Any = 100
    n_bands: int = 64
    f_min: float = 80.0
    f_max: float = 8000.0
    compression: Any = 0.3
    audio_fs: Optional[int] = None
    templates: bool = True

    def __post_init__(self):
        if self.below_target not in BELOW:
            raise ValueError(f"below_target must be one of {BELOW}")
        if self.cochleogram_fs != "neural" and float(self.cochleogram_fs) <= 0:
            raise ValueError("cochleogram_fs must be a rate or 'neural'")


def training_pipeline(config: TrainingConfig, cochleogram_fs: float, template: bool = True,
                      other_features: Sequence[str] = (), workers: int = 1) -> Pipeline:
    """The Pipeline of one record: neural Resample + SensorPositions, audio -> Cochleogram (+ resampled audio)."""
    below = "error" if config.below_target == "error" else "keep"
    coch = Cochleogram(fs=cochleogram_fs, n_bands=config.n_bands, f_min=config.f_min, f_max=config.f_max,
                       compression=config.compression, pass_ratio=config.pass_ratio, atten_db=config.atten_db,
                       workers=workers)
    steps = [Resample(config.sfreq, on=NEURAL, below=below, pass_ratio=config.pass_ratio,
                      atten_db=config.atten_db),
             SensorPositions(template=template, on=NEURAL),
             coch.where(keep_input=config.audio_fs is not None)]
    if config.audio_fs is not None:
        steps.append(Resample(config.audio_fs, on="audio", pass_ratio=config.pass_ratio, atten_db=config.atten_db))
    if other_features:  # array features shipped instead of / beside audio (envelopes): on the cochleogram clock
        steps.append(Resample(cochleogram_fs, on=list(other_features), pass_ratio=config.pass_ratio,
                              atten_db=config.atten_db))
    return Pipeline(*steps)


class _Selection:
    """The records of a DefaultSource that pass `keep(record)`."""

    def __init__(self, source, keep):
        self.source, self.keep = source, keep

    def iter_trials(self):
        return (r for r in self.source.iter_trials() if self.keep(r))


def _key(subject, session, run, ns_type) -> tuple:
    return subject_label(subject), int(session), int(run), ns_type


def _wanted(subject, subjects) -> bool:
    return subjects is None or str(subject) in subjects or subject_label(subject) in subjects


def prepare_training_dataset(std_dir, out_dir, config: TrainingConfig | None = None, n_jobs: int = 1,
                             subjects: Optional[Sequence[str]] = None, max_trials: Optional[int] = None,
                             cochleogram_workers: int = 4) -> dict:
    """
    Write the training version of the standardised dataset at std_dir to out_dir (module docstring).
    subjects: original labels or BIDS labels to keep (None: all); max_trials: per subject (pilots).
    n_jobs: worker processes (neural data and stimulus features); cochleogram_workers: threads per cochleogram.
    Returns the report also written to out_dir/training_report.json.
    """
    config = config or TrainingConfig()
    std_dir, out_dir = Path(std_dir).resolve(), Path(out_dir)
    t_start = time.time()
    df = read_dataset(std_dir)
    source_desc = json.loads((std_dir / "dataset_description.json").read_text(encoding="utf-8"))
    subjects = None if subjects is None else {str(s) for s in subjects}

    rows = df["trial"]
    selected = rows[[_wanted(s, subjects) for s in rows["subject"]]]
    if max_trials is not None:
        selected = selected.groupby("subject", group_keys=False).head(max_trials)
    low = selected[selected["sfreq"] < config.sfreq]
    if len(low) and config.below_target == "error":
        raise ValueError(f"{len(low)} recordings below {config.sfreq} Hz (e.g. {low.iloc[0]['neural_path']})")
    if len(low):
        log.warning("%d recordings below %s Hz: %s", len(low), config.sfreq,
                    "left out" if config.below_target == "skip" else "kept at their native rate")
    if config.below_target == "skip":
        selected = selected[selected["sfreq"] >= config.sfreq]
    out_rates = sorted(set(np.minimum(selected["sfreq"], config.sfreq)))
    if config.cochleogram_fs == "neural":
        if len(out_rates) != 1:
            raise ValueError(f"cochleogram_fs='neural' needs one output rate, not {out_rates}")
        coch_fs = float(out_rates[0])
    else:
        coch_fs = float(config.cochleogram_fs)
    keys = {_key(*r) for r in selected[["subject", "session", "run", "ns_type"]].itertuples(index=False)}

    features = pd.read_csv(std_dir / "stimuli.tsv", sep="\t", dtype=str, keep_default_na=False)
    other = sorted(set(features["feature"]) - {"audio"} - TEXT_FEATURES - set(
        features.loc[features["fs"].isin(["", "n/a"]), "feature"]))
    pipes = {t: training_pipeline(config, coch_fs, template=t, other_features=other, workers=cochleogram_workers)
             for t in (True, False)}

    description = {"CnspTraining": {**dataclasses.asdict(config), "cochleogram_fs_hz": coch_fs,
                                    "neural_rates_hz": out_rates,
                                    "selection": {"subjects": sorted(subjects) if subjects else None,
                                                  "max_trials": max_trials, "n_trials": len(keys)}},
                   "SourceDatasets": [{"URL": f"file://{std_dir}",
                                       "Commit": (source_desc.get("GeneratedBy") or [{}])[0].get("Commit")}]}
    _check_resume(out_dir, description["CnspTraining"])
    source = _Selection(DefaultSource(std_dir), lambda r: _key(r.subject, r.session, r.trial, r.ns_type) in keys)
    preprocess_dataset(source, pipes[True], out_dir, n_jobs=n_jobs,
                       dataset_name=source_desc.get("CnspDataset", std_dir.name),
                       metadata=source_desc.get("CnspMetadata"), description=description,
                       pipeline_for=lambda r: pipes[config.templates and r.ns_type == "eeg"])
    report = training_report(out_dir, time.time() - t_start)
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report


def _check_resume(out_dir: Path, training: dict) -> None:
    path = out_dir / "dataset_description.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8")).get("CnspTraining")
        new = json.loads(json.dumps(training, default=str))
        if old is not None and {k: v for k, v in old.items() if k != "selection"} != \
                {k: v for k, v in new.items() if k != "selection"}:
            raise ValueError(f"{out_dir} was written with another training configuration ({old}); use a new "
                             "directory")


def sensor_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trial: where its sensor positions come from (provenance "sensor_positions")."""
    rows = []
    col = ("provenance", "sensor_positions")
    for _, r in df.iterrows():
        sp = json.loads(r[col]) if col in df.columns and isinstance(r[col], str) else {}
        eeg, meg = sp.get("eeg") or {}, sp.get("meg") or {}
        rows.append({"subject": r["trial", "subject"], "session": r["trial", "session"], "run": r["trial", "run"],
                     "ns_type": r["trial", "ns_type"], "eeg_source": eeg.get("source"),
                     "eeg_montage": eeg.get("montage"), "n_eeg": eeg.get("n_eeg"),
                     "n_eeg_positions": eeg.get("n_positions"), "meg_source": meg.get("source"),
                     "n_meg": meg.get("n_meg"), "dev_head_t": meg.get("dev_head_t"),
                     "n_head_shape": meg.get("n_head_shape"), "n_fiducials": meg.get("n_fiducials")})
    return pd.DataFrame(rows)


def _size(paths) -> int:
    return int(sum(Path(p).stat().st_size for p in paths))


def training_report(out_dir, elapsed_s: float | None = None) -> dict:
    """Hours, sizes (bytes) and sensor-position sources of a training dataset; writes sensor_positions.tsv."""
    out_dir = Path(out_dir)
    df = read_dataset(out_dir)
    hours = float(df["trial", "duration_s"].sum() / 3600)
    neural = [f for p in df["trial", "neural_path"] for f in Path(p).parent.glob(Path(p).name.rsplit("_", 1)[0]
                                                                                  + "_*")]
    coch = list((out_dir / "derivatives").rglob("cochleogram/*.npz"))
    audio = list((out_dir / "stimuli").rglob("*.wav")) + list((out_dir / "stimuli").rglob("*.npz"))
    sensors = sensor_table(df)
    sensors.to_csv(out_dir / "sensor_positions.tsv", sep="\t", index=False, na_rep="n/a")
    stim = pd.read_csv(out_dir / "stimuli.tsv", sep="\t", dtype=str)
    coch_rows = stim[stim["feature"] == "cochleogram"]
    coch_hours = float((coch_rows["n_samples"].astype(float) / coch_rows["fs"].astype(float)).sum() / 3600)
    return {
        "n_trials": len(df), "n_subjects": int(df["trial", "subject"].nunique()), "neural_hours": hours,
        "neural_rates_hz": sorted(set(df["trial", "sfreq"])), "neural_bytes": _size(neural),
        "neural_bytes_per_hour": _size(neural) / hours if hours else None,
        "n_stimuli": len(coch_rows), "stimulus_hours": coch_hours, "cochleogram_bytes": _size(coch),
        "cochleogram_bytes_per_stimulus_hour": _size(coch) / coch_hours if coch_hours else None,
        "audio_bytes": _size(audio),
        "eeg_positions": sensors["eeg_source"].value_counts(dropna=True).to_dict(),
        "eeg_montages": sensors["eeg_montage"].value_counts(dropna=True).to_dict(),
        "meg_positions": sensors["meg_source"].value_counts(dropna=True).to_dict(),
        "elapsed_s": elapsed_s, "elapsed_s_per_neural_hour": elapsed_s / hours if elapsed_s and hours else None,
    }


def _rate(value: str):
    return value if value == "neural" else float(value)


def _compression(value: str):
    return None if value.lower() == "none" else value if value == "log" else float(value)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="python -m cnsp_datasets.preprocess.training",
                                description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("standardised_dir")
    p.add_argument("out_dir")
    p.add_argument("--sfreq", type=float, default=512, help="neural output rate (Hz), default 512")
    p.add_argument("--below-target", choices=BELOW, default="keep",
                   help="recordings below --sfreq: keep native rate (default), skip, or error")
    p.add_argument("--cochleogram-fs", type=_rate, default=100, help="frames/s (default 100) or 'neural'")
    p.add_argument("--bands", type=int, default=64, help="cochleogram bands (default 64)")
    p.add_argument("--f-min", type=float, default=80.0)
    p.add_argument("--f-max", type=float, default=8000.0)
    p.add_argument("--compression", type=_compression, default=0.3, help="power (default 0.3), 'log' or 'none'")
    p.add_argument("--audio-fs", type=int, default=None, help="also keep the audio at this rate (e.g. 16000)")
    p.add_argument("--pass-ratio", type=float, default=PASS_RATIO)
    p.add_argument("--atten-db", type=float, default=ATTEN_DB)
    p.add_argument("--no-templates", action="store_true", help="never assign template EEG positions")
    p.add_argument("--subjects", nargs="*", default=None)
    p.add_argument("--max-trials", type=int, default=None, help="per subject (pilots)")
    p.add_argument("--n-jobs", type=int, default=1, help="worker processes")
    p.add_argument("--cochleogram-workers", type=int, default=4, help="threads per cochleogram")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = TrainingConfig(sfreq=a.sfreq, below_target=a.below_target, pass_ratio=a.pass_ratio,
                            atten_db=a.atten_db, cochleogram_fs=a.cochleogram_fs, n_bands=a.bands, f_min=a.f_min,
                            f_max=a.f_max, compression=a.compression, audio_fs=a.audio_fs,
                            templates=not a.no_templates)
    report = prepare_training_dataset(a.standardised_dir, a.out_dir, config, n_jobs=a.n_jobs, subjects=a.subjects,
                                      max_trials=a.max_trials, cochleogram_workers=a.cochleogram_workers)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
