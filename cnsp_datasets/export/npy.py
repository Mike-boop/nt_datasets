"""
Numpy export of a standardised dataset for deep-learning training (2026-11-30): plain float16 arrays, one file per
trial (neural) and one per unique stimulus (gammatone envelopes), with tables and JSON sidecars.

    python -m cnsp_datasets.export.npy <standardised_dir> <out_dir> [--sfreq 128] [--stim-fs 512] [--n-jobs 2]

Layout of out_dir:
- neural/sub-<s>_ses-<ses>_run-<r>_<ns_type>.npy: float16 (channels, samples) at `sfreq` (pipeline.Resample: safe
  zero-phase resampler, never upsampled), encoded per channel (encode_f16); one montage per file. Bad channels stay
  in the data. neural/<same>.json: fs, channel names/types/units/positions, bads, the float32 offset/slope/scale to
  recover SI units, annotations (s from the trial start), the resampling and the measured float16 error.
- stimuli/<stim_id>_gammatone.npy: float16 (bands, frames) at `stim_fs`: Cochleogram with compression None (linear
  envelope; apply a power law downstream to max(x, 0)) with the per-band group delay compensated
  (compensate_delay="group"), divided by one scale per stimulus (its max |x|; stimuli.json). Not clipped: at 512
  frames/s the low bands keep their rectified fine structure (F0, 2 x CF < 205 Hz), which dips below 0.
- trials.tsv: one row per trial (subject, session, run, ns_type, file, n_samples, fs, condition and factors, per
  stimulus slot (attended, ignored, ...) its stimulus id, file, onset (s, relative to the trial) and duration,
  bads, the source provenance fields prefixed prov_, float16 error).
- channels_<ns_type>.json: the distinct channel sets of a montage (names, types, units, positions, their source)
  and, per file, its set and bads. stimuli.json: rate, centre frequencies, bandwidths, per-band delays (group
  delay compensated, envelope peak, formula), per stimulus its scale, frames, audio rate, error.
- dataset.json: provenance (repository commit, configuration, source dataset and commit, alignment grade and
  notes, corrections); export_report.json: hours, bytes, error summary.

Frame k of a stimulus is at neural time onset + k / stim_fs of its trial (onset from trials.tsv, usually 0).
Resumable: a trial or stimulus whose sidecar exists is skipped; the tables are rebuilt from the sidecars.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import mne
import numpy as np
import pandas as pd
from mne.io.constants import FIFF

from cnsp_datasets.preprocess.neural.sensors import SensorPositions
from cnsp_datasets.preprocess.pipeline import ATTEN_DB, PASS_RATIO, Resample, _bounded_map
from cnsp_datasets.preprocess.stimulus.cochleogram import Cochleogram
from cnsp_datasets.preprocess.stimulus.envelope import _erb_width
from cnsp_datasets.reader import load_feature, load_neural, read_dataset, stimulus_slots
from cnsp_datasets.standardise.default_sink import subject_label

log = logging.getLogger(__name__)

DROP_TYPES = {"stim", "chpi", "syst", "ias", "exci", "dipole", "gof"}  # not signals: left out of the arrays
MAX_SD = 30000.0  # encode_f16: the scale is raised so that no sample exceeds this many scales (float16 max 65504)
F16_TINY = float(np.finfo(np.float16).tiny)  # smallest normal float16 (6.1e-5)
UNITS = {FIFF.FIFF_UNIT_V: "V", FIFF.FIFF_UNIT_T: "T", FIFF.FIFF_UNIT_T_M: "T/m"}


@dataclasses.dataclass
class ExportConfig:
    """sfreq: neural rate (never upsampled); stim_fs, n_bands, f_min, f_max, compensate_delay: gammatone envelope."""
    sfreq: float = 128
    stim_fs: float = 512
    n_bands: int = 64
    f_min: float = 80.0
    f_max: float = 8000.0
    compensate_delay: Optional[str] = "group"
    pass_ratio: float = PASS_RATIO
    atten_db: float = ATTEN_DB
    templates: bool = True


# ---------------------------------------------------------------------------------------------------------------
# float16 encoding
# ---------------------------------------------------------------------------------------------------------------

def encode_f16(x: np.ndarray, fs: float) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    (channels, samples) -> float16 array and float32 {"offset", "slope", "scale"} per channel, such that
    x ~ stored * scale + offset + slope * t (t = k / fs, s): each channel minus its least-squares line (removes DC
    offsets and linear drift, which would swamp float16's 11-bit precision) divided by its robust SD (1.4826 MAD),
    raised where needed so that |stored| <= MAX_SD (no overflow); flat channels get scale 1.
    """
    x = np.asarray(x, dtype=np.float64)
    t = np.arange(x.shape[1]) / fs
    tc = t - t.mean()
    denom = float(tc @ tc) or 1.0
    slope = ((x @ tc) / denom).astype(np.float32)
    offset = (x.mean(1) - slope * t.mean()).astype(np.float32)
    r = x - offset[:, None] - slope[:, None].astype(np.float64) * t
    med = np.median(r, axis=1, keepdims=True)
    scale = 1.4826 * np.median(np.abs(r - med), axis=1)
    scale = np.maximum(scale, np.abs(r).max(1, initial=0.0) / MAX_SD)
    scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
    return (r / scale[:, None]).astype(np.float16), {"offset": offset, "slope": slope, "scale": scale}


def decode_f16(stored: np.ndarray, params: Dict[str, Any], fs: float) -> np.ndarray:
    """The float64 signal (SI units) of an encode_f16 array; params as in the sidecar (lists or arrays)."""
    p = {k: np.asarray(params[k], dtype=np.float32).astype(np.float64)[:, None] for k in ("offset", "slope", "scale")}
    t = np.arange(stored.shape[1]) / fs
    return stored.astype(np.float64) * p["scale"] + p["offset"] + p["slope"] * t


def f16_error(x: np.ndarray, stored: np.ndarray, params: dict, fs: float) -> Dict[str, Any]:
    """Reconstruction error per channel: RMS(error) / RMS(detrended signal) and RMS(error) / scale (robust SD)."""
    x = np.asarray(x, dtype=np.float64)
    err = np.sqrt(np.mean((decode_f16(stored, params, fs) - x) ** 2, axis=1))
    detrended = stored.astype(np.float64) * np.asarray(params["scale"], np.float64)[:, None]
    rms = np.sqrt(np.mean(detrended ** 2, axis=1))
    ok = rms > 0
    rel = err[ok] / rms[ok]
    return {"rel_rms_median": float(np.median(rel)) if ok.any() else 0.0,
            "rel_rms_max": float(rel.max()) if ok.any() else 0.0,
            "err_over_robust_sd_max": float((err / np.asarray(params["scale"], np.float64)).max(initial=0.0)),
            "n_flat": int((~ok).sum())}


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------

def stim_id(name: str) -> str:
    """A file-name-safe stimulus id."""
    return re.sub(r"[^A-Za-z0-9.-]+", "_", str(name)).strip("_")


def trial_base(row) -> str:
    """sub-<s>_ses-<ses>_run-<r>_<ns_type> of a read_dataset row (acq added when set)."""
    acq = row["trial", "acq"] if ("trial", "acq") in row.index else None
    acq = f"_acq-{acq}" if isinstance(acq, str) and acq else ""
    return (f"sub-{subject_label(row['trial', 'subject'])}_ses-{int(row['trial', 'session']):03d}"
            f"_run-{int(row['trial', 'run']):03d}{acq}_{row['trial', 'ns_type']}")


def _loader(row):
    onset = row.get(("trial", "onset_s"))
    if onset is None or pd.isna(onset):
        return partial(load_neural, row["trial", "neural_path"])
    return partial(load_neural, row["trial", "neural_path"], trial=int(row["trial", "run"]))


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _f32(a) -> List[float]:
    """float32 values as JSON floats (shortest repr that round-trips to the same float32)."""
    return [float(np.format_float_positional(v, unique=True, trim="-")) for v in np.asarray(a, np.float32)]


def _channels(raw: mne.io.BaseRaw, picks) -> Dict[str, Any]:
    chs = [raw.info["chs"][i] for i in picks]
    types = raw.get_channel_types(picks=picks)
    pos = []
    for ch, kind in zip(chs, types):
        loc = np.asarray(ch["loc"], float)
        ok = np.isfinite(loc[:3]).all() and np.any(loc[:3] != 0)
        if not ok:
            pos.append(None)
        elif kind in ("mag", "grad", "ref_meg"):
            pos.append(np.round(loc[:12], 7).tolist())  # device frame: position + coil orientation (ex, ey, ez)
        else:
            pos.append(np.round(loc[:3], 7).tolist())  # head frame (m)
    return {"names": [ch["ch_name"] for ch in chs], "types": types,
            "units": [UNITS.get(ch["unit"], "n/a") for ch in chs], "positions": pos}


def _annotations(raw: mne.io.BaseRaw) -> List[dict]:
    a = raw.annotations
    shift = raw.first_time if a.orig_time is not None else 0.0
    return [{"onset": round(float(o - shift), 6), "duration": round(float(d), 6), "description": str(s)}
            for o, d, s in zip(a.onset, a.duration, a.description)]


# ---------------------------------------------------------------------------------------------------------------
# trials and stimuli (worker functions)
# ---------------------------------------------------------------------------------------------------------------

def export_trial(job: dict) -> dict:
    """Resample, encode and write one trial (job: loader, base, out_dir, config, template); returns the sidecar."""
    cfg: ExportConfig = job["config"]
    out = Path(job["out_dir"]) / "neural"
    raw = job["loader"]()
    raw = Resample(cfg.sfreq, below="keep", pass_ratio=cfg.pass_ratio, atten_db=cfg.atten_db).run_neural(raw)
    raw = SensorPositions(template=job["template"]).run_neural(raw)
    types = raw.get_channel_types()
    picks = [i for i, t in enumerate(types) if t not in DROP_TYPES]
    fs = float(raw.info["sfreq"])
    x = raw.get_data(picks=picks)
    stored, params = encode_f16(x, fs)
    prov = json.loads(raw.info.get("description") or "{}")
    sidecar = {
        "file": f"neural/{job['base']}.npy", "fs": fs, "n_samples": int(stored.shape[1]),
        "n_channels": len(picks), "dtype": "float16", "ns_type": job["ns_type"],
        "encoding": "x = stored * scale + offset + slope * t, t = k / fs (s), per channel, SI units",
        "offset": _f32(params["offset"]), "slope": _f32(params["slope"]), "scale": _f32(params["scale"]),
        "error": f16_error(x, stored, params, fs), "bads": list(raw.info["bads"]),
        "channels": _channels(raw, picks), "annotations": _annotations(raw),
        "dropped_channels": [raw.ch_names[i] for i in range(len(types)) if i not in set(picks)],
        "resampling": prov.get("resampling"), "sensor_positions": prov.get("sensor_positions"),
        "dev_head_t": raw.info["dev_head_t"]["trans"].tolist() if raw.info.get("dev_head_t") is not None
        and len(mne.pick_types(raw.info, meg=True, ref_meg=True, exclude=[])) else None,
    }
    _save_npy(out / f"{job['base']}.npy", stored)
    _write_json(out / f"{job['base']}.json", sidecar)
    return sidecar


def _cochleogram(cfg: ExportConfig, workers: int) -> Cochleogram:
    return Cochleogram(fs=cfg.stim_fs, n_bands=cfg.n_bands, f_min=cfg.f_min, f_max=cfg.f_max, compression=None,
                       pass_ratio=cfg.pass_ratio, atten_db=cfg.atten_db, workers=workers,
                       compensate_delay=cfg.compensate_delay)


def export_stimulus(job: dict) -> dict:
    """Gammatone envelope of one stimulus (job: sid, name, path, out_dir, config, workers); returns the sidecar."""
    cfg: ExportConfig = job["config"]
    audio = load_feature(job["path"])
    c = _cochleogram(cfg, job["workers"])
    res = c.run(audio)
    data = res["data"].astype(np.float64)
    scale = np.float32(np.abs(data).max(initial=0.0) or 1.0)
    stored = (data / scale).astype(np.float16)
    back = stored.astype(np.float64) * scale
    rms = np.sqrt(np.mean(data ** 2)) or 1.0
    valid = np.asarray(res["band_valid"])
    sidecar = {
        "id": job["sid"], "name": job["name"], "file": f"stimuli/{job['sid']}_gammatone.npy",
        "fs": float(cfg.stim_fs), "n_frames": int(stored.shape[1]), "audio_fs": float(audio["fs"]),
        "audio_samples": int(np.atleast_2d(audio["data"]).shape[-1]), "audio_channels": res["audio_channels"],
        "scale": float(scale), "band_valid": np.asarray(res["band_valid"]).tolist(),
        "delays_applied_s": np.round(res["delays_s"], 9).tolist(),
        "min": float(stored.min(initial=0.0)),
        "frac_negative": float(np.mean(stored[valid] < 0)) if valid.any() else 0.0,
        "error": {"rel_rms": float(np.sqrt(np.mean((back - data) ** 2)) / rms),
                  "frac_subnormal": float(np.mean((stored != 0) & (np.abs(stored) < F16_TINY)))},
    }
    out = Path(job["out_dir"]) / "stimuli"
    _save_npy(out / f"{job['sid']}_gammatone.npy", stored)
    _write_json(out / f"{job['sid']}_gammatone.json", sidecar)
    return sidecar


def _run(fn, job):
    """Worker wrapper: (job key, result or the exception's text)."""
    try:
        return fn(job)
    except Exception as exc:  # noqa: BLE001 (reported by the caller)
        log.exception("failed: %s", job.get("base") or job.get("sid"))
        return exc


# ---------------------------------------------------------------------------------------------------------------
# a dataset
# ---------------------------------------------------------------------------------------------------------------

def _stimulus_jobs(df: pd.DataFrame) -> Dict[str, dict]:
    """{stim id: {sid, name, path}} of every stimulus with audio. The id is the stimulus name, or, when one name has
    several audio files (varano2022: stimuli/audio/F09.wav and stimuli/visual/F09.wav), <folder>_<name> for each."""
    paths: Dict[str, set] = {}
    for slot in stimulus_slots(df):
        if (slot, "audio") in df.columns:
            for name, path in df[[(slot, "name"), (slot, "audio")]].dropna().itertuples(index=False):
                paths.setdefault(str(name), set()).add(str(Path(path)))
    stims: Dict[str, dict] = {}
    for name, files in paths.items():
        for path in sorted(files):
            sid = stim_id(name if len(files) == 1 else f"{Path(path).parent.name}_{name}")
            if sid in stims:
                raise ValueError(f"stimulus id {sid} for two audio files: {stims[sid]['path']}, {path}")
            stims[sid] = {"sid": sid, "name": name, "path": path}
    return stims


def _repo_commit() -> dict:
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"path": str(root), "commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status) if status is not None else None}


def export_dataset(std_dir, out_dir, config: ExportConfig | None = None, n_jobs: int = 1, stim_workers: int = 2,
                   subjects=None, max_trials: Optional[int] = None, extra: Optional[dict] = None) -> dict:
    """
    Export the standardised dataset at std_dir to out_dir (module docstring). n_jobs worker processes (trials, and
    stimuli with stim_workers threads each); subjects / max_trials select a pilot; extra: fields added to
    dataset.json (alignment grade, notes). Returns the report (also export_report.json). Raises at the end if any
    trial or stimulus failed (the others are written).
    """
    cfg = config or ExportConfig()
    std_dir, out_dir = Path(std_dir).resolve(), Path(out_dir)
    t0 = time.time()
    (out_dir / "neural").mkdir(parents=True, exist_ok=True)
    (out_dir / "stimuli").mkdir(parents=True, exist_ok=True)
    _check_config(out_dir, cfg)
    df = read_dataset(std_dir)
    if subjects is not None:
        keep = {str(s) for s in subjects}
        df = df[[str(s) in keep or subject_label(s) in keep for s in df["trial", "subject"]]]
    if max_trials is not None:
        df = df.groupby(("trial", "subject"), group_keys=False).head(max_trials)
    df = df.reset_index(drop=True)
    bases = [trial_base(r) for _, r in df.iterrows()]
    if len(set(bases)) != len(bases):
        raise ValueError("trial file names are not unique (subject, session, run, acq, ns_type)")

    stims = _stimulus_jobs(df)
    s_jobs = [{**s, "out_dir": str(out_dir), "config": cfg, "workers": stim_workers} for s in stims.values()
              if not (out_dir / "stimuli" / f"{s['sid']}_gammatone.json").exists()]
    t_jobs = [{"loader": _loader(r), "base": b, "ns_type": r["trial", "ns_type"], "out_dir": str(out_dir),
               "config": cfg, "template": cfg.templates and r["trial", "ns_type"] == "eeg"}
              for (_, r), b in zip(df.iterrows(), bases) if not (out_dir / "neural" / f"{b}.json").exists()]
    log.info("%s: %d trials (%d to do), %d stimuli (%d to do)", out_dir.name, len(df), len(t_jobs), len(stims),
             len(s_jobs))
    failed = []
    for fn, jobs in ((export_stimulus, s_jobs), (export_trial, t_jobs)):
        if n_jobs == 1:
            results = ((j, _run(fn, j)) for j in jobs)
        else:
            pool = ProcessPoolExecutor(max_workers=n_jobs)
            results = _bounded_map(pool, partial(_run, fn), jobs, n_jobs + 1)
        for i, (job, res) in enumerate(results):
            key = job.get("base") or job.get("sid")
            if isinstance(res, BaseException):
                failed.append(f"{key}: {res!r}")
            else:
                log.info("%s %d/%d done", key, i + 1, len(jobs))
        if n_jobs != 1:
            pool.shutdown()
    report = finalize(std_dir, out_dir, df, bases, stims, cfg, extra, time.time() - t0)
    if failed:
        (out_dir / "FAILED.txt").write_text("\n".join(failed) + "\n", encoding="utf-8")
        raise RuntimeError(f"{len(failed)} trials/stimuli failed: {failed[:3]}")
    (out_dir / "FAILED.txt").unlink(missing_ok=True)
    return report


def _check_config(out_dir: Path, cfg: ExportConfig) -> None:
    path = out_dir / "dataset.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8")).get("config")
        if old is not None and old != json.loads(json.dumps(dataclasses.asdict(cfg))):
            raise ValueError(f"{out_dir} was exported with another configuration ({old}); use a new directory")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _trials_table(df: pd.DataFrame, bases: List[str], sidecars: Dict[str, dict],
                  sids: Dict[str, str]) -> pd.DataFrame:
    """One row per exported trial; sids maps an audio path to its stimulus id (_stimulus_jobs)."""
    rows = []
    slots = stimulus_slots(df)
    for (_, r), base in zip(df.iterrows(), bases):
        sc = sidecars.get(base)
        if sc is None:
            continue
        t = r["trial"]
        row = {"subject": t["subject"], "session": int(t["session"]), "run": int(t["run"]),
               "ns_type": t["ns_type"], "datatype": t["datatype"], "task": t["task"], "file": sc["file"],
               "n_samples": sc["n_samples"], "fs": sc["fs"], "n_channels": sc["n_channels"],
               "duration_s": sc["n_samples"] / sc["fs"], "channels_file": f"channels_{t['ns_type']}.json",
               "channel_set": sc.get("channel_set"), "bads": json.dumps(sc["bads"]),
               "n_annotations": len(sc["annotations"]), "condition": r["condition", "label"]}
        row.update({f"cond_{k}": v for k, v in r["condition"].items() if k != "label"})
        for slot in slots:
            name = r.get((slot, "name"))
            if name is None or pd.isna(name):
                continue
            has_audio = (slot, "audio") in r.index and isinstance(r[slot, "audio"], (str, Path))
            sid = sids.get(str(Path(r[slot, "audio"]))) if has_audio else None
            sid = sid or stim_id(name)
            row.update({f"{slot}_stim": sid, f"{slot}_onset": r.get((slot, "onset")),
                        f"{slot}_duration": r.get((slot, "duration")),
                        f"{slot}_file": f"stimuli/{sid}_gammatone.npy" if has_audio else None})
        if "provenance" in r.index.get_level_values(0):
            row.update({f"prov_{k}": v for k, v in r["provenance"].items()})
        if "onset_s" in t.index and pd.notna(t.get("onset_s")):
            row["recording_onset_s"] = t["onset_s"]
        row.update({"f16_rel_rms_median": sc["error"]["rel_rms_median"], "f16_rel_rms_max": sc["error"]["rel_rms_max"]})
        rows.append(row)
    return pd.DataFrame(rows)


def _channel_files(sidecars: Dict[str, dict]) -> Dict[str, dict]:
    """channels_<ns_type>.json contents: distinct channel sets per montage, and each file's set and bads."""
    out: Dict[str, dict] = {}
    for base, sc in sorted(sidecars.items()):
        ns = sc["ns_type"]
        m = out.setdefault(ns, {"ns_type": ns, "sets": {}, "files": {}})
        key = json.dumps(sc["channels"], sort_keys=True)
        set_id = next((k for k, v in m["sets"].items() if json.dumps(v["channels"], sort_keys=True) == key), None)
        if set_id is None:
            set_id = f"set-{len(m['sets']) + 1:02d}"
            m["sets"][set_id] = {"channels": sc["channels"], "sensor_positions": sc.get("sensor_positions")}
        m["files"][sc["file"]] = {"set": set_id, "bads": sc["bads"]}
        sc["channel_set"] = set_id
    for m in out.values():
        m["position_frame"] = ("EEG: head frame (m), x/y/z; MEG/ref: device frame (m), position + coil "
                               "orientation ex, ey, ez (MNE loc[:12]); dev_head_t per file in its sidecar")
    return out


def _band_table(cfg: ExportConfig, audio_fs: float) -> dict:
    c = _cochleogram(cfg, 1)
    bw = c.bandwidths()
    return {"center_freqs_hz": c.center_freqs().tolist(), "bandwidths_hz": bw.tolist(),
            "group_delay_s": c.delays(audio_fs, "group").tolist(),
            "envelope_peak_s": c.delays(audio_fs, "peak").tolist(),
            "formula_peak_s": (3 / (2 * np.pi * bw)).tolist(),
            "formula_group_s": (c.order / (2 * np.pi * bw)).tolist(),
            "erb_hz": _erb_width(c.center_freqs()).tolist(), "audio_fs_of_delays": audio_fs}


def finalize(std_dir: Path, out_dir: Path, df: pd.DataFrame, bases: List[str], stims: Dict[str, dict],
             cfg: ExportConfig, extra: Optional[dict], elapsed: float) -> dict:
    """Rebuild trials.tsv, channels_*.json, stimuli.json, dataset.json and export_report.json from the sidecars."""
    sidecars = {b: sc for b in bases if (sc := _read_json(out_dir / "neural" / f"{b}.json")) is not None}
    for ns, content in _channel_files(sidecars).items():
        _write_json(out_dir / f"channels_{ns}.json", content)
    table = _trials_table(df, bases, sidecars, {s["path"]: k for k, s in stims.items()})
    table.to_csv(out_dir / "trials.tsv", sep="\t", index=False, na_rep="n/a")
    stim_sc = {s: sc for s in stims if (sc := _read_json(out_dir / "stimuli" / f"{s}_gammatone.json"))}
    audio_rates = sorted({sc["audio_fs"] for sc in stim_sc.values()})
    _write_json(out_dir / "stimuli.json", {
        "feature": "gammatone envelope, linear (no compression), per-band delay compensated",
        "fs": cfg.stim_fs, "n_bands": cfg.n_bands, "f_min": cfg.f_min, "f_max": cfg.f_max,
        "filter": "4th-order gammatone, bandwidth 1.019 ERB (Glasberg & Moore), exact IIR, 0 dB at CF; "
                  "half-wave rectified; zero-phase Kaiser anti-alias resampling (flat to 0.4 fs)",
        "delay_compensation": f"{cfg.compensate_delay}: each band advanced by its group delay at CF measured on "
                              "the filter at the audio rate (whole audio samples; delays_applied_s per stimulus)",
        "encoding": "physical (linear envelope, audio full scale) = stored * scale (per stimulus); band-limited "
                    "rectified signal, so slightly negative in places (not clipped): power law on max(x, 0)",
        "bands": _band_table(cfg, audio_rates[0] if audio_rates else 44100.0),
        "audio_rates_hz": audio_rates, "stimuli": stim_sc,
        "missing_audio": sorted(set(stimulus_names(df)) - {s["name"] for s in stims.values()})})
    source = _read_json(std_dir / "dataset_description.json") or {}
    _write_json(out_dir / "dataset.json", {
        "dataset": source.get("CnspDataset", std_dir.name),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "repository": _repo_commit(),
        "config": dataclasses.asdict(cfg),
        "source": {"path": str(std_dir), "generated_by": source.get("GeneratedBy"),
                   "layout": source.get("CnspLayout") or "trial"},
        "metadata": source.get("CnspMetadata"), "corrections": _corrections(df),
        "neural_encoding": "float16 per channel: x = stored * scale + offset + slope * t (sidecar, float32)",
        **(extra or {})})
    errs = table[["f16_rel_rms_median", "f16_rel_rms_max"]] if len(table) else None
    neural_bytes = sum((out_dir / "neural" / f"{b}.npy").stat().st_size for b in sidecars)
    report = {
        "n_trials": len(sidecars), "n_trials_source": len(df), "n_stimuli": len(stim_sc),
        "neural_hours": float(table["duration_s"].sum() / 3600) if len(table) else 0.0,
        "neural_bytes": neural_bytes,
        "stimulus_bytes": sum((out_dir / "stimuli" / f"{s}_gammatone.npy").stat().st_size for s in stim_sc),
        "f16_neural_rel_rms_median": float(errs["f16_rel_rms_median"].median()) if errs is not None else None,
        "f16_neural_rel_rms_max": float(errs["f16_rel_rms_max"].max()) if errs is not None else None,
        "f16_stimulus_rel_rms_max": max((sc["error"]["rel_rms"] for sc in stim_sc.values()), default=None),
        "elapsed_s": elapsed}
    _write_json(out_dir / "export_report.json", report)
    return report


def stimulus_names(df: pd.DataFrame) -> List[str]:
    return sorted({n for slot in stimulus_slots(df) for n in df[slot, "name"].dropna()})


def _corrections(df: pd.DataFrame) -> dict:
    """Alignment provenance summarised over trials: value counts of the method fields, drift corrections."""
    if "provenance" not in df.columns.get_level_values(0):
        return {}
    prov = df["provenance"]
    out = {}
    for col in ("alignment_method", "alignment", "trigger_type", "validation_tier"):
        if col in prov:
            out[col] = prov[col].astype(str).value_counts().head(10).to_dict()
    for col in [c for c in prov.columns if "drift" in c or "offset" in c or "delay" in c]:
        values = pd.to_numeric(prov[col], errors="coerce")
        if values.notna().any():
            out[col] = {"n": int(values.notna().sum()), "median": float(values.median()),
                        "min": float(values.min()), "max": float(values.max())}
    return out


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="python -m cnsp_datasets.export.npy", description=__doc__.split("\n\n")[0])
    p.add_argument("standardised_dir")
    p.add_argument("out_dir")
    p.add_argument("--sfreq", type=float, default=128)
    p.add_argument("--stim-fs", type=float, default=512)
    p.add_argument("--bands", type=int, default=64)
    p.add_argument("--no-delay-compensation", action="store_true")
    p.add_argument("--subjects", nargs="*", default=None)
    p.add_argument("--max-trials", type=int, default=None)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--stim-workers", type=int, default=2, help="threads per gammatone filterbank")
    p.add_argument("--extra", default=None, help="JSON object added to dataset.json (grade, notes)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = ExportConfig(sfreq=a.sfreq, stim_fs=a.stim_fs, n_bands=a.bands,
                       compensate_delay=None if a.no_delay_compensation else "group")
    report = export_dataset(a.standardised_dir, a.out_dir, cfg, n_jobs=a.n_jobs, stim_workers=a.stim_workers,
                            subjects=a.subjects, max_trials=a.max_trials,
                            extra=json.loads(a.extra) if a.extra else None)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
