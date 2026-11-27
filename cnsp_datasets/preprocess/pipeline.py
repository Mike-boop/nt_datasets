"""
Ordered, lazy preprocessing of TrialRecords: one list of steps for the neural data and the stimulus features.

    from cnsp_datasets.preprocess import (Pipeline, Reference, Resample, Bandpass, GammatoneEnvelope,
                                          HilbertEnvelope, Compress, preprocess_dataset)
    pipe = Pipeline(
        Reference("average"),                                    # neural only
        GammatoneEnvelope(128).where(keep_input=True),           # audio -> gammatone_envelope (audio kept)
        HilbertEnvelope().where(on="audio"),                     # audio -> envelope (audio replaced)
        Compress(0.3, on="envelope"),
        Resample(128),                                           # shared: neural + every array feature
        Bandpass(1, 8, on="envelope"),                           # shared step, here restricted to one feature
    )
    record = pipe(record)      # lazy: nothing runs until the data are read (e.g. by the sink)
    preprocess_dataset(DefaultSource(std_dir), pipe, out_dir)

Each step has `targets` ("neural", "stimulus" or "both") and `on`, which narrows it: for neural streams a
datatype or montage ("eeg" matches every EEG montage, "ear-eeg" only that one), for stimuli feature names ("audio",
"envelope", "*"). Shared steps (Resample, Bandpass) apply to every stream they can process (text features such as
TextGrids pass unchanged) and use the same implementation on both sides, so EEG and features get identical
filters. This includes the raw "audio" feature (decided 2026-11-26): a plain Resample(128) turns a kept audio
waveform into a 128 Hz signal, so either let the last feature step replace the audio, or narrow the shared step,
e.g. Resample(128, on=["eeg", "envelope"]). Stimulus steps see only the stimulus, never the trial: the sink stores each stimulus once by name, so a
trial-dependent stimulus step would be wrong for the other trials (cut to the shorter length at the point of
use with `match_length`). Every step is recorded: in the trial's provenance (neural) and the feature dict's
"preprocessing" (stimuli). Resample's anti-alias filter is a zero-phase Kaiser FIR, flat to 0.4 x the new rate and
>= 80 dB down from its Nyquist (resample_plan); rates below the target are kept (never upsampled) unless
below="upsample".
"""
from __future__ import annotations

import copy
import json
import logging
import os
from fractions import Fraction
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Sequence

import mne
import numpy as np
from scipy.signal import butter, firwin, kaiserord, resample_poly, sosfiltfilt

from cnsp_datasets.preprocess.base.classes import NeuralPreprocStep, PreprocStep, StimulusPreprocStep, get_stim_array
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

log = logging.getLogger(__name__)

NEURAL_TYPES = ("eeg", "ieeg", "meg")


# ---------------------------------------------------------------------------------------------------------------
# which streams a step applies to
# ---------------------------------------------------------------------------------------------------------------

def targets_of(step: PreprocStep) -> str:
    """'neural', 'stimulus' or 'both' (old-style steps: from their base class)."""
    t = getattr(step, "targets", None)
    if t:
        return t
    if isinstance(step, NeuralPreprocStep):
        return "neural"
    if isinstance(step, StimulusPreprocStep):
        return "stimulus"
    raise TypeError(f"{step!r} does not say whether it processes neural data or stimuli")


def _as_list(on) -> List[str] | None:
    return None if on is None else ([on] if isinstance(on, str) else list(on))


def matches_neural(step: PreprocStep, ns_type: str) -> bool:
    on = _as_list(getattr(step, "on", None))
    if on is None:
        return True
    datatype = next((d for d in NEURAL_TYPES if ns_type == d or ns_type.endswith("-" + d)), ns_type)
    return any(o == ns_type or o == datatype for o in on)


def matches_stimulus(step: PreprocStep, feature: str) -> bool:
    on = _as_list(getattr(step, "on", None))
    return on is None or "*" in on or feature in on


# ---------------------------------------------------------------------------------------------------------------
# lazy application (picklable: no closures)
# ---------------------------------------------------------------------------------------------------------------

class Applied:
    """A loader with one step applied on access: Applied(fn, step, kind)() == step.run_<kind>(fn())."""

    def __init__(self, fn: Callable[[], Any], step: PreprocStep, kind: str):
        self.fn, self.step, self.kind = fn, step, kind

    def __call__(self):
        data = self.fn()
        if self.kind == "neural":
            out = _run_neural(self.step, data)
            _record_step(out, self.step)
            return out
        if isinstance(data, str):  # TextGrids, transcripts: time-based text, not resampled or filtered
            return data
        out = _run_stimulus(self.step, data)
        out["preprocessing"] = [*np.atleast_1d(data.get("preprocessing", [])).tolist(), repr(self.step)]
        return out

    def __repr__(self) -> str:
        return f"{self.fn!r} -> {self.step!r}"


def _run_neural(step, raw):
    return step.run_neural(raw) if hasattr(step, "run_neural") else step.run(raw)


def _run_stimulus(step, data):
    return step.run_stimulus(data) if hasattr(step, "run_stimulus") else step.run(data)


def _record_step(raw: mne.io.BaseRaw, step: PreprocStep) -> None:
    """Append the step to the provenance JSON in raw.info["description"]."""
    update_provenance(raw, preprocessing=[repr(step)])


class Pipeline:
    """An ordered list of steps; calling it on a TrialRecord returns a lazily preprocessed copy."""

    def __init__(self, *steps: PreprocStep):
        for s in steps:
            targets_of(s)  # raises early for steps of unknown kind
        self.steps = list(steps)

    def __call__(self, record: TrialRecord) -> TrialRecord:
        record = copy.copy(record)
        fn = record.neural_data_fn
        for step in self.steps:
            if targets_of(step) in ("neural", "both") and matches_neural(step, record.ns_type):
                fn = Applied(fn, step, "neural")
        record.neural_data_fn = fn
        if hasattr(record, "_neural_data"):  # a cached Raw would bypass the steps
            del record._neural_data

        streams = [copy.copy(s) for s in record.stimulus]
        for step in self.steps:
            if targets_of(step) not in ("stimulus", "both"):
                continue
            out = []
            for s in streams:
                if not matches_stimulus(step, s.feature_name):
                    out.append(s)
                    continue
                new = copy.copy(s)
                new.data_fn = Applied(s.data_fn, step, "stimulus")
                new.feature_name = getattr(step, "output_feature_name", None) or s.feature_name
                out += [s, new] if getattr(step, "keep_input", False) else [new]
            streams = out
        record.stimulus = streams
        return record

    def __repr__(self) -> str:
        return "Pipeline(" + ", ".join(map(repr, self.steps)) + ")"


def as_pipeline(pipeline) -> Pipeline:
    """A Pipeline from a Pipeline, a list of steps, or the old {stream key: [steps]} dict (key -> `on`)."""
    if isinstance(pipeline, Pipeline):
        return pipeline
    if isinstance(pipeline, dict):
        steps = []
        for key, ss in pipeline.items():
            for s in ss:
                steps.append(s.where(on=key) if getattr(s, "on", None) is None else s)
        return Pipeline(*steps)
    return Pipeline(*pipeline)


# ---------------------------------------------------------------------------------------------------------------
# shared steps (neural and stimulus, one implementation)
# ---------------------------------------------------------------------------------------------------------------

# Anti-alias design (2026-11-28): linear-phase Kaiser FIR, delay compensated by resample_poly (zero phase), flat
# to PASS_RATIO * fs_out (204.8 Hz at 512 Hz) and >= ATTEN_DB down from the new Nyquist on, so nothing above the
# new Nyquist aliases into the output by more than -80 dB. scipy's default (Kaiser beta 5, cutoff AT the new
# Nyquist) is -6 dB at Nyquist and lets the band just above it alias: anti_alias="scipy" keeps it for old results.
PASS_RATIO = 0.4
ATTEN_DB = 80.0
MULTISTAGE_RATIO = 4  # fs / fs_out at or above this: an integer decimation stage first (shorter filters)


def _fraction(fs: float) -> Fraction:
    return Fraction(str(float(fs)))


def _rate_ratio(fs: float, fs_out: float) -> Fraction:
    ratio = _fraction(fs_out) / _fraction(fs)
    if ratio.denominator > 10 ** 6:
        approx = ratio.limit_denominator(10 ** 6)
        log.warning("resampling %s -> %s Hz approximated by %s/%s (rate error %.2e)", fs, fs_out,
                    approx.numerator, approx.denominator, float(approx / ratio - 1))
        ratio = approx
    return ratio


def _kaiser_lowpass(fs_filter: float, f_pass: float, f_stop: float, atten_db: float) -> np.ndarray:
    """Odd-length linear-phase Kaiser low-pass at rate fs_filter: unity to f_pass, -atten_db from f_stop."""
    numtaps, beta = kaiserord(atten_db, (f_stop - f_pass) / (fs_filter / 2))
    numtaps += 1 - numtaps % 2
    return firwin(numtaps, (f_pass + f_stop) / 2, window=("kaiser", beta), fs=fs_filter)


@lru_cache(maxsize=32)
def resample_plan(fs: float, fs_out: float, pass_ratio: float = PASS_RATIO,
                  atten_db: float = ATTEN_DB) -> tuple:
    """
    The polyphase stages that resample fs -> fs_out exactly (rational factors, also for fractional rates such as
    1017.25 or 24414.0625 Hz): a tuple of dicts {up, down, fs_in, fs_out, f_pass, f_stop, n_taps, h}. Downsampling
    by >= MULTISTAGE_RATIO starts with an integer decimation whose stop band begins at fs1 - fs_out / 2 (only what
    would fold into the final band must go), chosen to make the second stage's up factor smallest.
    Upsampling: one stage that removes the images above the input's Nyquist (pass_ratio * fs).
    """
    ratio = _rate_ratio(fs, fs_out)
    down = fs_out < fs
    f_pass = pass_ratio * (fs_out if down else fs)
    f_stop = 0.5 * (fs_out if down else fs)
    stages, rate = [], float(fs)
    if down and fs / fs_out >= MULTISTAGE_RATIO:
        q_max = int(fs // (2 * fs_out))
        q = min(range(2, q_max + 1), key=lambda q: ((ratio * q).numerator, -q))
        fs1 = fs / q
        stages.append(dict(up=1, down=q, fs_in=rate, fs_out=fs1, f_pass=f_pass, f_stop=fs1 - fs_out / 2))
        ratio, rate = ratio * q, fs1
    stages.append(dict(up=ratio.numerator, down=ratio.denominator, fs_in=rate, fs_out=float(fs_out),
                       f_pass=f_pass, f_stop=f_stop))
    for st in stages:
        st["h"] = _kaiser_lowpass(st["fs_in"] * st["up"], st["f_pass"], st["f_stop"], atten_db)
        st["n_taps"] = len(st["h"])
        st["h"].setflags(write=False)
    return tuple(stages)


def describe_plan(fs: float, fs_out: float, pass_ratio: float = PASS_RATIO, atten_db: float = ATTEN_DB) -> dict:
    """The resampling as recorded in the provenance (no filter coefficients)."""
    stages = [{k: v for k, v in st.items() if k != "h"} for st in resample_plan(fs, fs_out, pass_ratio, atten_db)]
    return {"from_hz": float(fs), "to_hz": float(fs_out), "filter": "Kaiser-window linear-phase FIR, zero phase "
            "(delay compensated), polyphase (scipy resample_poly, padtype='line')", "pass_hz": stages[-1]["f_pass"],
            "stop_hz": stages[-1]["f_stop"], "atten_db": atten_db, "stages": stages}


def resample_array(x: np.ndarray, fs: float, fs_out: float, anti_alias: str = "kaiser",
                   pass_ratio: float = PASS_RATIO, atten_db: float = ATTEN_DB) -> np.ndarray:
    """
    Resample along the last axis with exact rational factors (also fractional rates) and a zero-phase
    anti-alias filter (resample_plan). Output sample k is at time k / fs_out (sample 0 stays at t = 0) and the
    output has ceil(n * fs_out / fs) samples (the ones before the input's end). Edges are padded along the line
    through the first and last samples (padtype="line"), so DC offsets do not ring at the ends.
    anti_alias="scipy": scipy's default filter (cutoff at the new Nyquist), only to reproduce old results.
    """
    if float(fs) == float(fs_out):
        return x
    if anti_alias == "scipy":
        ratio = _rate_ratio(fs, fs_out)
        return resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)
    if anti_alias != "kaiser":
        raise ValueError("anti_alias must be 'kaiser' or 'scipy'")
    n_out = -(-x.shape[-1] * _rate_ratio(fs, fs_out).numerator // _rate_ratio(fs, fs_out).denominator)
    for st in resample_plan(float(fs), float(fs_out), pass_ratio, atten_db):
        x = resample_poly(x, st["up"], st["down"], axis=-1, window=st["h"], padtype="line")
    return x[..., :n_out]


def _new_raw(raw: mne.io.BaseRaw, data: np.ndarray, sfreq: float, lowpass: float | None = None) -> mne.io.RawArray:
    """A RawArray with raw's info and annotations at a new rate (lowpass: the new info["lowpass"] cap)."""
    info = raw.info.copy()
    with info._unlock():
        info["sfreq"] = float(sfreq)
        info["lowpass"] = min(info["lowpass"], sfreq / 2, lowpass or np.inf)
    out = mne.io.RawArray(data, info, first_samp=int(round(raw.first_samp * sfreq / raw.info["sfreq"])),
                          verbose="ERROR")
    out.set_annotations(raw.annotations)
    return out


def update_provenance(raw: mne.io.BaseRaw, **fields) -> None:
    """Merge fields into the provenance JSON in raw.info["description"]; list fields are appended to."""
    text = raw.info.get("description") or ""
    try:
        prov = json.loads(text) if text else {}
        prov = prov if isinstance(prov, dict) else {"notes": text}
    except ValueError:
        prov = {"notes": text}
    for k, v in fields.items():
        prov[k] = [*prov.get(k, []), *v] if isinstance(v, list) else v
    raw.info["description"] = json.dumps(prov, default=_json_default)


def _json_default(x):
    return x.item() if isinstance(x, np.generic) else x.tolist() if isinstance(x, np.ndarray) else str(x)


BELOW_TARGET = ("keep", "error", "upsample")


class Resample(PreprocStep):
    """
    Resample to fs: the EEG/MEG and every array feature with the same zero-phase polyphase filter
    (resample_array: flat to pass_ratio * fs, >= atten_db down from fs / 2). below: what to do with an input whose
    rate is below fs: "keep" its native rate (default; never upsample, logged and recorded), "error", or
    "upsample". Neural data are resampled in blocks of `block` channels (a lazily loaded file is read block by
    block), bads, annotations, positions and the provenance are kept, and the resampling is recorded in the
    provenance ("resampling") and info["lowpass"].
    """

    targets = "both"

    def __init__(self, fs: float, on=None, below: str = "keep", pass_ratio: float = PASS_RATIO,
                 atten_db: float = ATTEN_DB, anti_alias: str = "kaiser", block: int = 32):
        if below not in BELOW_TARGET:
            raise ValueError(f"below must be one of {BELOW_TARGET}")
        self.fs, self.on, self.below = fs, on, below
        self.pass_ratio, self.atten_db, self.anti_alias, self.block = pass_ratio, atten_db, anti_alias, block

    def _target(self, fs: float, what: str) -> float:
        if fs >= self.fs or self.below == "upsample":
            return self.fs
        if self.below == "error":
            raise ValueError(f"{what} is at {fs} Hz, below the target {self.fs} Hz (never upsampled)")
        log.info("%s at %s Hz kept at its native rate (below the target %s Hz; never upsampled)", what, fs, self.fs)
        return fs

    def _resample(self, x, fs, fs_out):
        return resample_array(x, fs, fs_out, self.anti_alias, self.pass_ratio, self.atten_db)

    def run_neural(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        fs = raw.info["sfreq"]
        fs_out = self._target(fs, "recording")
        if fs_out == fs:
            if fs < self.fs:
                update_provenance(raw, resampling=[{"from_hz": fs, "to_hz": fs, "target_hz": float(self.fs),
                                                   "note": "native rate below the target: kept (never upsampled)"}])
            return raw
        n_ch = len(raw.ch_names)
        n_out = -(-raw.n_times * _rate_ratio(fs, fs_out).numerator // _rate_ratio(fs, fs_out).denominator)
        data = np.empty((n_ch, n_out))
        for start in range(0, n_ch, self.block):
            picks = np.arange(start, min(start + self.block, n_ch))
            data[picks] = self._resample(raw.get_data(picks=picks), fs, fs_out)
        if self.anti_alias == "kaiser":
            plan = describe_plan(fs, fs_out, self.pass_ratio, self.atten_db)
            lowpass = plan["pass_hz"] if fs_out < fs else None
        else:
            plan, lowpass = {"from_hz": fs, "to_hz": float(fs_out), "filter": "scipy resample_poly default"}, None
        out = _new_raw(raw, data, fs_out, lowpass)
        update_provenance(out, resampling=[plan])
        return out

    def run_stimulus(self, data: dict) -> dict:
        x = np.asarray(get_stim_array(data))
        fs_out = self._target(data["fs"], "stimulus feature")
        out = {k: v for k, v in data.items() if k not in ("data", "waveform")}
        out.update(fs=fs_out, data=self._resample(x, data["fs"], fs_out).astype(x.dtype, copy=False))
        return out

    def run(self, data):
        return self.run_neural(data) if isinstance(data, mne.io.BaseRaw) else self.run_stimulus(data)

    def __repr__(self) -> str:
        extra = ""
        if self.on:
            extra += f", on={self.on!r}"
        for name, default in (("below", "keep"), ("pass_ratio", PASS_RATIO), ("atten_db", ATTEN_DB),
                              ("anti_alias", "kaiser")):
            if getattr(self, name) != default:
                extra += f", {name}={getattr(self, name)!r}"
        return f"Resample({self.fs}{extra})"


def bandpass_array(x: np.ndarray, fs: float, l_freq: float | None, h_freq: float | None, order: int) -> np.ndarray:
    """Zero-phase Butterworth band/high/low-pass along the last axis (h_freq at or above Nyquist: high-pass)."""
    if h_freq is not None and h_freq >= fs / 2:
        h_freq = None
    if l_freq is None and h_freq is None:
        return x
    if l_freq is None:
        sos = butter(order, h_freq, btype="lowpass", fs=fs, output="sos")
    elif h_freq is None:
        sos = butter(order, l_freq, btype="highpass", fs=fs, output="sos")
    else:
        sos = butter(order, [l_freq, h_freq], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


class Bandpass(PreprocStep):
    """Zero-phase Butterworth filter (order per pass), the same design for EEG/MEG and features."""

    targets = "both"

    def __init__(self, l_freq: float | None, h_freq: float | None, order: int = 4, on=None):
        self.l_freq, self.h_freq, self.order, self.on = l_freq, h_freq, order, on

    def run_neural(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        data = bandpass_array(raw.get_data(), raw.info["sfreq"], self.l_freq, self.h_freq, self.order)
        out = _new_raw(raw, data, raw.info["sfreq"])
        with out.info._unlock():
            if self.l_freq:
                out.info["highpass"] = max(out.info["highpass"], self.l_freq)
            if self.h_freq and self.h_freq < out.info["sfreq"] / 2:
                out.info["lowpass"] = min(out.info["lowpass"], self.h_freq)
        return out

    def run_stimulus(self, data: dict) -> dict:
        x = np.asarray(get_stim_array(data))
        out = {k: v for k, v in data.items() if k not in ("data", "waveform")}
        out["data"] = bandpass_array(x, data["fs"], self.l_freq, self.h_freq, self.order).astype(x.dtype,
                                                                                               copy=False)
        return out

    def run(self, data):
        return self.run_neural(data) if isinstance(data, mne.io.BaseRaw) else self.run_stimulus(data)

    def __repr__(self) -> str:
        return f"Bandpass({self.l_freq}, {self.h_freq}, order={self.order}{', on=' + repr(self.on) if self.on else ''})"


# ---------------------------------------------------------------------------------------------------------------
# neural steps
# ---------------------------------------------------------------------------------------------------------------

class Reference(PreprocStep):
    """
    Re-reference the EEG/iEEG channels: ref="average" (over the good EEG channels), "mastoids" (mean of M1/M2),
    or a list of channel names. Bad channels stay in the data and are re-referenced too, but never enter an
    average reference. Other channel types (EOG, MEG, misc) are unchanged.
    """

    targets = "neural"

    def __init__(self, ref="average", on=None):
        self.ref, self.on = ref, on

    def run_neural(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        picks = mne.pick_types(raw.info, eeg=True, seeg=True, ecog=True, dbs=True, exclude=[])
        if not len(picks):
            return raw
        data = raw.get_data()
        if self.ref == "average":
            good = [i for i in picks if raw.ch_names[i] not in raw.info["bads"]]
            ref = data[good].mean(0)
        else:
            names = ["M1", "M2"] if self.ref == "mastoids" else list(self.ref)
            missing = [n for n in names if n not in raw.ch_names]
            if missing:
                raise ValueError(f"reference channels {missing} are not in the recording")
            ref = data[[raw.ch_names.index(n) for n in names]].mean(0)
        data[picks] -= ref
        out = _new_raw(raw, data, raw.info["sfreq"])
        with out.info._unlock():
            out.info["custom_ref_applied"] = True
        return out

    run = run_neural

    def __repr__(self) -> str:
        return f"Reference({self.ref!r})"


# ---------------------------------------------------------------------------------------------------------------
# stimulus front-ends (besides HilbertEnvelope and GammatoneEnvelope)
# ---------------------------------------------------------------------------------------------------------------

class OnsetEnvelope(StimulusPreprocStep):
    """Half-wave-rectified first difference of a feature (e.g. of an envelope), times fs (per second)."""

    on = "envelope"

    def __init__(self, on="envelope", output_feature_name: str = "onset_envelope"):
        self.on, self.output_feature_name = on, output_feature_name

    def run(self, data: dict) -> dict:
        x = np.asarray(get_stim_array(data))
        d = np.diff(x, axis=-1, prepend=x[..., :1]) * data["fs"]
        return {"fs": data["fs"], "data": np.maximum(d, 0).astype(x.dtype, copy=False)}

    def __repr__(self) -> str:
        return f"OnsetEnvelope(on={self.on!r})"


class Compress(StimulusPreprocStep):
    """Power-law compression |x| ** power (sign kept), e.g. 0.3 for envelopes."""

    def __init__(self, power: float, on=None):
        self.power, self.on = power, on

    def run(self, data: dict) -> dict:
        x = np.asarray(get_stim_array(data))
        out = {k: v for k, v in data.items() if k not in ("data", "waveform")}
        out["data"] = (np.sign(x) * np.abs(x) ** self.power).astype(x.dtype, copy=False)
        return out

    def __repr__(self) -> str:
        return f"Compress({self.power}{', on=' + repr(self.on) if self.on else ''})"


# ---------------------------------------------------------------------------------------------------------------
# at the point of use
# ---------------------------------------------------------------------------------------------------------------

def match_length(neural: np.ndarray, *features: np.ndarray, fs: float | None = None) -> tuple:
    """Cut the neural array and the feature arrays (all at one rate) to the shortest along the last axis."""
    n = min(a.shape[-1] for a in (neural, *features))
    return tuple(a[..., :n] for a in (neural, *features))


# ---------------------------------------------------------------------------------------------------------------
# whole datasets
# ---------------------------------------------------------------------------------------------------------------

def _materialise_neural(item) -> TrialRecord:
    """
    Worker: compute the (preprocessed) neural data, and the stimulus streams at the indices given (the ones this
    trial is the first to use, so each feature is computed once); the other stimuli stay lazy.
    """
    record, claimed = item if isinstance(item, tuple) else (item, ())
    raw = record.neural_data_fn()
    raw.load_data(verbose="ERROR")
    record.neural_data_fn = _Constant(raw)
    for i in claimed:
        stream = copy.copy(record.stimulus[i])
        stream.data_fn = _Constant(stream.data_fn())
        record.stimulus[i] = stream
    return record


class _Constant:
    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


def preprocess_dataset(source, pipeline, out_dir, n_jobs: int = 1, dataset_name: str | None = None,
                       default_task: str | None = None, metadata: dict | None = None,
                       description: dict | None = None, pipeline_for: Callable | None = None) -> None:
    """
    Preprocess every TrialRecord of `source` (an adaptor or a DefaultSource: anything with parse() or
    iter_trials()) with `pipeline` and write a new dataset in the default format to out_dir (its
    dataset_description.json records the pipeline, `metadata` as CnspMetadata and the `description` fields).
    Resumable: trials already in out_dir are skipped before anything is computed. n_jobs > 1 computes the neural
    data in worker processes (the records' loaders must be picklable, as DefaultSource's are), at most 2 * n_jobs
    trials in flight; each stimulus feature is computed once, by the worker of the first trial that uses it (by
    the sink in the main process if n_jobs == 1, or if that worker failed).
    pipeline_for(record) -> Pipeline, if given, picks the pipeline per record (e.g. by montage); `pipeline` is the
    one recorded. Failures are logged (out_dir/standardise.log) and raise at the end.
    """
    from concurrent.futures import ProcessPoolExecutor

    from cnsp_datasets.log import standardise_log
    from cnsp_datasets.standardise.default_sink import DefaultSink

    pipe = as_pipeline(pipeline)
    records: Iterable[TrialRecord] = source.iter_trials() if hasattr(source, "iter_trials") else source.parse()
    with standardise_log(out_dir) as log_path:
        log.info("preprocess into %s with %r", out_dir, pipe)
        sink = DefaultSink(out_dir, dataset_name=dataset_name, default_task=default_task, preprocessing=repr(pipe),
                           metadata=metadata, description=description)
        todo = (r for r in records if not _done(sink, r))
        processed = ((pipeline_for(r) if pipeline_for else pipe)(r) for r in todo)
        if n_jobs == 1:
            for record in processed:
                sink.save_record(record)
        else:
            workers = os.cpu_count() if n_jobs == -1 else n_jobs
            with ProcessPoolExecutor(max_workers=workers) as pool:
                claimed: set = set()
                items = (_claim(r, sink, claimed) for r in processed)
                for (record, _), result in _bounded_map(pool, _materialise_neural, items, 2 * workers):
                    if isinstance(result, BaseException):
                        log.error("could not compute %r", record, exc_info=result)
                        sink.failed.append(repr(record))
                    else:
                        sink.save_record(result)
        sink.finalize()
    if sink.failed:
        raise RuntimeError(f"{len(sink.failed)} trials could not be saved; tracebacks in {log_path}")


def _claim(record: TrialRecord, sink, claimed: set) -> tuple:
    """(record, indices of the stimulus streams no earlier trial computes and the sink has not written)."""
    idx = []
    for i, s in enumerate(record.stimulus):
        key = (s.modality, s.name, s.feature_name)
        if key not in claimed and key not in sink._stimuli:
            claimed.add(key)
            idx.append(i)
    return record, tuple(idx)


def _done(sink, record: TrialRecord) -> bool:
    try:
        done = sink.exists(record)
    except Exception:  # e.g. no task: let save_record log the failure
        return False
    if done:
        sink.n_skipped += 1
    return done


def _bounded_map(pool, fn, items, max_in_flight: int):
    """(item, fn(item)) in order, at most max_in_flight pending (an exception is returned as the result)."""
    from collections import deque
    pending = deque()
    for item in items:
        pending.append((item, pool.submit(fn, item)))
        if len(pending) >= max_in_flight:
            yield _result(*pending.popleft())
    while pending:
        yield _result(*pending.popleft())


def _result(item, future):
    try:
        return item, future.result()
    except Exception as exc:  # noqa: BLE001 (logged by the caller)
        return item, exc
