"""Load TrialRecords into band-passed neural and stimulus arrays for validation."""
import logging
import random
from collections import defaultdict

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from cnsp_datasets import reader
from cnsp_datasets.preprocess.base import get_stim_array
from cnsp_datasets.preprocess.stimulus import HalfWaveRectify, HilbertEnvelope, ResampleStimulus

STIM_FEATURES = ("audio", "envelope")
# Bad channels are interpolated by default (user, 2026-11-28), so every trial of a subject keeps the full channel
# set even when its bads differ (per-run bads, e.g. ds004408; sessions with extra unstable sensors, e.g. armeni2022).
# Bads that cannot be interpolated (no sensor positions, e.g. ear-EEG) are left out as before.
INTERPOLATE_BADS = True

log = logging.getLogger(__name__)


class NoGoodChannels(ValueError):
    """Every picked channel of a trial is bad (e.g. a whole ear-EEG montage): the trial is skipped, not failed."""


def group_by_subject(records, n_subjects=None, seed=0):
    """Group records by subject; keep a random subset of n_subjects (all if None)."""
    subjects = defaultdict(list)
    for record in records:
        subjects[record.subject].append(record)
    keys = sorted(subjects)
    if n_subjects is not None and n_subjects < len(keys):
        keys = sorted(random.Random(seed).sample(keys, n_subjects))
    return {k: sorted(subjects[k], key=lambda r: (r.session, r.trial)) for k in keys}


def sidecar_montage(record, picks):
    """
    (names, {name: xyz}) of the EEG channels that picks select in a record of the default format, from its sidecars
    (channels.tsv, electrodes.tsv) without reading the data; None for other sources (adaptors, legacy flat
    directories) or if picks select no EEG channel. Bads are included (they are interpolated).
    """
    fn = record.neural_data_fn
    if getattr(fn, "func", None) is not reader.load_neural or not fn.args:
        return None
    ch = reader.read_channels(fn.args[0])
    ch = ch[ch["mne_type"] == "eeg"]
    if isinstance(picks, (list, tuple, np.ndarray)):
        ch = ch[ch["name"].isin(picks)]
    elif picks not in ("eeg", "data", "all"):
        return None
    if ch.empty:
        return None
    xyz = ch[["x", "y", "z"]].to_numpy(float)
    return list(ch["name"]), {n: p for n, p in zip(ch["name"], xyz) if np.isfinite(p).all()}


def pick_stimulus(record):
    """The attended speech stimulus if one is marked, else the first; audio preferred over envelope."""
    stims = [s for s in record.stimulus if s.modality == "audio" and s.feature_name in STIM_FEATURES]
    if not stims:
        return None
    stims.sort(key=lambda s: (not s.is_attended, STIM_FEATURES.index(s.feature_name)))
    return stims[0]


def bandpass(x, band, fs, order=4):
    """Zero-phase Butterworth band-pass along the last axis."""
    sos = butter(order, [band[0], min(band[1], 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def _positions_known(raw, names):
    locs = [raw.info["chs"][raw.ch_names.index(n)]["loc"][:3] for n in names]
    return all(np.isfinite(p).all() and np.any(p != 0) for p in locs)


def interpolate_bads(raw, picks):
    """
    Interpolate the bad channels among picks in place (spherical splines for EEG, field mapping for MEG) and
    unmark them; bads without positions, or whose type cannot be interpolated, stay marked. Returns the names
    interpolated.
    """
    picked = set(raw.copy().pick(picks, exclude=[]).ch_names)
    bads = [b for b in raw.info["bads"] if b in picked]
    if not bads:
        return []
    types = set(raw.copy().pick(bads).get_channel_types())
    if not types <= {"eeg", "mag", "grad"}:
        return []
    goods = [c for c in picked if c not in raw.info["bads"]]
    if not (_positions_known(raw, bads) and _positions_known(raw, goods)):
        return []
    try:
        with mne.utils.use_log_level("ERROR"):
            raw.interpolate_bads(reset_bads=True, exclude=[b for b in raw.info["bads"] if b not in bads])
    except Exception as e:  # e.g. MEG without the full sensor geometry: leave the bads out as before
        log.warning("could not interpolate %s (%s); they are left out", bads, e)
        return []
    return bads


def load_neural(record, picks, reference=None, interpolate=None, subject_bads=()):
    """
    Raw at its native rate, picked and (for EEG) re-referenced; reference is 'average', channel names or None.
    Bad channels among the picks are interpolated first (interpolate: default INTERPOLATE_BADS), so trials with
    different bads keep the same channel set; bads that cannot be interpolated (no positions, e.g. KIT MEG shipped
    without geometry) are left out of the picks and the average reference (MNE keeps them unless told), together with
    subject_bads (the union of the subject's bads over its trials), so every trial of a subject still has the same
    channels. Explicitly named reference channels are kept.
    """
    raw = record.neural_data_fn()
    raw.load_data(verbose="ERROR")
    if INTERPOLATE_BADS if interpolate is None else interpolate:
        interpolate_bads(raw, picks)
    picked = set(raw.copy().pick(picks, exclude=[]).ch_names)
    if picked & set(raw.info["bads"]):  # picked bads left (not interpolable): use the subject's merged bads
        raw.info["bads"] = sorted((set(raw.info["bads"]) | set(subject_bads)) & set(raw.ch_names))
    if not picked - set(raw.info["bads"]):
        raise NoGoodChannels(f"all {len(picked)} channels picked by {picks!r} are bad"
                             + (f" ({sorted(picked)})" if len(picked) <= 12 else "") if picked
                             else f"no channels picked by {picks!r}")
    ref = None
    if reference == "average":
        ref = raw.copy().pick(picks, exclude="bads").get_data().mean(0)
    elif reference:
        ref = raw.get_data(picks=list(reference)).mean(0)
    raw.pick(picks, exclude="bads")
    if ref is not None:
        raw._data -= ref
    return raw


def stimulus_feature(stim, tier, fs, cache):
    """
    Envelope ('low') or high-rate feature ('hf') at fs, cached across subjects. For 'hf': the half-wave-rectified
    waveform from audio, or a shipped envelope sampled at fs or above (None below: no content in the hf bands).
    """
    key = (stim.modality, stim.name, stim.feature_name, tier, fs)
    if key not in cache:
        data = stim.data_fn()
        if tier == "hf" and stim.feature_name != "audio" and data["fs"] < fs:
            cache[key] = None
            return None
        steps = [ResampleStimulus(fs)]
        if stim.feature_name == "audio":
            steps.insert(0, HilbertEnvelope() if tier == "low" else HalfWaveRectify())
        for step in steps:
            data = step.run(data)
        cache[key] = np.atleast_2d(get_stim_array(data)).astype(float).mean(0)
    return cache[key]


def resampled(raw, fs):
    """Data of raw resampled to fs (or to the integer part of the native rate if that is lower), and the rate."""
    fs = min(fs, int(raw.info["sfreq"]))
    if fs == raw.info["sfreq"]:
        return raw.get_data(), fs
    return raw.copy().resample(fs, verbose="ERROR").get_data(), fs
