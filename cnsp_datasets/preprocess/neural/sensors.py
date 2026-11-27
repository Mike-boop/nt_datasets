"""
Sensor positions of a recording: where they come from (digitised / template / none) and template assignment.

EEG: positions in info["chs"][i]["loc"] (from the .vhdr [Coordinates] / electrodes.tsv) are compared with MNE's
built-in montages placed on the same channel names; a match within TEMPLATE_TOL_M means the positions are that
template, otherwise they count as digitised (or a non-standard template; the dataset's notes say which).
Without positions, SensorPositions(template=True) assigns a standard montage when the channel names allow it:
standard_1005 (10-05 names, any subset) or a cap montage whose channel set is exactly the recording's (biosemi*,
easycap-*, GSN-HydroCel-*, ...: letter-number names like A1..D32 are ambiguous between caps, so no subsets).
Ear-EEG montages (ear, around-ear / cEEGrid, in-ear) and iEEG never get templates: the repository decides those
case by case with the user (docs/DEFERRED.md, "Montages").
MEG: sensor positions and orientations (device frame), dev_head_t, fiducials, HPI coils and head-shape points
are in the fif info; they are summarised, never changed.
The result is recorded in the provenance (raw.info["description"]) as "sensor_positions".
"""
from __future__ import annotations

import logging
from functools import lru_cache

import mne
import numpy as np
from mne.io.constants import FIFF

from cnsp_datasets.preprocess.base.classes import PreprocStep
from cnsp_datasets.preprocess.pipeline import update_provenance

log = logging.getLogger(__name__)

TEMPLATE_TOL_M = 5e-4
GENERIC_TEMPLATES = ("standard_1005",)  # 10-05 names: a recording may use any subset
CAP_TEMPLATES = ("biosemi16", "biosemi32", "biosemi64", "biosemi128", "biosemi160", "biosemi256", "easycap-M1",
                 "easycap-M10", "easycap-M43", "GSN-HydroCel-32", "GSN-HydroCel-64_1.0", "GSN-HydroCel-65_1.0",
                 "GSN-HydroCel-128", "GSN-HydroCel-129", "GSN-HydroCel-256", "GSN-HydroCel-257", "EGI_256",
                 "brainproducts-RNP-BA-128", "mgh60", "mgh70")


def _eeg_picks(info: mne.Info) -> np.ndarray:
    return mne.pick_types(info, eeg=True, exclude=[])


def _positions(info: mne.Info, picks) -> np.ndarray:
    """(n, 3) positions, NaN where a channel has none (MNE uses 0 or NaN)."""
    pos = np.array([info["chs"][i]["loc"][:3] for i in picks], float).reshape(-1, 3)
    pos[~(np.isfinite(pos).all(1) & np.any(pos != 0, 1))] = np.nan
    return pos


@lru_cache(maxsize=256)
def template_positions(montage: str, names: tuple) -> np.ndarray:
    """Head-frame positions MNE gives `names` (EEG channels) with a built-in montage; NaN where it has none."""
    info = mne.create_info(list(names), 1000.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage(montage), match_case=False, on_missing="ignore",
                     verbose="ERROR")
    return _positions(info, range(len(names)))


def _known(montage: str) -> set:
    return {n.lower() for n in mne.channels.make_standard_montage(montage).ch_names}


def classify_eeg(info: mne.Info) -> dict:
    """{"source": "template" | "digitised" | "none", "montage", "n_eeg", "n_positions", "max_template_dev_mm"}."""
    picks = _eeg_picks(info)
    names = tuple(info.ch_names[i] for i in picks)
    pos = _positions(info, picks)
    has = np.isfinite(pos).all(1)
    out = {"n_eeg": len(picks), "n_positions": int(has.sum()), "montage": None}
    if not has.any():
        return {**out, "source": "none"}
    best, best_dev = None, np.inf
    for montage in mne.channels.get_builtin_montages():
        ref = template_positions(montage, names)
        if not np.isfinite(ref[has]).all():
            continue
        dev = float(np.max(np.linalg.norm(ref[has] - pos[has], axis=1)))
        if dev < best_dev:
            best, best_dev = montage, dev
    if best_dev <= TEMPLATE_TOL_M:
        return {**out, "source": "template", "montage": best, "max_template_dev_mm": round(best_dev * 1e3, 4)}
    dev = None if best is None else round(best_dev * 1e3, 1)
    return {**out, "source": "digitised", "closest_template": best, "max_template_dev_mm": dev}


def choose_template(names) -> str | None:
    """The built-in montage for EEG channel `names` (module docstring), or None."""
    lower = {n.lower() for n in names}
    if not lower:
        return None
    for montage in GENERIC_TEMPLATES:
        if lower <= _known(montage):
            return montage
    for montage in CAP_TEMPLATES:
        if lower == _known(montage):
            return montage
    return None


def _ident(kind_value, prefix: str) -> str:
    for name in dir(FIFF):
        if name.startswith(prefix) and getattr(FIFF, name) == kind_value:
            return name[len(prefix):].lower()
    return str(int(kind_value))


def summarise_meg(info: mne.Info) -> dict:
    """MEG sensors and head position as stored in the fif info (counts, coil types, dev_head_t; nothing changed)."""
    picks = mne.pick_types(info, meg=True, ref_meg=True, exclude=[])
    dig = info["dig"] or []
    kinds = [d["kind"] for d in dig]
    trans = info["dev_head_t"]
    identity = trans is None or np.allclose(trans["trans"], np.eye(4))
    fiducials = [d for d in dig if d["kind"] == FIFF.FIFFV_POINT_CARDINAL]
    return {
        "n_meg": len(picks),
        "coil_types": sorted({_ident(info["chs"][i]["coil_type"], "FIFFV_COIL_") for i in picks}),
        "dev_head_t": "identity (head position unknown)" if identity else "measured",
        "n_fiducials": len(fiducials), "n_hpi": kinds.count(FIFF.FIFFV_POINT_HPI),
        "n_head_shape": kinds.count(FIFF.FIFFV_POINT_EXTRA), "n_eeg_dig": kinds.count(FIFF.FIFFV_POINT_EEG),
        "source": "device + head position" if not identity and fiducials else "device only",
    }


class SensorPositions(PreprocStep):
    """
    Record where the sensor positions come from ("sensor_positions" in the provenance) and, for scalp EEG
    without positions and template=True, assign the matching built-in montage (choose_template; recorded as
    source "template", never as digitised). template=False (ear-EEG montages, iEEG): positions left as they
    are, flagged. MEG is summarised only (summarise_meg). Bads, data and annotations are untouched.
    """

    targets = "neural"

    def __init__(self, template: bool = True, on=None):
        self.template, self.on = template, on

    def run_neural(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        out = {}
        if len(_eeg_picks(raw.info)):
            eeg = classify_eeg(raw.info)
            if eeg["source"] == "none":
                names = [raw.ch_names[i] for i in _eeg_picks(raw.info)]
                montage = choose_template(names) if self.template else None
                if montage:
                    raw.set_montage(mne.channels.make_standard_montage(montage), match_case=False,
                                    on_missing="ignore", verbose="ERROR")
                    eeg = {**classify_eeg(raw.info), "source": "template", "montage": montage,
                           "assigned": "by the training pipeline from the channel names"}
                else:
                    eeg["note"] = ("ear-EEG / iEEG montage: no template (decided per dataset with the user)"
                                   if not self.template else "no built-in montage matches the channel names")
            out["eeg"] = eeg
        if len(mne.pick_types(raw.info, meg=True, ref_meg=True, exclude=[])):
            out["meg"] = summarise_meg(raw.info)
        update_provenance(raw, sensor_positions=out)
        return raw

    run = run_neural

    def __repr__(self) -> str:
        return f"SensorPositions(template={self.template})"
