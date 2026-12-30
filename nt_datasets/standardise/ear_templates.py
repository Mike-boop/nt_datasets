"""
Template positions for ear-EEG (in-ear, cEEGrid, other around-ear arrays) in MNE head coordinates of the
standard_1005 / fsaverage head (fiducials LPA (-82.5, 0, 0) mm, RPA (82.5, 0, 0) mm, nasion (0, 114, 0) mm), the
frame of `mne.channels.make_standard_montage("standard_1005")` after `compute_native_head_t`.

None of these datasets digitised its ear electrodes; the positions are a template built from the papers' figures
(user, 2026-11-28; proposals in tmp/review/<dataset>/montage_proposal):
- In-ear sites are offsets (anterior a, superior s, medial m; mm) from the tragal fiducial (LPA / RPA). The ear-canal
  point (thornton2025) is a -10, s -5, m 8; the Kidmose et al. (2013) letters A, B, C, T, E, I are placed around it.
- C-shaped around-ear arrays (cEEGrid and the like) are digitised from a figure (pixel coordinates), scaled to an
  assumed height, placed in (y, z) with the free ends at the front of the pinna's root, and projected onto the
  fsaverage scalp (`mne/data/fsaverage/fsaverage-head.fif`) by a ray along x from outside.
Expected accuracy: +-5-10 mm in the ear, +-10-15 mm for array electrodes (ear anatomy and placement vary). Good for
plotting, rough topographies and neighbour logic, not for source modelling.
"""
from __future__ import annotations

import os
from functools import lru_cache

import mne
import numpy as np

ACCURACY = "expected accuracy +-5-10 mm in the ear, +-10-15 mm for around-ear arrays"
FRAME = "MNE head coordinates of the standard_1005 / fsaverage head"
CANAL_MM = (-10.0, -5.0, 8.0)  # ear-canal point (a, s, m) from the tragal fiducial (as thornton2025)
# Kidmose et al. (2013) in-ear letters: (a, s, m) mm from the tragal fiducial
KIDMOSE_MM = {
    "A": (-12.0, 12.0, 2.0),  # cymba conchae (upper concha), anterior-superior
    "B": (-24.0, 8.0, 0.0),   # concha, posterior-superior (towards the antihelix)
    "C": (-20.0, -8.0, 1.0),  # cavum conchae, posterior-inferior (towards the antitragus)
    "T": (-5.0, -5.0, 3.0),   # tragus (inner surface, canal entrance)
    "E": (-13.0, -3.0, 8.0),  # ear canal, posterior-superior wall (canal point -3 a, +2 s)
    "I": (-7.0, -7.0, 8.0),   # ear canal, anterior-inferior wall (canal point +3 a, -2 s)
}
# cEEGrid (Zhang et al. 2025 Fig. 1a, left grid seen from the left; image x = posterior, image y down). Positions
# 1 = upper free end, over the top and down the back (5, 6 on the spine), 10 = lower free end.
CEEGRID_PX = {1: (160, 375), 2: (265, 215), 3: (478, 215), 4: (582, 365), 5: (615, 512), 6: (615, 642),
              7: (585, 780), 8: (477, 932), 9: (272, 932), 10: (160, 772)}
CEEGRID_GEOMETRY = {"height_mm": 65.0, "front_y_mm": -2.0, "centre_z_mm": 5.0}  # assumed (template)
SIDES = {"left": -1, "right": 1}


@lru_cache(maxsize=1)
def _standard() -> dict:
    """standard_1005 positions and fiducials (`nasion`, `lpa`, `rpa`) in head coordinates (m)."""
    montage = mne.channels.make_standard_montage("standard_1005")
    to_head = mne.channels.compute_native_head_t(montage)
    pos = montage.get_positions()
    points = {**pos["ch_pos"], **{k: pos[k] for k in ("nasion", "lpa", "rpa")}}
    return {k: mne.transforms.apply_trans(to_head, np.asarray(v, float)) for k, v in points.items()}


def standard_position(name: str) -> np.ndarray:
    """Head-coordinate position (m) of a standard_1005 electrode or fiducial (`nasion`, `lpa`, `rpa`)."""
    return _standard()[name].copy()


def ear_point(a_mm: float, s_mm: float, m_mm: float, side: str) -> np.ndarray:
    """The point a mm anterior, s mm superior and m mm medial of the tragal fiducial of `side` (m)."""
    fid = standard_position("lpa" if side == "left" else "rpa")
    return fid + np.array([-SIDES[side] * m_mm, a_mm, s_mm]) / 1e3


def in_ear(prefixes: dict | None = None) -> dict:
    """The six Kidmose sites per ear, named `<prefix><letter>` (default ELA..ELI, ERA..ERI): {name: xyz (m)}."""
    prefixes = prefixes or {"left": "EL", "right": "ER"}
    return {f"{pre}{k}": ear_point(*off, side) for side, pre in prefixes.items() for k, off in KIDMOSE_MM.items()}


@lru_cache(maxsize=1)
def _scalp() -> tuple[np.ndarray, np.ndarray]:
    """fsaverage scalp mesh (vertices in head coordinates, mm; triangles)."""
    path = os.path.join(os.path.dirname(mne.__file__), "data", "fsaverage", "fsaverage-head.fif")
    surf = mne.read_bem_surfaces(path, verbose="ERROR")[0]
    to_head = mne.channels.compute_native_head_t(mne.channels.make_standard_montage("standard_1005"))
    return mne.transforms.apply_trans(to_head, surf["rr"]) * 1e3, surf["tris"]


def on_scalp(y_mm: float, z_mm: float, side: str) -> np.ndarray:
    """The outermost fsaverage scalp point at (y, z) on `side`, by a ray along x from outside (m)."""
    rr, tris = _scalp()
    v0, v1, v2 = (rr[tris[:, i]] for i in range(3))
    o, d = np.array([SIDES[side] * 200.0, y_mm, z_mm]), np.array([-SIDES[side], 0.0, 0.0])
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-9
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = o - v0
    q = np.cross(s, e1)
    u, v, t = (s * p).sum(1) * inv, (q @ d) * inv, (q * e2).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    if not hit.any():
        raise ValueError(f"no scalp point at y={y_mm}, z={z_mm} mm on the {side}")
    return (o + t[hit].min() * d) / 1e3


def c_array(px: dict, height_mm: float, front_y_mm: float, centre_z_mm: float, side: str) -> dict:
    """
    A C-shaped array from figure pixel coordinates {k: (u, v)} (u = posterior, v = down, the left array seen from
    the left): scaled so its electrode centres span height_mm, free ends (smallest u) at y = front_y_mm, vertical
    centre at z = centre_z_mm, projected onto the scalp of `side` (the right array mirrored): {k: xyz (m)}.
    """
    u = np.array([p[0] for p in px.values()], float)
    v = np.array([p[1] for p in px.values()], float)
    scale, vc = height_mm / (v.max() - v.min()), (v.max() + v.min()) / 2
    return {k: on_scalp(front_y_mm - (pu - u.min()) * scale, centre_z_mm - (pv - vc) * scale, side)
            for k, (pu, pv) in px.items()}


@lru_cache(maxsize=2)
def _ceegrid(side: str) -> dict:
    return c_array(CEEGRID_PX, side=side, **CEEGRID_GEOMETRY)


def ceegrid(side: str) -> dict:
    """The ten cEEGrid positions of `side` (1 = upper free end ... 10 = lower free end): {k: xyz (m)}."""
    return {k: v.copy() for k, v in _ceegrid(side).items()}


def montage(ch_pos: dict, ref: np.ndarray | None = None) -> mne.channels.DigMontage:
    """A head-coordinate DigMontage of ch_pos (m) with the standard_1005 fiducials; `ref` = EEG reference position."""
    pos = dict(ch_pos) | ({"REF": ref} if ref is not None else {})
    return mne.channels.make_dig_montage(ch_pos=pos, nasion=standard_position("nasion"),
                                         lpa=standard_position("lpa"), rpa=standard_position("rpa"),
                                         coord_frame="head")


def positions_note(what: str) -> str:
    """The provenance `positions` text of a template ear montage (the sink takes its first word as the source)."""
    return f"template ({what}; {FRAME}; not digitised, {ACCURACY}; see notes.md)"
