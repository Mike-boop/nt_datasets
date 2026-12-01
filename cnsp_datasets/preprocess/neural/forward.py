"""
Template forward models: Schaefer-2018 cortical parcels -> sensors, on fsaverage, per dataset and montage.

    python -m cnsp_datasets.preprocess.neural.forward <std_dir> [<std_dir> ...] <out_dir> [--templates DIR]

Source space: fsaverage ico-5 cortex (MNE's fsaverage-ico-5-src.fif), dipoles fixed normal to the surface,
sources closer than MINDIST_MM to the inner skull dropped. Parcels: Schaefer et al. 2018, 200 parcels, 7 networks
(the CBIG fsaverage annot, SCHAEFER_URL). A parcel's leadfield is the sign-flipped mean of its dipoles'
leadfields (mne.label_sign_flip): the field of a total moment of 1 A*m spread equally over the parcel, the
dipoles whose normals point against the parcel's dominant direction reversed. Its quality number
`flip_energy_frac` is the leadfield energy captured by that flip-mean pattern relative to the parcel's first
singular component (1 = the flip-mean is the best rank-1 pattern).

Head model: fsaverage (no individual MRI). EEG: MNE's 3-layer fsaverage BEM (conductivities 0.3, 0.006,
0.3 S/m); MEG: the 1-layer inner-skull BEM (0.3 S/m).
- EEG positions are the ones stored with the standardised data (digitised or the repository's template; the
  source is recorded). They are brought to fsaverage by a similarity transform (rotation, translation, one
  scale): anchors (the fiducials; for spherical templates the 10-20 equator and vertex, whose fiducials are not
  anatomical) fitted to fsaverage's, then a similarity ICP of the electrodes onto the fsaverage scalp; MNE then
  projects each electrode onto the scalp. The
  leadfield is stored unreferenced (`leadfield`) and average-referenced over all EEG channels, bads included
  (`leadfield_avgref`; `average_reference` re-references without the bads). Non-EEG channels are dropped, the
  EEG channels keep the data files' order, bads are listed and included.
- MEG: sensors and dev_head_t as stored; the recording's head frame (defined by its fiducials) is fsaverage's
  head frame, with fsaverage (source space, inner skull, head<->MRI translation) scaled uniformly to the
  recording's head size (scale_template: the scale of the similarity fit of fsaverage's fiducials to the
  recording's, as mne.coreg.scale_mri would scale it). One forward model per subject, session and sensor set, at
  the head position of the run nearest the session's mean (meg_session_montage; the spread is recorded); CTF
  compensation as stored, reference sensors ignored without it (KIT).
- Ear-EEG (around-ear, in-ear) montages and channels without positions are skipped and flagged.

<std_dir> may also be a folder of saved infos, so the models can be recomputed after the standardised data are
deleted: the export driver's (dl_export/<dataset>/infos: <hash>-info.fif + files.tsv) or extract_infos' (one
-info.fif per sensor set + files.json with each file's dev_head_t and bads).
Output per dataset: <out_dir>/<dataset>/forward_<montage>.npz (MONTAGE_KEYS) and forward_summary.json (montages,
which file uses which, skipped files); <out_dir>/index.json lists every dataset. Montages already computed (same
content hash) are not recomputed, so the command can be re-run as more data are standardised.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import struct
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import mne
import numpy as np
from mne.io.constants import FIFF
from scipy.spatial import Delaunay, cKDTree

from cnsp_datasets.preprocess.neural.sensors import classify_eeg, template_positions
from cnsp_datasets.reader import ENTITY, _neural_files, read_channels

log = logging.getLogger(__name__)

VERSION = {"eeg": 3, "meg": 3}  # bump when the computation changes (part of every montage hash)
MINDIST_MM = 5.0
PARC = "Schaefer2018_200Parcels_7Networks_order"
SCHAEFER_URL = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/"
                "Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage/label/{hemi}." + PARC + ".annot")
SCHAEFER_SHA256 = {"lh": "c225937c31584c74d3e7c8fba7c17916ce4e730faa542ee61659041db136ac87",
                   "rh": "5439cd1fb913cbb76366f9590b5733efcb7adf9cde25413f6e0b681ff0abdcf8"}  # 2026-11-30
EAR_ACQ = re.compile(r"ear|ceegrid|around|inear", re.I)
MONTAGE_KEYS = ("leadfield", "leadfield_avgref", "ch_names", "ch_types", "bads", "sensor_pos", "parcel_names",
                "parcel_network", "parcel_hemi", "parcel_centroid_mm", "parcel_n_dipoles", "flip_energy_frac",
                "svd1_energy_frac", "provenance")


# ---------------------------------------------------------------------------------------------------------------
# templates
# ---------------------------------------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_templates(template_dir: str | Path) -> dict:
    """fsaverage (MNE's OSF copy) and the Schaefer annot, each in its own folder of `template_dir`."""
    template_dir = Path(template_dir)
    subjects_dir = template_dir / "fsaverage_osf"
    subjects_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SUBJECTS_DIR", str(subjects_dir))  # else MNE writes it into the user's config
    mne.datasets.fetch_fsaverage(subjects_dir=subjects_dir, verbose="ERROR")
    annot_dir = template_dir / "schaefer2018_cbig"
    annot_dir.mkdir(exist_ok=True)
    annots = {}
    for hemi in ("lh", "rh"):
        path = annot_dir / f"{hemi}.{PARC}.annot"
        if not path.exists():
            urllib.request.urlretrieve(SCHAEFER_URL.format(hemi=hemi), path)
        digest = _sha256(path)
        if SCHAEFER_SHA256[hemi] and digest != SCHAEFER_SHA256[hemi]:
            raise ValueError(f"{path}: sha256 {digest} != {SCHAEFER_SHA256[hemi]}")
        annots[hemi] = {"path": str(path), "url": SCHAEFER_URL.format(hemi=hemi), "sha256": digest}
    (annot_dir / "SOURCES.json").write_text(json.dumps(annots, indent=1))
    bem = subjects_dir / "fsaverage" / "bem"
    return {"subjects_dir": str(subjects_dir), "annot": annots, "src": str(bem / "fsaverage-ico-5-src.fif"),
            "bem_eeg": str(bem / "fsaverage-5120-5120-5120-bem-sol.fif"),
            "bem_meg_surf": str(bem / "fsaverage-inner_skull-bem.fif"), "trans": str(bem / "fsaverage-trans.fif"),
            "fiducials": str(bem / "fsaverage-fiducials.fif"),
            "head_dense": str(bem / "fsaverage-head-dense.fif")}


@lru_cache(maxsize=4)
def _load(templates_json: str) -> dict:
    """Source space, BEMs, trans, fsaverage fiducials (head frame), scalp and Schaefer labels (cached)."""
    t = json.loads(templates_json)
    trans = mne.read_trans(t["trans"])  # head -> MRI
    fids, _ = mne.io.read_fiducials(t["fiducials"])
    head_mri = trans["trans"]
    mri_head = np.linalg.inv(head_mri)
    fid = {d["ident"]: mne.transforms.apply_trans(mri_head, d["r"]) for d in fids}
    surf = mne.read_bem_surfaces(t["bem_meg_surf"], verbose="ERROR")[0]
    surf["sigma"] = 0.3
    bem_meg = mne.make_bem_solution([surf], verbose="ERROR")
    bem_eeg = mne.read_bem_solution(t["bem_eeg"], verbose="ERROR")
    dense = mne.read_bem_surfaces(t["head_dense"], verbose="ERROR")[0]
    labels = []
    for hemi in ("lh", "rh"):
        labels += [lab for lab in mne.read_labels_from_annot(
            "fsaverage", hemi=hemi, annot_fname=t["annot"][hemi]["path"], subjects_dir=t["subjects_dir"],
            sort=False, verbose="ERROR") if "Networks" in lab.name]
    return {"src": mne.read_source_spaces(t["src"], verbose="ERROR"), "bem_eeg": bem_eeg, "bem_meg": bem_meg,
            "trans": trans, "fid": np.array([fid[FIFF.FIFFV_POINT_NASION], fid[FIFF.FIFFV_POINT_LPA],
                                             fid[FIFF.FIFFV_POINT_RPA]]),
            "scalp_tree": cKDTree(mne.transforms.apply_trans(mri_head, dense["rr"])), "labels": labels}


# ---------------------------------------------------------------------------------------------------------------
# montages of a standardised dataset
# ---------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=8)
def scale_template(templates_json: str, scale: float) -> dict:
    """The MEG parts of _load with fsaverage scaled uniformly by `scale` about the MRI origin, as
    mne.coreg.scale_mri scales a subject (source positions and inner skull x scale, normals kept); the head frame
    is again defined by the scaled fiducials, so the head -> MRI translation scales too (rotation kept). The
    1-layer BEM solution (linear collocation: solid angles) does not change with scale, so only its geometry is
    scaled instead of solving it again."""
    tpl = _load(templates_json)
    if scale == 1:
        return tpl
    src = tpl["src"].copy()
    for hemi in src:
        hemi["rr"] = hemi["rr"] * scale
    bem = tpl["bem_meg"].copy()
    bem["surfs"] = [dict(surf, rr=surf["rr"] * scale, tri_cent=surf["tri_cent"] * scale,
                         tri_area=surf["tri_area"] * scale ** 2) for surf in bem["surfs"]]
    trans = tpl["trans"]["trans"].copy()
    trans[:3, 3] *= scale
    return {**tpl, "src": src, "bem_meg": bem, "trans": mne.transforms.Transform("head", "mri", trans),
            "fid": tpl["fid"] * scale, "scale": scale}


def _digest(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()[:10]


def _fiducials(info: mne.Info):
    """(3, 3) nasion, LPA, RPA in head coordinates, or None."""
    pts = {d["ident"]: d["r"] for d in info["dig"] or [] if d["kind"] == FIFF.FIFFV_POINT_CARDINAL
           and d["coord_frame"] == FIFF.FIFFV_COORD_HEAD}
    keys = (FIFF.FIFFV_POINT_NASION, FIFF.FIFFV_POINT_LPA, FIFF.FIFFV_POINT_RPA)
    return np.array([pts[k] for k in keys], float) if all(k in pts for k in keys) else None


def eeg_montage(info: mne.Info, acq: str | None = None) -> dict:
    """EEG channels of `info` (data order) with positions, fiducials and position source; `skip` says why not."""
    picks = mne.pick_types(info, eeg=True, exclude=[])
    names = [info.ch_names[i] for i in picks]
    pos = np.array([info["chs"][i]["loc"][:3] for i in picks], float).reshape(-1, 3)
    has = np.isfinite(pos).all(1) & np.any(pos != 0, 1)
    out = {"kind": "eeg", "ch_names": names, "pos": pos, "fid": _fiducials(info),
           "bads": [b for b in info["bads"] if b in names], "positions": classify_eeg(info)}
    if acq and EAR_ACQ.search(acq):
        out["skip"] = f"ear-EEG montage (acq-{acq}): no template head geometry"
    elif not has.any():
        out["skip"] = "no EEG positions"
    elif not has.all():
        out["missing_positions"] = [n for n, h in zip(names, has) if not h]
    return out


def meg_montage(info: mne.Info) -> dict:
    """MEG (and reference) sensors of `info` and its dev_head_t."""
    picks = mne.pick_types(info, meg=True, ref_meg=True, exclude=[])
    meg = mne.pick_info(info, picks)
    out = {"kind": "meg", "info": meg, "bads": list(meg["bads"])}
    trans = info["dev_head_t"]
    if trans is None or np.allclose(trans["trans"], np.eye(4)):
        out["skip"] = "dev_head_t unknown (identity)"
    return out


def _eeg_key(m: dict) -> str:
    return _digest(VERSION["eeg"], "eeg", m["ch_names"], np.round(np.nan_to_num(m["pos"]), 5),
                   None if m["fid"] is None else np.round(m["fid"], 5))


def comp_grade(info: mne.Info) -> int:
    """CTF software-gradient compensation grade of the MEG channels (0: none), as MNE stores it in the upper 16 bits
    of their coil type (mne.io has no public get_current_comp)."""
    kinds = [c["coil_type"] >> 16 for c in info["chs"] if c["kind"] == mne.io.constants.FIFF.FIFFV_MEG_CH]
    return int(kinds[0]) if kinds else 0


def _meg_sensor_key(info: mne.Info) -> str:
    return _digest(VERSION["meg"], "meg", info.ch_names, [c["coil_type"] for c in info["chs"]],
                   np.round(np.array([c["loc"] for c in info["chs"]]), 6), info["comps"] and
                   [c["kind"] for c in info["comps"]], comp_grade(info))


def _trans_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(translation mm, rotation deg) between two 4 x 4 rigid transforms."""
    d = np.linalg.inv(a) @ b
    angle = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
    return float(np.linalg.norm(d[:3, 3]) * 1e3), float(angle)


def read_fif_info(path: Path) -> mne.Info:
    """mne.io.read_info of a raw fif, reading only the bytes before the first data buffer (mne scans whole files,
    slow for many GB on network storage): FIFF tag headers are walked to the first FIFF_DATA_BUFFER, that head is
    copied to a temporary file and read there. Falls back to the whole file."""
    end, pos, head = 0, 0, b""
    with open(path, "rb") as fh:
        while pos >= 0:
            while len(head) < pos + 16:  # read in large chunks: one request per file on network storage
                chunk = fh.read(max(2 ** 22, pos + 16 - len(head)))
                if not chunk:
                    break
                head += chunk
            if len(head) < pos + 16:
                break
            kind, _, size, nxt = struct.unpack(">iIii", head[pos:pos + 16])
            if kind == FIFF.FIFF_DATA_BUFFER:
                end = pos
                break
            pos = pos + 16 + size if nxt == 0 else nxt
    head = head[:end]
    if not end:
        return mne.io.read_info(path, verbose="ERROR")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "head_meg.fif"
        copy.write_bytes(head)
        return mne.io.read_info(copy, verbose="ERROR")


def _file_infos(path: Path):
    """[(info, acq)] of a neural file without reading its data (BrainVision: sidecars; fif: header)."""
    m = ENTITY.match(path.name.rsplit(".", 1)[0])
    if path.suffix == ".fif":
        return read_fif_info(path), m["acq"]
    ch = read_channels(path)
    eeg = ch[ch.mne_type == "eeg"]
    info = mne.create_info(list(eeg.name), 1000.0, "eeg")
    info["bads"] = list(eeg.name[eeg["status"] == "bad"]) if "status" in eeg else []
    pos = eeg[["x", "y", "z"]].to_numpy(float)
    ok = np.isfinite(pos).all(1)
    if ok.any():
        stem = Path(str(path)[:str(path).index("_task-")] + (f"_acq-{m['acq']}" if m["acq"] else ""))
        coord = Path(f"{stem}_coordsystem.json")
        lm = json.loads(coord.read_text()).get("AnatomicalLandmarkCoordinates") or {} if coord.exists() else {}
        fid = {k: np.asarray(lm[b], float) for k, b in (("nasion", "NAS"), ("lpa", "LPA"), ("rpa", "RPA"))
               if b in lm}
        info.set_montage(mne.channels.make_dig_montage(dict(zip(eeg.name[ok], pos[ok])), coord_frame="head",
                                                       **fid), on_missing="ignore", verbose="ERROR")
    return info, m["acq"]


def scan(std_dir: str | Path):
    """Yield (relative file, info, acq) of every neural file of a standardised dataset (headers / sidecars only;
    info is None and acq the error for a file that cannot be read, e.g. one still being written)."""
    std_dir = Path(std_dir)
    sidecar_cache = {}
    for path in _neural_files(std_dir):
        rel = str(path.relative_to(std_dir))
        try:
            if path.suffix == ".vhdr":
                key = tuple(Path(f).read_bytes() for f in _sidecars(path))
                if key not in sidecar_cache:
                    sidecar_cache[key] = _file_infos(path)
                info, acq = sidecar_cache[key]
            else:
                info, acq = _file_infos(path)
        except Exception as err:
            yield rel, None, f"unreadable: {err!r}"
            continue
        yield rel, info, acq


def _info_key(info: mne.Info) -> str:
    """Content hash of an info's sensors, digitisation and compensation (not dev_head_t, not bads)."""
    return _digest(info.ch_names, [c["kind"] for c in info["chs"]], [c["coil_type"] for c in info["chs"]],
                   np.round(np.nan_to_num(np.array([c["loc"] for c in info["chs"]])), 7),
                   np.round(np.array([d["r"] for d in info["dig"] or []]), 7).reshape(-1, 3),
                   [d["kind"] for d in info["dig"] or []], [c["kind"] for c in info["comps"]],
                   comp_grade(info))


def extract_infos(records, infos_dir: str | Path) -> None:
    """
    Save what the forward models need, so they can be recomputed after the data are deleted:
    <infos_dir>/info_<hash>-info.fif (EEG / MEG / reference channels of each distinct sensor set, digitisation,
    compensation) and files.json ({file: {info, acq, dev_head_t, bads} or {error}}, merged with an existing one).
    """
    infos_dir = Path(infos_dir)
    infos_dir.mkdir(parents=True, exist_ok=True)
    index_path = infos_dir / "files.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for rel, info, acq in records:
        if info is None:
            index.setdefault(rel, {"error": acq})
            continue
        picks = mne.pick_types(info, meg=True, ref_meg=True, eeg=True, exclude=[])
        small = mne.pick_info(info, picks)
        bads = list(small["bads"])
        trans = small["dev_head_t"]
        with small._unlock():
            small["bads"] = []
        key = _info_key(small)
        path = infos_dir / f"info_{key}-info.fif"
        if not path.exists():
            mne.io.write_info(path, small)
        index[rel] = {"info": key, "acq": acq, "bads": bads,
                      "dev_head_t": None if trans is None else trans["trans"].tolist()}
    index_path.write_text(json.dumps(dict(sorted(index.items())), indent=0))


def load_infos(infos_dir: str | Path):
    """Yield (relative file, info, acq) from extract_infos' output (dev_head_t and bads per file restored)."""
    infos_dir = Path(infos_dir)
    cache = {}
    for rel, e in json.loads((infos_dir / "files.json").read_text()).items():
        if "error" in e:
            yield rel, None, e["error"]
            continue
        if e["info"] not in cache:
            cache[e["info"]] = mne.io.read_info(infos_dir / f"info_{e['info']}-info.fif", verbose="ERROR")
        info = cache[e["info"]].copy()
        with info._unlock():
            info["bads"] = list(e["bads"])
            if e["dev_head_t"] is not None:
                info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.array(e["dev_head_t"]))
        yield rel, info, e["acq"]


def load_export_infos(infos_dir: str | Path):
    """Yield (relative file, info, acq) from the export driver's infos (<hash>-info.fif and files.tsv: file, info)."""
    infos_dir = Path(infos_dir)
    cache = {}
    for line in (infos_dir / "files.tsv").read_text().splitlines()[1:]:
        rel, key = line.split("\t")[:2]
        if key not in cache:
            cache[key] = mne.io.read_info(infos_dir / f"{key}-info.fif", verbose="ERROR")
        m = ENTITY.match(Path(rel).name.rsplit(".", 1)[0])
        yield rel, cache[key], m["acq"] if m else None


def records(source: str | Path):
    """(file, info, acq) records of a standardised dataset, an export infos folder (files.tsv) or extract_infos'
    output (files.json)."""
    source = Path(source)
    if (source / "files.tsv").exists():
        return load_export_infos(source)
    if (source / "files.json").exists():
        return load_infos(source)
    return scan(source)


def collect_montages(records) -> tuple[dict, dict, dict]:
    """
    ({montage_id: montage}, {relative file: [montage ids]}, {relative file: reason skipped}) of (file, info, acq)
    records (scan, load_infos). EEG montages are keyed by channel names, positions and fiducials; MEG has one
    montage per subject, session and sensor set (meg_session_montage).
    """
    montages, files, skipped, sessions = {}, {}, {}, {}
    for rel, info, acq in records:
        if info is None:
            skipped[rel] = acq
            continue
        m = ENTITY.match(Path(rel).name.rsplit(".", 1)[0])
        if len(mne.pick_types(info, eeg=True, exclude=[])):
            mon = eeg_montage(info, acq)
            if "skip" in mon:
                skipped[rel] = mon["skip"]
            else:
                mid = f"eeg{'-' + acq if acq else ''}_{_eeg_key(mon)}"
                prev = montages.setdefault(mid, {**mon, "files": [], "subjects": set()})
                prev["bads"] = sorted(set(prev["bads"]) | set(mon["bads"]))
                prev["files"].append(rel)
                prev["subjects"].add(m["sub"])
                files.setdefault(rel, []).append(mid)
        if len(mne.pick_types(info, meg=True, ref_meg=False, exclude=[])):
            mon = meg_montage(info)
            if "skip" in mon:
                skipped[rel] = mon["skip"]
            else:
                sessions.setdefault((m["sub"], m["ses"], _meg_sensor_key(mon["info"])), []).append((rel, mon))
    for (sub, ses, skey), runs in sessions.items():
        mon = meg_session_montage(runs)
        mid = f"meg_sub-{sub}_ses-{ses}_{_digest(skey, np.round(mon['info']['dev_head_t']['trans'], 6))}"
        montages[mid] = {**mon, "files": [r for r, _ in runs], "subjects": {sub}}
        for rel, _ in runs:
            files.setdefault(rel, []).append(mid)
    return montages, files, skipped


def meg_session_montage(runs) -> dict:
    """One MEG montage for a session's runs [(file, meg_montage)]: the run whose head origin (device frame) is
    nearest the runs' mean, bads merged, the spread of the runs' head positions around it recorded."""
    origins = np.array([np.linalg.inv(mon["info"]["dev_head_t"]["trans"])[:3, 3] for _, mon in runs])
    rep = int(np.argmin(np.linalg.norm(origins - origins.mean(0), axis=1)))
    rep_t = runs[rep][1]["info"]["dev_head_t"]["trans"]
    moves = np.array([_trans_distance(rep_t, mon["info"]["dev_head_t"]["trans"]) for _, mon in runs])
    out = dict(runs[rep][1])
    out["bads"] = sorted({b for _, mon in runs for b in mon["bads"]})
    out["head_position"] = {"representative_file": runs[rep][0], "n_runs": len(runs),
                            "max_shift_mm": round(float(moves[:, 0].max()), 1),
                            "median_shift_mm": round(float(np.median(moves[:, 0])), 1),
                            "max_rotation_deg": round(float(moves[:, 1].max()), 1)}
    return out


def _sidecars(path: Path) -> list:
    """channels.tsv, electrodes.tsv and coordsystem.json of a BrainVision recording (those that exist)."""
    m = ENTITY.match(path.name.rsplit(".", 1)[0])
    stem = str(path)[:str(path).index("_task-")] + (f"_acq-{m['acq']}" if m["acq"] else "")
    base = re.sub(r"_eeg\.vhdr$|_ieeg\.vhdr$", "", str(path))
    return [p for p in (f"{base}_channels.tsv", f"{stem}_electrodes.tsv", f"{stem}_coordsystem.json")
            if Path(p).exists()]


# ---------------------------------------------------------------------------------------------------------------
# forward models
# ---------------------------------------------------------------------------------------------------------------

def fit_fiducials(fid: np.ndarray, fid_target: np.ndarray) -> np.ndarray:
    """4 x 4 similarity transform (rotation, translation, one scale) taking `fid` onto `fid_target`."""
    return mne.coreg.fit_matched_points(fid, fid_target, scale=True, out="trans")


def fit_scalp(pos: np.ndarray, scalp_tree, start: np.ndarray, anchors=None, anchor_target=None,
              n_iter: int = 30) -> np.ndarray:
    """Similarity ICP of electrode positions onto a scalp (cKDTree of its points), from `start`; anchor points
    (fiducials, 10-20 landmarks) pull towards `anchor_target` with half the electrodes' total weight."""
    src, weights = pos, np.ones(len(pos))
    if anchors is not None:
        src = np.vstack([pos, anchors])
        weights = np.r_[weights, np.full(len(anchors), len(pos) / 2 / len(anchors))]
    t = start
    for _ in range(n_iter):
        moved = mne.transforms.apply_trans(t, pos)
        target = scalp_tree.data[scalp_tree.query(moved)[1]]
        if anchors is not None:
            target = np.vstack([target, anchor_target])
        new = mne.coreg.fit_matched_points(src, target, scale=True, weights=weights, out="trans")
        if np.allclose(new, t, atol=1e-6):
            break
        t = new
    return t


def fit_sphere(pos: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares sphere (centre, radius, rms residual) through points."""
    a = np.c_[2 * pos, np.ones(len(pos))]
    sol = np.linalg.lstsq(a, (pos ** 2).sum(1), rcond=None)[0]
    centre = sol[:3]
    radius = float(np.sqrt(sol[3] + centre @ centre))
    rms = float(np.sqrt(np.mean((np.linalg.norm(pos - centre, axis=1) - radius) ** 2)))
    return centre, radius, rms


DEEP_SENSOR_M = 0.03
SPHERE_RMS_M = 5e-4  # positions this close to a sphere are a spherical template (biosemi, easycap-M*, .bvef)
LANDMARKS_1020 = (("Fpz", (0, 1, 0)), ("T7", (-1, 0, 0)), ("T8", (1, 0, 0)), ("Oz", (0, -1, 0)), ("Cz", (0, 0, 1)))


def _anchors(mon: dict, pos: np.ndarray, tpl: dict) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Anchor points and their fsaverage targets: the 10-20 landmarks of a spherical template (its equator and
    vertex are the Fpz-T7-Oz-T8 circle and Cz), else the fiducials (None if not stored)."""
    centre, radius, rms = fit_sphere(pos) if len(pos) >= 8 else (None, None, np.inf)
    if rms < SPHERE_RMS_M:
        names = tuple(n for n, _ in LANDMARKS_1020)
        src = centre + radius * np.array([d for _, d in LANDMARKS_1020], float)
        return src, template_positions("standard_1005", names), (
            f"spherical template (r = {radius * 1e3:.0f} mm, rms {rms * 1e3:.2f} mm): its 10-20 equator and vertex "
            "(Fpz, T7, T8, Oz, Cz directions) fitted to fsaverage's standard_1005 positions")
    if mon["fid"] is not None:
        return mon["fid"], tpl["fid"], "fiducials (NAS, LPA, RPA) fitted to fsaverage's"
    return None, None, "no fiducials stored: positions taken as head coordinates"


def _coreg_report(t: np.ndarray, pos: np.ndarray, anchors, target, tpl: dict) -> dict:
    """Scale, anchor residuals and electrode-scalp distances (mm) of a transform."""
    dist = tpl["scalp_tree"].query(mne.transforms.apply_trans(t, pos))[0] * 1e3
    out = {"scale": round(float(np.cbrt(abs(np.linalg.det(t[:3, :3])))), 4),
           "scalp_distance_mm": {"median": round(float(np.median(dist)), 1), "max": round(float(dist.max()), 1)}}
    if anchors is not None:
        res = np.linalg.norm(mne.transforms.apply_trans(t, anchors) - target, axis=1) * 1e3
        out["anchor_residual_mm"] = np.round(res, 1).tolist()
    return out


def _eeg_info(mon: dict, tpl: dict) -> tuple[mne.Info, np.ndarray, dict]:
    """An info with the montage's positioned EEG channels moved to fsaverage; positions; coregistration."""
    keep = [i for i, p in enumerate(mon["pos"]) if np.isfinite(p).all() and np.any(p != 0)]
    names = [mon["ch_names"][i] for i in keep]
    pos = mon["pos"][keep]
    same = template_positions("standard_1005", tuple(names))
    if len(pos) >= 8 and fit_sphere(pos)[2] < SPHERE_RMS_M and np.isfinite(same).all():
        coreg = {"method": "spherical template with 10-05 names: replaced by MNE's standard_1005 positions of the "
                           "same names (already in fsaverage head coordinates); MNE projects onto the scalp",
                 "final": _coreg_report(np.eye(4), same, None, None, tpl)}
        return _positioned_info(names, same, tpl), same, coreg
    anchors, target, how = _anchors(mon, pos, tpl)
    coreg = {"anchors": how, "method": "similarity fit (rotation, translation, one scale) of the anchors, refined "
                                       "by a similarity ICP of the electrodes to the fsaverage scalp (anchors "
                                       "weighted as half of all electrodes); MNE then projects onto the scalp"}
    start = np.eye(4)
    if anchors is not None:
        start = mne.coreg.fit_matched_points(anchors, target, scale=True, out="trans")
        coreg["after_anchor_fit"] = _coreg_report(start, pos, anchors, target, tpl)
    t = fit_scalp(pos, tpl["scalp_tree"], start, anchors, target)
    coreg["final"] = _coreg_report(t, pos, anchors, target, tpl)
    pos = mne.transforms.apply_trans(t, pos)
    return _positioned_info(names, pos, tpl), pos, coreg


def _positioned_info(names, pos: np.ndarray, tpl: dict) -> mne.Info:
    """EEG info with `pos` (fsaverage head coordinates) and fsaverage's fiducials."""
    info = mne.create_info(list(names), 1000.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(names, pos)), coord_frame="head",
                                                   nasion=tpl["fid"][0], lpa=tpl["fid"][1], rpa=tpl["fid"][2]),
                     verbose="ERROR")
    return info


def compute_forward(info: mne.Info, kind: str, tpl: dict) -> mne.Forward:
    """Fixed-orientation (surface-normal) forward solution on the fsaverage template head."""
    # reference sensors matter only through CTF compensation (info["comps"]); KIT / others without it ignore them
    fwd = mne.make_forward_solution(info, tpl["trans"], tpl["src"], tpl["bem_eeg" if kind == "eeg" else "bem_meg"],
                                    meg=kind == "meg", eeg=kind == "eeg", mindist=MINDIST_MM, n_jobs=1,
                                    ignore_ref=not info["comps"], verbose="ERROR")
    return mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose="ERROR")


def parcel_leadfield(fwd: mne.Forward, labels, ch_scale: np.ndarray | None = None,
                     head_mri_t: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """
    (n_channels, n_parcels) sign-flipped mean leadfield and the parcel table. `ch_scale` (per channel) weighs
    channels for the quality numbers only (mixed MEG channel types); `head_mri_t` takes the source positions of a
    forward solution (head coordinates) back to MRI coordinates for the centroids (fsaverage: ~MNI305 mm).
    """
    gain = fwd["sol"]["data"]
    src = fwd["src"]
    offset = (0, len(src[0]["vertno"]))
    weight = np.ones(len(gain)) if ch_scale is None else ch_scale
    lf = np.zeros((len(gain), len(labels)))
    table = {k: [] for k in ("parcel_names", "parcel_network", "parcel_hemi", "parcel_centroid_mm",
                             "parcel_n_dipoles", "flip_energy_frac", "svd1_energy_frac")}
    for j, lab in enumerate(labels):
        h = 0 if lab.hemi == "lh" else 1
        verts = np.intersect1d(src[h]["vertno"], lab.vertices)
        cols = offset[h] + np.searchsorted(src[h]["vertno"], verts)
        flip = mne.label_sign_flip(lab, src)
        g = gain[:, cols]
        lf[:, j] = g @ flip / len(cols)
        s = np.linalg.svd(g * weight[:, None], compute_uv=False)
        captured = np.sum(((g * weight[:, None]) @ flip) ** 2) / len(cols)
        name = lab.name.rsplit("-", 1)[0]
        table["parcel_names"].append(name)
        table["parcel_network"].append(name.split("_")[2])
        table["parcel_hemi"].append(lab.hemi)
        centroid = src[h]["rr"][verts].mean(0)
        if head_mri_t is not None:
            centroid = mne.transforms.apply_trans(head_mri_t, centroid)
        table["parcel_centroid_mm"].append(centroid * 1e3)
        table["parcel_n_dipoles"].append(len(cols))
        table["flip_energy_frac"].append(captured / s[0] ** 2)
        table["svd1_energy_frac"].append(s[0] ** 2 / np.sum(s ** 2))
    table = {k: np.asarray(v) for k, v in table.items()}
    return lf, table


def average_reference(leadfield: np.ndarray, ch_names, exclude=()) -> np.ndarray:
    """EEG leadfield re-referenced to the mean of the channels not in `exclude` (e.g. the bads)."""
    use = np.array([n not in set(exclude) for n in ch_names])
    return leadfield - leadfield[use].mean(0, keepdims=True)


def _type_scale(info: mne.Info, gain: np.ndarray) -> np.ndarray:
    """Per-channel weights equalising the channel types' total leadfield energy."""
    types = np.array(info.get_channel_types())
    w = np.ones(len(types))
    for t in set(types):
        w[types == t] = 1 / np.sqrt(np.mean(gain[types == t] ** 2))
    return w


def _clear_inner_skull(info: mne.Info, tpl: dict, step_mm: float = 2.0, max_mm: float = 20.0):
    """
    (info, shift mm, dropped channels) so that no MEG sensor lies inside the template inner skull: channels
    inside it that are bad or lie DEEP_SENSOR_M closer to the device origin than the median sensor are dropped
    (corrupt positions: karunathilake2023's KIT channel MEG 056 sits 68 mm from the origin, the others >= 114
    mm, and is marked bad in 29 of 39 sessions); if good ones
    remain inside (a head deeper in the helmet than fsaverage's size allows), the head is moved down in the head
    frame by step_mm until they clear it (at most max_mm; dev_head_t of the returned copy changes).
    """
    hull = Delaunay(tpl["bem_meg"]["surfs"][0]["rr"])  # MRI coordinates; the inner skull is nearly convex
    head_mri = tpl["trans"]["trans"]

    def inside(t):
        picks = mne.pick_types(info, meg=True, ref_meg=False, exclude=[])
        rr = mne.transforms.apply_trans(head_mri @ t, np.array([info["chs"][i]["loc"][:3] for i in picks]))
        return [info.ch_names[i] for i, f in zip(picks, hull.find_simplex(rr) >= 0) if f]

    picks = mne.pick_types(info, meg=True, ref_meg=False, exclude=[])
    norm = {info.ch_names[i]: np.linalg.norm(info["chs"][i]["loc"][:3]) for i in picks}
    deep = np.median(list(norm.values())) - DEEP_SENSOR_M  # far inside the helmet: a corrupt position
    dropped = [n for n in inside(info["dev_head_t"]["trans"]) if n in info["bads"] or norm[n] < deep]
    if dropped:
        info = mne.pick_info(info, [i for i, n in enumerate(info.ch_names) if n not in dropped])
    shift = 0.0
    while shift <= max_mm:
        t = info["dev_head_t"]["trans"].copy()
        t[2, 3] += shift / 1e3
        if not inside(t):
            if shift:
                info = info.copy()
                with info._unlock():
                    info["dev_head_t"] = mne.transforms.Transform("meg", "head", t)
            return info, shift, dropped
        shift += step_mm
    return info, 0.0, dropped  # leave it to make_forward_solution to report


def montage_forward(mon: dict, tpl: dict, templates: dict) -> dict:
    """Arrays and provenance of one montage's parcel forward model (MONTAGE_KEYS)."""
    templates_json = json.dumps(templates, sort_keys=True)
    if mon["kind"] == "eeg":
        info, pos, coreg = _eeg_info(mon, tpl)
        source = mon["positions"]
    else:
        info = mon["info"]
        coreg = {"method": "the recording's dev_head_t; its head frame (fiducial-defined) taken as the scaled "
                           "fsaverage's head frame (no individual MRI)"}
        fid = _fiducials(info)
        scale = 1.0
        if fid is not None:  # fsaverage -> recording fiducials; 3 decimals so sessions share scaled templates
            scale = round(float(np.cbrt(abs(np.linalg.det(fit_fiducials(tpl["fid"], fid)[:3, :3])))), 3)
        coreg["head_scale"] = scale
        coreg["head_scale_method"] = ("fsaverage scaled uniformly by the scale of the similarity fit of its "
                                      "fiducials to the recording's" if fid is not None
                                      else "no fiducials stored: fsaverage unscaled")
        coreg["head_position"] = mon.get("head_position")
        tpl = scale_template(templates_json, scale)
        source = {"source": "device + dev_head_t (as stored)",
                  "dev_head_t": np.round(info["dev_head_t"]["trans"], 6).tolist()}
        info, shift, dropped = _clear_inner_skull(info, tpl)
        if dropped:
            coreg["dropped_bad_sensors_inside_inner_skull"] = dropped
        if shift:
            coreg["head_lowered_mm"] = shift
            coreg["note"] = (f"sensors inside the fsaverage inner skull at the stored head position: head moved "
                             f"{shift} mm down (head frame) until they cleared it")
    fwd = compute_forward(info, mon["kind"], tpl)
    names = fwd["sol"]["row_names"]
    if mon["kind"] == "meg":
        idx = [info.ch_names.index(n) for n in names]
        pos = np.array([info["chs"][i]["loc"][:3] for i in idx])
        pos = mne.transforms.apply_trans(info["dev_head_t"], pos)
        ch_types = np.array(mne.pick_info(info, idx).get_channel_types())
        weight = _type_scale(mne.pick_info(info, idx), fwd["sol"]["data"])
    else:
        ch_types = np.array(["eeg"] * len(names))
        weight = None
    head_mri_t = tpl["trans"]["trans"] if fwd["src"][0]["coord_frame"] == FIFF.FIFFV_COORD_HEAD else None
    lf, table = parcel_leadfield(fwd, tpl["labels"], weight, head_mri_t)
    table["parcel_centroid_mm"] /= tpl.get("scale", 1.0)  # fsaverage (unscaled) MRI ~ MNI305 mm
    out = {"leadfield": lf.astype(np.float32), "ch_names": np.array(names), "ch_types": ch_types,
           "bads": np.array([b for b in mon["bads"] if b in names], dtype=str),
           "sensor_pos": pos.astype(np.float32), **table}
    if mon["kind"] == "eeg":
        out["leadfield_avgref"] = average_reference(lf, names).astype(np.float32)
    prov = {"version": VERSION[mon["kind"]], "kind": mon["kind"], "mne": mne.__version__, "positions": source,
            "coregistration": coreg, "head_model": "fsaverage (MNE OSF), " + (
                "3-layer BEM 5120x3, conductivity 0.3/0.006/0.3 S/m" if mon["kind"] == "eeg"
                else f"1-layer inner-skull BEM 5120, 0.3 S/m, scaled x{tpl.get('scale', 1.0)}"),
            "source_space": f"fsaverage ico-5 cortex, fixed surface-normal, mindist {MINDIST_MM} mm, "
                            f"{fwd['nsource']} dipoles", "parcellation": PARC, "annot": templates["annot"],
            "parcel_leadfield": "sign-flipped mean of the parcel's dipole leadfields (mne.label_sign_flip)",
            "units": "V/(A*m)" if mon["kind"] == "eeg" else "T/(A*m), T/m/(A*m) for gradiometers",
            "reference": "unreferenced (leadfield); average of all EEG channels, bads included (leadfield_avgref)"
            if mon["kind"] == "eeg" else None,
            "missing_positions_dropped": mon.get("missing_positions", []),
            "bads": "listed, included in the leadfield"}
    if mon["kind"] == "meg" and info["comps"]:
        prov["ctf_compensation_grade"] = comp_grade(info)
    out["provenance"] = np.array(json.dumps(prov))
    return out


def _summary_entry(mid: str, mon: dict, path: Path) -> dict:
    with np.load(path) as z:
        prov = json.loads(str(z["provenance"]))
        frac = z["flip_energy_frac"]
        return {"montage": mid, "kind": mon["kind"], "file": path.name, "n_channels": int(z["leadfield"].shape[0]),
                "n_files": len(mon["files"]), "subjects": sorted(mon["subjects"]), "bads": list(z["bads"]),
                "positions": prov["positions"], "coregistration": prov["coregistration"],
                "flip_energy_frac": {"median": round(float(np.median(frac)), 3),
                                     "p5": round(float(np.percentile(frac, 5)), 3),
                                     "min": round(float(frac.min()), 3)}}


def _dataset_name(std_dir: Path) -> str:
    desc = std_dir / "dataset_description.json"
    name = json.loads(desc.read_text()).get("CnspDataset") if desc.exists() else None
    if name:
        return name
    parts = [p for p in std_dir.resolve().parts if p not in ("standardised", "run2", "dlexp", "infos")]
    return parts[-1]


def run(std_dir: str | Path, out_dir: str | Path, template_dir: str | Path, dataset: str | None = None) -> dict:
    """Forward models of every montage of a standardised dataset (resumable); returns its summary."""
    std_dir, out_dir = Path(std_dir), Path(out_dir)
    templates = fetch_templates(template_dir)
    tpl = _load(json.dumps(templates, sort_keys=True))
    dataset = dataset or _dataset_name(std_dir)
    dest = out_dir / dataset
    dest.mkdir(parents=True, exist_ok=True)
    montages, files, skipped = collect_montages(records(std_dir))
    unreadable = [f for f, why in skipped.items() if why.startswith("unreadable")]
    if not files or unreadable:  # source gone or being deleted: keep the previous results untouched
        raise RuntimeError(f"{dataset}: {std_dir} has {len(files)} usable files, {len(unreadable)} unreadable; "
                           "nothing written (re-run when its data or infos are complete)")
    entries, failed = [], {}
    for mid, mon in montages.items():
        path = dest / f"forward_{mid}.npz"
        if not path.exists():
            log.info("%s: computing %s (%d files)", dataset, mid, len(mon["files"]))
            try:
                arrays = montage_forward(mon, tpl, templates)
            except Exception as err:
                log.exception("%s: %s failed", dataset, mid)
                failed[mid] = repr(err)
                continue
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(path)
        entries.append(_summary_entry(mid, mon, path))
    for stale in set(dest.glob("forward_*.npz")) - {dest / f"forward_{mid}.npz" for mid in montages}:
        log.info("%s: removing %s (no montage uses it: older version or grouping)", dataset, stale.name)
        stale.unlink()
    summary ={"dataset": dataset, "standardised": str(std_dir), "n_files": len(files) + len(skipped),
               "montages": entries, "failed": failed, "files": files, "skipped": skipped}
    (dest / "forward_summary.json").write_text(json.dumps(summary, indent=1))
    write_index(out_dir)
    return summary


def write_index(out_dir: str | Path) -> None:
    """<out_dir>/index.json: per dataset its montages (kind, channels, files, quality) and skipped files."""
    out_dir = Path(out_dir)
    index = {}
    for path in sorted(out_dir.glob("*/forward_summary.json")):
        s = json.loads(path.read_text())
        index[s["dataset"]] = {"montages": [{k: e[k] for k in ("montage", "kind", "file", "n_channels", "n_files",
                                                               "flip_energy_frac")} for e in s["montages"]],
                               "n_files": s["n_files"], "n_skipped": len(s["skipped"]), "failed": s["failed"]}
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("paths", nargs="+", help="<std_dir> [<std_dir> ...] <out_dir>")
    p.add_argument("--templates", help="template folder (default <out_dir>/templates)")
    p.add_argument("--dataset", help="dataset name (one std_dir only; default from the path)")
    a = p.parse_args(argv)
    *std_dirs, out_dir = a.paths
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for std_dir in std_dirs:
        try:
            s = run(std_dir, out_dir, a.templates or Path(out_dir) / "templates", a.dataset)
        except Exception:
            log.exception("%s failed", std_dir)
            continue
        log.info("%s: %d montages, %d failed, %d files skipped", s["dataset"], len(s["montages"]),
                 len(s["failed"]), len(s["skipped"]))


if __name__ == "__main__":
    main()
