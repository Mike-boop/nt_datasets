"""Template forward models (preprocess/neural/forward.py) on synthetic montages and leadfields (no fsaverage)."""
import mne
import numpy as np
import pytest
from scipy.spatial import cKDTree

from cnsp_datasets.preprocess.neural import forward as fw


def _sphere(n, r=0.09, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v[:, 2] = np.abs(v[:, 2])
    return r * v / np.linalg.norm(v, axis=1, keepdims=True)


def _similarity(scale, angle_deg, shift):
    a = np.radians(angle_deg)
    t = np.eye(4)
    t[:3, :3] = scale * np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t[:3, 3] = shift
    return t


def _fake_forward(n_ch=8, seed=1):
    """Two hemispheres of 6 sources; parcel lh-0 has one pattern with normals flipped, as label_sign_flip sees."""
    rng = np.random.default_rng(seed)
    nn = np.tile([0, 0, 1.0], (6, 1))
    nn[[1, 3]] *= -1  # opposite normals in the same parcel
    src = [{"vertno": np.arange(6), "nn": nn.copy(), "rr": rng.normal(size=(6, 3)) * 0.01, "type": "surf"}
           for _ in range(2)]
    pattern = rng.normal(size=n_ch)
    gain = rng.normal(size=(n_ch, 12))
    gain[:, :4] = pattern[:, None] * np.sign(nn[:4, 2])  # a dipole's field flips with its normal
    labels = [mne.Label(np.arange(4), hemi="lh", name="7Networks_LH_SomMot_1-lh"),
              mne.Label(np.arange(4, 6), hemi="lh", name="7Networks_LH_Vis_1-lh"),
              mne.Label(np.arange(6), hemi="rh", name="7Networks_RH_Default_1-rh")]
    return {"sol": {"data": gain}, "src": src}, labels, pattern


def test_parcel_leadfield_sign_flip():
    fwd, labels, pattern = _fake_forward()
    lf, table = fw.parcel_leadfield(fwd, labels)
    assert lf.shape == (8, 3)
    assert np.allclose(np.abs(lf[:, 0]), np.abs(pattern))  # flips undo the opposite normals: no cancellation
    assert table["flip_energy_frac"][0] == pytest.approx(1.0)
    assert table["svd1_energy_frac"][0] == pytest.approx(1.0)
    assert np.all(table["flip_energy_frac"] <= 1 + 1e-9)
    assert list(table["parcel_network"]) == ["SomMot", "Vis", "Default"]
    assert list(table["parcel_hemi"]) == ["lh", "lh", "rh"]
    assert list(table["parcel_n_dipoles"]) == [4, 2, 6]
    assert table["parcel_centroid_mm"].shape == (3, 3)


def test_average_reference():
    lf = np.random.default_rng(0).normal(size=(5, 3))
    names = list("abcde")
    assert np.allclose(fw.average_reference(lf, names).sum(0), 0)
    out = fw.average_reference(lf, names, exclude=["e"])
    assert np.allclose(out[:4].sum(0), 0) and not np.allclose(out.sum(0), 0)


def test_fit_fiducials_recovers_similarity():
    fid = np.array([[0, 0.1, 0], [-0.08, 0, 0], [0.08, 0, 0]])
    t = _similarity(1.1, 10, [0.002, -0.003, 0.004])
    fit = fw.fit_fiducials(fid, mne.transforms.apply_trans(t, fid))
    assert np.allclose(fit, t, atol=1e-6)


def test_fit_scalp_recovers_scale_and_shift():
    scalp = _sphere(4000, seed=1)
    pos = _sphere(60, seed=2)  # electrodes on the same head, then shrunk and shifted
    t = _similarity(0.85, 0, [0.0, 0.004, -0.003])
    fit = fw.fit_scalp(mne.transforms.apply_trans(t, pos), cKDTree(scalp), np.eye(4))
    moved = mne.transforms.apply_trans(fit @ t, pos)
    assert np.median(np.linalg.norm(moved, axis=1) - 0.09) == pytest.approx(0, abs=1e-3)


def _write(path, names, pos, bads=()):
    info = mne.create_info(names, 100.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(dict(zip(names, pos)), coord_frame="head",
                                                   nasion=[0, 0.1, 0], lpa=[-0.08, 0, 0], rpa=[0.08, 0, 0]))
    info["bads"] = list(bads)
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.io.RawArray(np.zeros((len(names), 500)), info).save(path, verbose="ERROR")


def test_read_fif_info_head_only(tmp_path):
    path = tmp_path / "sub-01_ses-01_task-x_run-001_meg.fif"
    _write(path, ["a", "b", "c"], _sphere(3), bads=["b"])
    info = fw.read_fif_info(path)
    full = mne.io.read_info(path, verbose="ERROR")
    assert info.ch_names == full.ch_names and info["bads"] == ["b"]
    assert np.allclose([c["loc"] for c in info["chs"]], [c["loc"] for c in full["chs"]], equal_nan=True)
    assert fw._fiducials(info) is not None


def test_collect_montages(tmp_path):
    names = ["Fz", "Cz", "Pz", "Oz"]
    pos = _sphere(4)
    for sub, p, bads in (("01", pos, ["Cz"]), ("02", pos, ["Pz"]), ("03", pos * 1.05, [])):
        _write(tmp_path / f"sub-{sub}/ses-01/meg/sub-{sub}_ses-01_task-x_run-001_meg.fif", names, p, bads)
    _write(tmp_path / "sub-01/ses-01/meg/sub-01_ses-01_task-x_acq-aroundEar_run-001_meg.fif", names, pos)
    montages, files, skipped = fw.collect_montages(fw.scan(tmp_path))
    assert len(montages) == 2  # 01 and 02 share positions; 03 differs
    shared = montages[files["sub-01/ses-01/meg/sub-01_ses-01_task-x_run-001_meg.fif"][0]]
    assert shared["ch_names"] == names and shared["bads"] == ["Cz", "Pz"] and shared["subjects"] == {"01", "02"}
    assert list(skipped) == ["sub-01/ses-01/meg/sub-01_ses-01_task-x_acq-aroundEar_run-001_meg.fif"]


def test_trans_distance():
    a = np.eye(4)
    b = _similarity(1.0, 3, [0.001, 0, 0])
    mm, deg = fw._trans_distance(a, b)
    assert mm == pytest.approx(1.0) and deg == pytest.approx(3.0)


def test_infos_round_trip(tmp_path):
    names = ["Fz", "Cz", "Pz", "Oz"]
    for sub, bads in (("01", ["Cz"]), ("02", [])):
        _write(tmp_path / f"std/sub-{sub}/ses-01/meg/sub-{sub}_ses-01_task-x_run-001_meg.fif", names, _sphere(4),
               bads)
    fw.extract_infos(fw.scan(tmp_path / "std"), tmp_path / "infos")
    assert len(list((tmp_path / "infos").glob("info_*-info.fif"))) == 1  # one sensor set, bads per file
    direct = fw.collect_montages(fw.scan(tmp_path / "std"))
    saved = fw.collect_montages(fw.load_infos(tmp_path / "infos"))
    assert direct[1] == saved[1] and list(direct[0]) == list(saved[0])
    rel = "sub-01/ses-01/meg/sub-01_ses-01_task-x_run-001_meg.fif"
    assert dict((r, i["bads"]) for r, i, _ in fw.load_infos(tmp_path / "infos"))[rel] == ["Cz"]


def test_export_infos(tmp_path):
    names = ["Fz", "Cz", "Pz", "Oz"]
    path = tmp_path / "std/sub-01/ses-01/meg/sub-01_ses-01_task-x_run-001_meg.fif"
    _write(path, names, _sphere(4), ["Cz"])
    infos = tmp_path / "export" / "infos"
    infos.mkdir(parents=True)
    mne.io.write_info(infos / "abc-info.fif", mne.io.read_info(path, verbose="ERROR"))
    (infos / "files.tsv").write_text("file\tinfo\nsub-01/ses-01/meg/sub-01_ses-01_task-x_run-001_meg.fif\tabc\n")
    assert fw.collect_montages(fw.records(infos))[1] == fw.collect_montages(fw.records(tmp_path / "std"))[1]
    assert fw._dataset_name(infos) == "export"


def test_run_refuses_empty_source(tmp_path, monkeypatch):
    monkeypatch.setattr(fw, "fetch_templates", lambda d: {})
    monkeypatch.setattr(fw, "_load", lambda t: {})
    (tmp_path / "out" / "gone").mkdir(parents=True)
    keep = tmp_path / "out" / "gone" / "forward_eeg_x.npz"
    keep.write_bytes(b"")
    with pytest.raises(RuntimeError, match="0 usable files"):
        fw.run(tmp_path / "gone", tmp_path / "out", tmp_path / "templates", dataset="gone")
    assert keep.exists()


def _mag_info(pos):
    info = mne.create_info([f"M{i}" for i in range(len(pos))], 100.0, "mag")
    for ch, p in zip(info["chs"], pos):
        ch["loc"][:3] = p
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    return info


def test_meg_session_montage():
    runs = []
    for i, dz in enumerate((0.0, 0.004, 0.010)):  # head origins at z = 0, 4, 10 mm: mean 4.7 -> run 1
        info = _mag_info(_sphere(10, 0.12))
        with info._unlock():
            info["dev_head_t"] = mne.transforms.Transform("meg", "head", _similarity(1, 0, [0, 0, -dz]))
            info["bads"] = [f"M{i}"]
        runs.append((f"run-{i}", fw.meg_montage(info)))
    mon = fw.meg_session_montage(runs)
    assert mon["head_position"]["representative_file"] == "run-1"
    assert mon["head_position"]["max_shift_mm"] == pytest.approx(6.0) and mon["bads"] == ["M0", "M1", "M2"]


def test_clear_inner_skull():
    skull = np.vstack([_sphere(500, 0.07), _sphere(500, 0.07) * [1, 1, -1]])
    tpl = {"bem_meg": {"surfs": [{"rr": skull}]}, "trans": {"trans": np.eye(4)}}
    corrupt = np.vstack([_sphere(40, 0.12, seed=3), [[0.0, 0.0, 0.05]]])  # a good channel, corrupt position
    info, shift, dropped = fw._clear_inner_skull(_mag_info(corrupt), tpl)
    assert dropped == ["M40"] and shift == 0 and "M40" not in info.ch_names
    low = _sphere(40, 0.075, seed=3) + [0, 0, -0.01]  # a head deep in the helmet: lateral sensors inside
    info, shift, dropped = fw._clear_inner_skull(_mag_info(low), tpl)
    assert not dropped and 0 < shift <= 20 and info["dev_head_t"]["trans"][2, 3] == pytest.approx(shift / 1e3)


def test_comp_grade_from_coil_type():
    """CTF compensation grade read from the MEG channels' coil type (upper 16 bits); 0 without MEG."""
    import mne

    from cnsp_datasets.preprocess.neural.forward import comp_grade
    info = mne.create_info(["M1", "E1"], 1000.0, ["mag", "eeg"])
    assert comp_grade(info) == 0
    with info._unlock():
        info["chs"][0]["coil_type"] = (3 << 16) | int(info["chs"][0]["coil_type"])
    assert comp_grade(info) == 3
    assert comp_grade(mne.create_info(["E1"], 1000.0, ["eeg"])) == 0
