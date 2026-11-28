"""jehn2025 / jehn2024 adaptors on a synthetic HDF5 archive in the shipped layout."""
import json

import h5py
import mne
import numpy as np
import pytest

from cnsp_datasets.datasets.jehn2024.adaptor import Jehn2024Adaptor
from cnsp_datasets.datasets.jehn2025_base.adaptor import MONTAGE_JSON, read_montage
from cnsp_datasets.datasets.jehn2025_ci.adaptor import Jehn2025CIAdaptor


def _archive(path, fs, subs=("103", "104")):
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        for code in ("111", "221"):
            for role in ("attended", "distractor"):
                f[f"stimulus_files/{code}/{role}_wav"] = (rng.standard_normal(480) * 1000).astype(np.int16)
        for sub in subs:
            for trial, code in ((1, "111"), (2, "221")):
                f[f"eeg/{sub}/{trial}"] = rng.standard_normal((33, 2 * fs))
                f[f"eeg/{sub}/{trial}"].attrs["stimulus"] = code
            f[f"eeg/{sub}/taken_out_indices"] = np.array([3, 5])


def test_jehn2025_ci(tmp_path):
    _archive(tmp_path / "ci_dataset_1kHz.hdf5", 1000)
    trials = list(Jehn2025CIAdaptor(tmp_path).parse())
    assert [(t.subject, t.trial, t.condition) for t in trials] == [
        (3, 1, "natural_fL_ci"), (3, 2, "competing_fR_ci"), (4, 1, "natural_fR_ci"), (4, 2, "competing_fL_ci")]
    raw = trials[0].neural_data_fn()
    assert len(raw.ch_names) == 31 and raw.info["bads"] == [raw.ch_names[3], raw.ch_names[5]]
    names = [s.name for s in trials[1].stimulus]
    assert names == ["polarnacht_1_target", "elbenwald_1_distractor"]
    audio = trials[1].stimulus[0].data_fn()
    assert audio["fs"] == 48000 and audio["data"].dtype == np.float32 and audio["data"].shape == (1, 480)
    assert np.abs(audio["data"]).max() < 1


def test_jehn2025_unknown_group(tmp_path):
    _archive(tmp_path / "ci_dataset_1kHz.hdf5", 1000, subs=("403",))
    with pytest.raises(ValueError, match="first digit"):
        list(Jehn2025CIAdaptor(tmp_path).parse())


def test_jehn2025_option(tmp_path):
    _archive(tmp_path / "ci_dataset_1kHz.hdf5", 1000)
    with pytest.raises(ValueError, match="drift_correction"):
        Jehn2025CIAdaptor(tmp_path, drift_correction="trial")


def test_jehn2024(tmp_path):
    _archive(tmp_path / Jehn2024Adaptor.H5_FNAME, 125)
    trials = list(Jehn2024Adaptor(tmp_path).parse())
    assert trials[0].condition == "natural_fR_ci"  # no swapped sides in jehn2024
    assert [s.name for s in trials[1].stimulus] == ["polarnacht_1", "elbenwald_1"]
    assert trials[0].neural_data_fn().info["sfreq"] == 125


def test_jehn_montage():
    """The committed montage: 31 EEG channels in archive order, finite head coordinates and fiducials."""
    pos = read_montage().get_positions()
    assert pos["coord_frame"] == "head" and len(pos["ch_pos"]) == 31
    assert list(pos["ch_pos"])[:3] == ["Fp1", "Fz", "F3"] and list(pos["ch_pos"])[-1] == "Fp2"
    xyz = np.array(list(pos["ch_pos"].values()))
    assert np.isfinite(xyz).all() and np.allclose(np.linalg.norm(xyz, axis=1), 0.095)  # 95 mm sphere
    assert all(np.isfinite(pos[k]).all() for k in ("nasion", "lpa", "rpa"))


def test_jehn_montage_round_trip(tmp_path):
    """A toy info's montage written in the JSON layout reads back to identical channel locs and dig."""
    info = mne.create_info(["A", "B", "C"], 100.0, "eeg")
    rng = np.random.default_rng(1)
    toy = mne.channels.make_dig_montage(ch_pos={c: rng.standard_normal(3) * 0.1 for c in info.ch_names},
                                        nasion=[0, 0.1, 0], lpa=[-0.08, 0, 0], rpa=[0.08, 0, 0], coord_frame="head")
    info.set_montage(toy)
    pos = info.get_montage().get_positions()
    doc = {"coord_frame": "head", "units": "m", **{k: pos[k].tolist() for k in ("nasion", "lpa", "rpa")},
           "ch_pos": {k: v.tolist() for k, v in pos["ch_pos"].items()}}
    (tmp_path / "m.json").write_text(json.dumps(doc))
    back = mne.create_info(["A", "B", "C"], 100.0, "eeg")
    back.set_montage(read_montage(str(tmp_path / "m.json")))
    assert all(np.array_equal(a["loc"], b["loc"], equal_nan=True) for a, b in zip(info["chs"], back["chs"]))
    assert [(d["kind"], d["ident"], d["coord_frame"]) for d in info["dig"]] == \
        [(d["kind"], d["ident"], d["coord_frame"]) for d in back["dig"]]
    assert all(np.array_equal(a["r"], b["r"]) for a, b in zip(info["dig"], back["dig"]))


def test_jehn_positions(tmp_path):
    """The adaptor's EEG carries the montage and marks the positions as a template in the provenance."""
    _archive(tmp_path / "ci_dataset_1kHz.hdf5", 1000)
    raw = next(iter(Jehn2025CIAdaptor(tmp_path).parse())).neural_data_fn()
    with open(MONTAGE_JSON) as f:
        ch_pos = json.load(f)["ch_pos"]
    assert raw.ch_names == list(ch_pos)
    assert np.array_equal(np.array([c["loc"][:3] for c in raw.info["chs"]]), np.array(list(ch_pos.values())))
    prov = json.loads(raw.info["description"])
    assert prov["positions"].split()[0] == "template" and prov["alignment_method"] == "onset_only"
