"""Template ear-EEG positions (user, 2026-11-28): ear_templates and the adaptors that use it (geirnaert2025,
nguyen2025, zhang2025, holtze2021 cEEGrid, fuglsang2020 ear-EEG), through the adaptor's loader, the sink and the
reader, on synthetic recordings."""
import json

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from cnsp_datasets import reader
from cnsp_datasets.datasets.fuglsang2020 import adaptor as fuglsang
from cnsp_datasets.datasets.geirnaert2025 import adaptor as geirnaert
from cnsp_datasets.datasets.holtze2021 import adaptor as holtze
from cnsp_datasets.datasets.nguyen2025 import adaptor as nguyen
from cnsp_datasets.datasets.zhang2025 import adaptor as zhang
from cnsp_datasets.standardise import ear_templates as et
from cnsp_datasets.standardise.default_sink import DefaultSink
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

FS = 100.0


def _mm(p):
    return np.round(np.asarray(p) * 1e3, 1)


def _raw(names, types="eeg", fs=FS, n=200):
    rng = np.random.default_rng(0)
    return mne.io.RawArray(rng.standard_normal((len(names), n)) * 1e-6, mne.create_info(names, fs, types),
                           verbose="ERROR")


def _roundtrip(raw, ns_type, tmp_path):
    """Save raw as one trial (ns_type) and read it back: (electrodes.tsv, coordsystem.json, raw read back)."""
    stim = StimulusRecord("audio", "s1", lambda: {"fs": 1000, "data": np.zeros((1, 2000), np.float32)})
    sink = DefaultSink(tmp_path / "std", dataset_name="toy", default_task="competing_speakers")
    assert sink.save_record(TrialRecord(subject=1, session=1, trial=1, condition="c", ns_type=ns_type,
                                        stimulus=[stim], neural_data_fn=lambda: raw))
    eeg = tmp_path / "std/sub-001/ses-001/eeg"
    stem = next(eeg.glob("*_electrodes.tsv")).name.removesuffix("_electrodes.tsv")
    tsv = pd.read_csv(eeg / f"{stem}_electrodes.tsv", sep="\t")
    coords = json.loads((eeg / f"{stem}_coordsystem.json").read_text())
    df = reader.read_dataset(tmp_path / "std")
    return tsv, coords, reader.load_neural(df["trial", "neural_path"].iloc[0])


def _check_template(raw, tsv, coords, back, names, ref=None):
    """Positions of `names` set, in head coordinates with fiducials; reference row; positions read back."""
    assert raw.info["chs"][raw.ch_names.index(names[0])]["coord_frame"] == mne.io.constants.FIFF.FIFFV_COORD_HEAD
    lpa = [d for d in raw.info["dig"] if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_CARDINAL]
    assert len(lpa) == 3
    assert coords["CnspPositionSource"] == "template" and "15 mm" in coords["CnspPositionNote"]
    assert np.allclose(coords["AnatomicalLandmarkCoordinates"]["LPA"], et.standard_position("lpa"))
    rows = tsv.set_index("name")
    for n in names:
        i = raw.ch_names.index(n)
        assert np.allclose(rows.loc[n, ["x", "y", "z"]].astype(float), raw.info["chs"][i]["loc"][:3], atol=1e-6)
        assert np.allclose(back.info["chs"][back.ch_names.index(n)]["loc"][:3], raw.info["chs"][i]["loc"][:3],
                           atol=1e-6)
    if ref is None:
        assert "cnsp_role" not in tsv or "reference" not in set(tsv.cnsp_role)
    else:
        name, xyz = ref
        assert tsv.loc[tsv.cnsp_role == "reference", "name"].tolist() == [name]
        assert np.allclose(rows.loc[name, ["x", "y", "z"]].astype(float), xyz, atol=1e-6)
        assert np.allclose(back.info["chs"][back.ch_names.index(names[0])]["loc"][3:6], xyz, atol=1e-6)


def test_ear_templates():
    assert np.allclose(_mm(et.standard_position("lpa")), [-82.5, 0, 0], atol=0.1)
    assert np.allclose(_mm(et.ear_point(*et.CANAL_MM, "left")), [-74.5, -10, -5], atol=0.1)  # thornton2025's canal
    ear = et.in_ear()
    assert np.allclose(_mm(ear["ELE"]), [-74.5, -13, -3], atol=0.1)
    assert np.allclose(_mm(ear["ERA"]), [80.5, -12, 12], atol=0.1)
    left, right = et.ceegrid("left"), et.ceegrid("right")
    assert np.allclose(_mm(left[1]), [-84.0, -2.0, 23.0], atol=0.15)  # values of the 2026-11-28 proposal
    assert np.allclose(_mm(left[6]), [-68.6, -43.2, -1.2], atol=0.15)
    assert np.allclose(_mm(right[6]), [67.0, -43.2, -1.2], atol=0.15)
    d = np.linalg.norm(np.diff(np.array([left[k] for k in range(1, 11)]), axis=0), axis=1) * 1e3
    assert 9 < d.min() and d.max() < 25  # neighbour spacing along the grid


def test_zhang2025(tmp_path):
    savemat(tmp_path / "t.mat", {"eeg": np.random.default_rng(1).standard_normal((zhang.N + 10, 16))})
    desc = provenance("onset_only", zhang.TRIGGER, zhang.NOTES, reference=zhang.REFERENCE, ground=zhang.GROUND,
                      positions=zhang.POSITIONS)
    raw = zhang._eeg_loader(str(tmp_path / "t.mat"), 5, ["R1"], {}, desc)()
    tsv, coords, back = _roundtrip(raw, "eeg", tmp_path)
    _check_template(raw, tsv, coords, back, zhang.CHANNELS, ref=("L6", et.ceegrid("left")[6]))
    assert np.allclose(raw.info["chs"][raw.ch_names.index("R10")]["loc"][:3], et.ceegrid("right")[10])
    assert "R6" not in tsv.name.tolist() and "L5" not in tsv.name.tolist()


def test_holtze2021_ceegrid(tmp_path, monkeypatch):
    names = ["R08", "R07", "R06", "R05", "R04", "R03", "R02", "R01", "L08", "L07", "L06", "L05", "L04b", "L04a",
             "L04", "L03", "L02", "L01"]
    shipped = _raw(names, fs=500.0)  # with the shipped EEGLAB sphere (100 mm, wrong place): replaced
    sphere = {n: np.array([-1.0 if n[0] == "L" else 1.0, 0.3, -0.3]) * 0.1 for n in names}
    shipped.set_montage(mne.channels.make_dig_montage(sphere, coord_frame="head"))
    monkeypatch.setattr(holtze.mne.io, "read_raw_eeglab", lambda *a, **k: shipped.copy())
    grid = object.__new__(holtze._GridSource)
    grid.shipped = True
    g = {"starts": [0.1], "orig_study": "jaeger2020", "participant_id": "sub-001", "attended_ch": "left",
         "gender": "f", "age": "25", "orig_id": "maj_s07", "first_bl": 1, "second_bl": 2, "third_bl": 3, "path": "x"}
    record = grid.record(g, 107, 1, "attend-left-freefield", [], 0.2, None)
    raw = record.neural_data
    tsv, coords, back = _roundtrip(raw, record.ns_type, tmp_path)
    _check_template(raw, tsv, coords, back, names, ref=("R04b", et.ceegrid("right")[6]))
    assert np.allclose(raw.info["chs"][raw.ch_names.index("L04a")]["loc"][:3], et.ceegrid("left")[5])
    assert np.allclose(raw.info["chs"][raw.ch_names.index("R08")]["loc"][:3], et.ceegrid("right")[10])
    assert "zhang2025" in coords["CnspPositionNote"]


def test_nguyen2025_ear(tmp_path, monkeypatch):
    names = nguyen.EAR + ["EOG", "cRef"]
    src = _raw(names, ["eeg"] * 12 + ["eog", "eeg"], fs=1000.0, n=1200)
    src._data[-1] = 0
    monkeypatch.setattr(nguyen, "_read_set", lambda path: src)
    desc = provenance("onset_only", nguyen.TRIGGER, nguyen.NOTES, reference="cRef (offline)",
                      positions=nguyen.EAR_POSITIONS)
    raw = nguyen._eeg_loader("x.set", 0, 100, names, "cRef", None, [], desc)()
    tsv, coords, back = _roundtrip(raw, "ear-eeg", tmp_path)
    _check_template(raw, tsv, coords, back, nguyen.EAR + ["cRef"])  # the reference is the cRef channel's row
    assert np.allclose(raw.info["chs"][raw.ch_names.index("cRef")]["loc"][:3], et.standard_position("Fpz"))
    assert np.allclose(raw.info["chs"][raw.ch_names.index("ELT")]["loc"][:3], et.in_ear()["ELT"])
    assert "EOG" not in tsv.name.tolist()


def test_geirnaert2025_ear(tmp_path, monkeypatch):
    ear = ["Fp1-cr"] + list(et.in_ear()) + [f"cEL{k}" for k in range(1, 10)] + [f"cER{k}" for k in range(1, 11)]
    src = _raw([f"S{k}" for k in range(32)] + ear, fs=1000.0)
    monkeypatch.setattr(geirnaert.mne.io, "read_raw_eeglab", lambda *a, **k: src.copy())
    chans, montage, _ = geirnaert.SYSTEMS["ear-eeg"]
    desc = provenance("onset_only", "hardware (test)", "", positions=geirnaert.EAR_POSITIONS)
    raw = geirnaert._eeg_loader("x.set", 0.0, 0.1, chans, montage, [], desc)()
    assert raw.get_channel_types(["Fp1-cr"]) == ["misc"]
    tsv, coords, back = _roundtrip(raw, "ear-eeg", tmp_path)
    _check_template(raw, tsv, coords, back, ear[1:])  # common amplifier reference: no position, no row
    assert "Fp1-cr" not in tsv.name.tolist()
    assert np.allclose(_mm(raw.info["chs"][raw.ch_names.index("cER10")]["loc"][:3]), [78.9, 6.0, -11.7], atol=0.15)
    assert np.allclose(_mm(raw.info["chs"][raw.ch_names.index("cEL1")]["loc"][:3]), [-84.0, 3.2, 26.5], atol=0.15)


def test_geirnaert2025_scalp_unchanged(monkeypatch):
    src = _raw(["Fp1", "Fz", "M1"] + [f"S{k}" for k in range(61)], fs=1000.0)
    monkeypatch.setattr(geirnaert.mne.io, "read_raw_eeglab", lambda *a, **k: src.copy())
    raw = geirnaert._eeg_loader("x.set", 0.0, 0.1, slice(0, 3), "standard_1020", [], "{}")()
    assert np.allclose(raw.info["chs"][0]["loc"][:3], et.standard_position("Fp1"), atol=1e-4)  # as before


@pytest.mark.parametrize("ns_type", ["ear-eeg", "eeg"])
def test_fuglsang2020(tmp_path, monkeypatch, ns_type):
    ear = [(f"EXG{k}", f"E{s}{i}", "eeg", "ear-eeg") for k, (s, i) in
           enumerate([("R", 1), ("R", 2), ("R", 3), ("L", 1), ("L", 2), ("L", 3)], 3)]
    scalp = [("Fp1", "Fp1", "eeg", "eeg"), ("Cz", "Cz", "eeg", "eeg")]
    src = _raw([c[0] for c in scalp + ear], fs=fuglsang.FS)
    monkeypatch.setattr(fuglsang.mne.io, "read_raw_bdf", lambda *a, **k: src.copy())
    channels = [c for c in scalp + ear if c[3] == ns_type]
    raw = fuglsang._eeg_loader("x.bdf", 0, 100, ns_type, channels, [], {})()
    prov = json.loads(raw.info["description"])
    if ns_type == "eeg":
        assert "positions" not in prov  # scalp file as before (biosemi64 template)
        assert np.isfinite(raw.info["chs"][0]["loc"][:3]).all()
        return
    tsv, coords, back = _roundtrip(raw, ns_type, tmp_path)
    names = [c[1] for c in ear]
    _check_template(raw, tsv, coords, back, names)  # BioSemi CMS/DRL: no reference row
    pos = np.array([raw.info["chs"][raw.ch_names.index(f"EL{k}")]["loc"][:3] for k in (1, 2, 3)])
    assert np.allclose(np.linalg.norm(pos - et.ear_point(*et.CANAL_MM, "left"), axis=1), 3e-3, atol=1e-5)
