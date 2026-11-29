"""NMED adaptors (nmed_base + losorelli2017, kaneshiro2020, dauer2021, kaneshiro2024) on synthetic raw files."""
import json

import numpy as np
import pytest
from scipy.io import savemat

from cnsp_datasets.datasets.nmed_base import adaptor as base
from cnsp_datasets.datasets.nmed_base import clicks

DRIFT = -40e-6  # EEG samples per audio sample - 1


def _din(events):
    din = np.empty((4, len(events)), object)
    for j, (code, ms) in enumerate(events):
        name = f"D{code}" if code >= 100 else (f"DI{code}" if code >= 10 else f"DIN{code}")
        din[:, j] = [name, float(ms), 1.0, float(ms)]
    return din


def _trial(trigger_ms, length_s, code, end_code=11, lead_ms=70):
    """Trial trigger, clicks at 1 + 60 k s of audio (on the drifting EEG clock), then end_code."""
    onset = trigger_ms + lead_ms
    ks = np.arange(int((length_s - 1) // 60) + 1)
    ev = [(code, trigger_ms)] + [(128, int(round(onset + (1 + 60 * k) * 1000 * (1 + DRIFT)))) for k in ks]
    end = [] if end_code is None else [(end_code, int(onset + length_s * 1000 + 1500))]
    return ev + end, onset


def _write(path, events, n_ms, fs, rng):
    n = int(n_ms * fs / 1000)
    x = rng.standard_normal((129, n)) * 10.0  # uV
    x[128] = 0
    x[5] *= 100  # a noisy channel -> bad
    savemat(path, {"X": x, "fs": float(fs), "DIN_1": _din(events)})


def test_clicks_fit_and_onset():
    ev, onset = _trial(10_000, 250.0, 21)
    (p,) = clicks.presentations(sorted(ev, key=lambda e: e[1]), {21})
    drift, _, sd = p.fit()
    assert len(p.clicks_ms) == 5 and abs(drift - DRIFT * 1e6) < 3 and sd < 1
    assert abs(p.onset_ms(DRIFT) - onset) < 1
    assert abs(clicks.pooled_drift([p]) - DRIFT * 1e6) < 3


def test_clicks_playback_gap():
    clicks_ms = [2000, 62000, 122000, 182241, 242241]
    (p,) = clicks.presentations([(30, 1000)] + [(128, t) for t in clicks_ms], {30})
    assert p.clicks_ms == (2000, 62000, 122000) and p.gaps == ((121.0, 241.0),)


def test_clicks_first_click_missing():
    (p,) = clicks.presentations([(22, 1000), (128, 62270), (128, 122268), (128, 182266)], {22})
    assert p.click_index == (1, 2, 3) and abs(p.onset_ms() - 1270) < 1e-6


def test_clicks_missing_click_raises():
    with pytest.raises(ValueError, match="no click"):
        clicks.presentations([(21, 1000), (11, 2000)], {21})


@pytest.fixture
def nmedh(tmp_path, monkeypatch):
    from cnsp_datasets.datasets.kaneshiro2020 import adaptor as mod
    monkeypatch.setattr(mod, "SONGS", {s: (t, 44100 * 130) for s, (t, _) in mod.SONGS.items()})
    monkeypatch.setattr(mod.Kaneshiro2020Adaptor, "STIMULI", mod._stimuli())
    rng = np.random.default_rng(0)
    assign = np.empty((16, 1), object)
    for i in range(16):
        assign[i, 0] = "S3" if i in (0, 5) else "S9"
    savemat(tmp_path / "stimAssignment.mat", {"stimAssignment": assign})
    (tmp_path / "x").mkdir()
    for rec in ("1", "2"):
        ev1, _ = _trial(5_000, 130, 21)
        ev2, _ = _trial(150_000, 130, 26)
        _write(tmp_path / "x" / f"S3_{rec}_raw.mat", [(126, 1000)] + ev1 + ev2, 300_000, 125, rng)
    base._read.cache_clear()
    base._n_times.cache_clear()
    return tmp_path, mod


def test_kaneshiro2020(nmedh):
    root, mod = nmedh
    recs = list(mod.ADAPTOR(root).parse())
    assert [(r.subject, r.trial, r.condition, r.factors["listen"], r.factors["song"]) for r in recs] == [
        ("S3", 1, "intact", "a", 1), ("S3", 2, "reversed", "a", 2), ("S3", 3, "intact", "b", 1),
        ("S3", 4, "reversed", "b", 2)]
    raw = recs[1].neural_data_fn()
    assert raw.info["sfreq"] == 125 and raw.n_times == 130 * 125 and raw.ch_names[-1] == "VREF"
    assert raw.info["bads"] == ["E6"] and not raw.get_data(picks="VREF").any()
    assert np.isclose(np.median(raw.get_data()[:128].std(1)), 10e-6, rtol=0.1)  # uV -> V
    prov = json.loads(raw.info["description"])
    assert prov["alignment_method"] == "hw_trigger" and abs(prov["drift_corrected_ppm"] - DRIFT * 1e6) < 3
    assert abs(prov["onset_ms"] - 150_070) < 1 and prov["n_clicks"] == 3
    none = list(mod.ADAPTOR(root, drift="none").parse())[1].neural_data_fn()
    assert json.loads(none.info["description"])["drift_corrected_ppm"] == 0


def test_kaneshiro2020_unassigned(nmedh):
    root, mod = nmedh
    ev, _ = _trial(5_000, 130, 22)
    _write(root / "x" / "S3_2_raw.mat", ev, 140_000, 125, np.random.default_rng(1))
    with pytest.raises(ValueError, match="not all assigned"):
        list(mod.ADAPTOR(root).parse())


def test_audio_hook_not_implemented(nmedh):
    root, mod = nmedh
    with pytest.raises(ValueError, match="not implemented"):
        mod.ADAPTOR(root, audio_dir="/x")


def _write_v73(path, events, n_ms, rng):
    """MATLAB v7.3 (HDF5) raw file like NMED-T: X and fs transposed, DIN_1 as an n x 4 array of references."""
    import h5py
    x = rng.standard_normal((129, n_ms)) * 10.0
    x[128] = 0
    with h5py.File(path, "w") as f:
        f["X"] = x.T
        f["fs"] = np.array([[1000.0]])
        refs = f.create_group("#refs#")
        din = f.create_dataset("DIN_1", (len(events), 4), dtype=h5py.ref_dtype)
        for j, (code, ms) in enumerate(events):
            name = f"D{code}" if code >= 100 else f"DI{code}"
            cells = [np.array([[ord(c)] for c in name], np.uint16), np.array([[float(ms)]]), np.array([[1.0]]),
                     np.array([[float(ms)]])]
            for c, v in enumerate(cells):
                d = refs.create_dataset(f"{j}_{c}", data=v)
                if c == 0:
                    d.attrs["MATLAB_class"] = np.bytes_("char")
                din[j, c] = d.ref


@pytest.fixture
def nmedt(tmp_path, monkeypatch):
    from cnsp_datasets.datasets.losorelli2017 import adaptor as mod
    monkeypatch.setattr(mod.Losorelli2017Adaptor, "STIMULI", {
        21: base.Stimulus("song01", 200.0, "listening", {"song": 1}, "test"),
        22: base.Stimulus("song02", 200.0, "listening", {"song": 2}, "test")})
    ev1, _ = _trial(5_000, 200, 21, end_code=5)
    ev2 = [(22, 220_000), (128, 221_070), (128, 281_070), (128, 341_311), (5, 425_000)]  # stall after 61 s
    _write_v73(tmp_path / "02_1_raw.mat", ev1 + ev2, 430_000, np.random.default_rng(2))
    base._read.cache_clear()
    base._n_times.cache_clear()
    return tmp_path, mod


def test_losorelli2017_v73_and_gap(nmedt):
    root, mod = nmedt
    assert clicks.read_din(str(root / "02_1_raw.mat"))[:2] == [(21, 5000), (128, 6070)]
    recs = list(mod.ADAPTOR(root).parse())
    assert [(r.subject, r.trial, r.factors["stimulus_id"]) for r in recs] == [("S02", 1, 21), ("S02", 2, 22)]
    raw = recs[1].neural_data_fn()
    assert raw.n_times == 61_000 and len(raw.ch_names) == 129  # cut at the last click before the stall
    prov = json.loads(raw.info["description"])
    assert prov["playback_gaps"] == [[61.0, 241.0]] and prov["playback_gap_handling"] == "cut"
    keep = list(mod.ADAPTOR(root, playback_gaps="keep").parse())[1].neural_data_fn()
    assert keep.n_times == 200_000


@pytest.fixture
def nmede(tmp_path):
    from cnsp_datasets.datasets.kaneshiro2024 import adaptor as mod
    rng = np.random.default_rng(3)
    ev = []
    t = 5_000
    for code in (22, 23):
        b, _ = _trial(t, 60, 21, end_code=None)
        s, _ = _trial(t + 61_300, 480, code, end_code=code - 10)
        ev += b + s
        t += 600_000
    _write(tmp_path / "RawEEG_S01.mat", ev, 1_250_000, 1000, rng)
    (tmp_path / "physio").mkdir()
    x = rng.standard_normal((3, 1_250_000)) * 100
    x[2] *= 0.01  # flat chest belt
    savemat(tmp_path / "physio" / "RawPhysio_S01.mat", {"ECG": x[:1], "Respiratory_Effort_Abdomen": x[1:2],
                                                        "Respiratory_Effort_Chest": x[2:], "fs": 1000.0,
                                                        "DIN_1": _din(ev)})
    base._read.cache_clear()
    base._n_times.cache_clear()
    return tmp_path, mod


def test_kaneshiro2024_baselines_and_physio(nmede):
    root, mod = nmede
    recs = list(mod.ADAPTOR(root).parse())
    assert [(r.trial, r.factors["stimulus_id"], r.condition) for r in recs] == [
        (1, 122, "baseline"), (2, 22, "intact"), (3, 123, "baseline"), (4, 23, "phase_scrambled")]
    raw = recs[0].neural_data_fn()
    assert raw.n_times == 60_000 and raw.ch_names[-3:] == ["ECG", "RESP_abdomen", "RESP_chest"]
    assert raw.get_channel_types()[-3:] == ["ecg", "resp", "resp"] and "RESP_chest" in raw.info["bads"]


def test_dauer2021_tremolo_audio_and_rereferenced(tmp_path, monkeypatch):
    import soundfile
    from cnsp_datasets.datasets.dauer2021 import adaptor as mod
    monkeypatch.setattr(mod.Dauer2021Adaptor, "STIMULI", {
        c: base.Stimulus(s.name, 70.0, s.condition, s.factors, "test") for c, s in mod.STIMULI.items()})
    monkeypatch.setattr(mod.Dauer2021Adaptor, "REREFERENCED", {("S11", "1"): "unknown"})
    soundfile.write(tmp_path / mod.TREMOLO, np.zeros(44100), 44100)
    rng = np.random.default_rng(4)
    ev = _trial(5_000, 70, 21)[0] + _trial(80_000, 70, 25)[0]
    _write(tmp_path / "RawEEG_S01.mat", ev, 160_000, 1000, rng)
    x = rng.standard_normal((129, 160_000))  # S11: re-referenced, row 129 not zero
    savemat(tmp_path / "RawEEG_S11.mat", {"X": x, "fs": 1000.0, "DIN_1": _din(ev)})
    base._read.cache_clear()
    base._n_times.cache_clear()
    recs = list(mod.ADAPTOR(tmp_path).parse())
    assert [len(r.stimulus) for r in recs] == [0, 1, 0, 1] and recs[1].stimulus[0].name == "piano_phase_tremolo"
    prov = json.loads(recs[3].neural_data_fn().info["description"])
    assert prov["reference"] == "unknown" and prov["stimulus_unavailable"] is None
    assert not list(mod.ADAPTOR(tmp_path, tremolo_audio=False).parse())[1].stimulus
