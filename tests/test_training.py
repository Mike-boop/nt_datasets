"""Training pipeline: safe resampling, cochleogram timing, sensor positions, round trip (synthetic data)."""
import json

import mne
import numpy as np
import pytest
from mne.io.constants import FIFF

from cnsp_datasets import reader
from cnsp_datasets.preprocess import Cochleogram, Resample
from cnsp_datasets.preprocess.neural.sensors import SensorPositions, choose_template, classify_eeg
from cnsp_datasets.preprocess.pipeline import resample_array, resample_plan
from cnsp_datasets.preprocess.training import TrainingConfig, main, prepare_training_dataset
from cnsp_datasets.standardise.default_sink import DefaultSink
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

EEG_NAMES = ["Fz", "Cz", "Pz", "Oz", "C3", "C4"]


def _amplitude(y):
    mid = y[..., y.shape[-1] // 4: 3 * y.shape[-1] // 4]
    return np.sqrt(2 * np.mean(mid ** 2, axis=-1))


# ---------------------------------------------------------------------------------------------------------------
# resampling
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fs, fs_out", [(1024, 512), (1000, 512), (1017.25, 512), (2048, 512), (16000, 100)])
def test_no_aliasing_above_the_new_nyquist(fs, fs_out):
    t = np.arange(int(20 * fs)) / fs
    above = [0.5 * fs_out + 1, 0.55 * fs_out, 0.7 * fs_out, min(0.45 * fs, 3 * fs_out)]
    x = np.array([np.sin(2 * np.pi * f * t) for f in above])
    assert (_amplitude(resample_array(x, fs, fs_out)) < 10 ** (-80 / 20)).all()  # >= 80 dB down
    passband = np.array([np.sin(2 * np.pi * f * t) for f in (1.0, 0.2 * fs_out, 0.39 * fs_out)])
    assert np.allclose(_amplitude(resample_array(passband, fs, fs_out)), 1, atol=1e-3)
    # scipy's default filter (cutoff at the new Nyquist) lets the band just above it through
    assert _amplitude(resample_array(x[:1], fs, fs_out, anti_alias="scipy"))[0] > 0.1


@pytest.mark.parametrize("fs", [1017.25, 24414.0625, 1000.0])
def test_fractional_rates_exact_length_and_timing(fs):
    n = int(8 * fs)
    t = np.arange(n) / fs
    y = resample_array(np.sin(2 * np.pi * 7.3 * t + 0.4)[None], fs, 512)[0]
    assert len(y) == int(np.ceil(n * 512 / fs))
    t_out = np.arange(len(y)) / 512  # sample k at k / fs_out: t = 0 kept
    mid = slice(len(y) // 8, -len(y) // 8)
    assert np.abs(y[mid] - np.sin(2 * np.pi * 7.3 * t_out[mid] + 0.4)).max() < 1e-3
    stages = resample_plan(fs, 512)
    up = np.prod([s["up"] for s in stages])
    down = np.prod([s["down"] for s in stages])
    assert abs(fs * up / down - 512) < 1e-9  # exact rational factors


def test_edges_do_not_ring_with_a_dc_offset():
    x = np.full((1, 4096), 0.05) + 1e-6 * np.random.default_rng(0).standard_normal((1, 4096))  # BioSemi-like DC
    y = resample_array(x, 1024, 512)
    assert np.abs(y - 0.05).max() < 1e-5


def _eeg_raw(fs=1024.0, n_s=4.0, names=EEG_NAMES, positions=False):
    rng = np.random.default_rng(1)
    n = int(n_s * fs)
    raw = mne.io.RawArray(rng.standard_normal((len(names) + 1, n)) * 1e-5,
                          mne.create_info(names + ["VEOG"], fs, ["eeg"] * len(names) + ["eog"]), verbose="ERROR")
    raw.info["bads"] = [names[1]]
    raw.set_annotations(mne.Annotations([1.0], [0.5], ["BAD_blink"]))
    raw.info["description"] = provenance("hw_trigger", "hardware", "toy")
    if positions:
        raw.set_montage("standard_1005", verbose="ERROR")
    return raw


def test_resample_keeps_bads_annotations_positions_and_records_the_filter():
    raw = Resample(512)(lambda: _eeg_raw(positions=True))()
    assert raw.info["sfreq"] == 512 and raw.n_times == 2048 and raw.info["bads"] == ["Cz"]
    assert list(raw.annotations.description) == ["BAD_blink"] and raw.annotations.onset[0] == 1.0
    assert classify_eeg(raw.info)["montage"] == "standard_1005"
    assert raw.info["lowpass"] == pytest.approx(0.4 * 512)
    prov = json.loads(raw.info["description"])
    assert prov["alignment_method"] == "hw_trigger" and prov["resampling"][0]["stop_hz"] == 256


def test_never_upsample_policies():
    raw = Resample(512)(lambda: _eeg_raw(fs=250.0))()
    assert raw.info["sfreq"] == 250
    assert "never upsampled" in json.loads(raw.info["description"])["resampling"][0]["note"]
    with pytest.raises(ValueError, match="never upsampled"):
        Resample(512, below="error")(lambda: _eeg_raw(fs=250.0))()
    assert Resample(512, below="upsample")(lambda: _eeg_raw(fs=250.0))().info["sfreq"] == 512


# ---------------------------------------------------------------------------------------------------------------
# cochleogram
# ---------------------------------------------------------------------------------------------------------------

def _tone_burst(sr=16000, onset=0.6137, f=1000.0, dur=1.5):
    t = np.arange(int(sr * dur)) / sr
    return {"fs": sr, "data": (np.sin(2 * np.pi * f * (t - onset)) * (t >= onset))[None]}


def _crossing(e, fs, level):
    k = int(np.argmax(e > level))
    return (k - 1 + (level - e[k - 1]) / (e[k] - e[k - 1])) / fs


def test_cochleogram_bands_rates_and_keys():
    c = Cochleogram(fs=100, n_bands=32, f_min=80, f_max=8000)
    out = c.run(_tone_burst(sr=16000))
    assert out["data"].shape == (32, int(np.ceil(1.5 * 16000 * 100 / 16000))) and out["fs"] == 100
    cf = out["center_freqs"]
    assert cf[0] == pytest.approx(80) and cf[-1] == pytest.approx(8000) and np.all(np.diff(cf) > 0)
    assert out["t0"] == 0.0 and out["data"].dtype == np.float32
    assert not out["band_valid"][-1] and out["band_valid"][0]  # 8 kHz is above 0.45 * 16 kHz: zeroed
    assert (out["data"][~out["band_valid"]] == 0).all()


def test_cochleogram_is_causal_and_aligned_to_the_onset():
    onset = 0.6137
    burst = _tone_burst(sr=16000, onset=onset)
    c = Cochleogram(fs=100, n_bands=32, f_max=6000, compression=None)
    band = int(np.argmin(np.abs(c.center_freqs() - 1000)))
    sub = c.subband(burst["data"][0], 16000, band)
    assert np.all(sub[: int(onset * 16000) + 1] == 0)  # filterbank: nothing before the sound
    for fs in (100, 512):
        e = Cochleogram(fs=fs, n_bands=32, f_max=6000, compression=None).run(burst)["data"][band]
        plateau = np.median(e[int(1.0 * fs): int(1.4 * fs)])
        delay = _crossing(e, fs, plateau / 2) - onset
        assert 0 < delay < 0.008  # half level at onset + the gammatone's group delay (~4 ms at 1 kHz)
        assert np.abs(e[: int((onset - 0.04) * fs)]).max() < 0.02 * plateau  # little smoothing leakage


def _envelope_lag(e, fs, f_mod):
    k = np.arange(int(fs), 3 * int(fs))
    ph = np.angle(np.sum((e[k] - e[k].mean()) * np.exp(-2j * np.pi * f_mod * k / fs)))
    return -(ph + np.pi / 2) / (2 * np.pi * f_mod)


def test_cochleogram_delay_compensation():
    sr, f_mod = 16000, 4.0
    t = np.arange(4 * sr) / sr
    default = Cochleogram(fs=512, n_bands=32, f_max=6000, compression=None)
    assert "compensate_delay" not in repr(default) and default.compensate_delay is None
    comp = Cochleogram(fs=512, n_bands=32, f_max=6000, compression=None, compensate_delay="group")
    bw = comp.bandwidths()
    group, peak = comp.delays(sr, "group"), comp.delays(sr, "peak")
    assert np.allclose(group[1:], 4 / (2 * np.pi * bw[1:]), rtol=1e-3)  # order / (2 pi b) of the gammatone
    assert np.allclose(peak[1:], 3 / (2 * np.pi * bw[1:]), rtol=2e-2)
    for band in (0, 12, 24):
        x = (1 + 0.8 * np.sin(2 * np.pi * f_mod * t)) * np.sin(2 * np.pi * comp.center_freqs()[band] * t)
        before = default.run({"fs": sr, "data": x[None]})
        after = comp.run({"fs": sr, "data": x[None]})
        assert not before["delays_s"].any() and after["delays_s"][band] == pytest.approx(group[band], abs=1 / sr)
        assert _envelope_lag(before["data"][band], 512, f_mod) == pytest.approx(group[band], abs=3e-4)
        assert abs(_envelope_lag(after["data"][band], 512, f_mod)) < 3e-4
    with pytest.raises(ValueError):
        Cochleogram(compensate_delay="formula")


def test_cochleogram_of_multichannel_audio_and_compression():
    x = _tone_burst()["data"][0]
    same = Cochleogram(n_bands=8, f_max=6000).run({"fs": 16000, "data": np.vstack([x, x])})
    assert same["audio_channels"].startswith("first of 2")
    lin = Cochleogram(n_bands=8, f_max=6000, compression="log").run({"fs": 16000, "data": x[None]})
    assert lin["data"].min() >= -6 - 1e-6
    with pytest.raises(ValueError):
        Cochleogram(compression=-1)


# ---------------------------------------------------------------------------------------------------------------
# sensor positions
# ---------------------------------------------------------------------------------------------------------------

def test_positions_classified_and_templates_flagged():
    raw = _eeg_raw()
    assert classify_eeg(raw.info)["source"] == "none"
    out = SensorPositions()(lambda: _eeg_raw())()
    sp = json.loads(out.info["description"])["sensor_positions"]["eeg"]
    assert sp["source"] == "template" and sp["montage"] == "standard_1005" and sp["n_positions"] == 6
    ear = SensorPositions(template=False)(lambda: _eeg_raw())()
    assert json.loads(ear.info["description"])["sensor_positions"]["eeg"]["source"] == "none"
    biosemi = mne.channels.make_standard_montage("biosemi64")
    raw = _eeg_raw(names=biosemi.ch_names)
    raw.set_montage(biosemi)
    assert classify_eeg(raw.info)["montage"] == "biosemi64"
    moved = raw.copy()
    for ch in moved.info["chs"][:10]:
        ch["loc"][:3] += 0.004  # 4 mm: a digitisation, not the template
    assert classify_eeg(moved.info)["source"] == "digitised"
    assert choose_template(["A1", "A2", "B1"]) is None  # ambiguous letter-number names: no subset templates
    assert choose_template(["xyz"]) is None


def _meg_raw(fs=1000.0, n_s=3.0):
    names = [f"MEG{i:03d}" for i in range(6)]
    info = mne.create_info(names, fs, "mag")
    rng = np.random.default_rng(2)
    with info._unlock():
        for ch in info["chs"]:
            ch["loc"][:3] = rng.normal(0, 0.05, 3) + [0, 0, 0.1]
            ch["loc"][9:12] = [0, 0, 1]
            ch["coil_type"] = FIFF.FIFFV_COIL_MAGNES_MAG
        trans = np.eye(4)
        trans[:3, 3] = [0.001, -0.002, 0.04]
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", trans)
        info["dig"] = mne.channels.make_dig_montage(nasion=[0, 0.1, 0], lpa=[-0.07, 0, 0], rpa=[0.07, 0, 0],
                                                    hsp=rng.normal(0, 0.08, (20, 3)), coord_frame="head").dig
    raw = mne.io.RawArray(rng.standard_normal((6, int(n_s * fs))) * 1e-13, info, verbose="ERROR")
    raw.info["bads"] = ["MEG002"]
    return raw


# ---------------------------------------------------------------------------------------------------------------
# whole datasets
# ---------------------------------------------------------------------------------------------------------------

class Loader:
    """Picklable loader returning a fixed object."""

    def __init__(self, kind, **kw):
        self.kind, self.kw = kind, kw

    def __call__(self):
        if self.kind == "eeg":
            return _eeg_raw(**self.kw)
        if self.kind == "meg":
            return _meg_raw(**self.kw)
        return _tone_burst(**self.kw)


def _toy_dataset(root):
    sink = DefaultSink(root, dataset_name="toy", default_task="competing_speakers", metadata={"title": "toy"})
    for sub, ns_type in ((1, "eeg"), (2, "ear-eeg"), (3, "meg")):
        for trial in (1, 2):
            stims = [StimulusRecord("audio", "talker_a", Loader("audio", onset=0.5, dur=4.0), role="attended"),
                     StimulusRecord("audio", "talker_b", Loader("audio", onset=1.0, f=500.0, dur=4.0),
                                    role="ignored")]
            neural = Loader("meg") if ns_type == "meg" else Loader("eeg", n_s=4.0)
            sink.save_record(TrialRecord(sub, 1, trial, "c", ns_type, stims, neural))
    assert not sink.failed


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_training_dataset_round_trip(tmp_path, n_jobs):
    _toy_dataset(tmp_path / "std")
    out = tmp_path / "train"
    report = prepare_training_dataset(tmp_path / "std", out, TrainingConfig(sfreq=512, n_bands=16, f_max=6000),
                                      n_jobs=n_jobs, cochleogram_workers=2)
    df = reader.read_dataset(out)
    assert len(df) == 6 and set(df["trial", "sfreq"]) == {512.0}
    assert df["attended", "cochleogram"].notna().all() and df["ignored", "cochleogram"].notna().all()
    assert ("attended", "audio") not in df.columns  # audio dropped by default
    coch = reader.load_feature(df["attended", "cochleogram"][0])
    assert coch["data"].shape == (16, 400) and coch["fs"] == 100 and float(coch["t0"]) == 0.0
    ign = reader.load_feature(df["ignored", "cochleogram"][0])
    a_on = _crossing(coch["data"].mean(0), 100, coch["data"].mean(0)[200:300].mean() / 2)
    i_on = _crossing(ign["data"].mean(0), 100, ign["data"].mean(0)[250:350].mean() / 2)
    assert 0.48 < a_on < 0.52 and 0.98 < i_on < 1.02  # one cochleogram per stream, each on its own onset
    raw = reader.load_neural(df["trial", "neural_path"][0])
    assert raw.n_times == 2048 and raw.info["bads"] == ["Cz"]
    assert list(raw.annotations.description) == ["BAD_blink"]
    prov = json.loads(raw.info["description"])
    assert prov["sensor_positions"]["eeg"]["source"] == "template"
    eeg_dir = df["trial", "neural_path"][0].parent
    coord = json.loads((eeg_dir / "sub-001_ses-001_coordsystem.json").read_text())
    assert coord["CnspPositionSource"] == "template" and coord["CnspTemplateMontage"] == "standard_1005"
    assert np.isfinite(raw.info["chs"][0]["loc"][:3]).all() and raw.info["chs"][0]["loc"][:3].any()
    ear = df[df["trial", "ns_type"] == "ear-eeg"].iloc[0]
    assert json.loads(ear["provenance", "sensor_positions"])["eeg"]["source"] == "none"
    assert not list(ear["trial", "neural_path"].parent.glob("*electrodes.tsv"))
    meg = df[df["trial", "datatype"] == "meg"].iloc[0]
    meg_raw = reader.load_neural(meg["trial", "neural_path"])
    assert meg_raw.info["sfreq"] == 512 and meg_raw.info["bads"] == ["MEG002"]
    assert np.allclose(meg_raw.info["dev_head_t"]["trans"][:3, 3], [0.001, -0.002, 0.04])
    assert len(meg_raw.info["dig"]) == 23 and meg_raw.info["chs"][0]["loc"][9:12].tolist() == [0, 0, 1]
    meg_dir = meg["trial", "neural_path"].parent
    assert len(open(meg_dir / "sub-003_ses-001_sensors.tsv").read().splitlines()) == 7
    mcoord = json.loads((meg_dir / "sub-003_ses-001_coordsystem.json").read_text())
    assert set(mcoord["AnatomicalLandmarkCoordinates"]) == {"NAS", "LPA", "RPA"}
    assert mcoord["DigitizedHeadPoints"] == 20 and mcoord["CnspSensorPositions"]["dev_head_t"] == "measured"
    sidecar = json.loads(next(meg_dir.glob("*_run-001_meg.json")).read_text())
    assert sidecar["CnspDevHeadT"][2][3] == pytest.approx(0.04)
    desc = json.loads((out / "dataset_description.json").read_text())
    assert desc["CnspTraining"]["sfreq"] == 512 and desc["CnspTraining"]["cochleogram_fs_hz"] == 100
    assert desc["CnspMetadata"]["title"] == "toy" and "Cochleogram(fs=100" in desc["CnspPreprocessing"]
    assert report["n_trials"] == 6 and report["eeg_positions"] == {"template": 2, "none": 2}
    assert (out / "sensor_positions.tsv").exists()


def test_training_resumes_and_refuses_other_configs(tmp_path):
    _toy_dataset(tmp_path / "std")
    out = tmp_path / "train"
    cfg = TrainingConfig(sfreq=256, n_bands=8, f_max=6000, cochleogram_fs="neural", audio_fs=8000)
    prepare_training_dataset(tmp_path / "std", out, cfg, subjects=["1"], max_trials=1)
    df = reader.read_dataset(out)
    assert len(df) == 1 and reader.load_feature(df["attended", "cochleogram"][0])["fs"] == 256
    assert reader.load_feature(df["attended", "audio"][0])["fs"] == 8000  # audio kept, resampled
    first = df["trial", "neural_path"][0].stat().st_mtime_ns
    prepare_training_dataset(tmp_path / "std", out, cfg, subjects=["1", "003"])
    df = reader.read_dataset(out)
    assert len(df) == 4 and df["trial", "neural_path"][0].stat().st_mtime_ns == first  # written trial skipped
    with pytest.raises(ValueError, match="another training configuration"):
        prepare_training_dataset(tmp_path / "std", out, TrainingConfig(sfreq=128))


def test_below_target_skip_and_cli(tmp_path, capsys):
    _toy_dataset(tmp_path / "std")  # EEG at 1024 Hz, MEG at 1000 Hz
    main([str(tmp_path / "std"), str(tmp_path / "train"), "--sfreq", "1010", "--below-target", "skip",
          "--bands", "8", "--f-max", "6000"])
    assert json.loads(capsys.readouterr().out)["n_trials"] == 4  # the MEG (1000 Hz < 1010 Hz) left out
    df = reader.read_dataset(tmp_path / "train")
    assert set(df["trial", "sfreq"]) == {1010.0} and set(df["trial", "datatype"]) == {"eeg"}
    with pytest.raises(ValueError, match="below"):
        prepare_training_dataset(tmp_path / "std", tmp_path / "t2", TrainingConfig(sfreq=1010,
                                                                                   below_target="error"))
    prepare_training_dataset(tmp_path / "std", tmp_path / "t3", TrainingConfig(sfreq=1010, n_bands=8,
                                                                               f_max=6000))
    df = reader.read_dataset(tmp_path / "t3")  # keep: the MEG stays at 1000 Hz, recorded
    meg = df[df["trial", "datatype"] == "meg"]
    assert set(meg["trial", "sfreq"]) == {1000.0}
    assert "never upsampled" in meg["provenance", "resampling"].iloc[0]
