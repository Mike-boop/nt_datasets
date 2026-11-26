import json
import pickle

import mne
import numpy as np
import pytest

from cnsp_datasets import reader
from cnsp_datasets.preprocess import (Bandpass, Compress, GammatoneEnvelope, HilbertEnvelope, OnsetEnvelope,
                                      Pipeline, Reference, Resample, ResampleStimulus, apply_preproc_pipeline,
                                      match_length, preprocess_dataset)
from cnsp_datasets.preprocess.pipeline import resample_array
from cnsp_datasets.standardise.default_sink import DefaultSink
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

FS = 1000.0


class Eeg:
    """Picklable neural loader (counts calls)."""
    calls = 0

    def __init__(self, n=4000):
        self.n = n

    def __call__(self):
        Eeg.calls += 1
        t = np.arange(self.n) / FS
        x = np.vstack([np.sin(2 * np.pi * 3 * t) + k for k in range(3)] + [np.full(self.n, 10.0)]) * 1e-6
        raw = mne.io.RawArray(x, mne.create_info(["Fz", "Cz", "M1", "VEOG"], FS, ["eeg", "eeg", "misc", "eog"]),
                              verbose="ERROR")
        raw.info["bads"] = ["Cz"]
        raw.set_annotations(mne.Annotations([1.0], [0.5], ["switch_cue"]))
        raw.info["description"] = provenance("hw_trigger", "hardware", "t")
        return raw


class Audio:
    def __call__(self):
        t = np.arange(16000) / 16000
        return {"fs": 16000, "data": (np.sin(2 * np.pi * 440 * t) * (1 + np.sin(2 * np.pi * 2 * t)))[None, :]}


def _record(ns_type="eeg"):
    stims = [StimulusRecord("audio", "story", Audio(), is_attended=True),
             StimulusRecord("audio", "story", lambda: 'File type = "ooTextFile"\n', is_attended=True,
                            feature_name="textgrid")]
    return TrialRecord(1, 1, 1, "c", ns_type, stims, Eeg(), task="speech_in_quiet", factors={"snr_db": 3.0})


def test_lazy_and_shared_resample_on_both_sides():
    Eeg.calls = 0
    pipe = Pipeline(Reference("average"), HilbertEnvelope().where(keep_input=True), Resample(100))
    rec = pipe(_record())
    assert Eeg.calls == 0  # lazy
    raw = rec.neural_data
    assert raw.info["sfreq"] == 100 and raw.n_times == 400 and raw.info["bads"] == ["Cz"]
    assert list(raw.annotations.description) == ["switch_cue"]
    feats = {s.feature_name: s for s in rec.stimulus}
    assert set(feats) == {"audio", "envelope", "textgrid"}
    assert feats["audio"].data_fn()["fs"] == 100 and feats["envelope"].data_fn()["fs"] == 100
    assert feats["textgrid"].data_fn().startswith("File type")  # text passes unchanged
    prov = json.loads(raw.info["description"])
    assert prov["preprocessing"] == ["Reference('average')", "Resample(100)"] and prov["alignment_method"]
    assert feats["envelope"].data_fn()["preprocessing"] == ["HilbertEnvelope", "Resample(100)"]


def test_reference_average_excludes_bads_and_mastoids():
    raw = Reference("average")(Eeg())()
    fz, cz = raw.get_data(picks=["Fz", "Cz"])
    assert np.allclose(fz, 0) and np.allclose(cz, 1e-6)  # only Fz (good) enters the average
    assert np.allclose(raw.get_data(picks=["VEOG"]), 10e-6)  # EOG untouched
    m = Reference(["M1"])(Eeg())()
    assert np.allclose(m.get_data(picks=["Fz"]), -2e-6)  # Fz - M1 = (sin + 0) - (sin + 2) µV
    with pytest.raises(ValueError, match="M2"):  # linked mastoids need both
        Reference("mastoids")(Eeg())()
    with pytest.raises(ValueError, match="not in the recording"):
        Reference(["T7"])(Eeg())()


def test_bandpass_is_identical_on_eeg_and_features():
    pipe = Pipeline(Resample(100), Bandpass(1, 8))
    rec = pipe(_record())
    eeg = rec.neural_data.get_data(picks=["Fz"])[0]
    x = np.sin(2 * np.pi * 3 * np.arange(4000) / FS) * 1e-6
    from cnsp_datasets.preprocess.pipeline import bandpass_array
    assert np.allclose(eeg, bandpass_array(resample_array(x, FS, 100), 100, 1, 8, 4), atol=1e-15)
    assert rec.neural_data.info["highpass"] == 1 and rec.neural_data.info["lowpass"] == 8


def test_on_filters_streams_and_montages():
    pipe = Pipeline(Resample(500, on="ear-eeg"), Compress(0.5, on="envelope"),
                    HilbertEnvelope().where(keep_input=True))
    scalp, ear = pipe(_record("eeg")), pipe(_record("ear-eeg"))
    assert scalp.neural_data.info["sfreq"] == FS and ear.neural_data.info["sfreq"] == 500
    env = next(s for s in scalp.stimulus if s.feature_name == "envelope").data_fn()
    assert env["preprocessing"] == ["HilbertEnvelope"]  # Compress came before the envelope existed
    pipe2 = Pipeline(HilbertEnvelope(), Compress(0.5, on="envelope"), Resample(100, on="eeg"))
    feats = {s.feature_name for s in pipe2(_record("ear-eeg")).stimulus}
    assert feats == {"envelope", "textgrid"}  # audio replaced
    assert pipe2(_record("ear-eeg")).neural_data.info["sfreq"] == 100  # "eeg" matches every EEG montage


def test_fractional_rates_and_onset_envelope():
    y = resample_array(np.ones((1, 24414 * 2)), 24414.0625, 1000)
    assert abs(y.shape[1] - 2 * 24414 / 24414.0625 * 1000) < 2
    on = OnsetEnvelope()(lambda: {"fs": 10, "data": np.array([[0, 1, 3, 2, 2]], float)})()
    assert on["data"].tolist() == [[0, 10, 20, 0, 0]]


def test_pipeline_records_are_picklable():
    rec = Pipeline(Reference("average"), Resample(100), ResampleStimulus(1000).where(on="audio"))(_record())
    rec.stimulus = rec.stimulus[:1]  # the TextGrid loader of the fixture is a lambda
    back = pickle.loads(pickle.dumps(rec))
    assert back.neural_data.info["sfreq"] == 100


def test_old_dict_pipelines_still_work():
    rec = apply_preproc_pipeline(_record(), {"eeg": [Resample(100)], "audio": [HilbertEnvelope()]})
    assert rec.neural_data.info["sfreq"] == 100
    assert {s.feature_name for s in rec.stimulus} == {"envelope", "textgrid"}
    with pytest.raises(KeyError):
        apply_preproc_pipeline(_record(), {"meg": [Resample(100)]}, on_missing_key="raise")


def test_match_length():
    a, b = match_length(np.zeros((2, 10)), np.zeros((1, 7)))
    assert a.shape == (2, 7) and b.shape == (1, 7)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_preprocess_dataset_writes_a_derived_dataset(tmp_path, n_jobs):
    src = tmp_path / "std"
    sink = DefaultSink(src, dataset_name="toy", default_task="speech_in_quiet")
    for t in (1, 2):
        r = _record()
        r.trial = t
        r.stimulus = r.stimulus[:1]
        sink.save_record(r)
    pipe = Pipeline(Reference("average"), HilbertEnvelope().where(keep_input=True), Resample(100))
    preprocess_dataset(reader.DefaultSource(src), pipe, tmp_path / "out", n_jobs=n_jobs, dataset_name="toy")
    df = reader.read_dataset(tmp_path / "out")
    assert len(df) == 2 and set(df["trial", "sfreq"]) == {100.0}
    assert df["attended", "envelope"].notna().all() and df["attended", "audio"].notna().all()
    assert reader.load_feature(df["attended", "envelope"][0])["fs"] == 100
    desc = json.loads((tmp_path / "out" / "dataset_description.json").read_text())
    assert desc["CnspPreprocessing"].startswith("Pipeline(Reference('average')")
    raw = reader.load_neural(df["trial", "neural_path"][0])
    assert json.loads(raw.info["description"])["preprocessing"][-1] == "Resample(100)"
    assert df["condition", "snr_db"].tolist() == [3.0, 3.0]
