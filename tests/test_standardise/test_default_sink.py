import json

import mne
import numpy as np
import pytest

from cnsp_datasets import reader
from cnsp_datasets.standardise import default_sink as ds
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

FS = 500.0


def _eeg(n=2000, bads=("Cz",)):
    info = mne.create_info(["Fz", "Cz", "Pz", "M1", "VEOG"], FS, ["eeg", "eeg", "eeg", "misc", "eog"])
    x = np.random.default_rng(1).standard_normal((5, n)) * 1e-5
    raw = mne.io.RawArray(x, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    raw.info["bads"] = list(bads)
    raw.set_annotations(mne.Annotations([1.0, 2.5], [0.5, 0.0], ["switch_cue", "BAD boundary"]))
    raw.info["description"] = provenance("hw_trigger", "hardware", "test", drift_ppm=3.0, reference="M1")
    return raw


def _meg(n=1000):
    info = mne.create_info(["MEG0111", "MEG0112", "EEG001"], 1000.0, ["mag", "grad", "eeg"])
    raw = mne.io.RawArray(np.random.default_rng(2).standard_normal((3, n)) * 1e-12, info, verbose="ERROR")
    raw.info["bads"] = ["MEG0112"]
    raw.info["description"] = provenance("onset_only", "unknown", "meg test")
    return raw


def _stims(t):
    audio = {"fs": 16000, "data": (np.arange(32000) % 7 / 10).astype(np.float32)[None, :]}
    env = {"fs": 64, "data": np.ones((1, 128), np.float32)}
    return [
        StimulusRecord("audio", "story_a", lambda: audio, is_attended=True),
        StimulusRecord("audio", "story_a", lambda: env, is_attended=True, feature_name="envelope"),
        StimulusRecord("audio", "story_a", lambda: 'File type = "ooTextFile"\n', is_attended=True,
                       feature_name="textgrid"),
        StimulusRecord("audio", f"story_b{t}", lambda: env, feature_name="envelope"),  # shipped envelope only
    ]


def _records():
    out = []
    for t in (1, 2):
        out.append(TrialRecord(7, 1, t, "competing_fL_dry", "ear-eeg", _stims(t), _eeg,
                               task="competing_speakers", factors={"attend_side": "left", "acoustics": "dry"}))
        out.append(TrialRecord(7, 1, t, "competing_fL_dry", "eeg", _stims(t), _eeg, task="competing_speakers",
                               factors={"attend_side": "left", "acoustics": "dry"}))
    out.append(TrialRecord("S2a", 2, 1, "quiet", "meg", [StimulusRecord("audio", "story_a", _stims(1)[0].data_fn,
                                                                     is_attended=True)], _meg))  # default task
    return out


def _write(tmp_path, records=None, **kw):
    sink = ds.DefaultSink(tmp_path, dataset_name="toy2026", default_task="speech_in_quiet",
                          adaptor_options={"onset": "x"}, metadata={"title": "Toy"}, **kw)
    for r in records or _records():
        assert sink.save_record(r), sink.failed
    sink.finalize()
    return sink


def test_layout_and_sidecars(tmp_path):
    _write(tmp_path)
    eeg = tmp_path / "sub-007/ses-001/eeg"
    stem = "sub-007_ses-001_task-competingSpeakers_acq-ear_run-001"
    for suffix in ("_eeg.vhdr", "_eeg.vmrk", "_eeg.eeg", "_eeg.json", "_channels.tsv", "_events.tsv"):
        assert (eeg / f"{stem}{suffix}").exists(), suffix
    assert (tmp_path / "sub-S2a/ses-002/meg/sub-S2a_ses-002_task-speechInQuiet_run-001_meg.fif").exists()
    assert (tmp_path / "stimuli/audio/story_a.wav").exists()
    assert (tmp_path / "derivatives/audio/envelope/story_a.npz").exists()
    assert (tmp_path / "derivatives/audio/textgrid/story_a.TextGrid").exists()
    side = json.loads((eeg / f"{stem}_eeg.json").read_text())
    assert side["TaskName"] == "competingSpeakers" and side["EEGReference"] == "M1"
    assert side["Provenance"]["drift_ppm"] == 3.0
    desc = json.loads((tmp_path / "dataset_description.json").read_text())
    assert desc["CnspDataset"] == "toy2026" and desc["CnspAdaptorOptions"] == {"onset": "x"}
    events = (eeg / f"{stem}_events.tsv").read_text()
    assert "switch_cue" in events and "BAD boundary" in events and "audio/story_a.wav" in events


def test_reader_long_table(tmp_path):
    _write(tmp_path)
    df = reader.read_dataset(tmp_path)
    assert len(df) == 2 * 2 * 2 + 1  # (ear + scalp) x 2 trials x 2 stimuli + the MEG trial
    att = df[(df.task == "competing_speakers") & (df.role == "attended") & (df.acq == "ear")]
    assert len(att) == 2 and att.attend_side.eq("left").all()
    row = att.iloc[0]
    assert row.audio_path.name == "story_a.wav" and row.envelope_path.exists() and row.textgrid_path.exists()
    assert row.stim_duration == pytest.approx(2.0) and row.bads == ["Cz"] and row.drift_ppm == 3.0
    ignored = df[df.role == "ignored"]
    assert ignored.audio_path.isna().all() and ignored.envelope_path.notna().all()
    meg = df[df.datatype == "meg"].iloc[0]
    assert meg.subject == "S2a" and meg.task == "speech_in_quiet" and (meg.acq is None or np.isnan(meg.acq))
    assert df.attrs["dataset"] == {"title": "Toy"} and set(df.attrs["factors"]) == {"attend_side", "acoustics"}


def test_trials_and_events(tmp_path):
    _write(tmp_path)
    t = reader.trials(reader.read_dataset(tmp_path))
    assert len(t) == 5
    eeg = t[t.datatype == "eeg"].iloc[0]
    assert eeg.attended_name == "story_a" and eeg.ignored_stims == ["story_b1"]
    ev = reader.read_events(tmp_path)
    assert set(ev.trial_type) == {"switch_cue", "BAD boundary"}


def test_load_neural_restores_what_brainvision_loses(tmp_path):
    _write(tmp_path)
    path = next((tmp_path / "sub-007/ses-001/eeg").glob("*acq-ear_run-001_eeg.vhdr"))
    raw = reader.load_neural(path, preload=True)
    orig = _eeg()
    assert raw.get_channel_types() == ["eeg", "eeg", "eeg", "misc", "eog"]
    assert raw.info["bads"] == ["Cz"]
    assert np.allclose(raw.get_data(), orig.get_data(), rtol=1e-6, atol=1e-12)
    assert np.allclose(raw.info["chs"][0]["loc"][:3], orig.info["chs"][0]["loc"][:3])
    assert list(raw.annotations.description) == ["switch_cue", "BAD boundary"]
    assert json.loads(raw.info["description"])["alignment_method"] == "hw_trigger"
    meg = reader.load_neural(next(tmp_path.glob("sub-S2a/ses-002/meg/*.fif")))
    assert meg.info["bads"] == ["MEG0112"] and meg.get_channel_types() == ["mag", "grad", "eeg"]


def test_features_round_trip(tmp_path):
    _write(tmp_path)
    audio = reader.load_feature(tmp_path / "stimuli/audio/story_a.wav")
    assert audio["fs"] == 16000 and audio["data"].dtype == np.float32
    assert np.array_equal(audio["data"], _stims(1)[0].data_fn()["data"])
    env = reader.load_feature(tmp_path / "derivatives/audio/envelope/story_a.npz")
    assert env["fs"] == 64 and env["data"].shape == (1, 128)


def test_source_yields_equivalent_records(tmp_path):
    _write(tmp_path)
    records = list(reader.DefaultSource(tmp_path).iter_trials())
    assert len(records) == 5
    r = next(r for r in records if r.ns_type == "ear-eeg" and r.trial == 2)
    assert (r.subject, r.session, r.condition, r.task) == (7, 1, "competing_fL_dry", "competing_speakers")
    assert r.factors == {"acoustics": "dry", "attend_side": "left"}
    feats = sorted((s.name, s.feature_name, s.is_attended) for s in r.stimulus)
    assert feats == [("story_a", "audio", True), ("story_a", "envelope", True), ("story_a", "textgrid", True),
                     ("story_b2", "envelope", False)]
    assert r.neural_data.n_times == 2000


def test_resume_skips_and_task_required(tmp_path):
    _write(tmp_path)
    again = _write(tmp_path)
    assert again.n_saved == 0 and again.n_skipped == 5
    bad = ds.DefaultSink(tmp_path / "x")
    assert not bad.save_record(_records()[-1])  # no task anywhere
    assert len(bad.failed) == 1


def test_labels():
    assert ds.to_camel("speech_in_noise") == "speechInNoise" and ds.to_snake("speechInNoise") == "speech_in_noise"
    assert ds.datatype_and_acq("around-ear-eeg") == ("eeg", "aroundEar")
    assert ds.datatype_and_acq("meg") == ("meg", None)
    with pytest.raises(ValueError):
        ds.datatype_and_acq("fnirs")
    assert ds.subject_label(3) == "003" and ds.subject_label("S-01") == "S01"


@pytest.mark.parametrize("feature, data, ext", [
    ("envelope", {"fs": 64, "data": np.zeros(4)}, "npz"),
    ("transcript", "some words", "txt"),
    ("textgrid", 'File type = "ooTextFile"', "TextGrid"),
])
def test_stimulus_written_once_and_not_reloaded(tmp_path, feature, data, ext):
    calls = []

    def data_fn():
        calls.append(1)
        return data

    stim = StimulusRecord("audio", "story", data_fn, feature_name=feature)
    records = [TrialRecord(1, 1, t, "c", "eeg", [stim], _eeg, task="speech_in_quiet") for t in (1, 2)]
    _write(tmp_path, records)
    assert (tmp_path / f"derivatives/audio/{feature}/story.{ext}").exists() and len(calls) == 1
    again = ds.DefaultSink(tmp_path)  # a resumed run reads stimuli.tsv and does not reload either
    again.save_record(TrialRecord(1, 1, 3, "c", "eeg", [stim], _eeg, task="speech_in_quiet"))
    assert len(calls) == 1


def test_format_dataset_uses_the_default_sink_and_dataset_task(tmp_path, monkeypatch):
    from cnsp_datasets.standardise import format_dataset as fd
    stim = StimulusRecord("audio", "s", lambda: {"fs": 100, "data": np.zeros((1, 10))})

    class Adaptor:
        def __init__(self, download_dir):
            pass

        def parse(self):
            yield TrialRecord(1, 1, 1, "c", "eeg", [stim], _eeg)

    monkeypatch.setattr(fd, "get_adaptor_class", lambda name: Adaptor)
    fd.format_dataset("li2022", str(tmp_path), str(tmp_path / "out"))
    df = reader.read_dataset(tmp_path / "out")
    assert df.task.iloc[0] == "competing_speakers" and df.dataset.iloc[0] == "li2022"
