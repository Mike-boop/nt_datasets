import json

import mne
import numpy as np
import pandas as pd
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
    assert (tmp_path / "derivatives/cnsp_features/audio/envelope/story_a.npz").exists()
    assert (tmp_path / "derivatives/cnsp_features/audio/textgrid/story_a.TextGrid").exists()
    side = json.loads((eeg / f"{stem}_eeg.json").read_text())
    assert side["TaskName"] == "competingSpeakers" and side["EEGReference"] == "M1"
    assert side["Provenance"]["drift_ppm"] == 3.0
    desc = json.loads((tmp_path / "dataset_description.json").read_text())
    assert desc["CnspDataset"] == "toy2026" and desc["CnspAdaptorOptions"] == {"onset": "x"}
    events = (eeg / f"{stem}_events.tsv").read_text()
    assert "switch_cue" in events and "BAD boundary" in events and "audio/story_a.wav" in events


def test_reader_table(tmp_path):
    _write(tmp_path)
    df = reader.read_dataset(tmp_path)
    assert len(df) == 5 and df.columns.nlevels == 2  # (ear + scalp) x 2 trials + the MEG trial
    assert reader.stimulus_slots(df) == ["attended", "ignored"]
    ear = df[(df["trial", "task"] == "competing_speakers") & (df["trial", "acq"] == "ear")]
    assert len(ear) == 2 and ear["condition", "attend_side"].eq("left").all()
    assert ear["condition", "label"].eq("competing_fL_dry").all()
    row = ear.iloc[0]
    assert row["attended", "name"] == "story_a" and row["attended", "audio"].name == "story_a.wav"
    assert row["attended", "envelope"].exists() and row["attended", "textgrid"].exists()
    assert row["attended", "duration"] == pytest.approx(2.0) and row["trial", "bads"] == ["Cz"]
    assert row["ignored", "name"] == "story_b1" and pd.isna(row["ignored", "audio"]) and row["ignored", "envelope"]
    assert row["provenance", "drift_ppm"] == 3.0
    meg = df[df["trial", "datatype"] == "meg"].iloc[0]
    assert meg["trial", "subject"] == "S2a" and meg["trial", "task"] == "speech_in_quiet"
    assert meg["attended", "name"] == "story_a" and pd.isna(meg["ignored", "name"])
    assert df.attrs["dataset"] == {"title": "Toy"}
    assert df.columns.get_level_values(0).tolist()[:1] == ["trial"]


def test_filter_on_any_stimulus_and_long_view(tmp_path):
    _write(tmp_path)
    df = reader.read_dataset(tmp_path)
    assert reader.with_stimulus(df, "story_b2").sum() == 2  # ignored in trial 2 (ear + scalp)
    assert reader.with_stimulus(df, "story_a").sum() == 5
    long = reader.stimuli_long(df[df["trial", "acq"] == "ear"])
    assert len(long) == 4 and sorted(long.role.unique()) == ["attended", "ignored"]
    assert {"envelope", "audio", "condition_attend_side", "neural_path"} <= set(long.columns)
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
    env = reader.load_feature(tmp_path / "derivatives/cnsp_features/audio/envelope/story_a.npz")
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
    assert (tmp_path / f"derivatives/cnsp_features/audio/{feature}/story.{ext}").exists() and len(calls) == 1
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
    assert df["trial", "task"].iloc[0] == "competing_speakers" and df["trial", "dataset"].iloc[0] == "li2022"


# -- review findings (2026-11-26) ----------------------------------------------------------------------------------

def _rec(raw_fn, trial=1, stimuli=None, **kw):
    stims = stimuli if stimuli is not None else [StimulusRecord("audio", "s", lambda: {"fs": 100, "data": np.ones(5)})]
    return TrialRecord(kw.pop("subject", 1), 1, trial, "c", "eeg", stims, raw_fn, task="speech_in_quiet", **kw)


@pytest.mark.parametrize("meas_date", [True, False])
def test_annotation_onsets_relative_to_the_first_sample(tmp_path, meas_date):
    def cropped():
        raw = mne.io.RawArray(np.zeros((1, 3000)), mne.create_info(["Cz"], 500.0, "eeg"), verbose="ERROR")
        if not meas_date:
            raw.set_meas_date(None)
        raw.set_annotations(mne.Annotations([3.0], [0.1], ["blink"]))
        return raw.crop(tmin=1.0)  # first_samp 500; the annotation is 2.0 s into the data
    _write(tmp_path, [_rec(cropped)])
    ev = reader.read_events(tmp_path)
    assert ev.onset.tolist() == [pytest.approx(2.0)]
    raw = reader.load_neural(ev.neural_path.iloc[0])
    sample = mne.events_from_annotations(raw, verbose="ERROR")[0][0, 0] - raw.first_samp
    assert sample == 1000


def test_identifiers_stay_strings(tmp_path):
    def numeric_names():
        raw = mne.io.RawArray(np.zeros((3, 100)), mne.create_info(["1", "2", "3"], 100.0, "eeg"), verbose="ERROR")
        raw.info["bads"] = ["2"]
        return raw
    stims = [StimulusRecord("audio", "12", lambda: {"fs": 100, "data": np.ones(5)}, is_attended=True),
             StimulusRecord("audio", "13", lambda: {"fs": 100, "data": np.ones(5)})]
    sink = _write(tmp_path, [TrialRecord("007", 1, 1, "007", "eeg", stims, numeric_names, task="speech_in_quiet",
                                         factors={"snr_db": float("nan"), "level": "05"})])
    assert not sink.failed
    df = reader.read_dataset(tmp_path)
    r = df.iloc[0]
    assert r["trial", "bads"] == ["2"] and r["condition", "label"] == "007" and r["trial", "subject"] == "007"
    assert (r["attended", "name"], r["ignored", "name"]) == ("12", "13") and r["trial", "stimuli"] == ("12", "13")
    assert r["condition", "level"] == "05" and pd.isna(r["condition", "snr_db"])
    assert reader.load_neural(r["trial", "neural_path"]).info["bads"] == ["2"]
    assert "nan" not in (tmp_path / "sub-007/ses-001/sub-007_ses-001_scans.tsv").read_text()


def test_provenance_and_factor_names_do_not_overwrite_columns(tmp_path):
    def raw_fn():
        raw = _eeg()
        raw.info["description"] = provenance("hw_trigger", "hardware", "n", run=9, task="other", bads=["x"])
        return raw
    _write(tmp_path, [_rec(raw_fn, trial=2)])
    df = reader.read_dataset(tmp_path)
    r = df.iloc[0]
    assert (r["trial", "run"], r["trial", "task"], r["provenance", "run"], r["provenance", "task"]) == (
        2, "speech_in_quiet", 9, "other")
    assert next(reader.DefaultSource(tmp_path).iter_trials()).trial == 2
    sink = ds.DefaultSink(tmp_path / "f")
    assert not sink.save_record(_rec(_eeg, factors={"label": 3}))


def test_stimulus_file_collisions_raise(tmp_path):
    sink = ds.DefaultSink(tmp_path, default_task="speech_in_quiet")
    a = StimulusRecord("audio", "a/b", lambda: {"fs": 64, "data": np.ones(4)}, feature_name="envelope")
    b = StimulusRecord("audio", "a%2Fb", lambda: {"fs": 64, "data": np.zeros(4)}, feature_name="envelope")
    c = StimulusRecord("audio", "a_b", lambda: {"fs": 64, "data": np.zeros(4)}, feature_name="envelope")
    for t, s in enumerate((a, b, c), 1):  # names are percent-encoded reversibly: three distinct files
        assert sink.save_record(_rec(_eeg, t, [s]))
    assert len(list((tmp_path / "derivatives/cnsp_features/audio/envelope").glob("*.npz"))) == 3
    sink._stimuli[("audio", "other", "envelope")] = {"file": "derivatives/cnsp_features/audio/envelope/x.npz",
                                                      "name": "other"}
    x = StimulusRecord("audio", "x", lambda: {"fs": 64, "data": np.ones(4)}, feature_name="envelope")
    assert not sink.save_record(_rec(_eeg, 4, [x]))  # a different name already owns that file


def test_unmarked_and_multiple_stimuli_get_their_own_slots(tmp_path):
    env = {"fs": 64, "data": np.ones((1, 64), np.float32)}
    three = [StimulusRecord("audio", "t1", lambda: env, is_attended=True, feature_name="envelope"),
             StimulusRecord("audio", "t2", lambda: env, feature_name="envelope"),
             StimulusRecord("audio", "t3", lambda: env, feature_name="envelope")]
    single = [StimulusRecord("audio", "solo", lambda: env, feature_name="envelope")]
    _write(tmp_path, [_rec(_eeg, 1, three), _rec(_eeg, 2, single)])
    df = reader.read_dataset(tmp_path)
    assert reader.stimulus_slots(df) == ["attended", "ignored", "ignored_2", "stimulus"]
    assert df["ignored_2", "name"].tolist()[0] == "t3" and df["stimulus", "name"].tolist()[1] == "solo"
    both = reader.read_datasets([tmp_path, tmp_path])
    assert len(both) == 4 and reader.stimulus_slots(both) == reader.stimulus_slots(df)


def test_overwrite_rewrites_stimuli(tmp_path):
    value = {"x": 1.0}
    stim = StimulusRecord("audio", "s", lambda: {"fs": 64, "data": np.full(4, value["x"])}, feature_name="envelope")
    _write(tmp_path, [_rec(_eeg, stimuli=[stim])])
    value["x"] = 2.0
    _write(tmp_path, [_rec(_eeg, stimuli=[stim])], overwrite=True)
    assert reader.load_feature(tmp_path / "derivatives/cnsp_features/audio/envelope/s.npz")["data"].max() == 2.0


def test_subject_label_clash_and_resume_options(tmp_path):
    sink = _write(tmp_path, [_rec(_eeg, subject=1)])
    assert not sink.save_record(_rec(_eeg, trial=2, subject="001"))
    with pytest.raises(ValueError, match="adaptor options"):
        ds.DefaultSink(tmp_path, adaptor_options={"onset": "other"})


def test_electrodes_written_with_missing_positions(tmp_path):
    def raw_fn():
        raw = _eeg()
        raw.info["chs"][2]["loc"][:3] = np.nan  # Pz without a position
        return raw
    _write(tmp_path, [_rec(raw_fn)])
    path = next(tmp_path.glob("sub-001/ses-001/eeg/*_electrodes.tsv"))
    assert "n/a" in path.read_text() and "Fz" in path.read_text()
    raw = reader.load_neural(next(tmp_path.glob("sub-001/ses-001/eeg/*.vhdr")))
    assert np.isfinite(raw.info["chs"][0]["loc"][:3]).all()


# -- factors and roles (2026-11-26) --------------------------------------------------------------------------------

def test_typed_factors_and_scans_json(tmp_path):
    stims = [StimulusRecord("audio", "s", lambda: {"fs": 100, "data": np.ones(5)})]
    _write(tmp_path, [
        TrialRecord(1, 1, 1, "c1", "eeg", stims, _eeg, task="speech_in_noise",
                    factors={"snr_db": 5, "noise_type": "babble", "vocoder_channels": None, "custom": 3}),
        TrialRecord(1, 1, 2, "c2", "eeg", stims, _eeg, task="speech_in_noise",
                    factors={"snr_db": -2.5, "noise_type": "stationary", "vocoder_channels": 8, "custom": 4})])
    meta = json.loads((tmp_path / "scans.json").read_text())
    assert meta["snr_db"]["CnspType"] == "float" and meta["custom"]["CnspType"] == "int"
    df = reader.read_dataset(tmp_path)
    assert (df["condition", "snr_db"] > 0).tolist() == [True, False]
    assert df["condition", "vocoder_channels"].dtype == "Int64" and pd.isna(df["condition", "vocoder_channels"][0])
    assert df["condition", "custom"].sum() == 7
    with pytest.raises(ValueError, match="should be float"):
        ds.check_factors({"snr_db": "loud"})
    sink = ds.DefaultSink(tmp_path, default_task="speech_in_noise")
    assert not sink.save_record(TrialRecord(1, 1, 3, "c", "eeg", stims, _eeg, factors={"custom": "x"}))


def test_attention_switch_roles_and_background(tmp_path):
    env = lambda: {"fs": 64, "data": np.ones((1, 64), np.float32)}
    stims = [StimulusRecord("audio", "m", env, feature_name="envelope", role="attended_initially"),
             StimulusRecord("audio", "f", env, feature_name="envelope", role="ignored_initially"),
             StimulusRecord("audio", "babble", env, feature_name="envelope", role="background")]
    _write(tmp_path, [TrialRecord(1, 1, 1, "switch", "eeg", stims, _eeg, task="attention_switch",
                                  factors={"attend_side": None})])
    df = reader.read_dataset(tmp_path)
    assert reader.stimulus_slots(df) == ["attended_initially", "ignored_initially", "background"]
    assert df["background", "name"][0] == "babble" and pd.isna(df["condition", "attend_side"][0])
    rec = next(reader.DefaultSource(tmp_path).iter_trials())
    roles = {s.name: (s.role, s.is_attended) for s in rec.stimulus}
    assert roles == {"m": ("attended_initially", True), "f": ("ignored_initially", False),
                     "babble": ("background", False)}
    long = reader.stimuli_long(df)
    assert long.role.tolist() == ["attended_initially", "ignored_initially", "background"]
    bad = ds.DefaultSink(tmp_path / "b", default_task="attention_switch")
    assert not bad.save_record(TrialRecord(1, 1, 1, "c", "eeg", [StimulusRecord("audio", "x", env, role="loud")],
                                           _eeg))


def test_mixture_role(tmp_path):
    env = lambda: {"fs": 64, "data": np.ones((1, 64), np.float32)}
    stims = [StimulusRecord("audio", "mix", env, feature_name="envelope", role="mixture"),
             StimulusRecord("audio", "cello", env, feature_name="envelope", role="attended"),
             StimulusRecord("audio", "flute", env, feature_name="envelope", role="ignored")]
    _write(tmp_path, [TrialRecord(1, 1, 1, "duo", "eeg", stims, _eeg, task="music_listening")])
    df = reader.read_dataset(tmp_path)
    assert reader.stimulus_slots(df) == ["attended", "ignored", "mixture"]
    rec = next(reader.DefaultSource(tmp_path).iter_trials())
    assert {s.name: (s.role, s.is_attended) for s in rec.stimulus} == {
        "mix": ("mixture", False), "cello": ("attended", True), "flute": ("ignored", False)}


def test_stimuli_tsv_keeps_integers(tmp_path):
    _write(tmp_path)
    text = (tmp_path / "stimuli.tsv").read_text()
    assert "\t16000\t32000\t1\t" in text and "16000.0" not in text


def test_brainvision_header_carries_the_layout(tmp_path):
    _write(tmp_path)
    vhdr = next((tmp_path / "sub-007/ses-001/eeg").glob("*_run-001_eeg.vhdr"))
    assert "[Coordinates]" in vhdr.read_text()
    plain = mne.io.read_raw_brainvision(vhdr, verbose="ERROR")  # no cnsp_datasets reader involved
    orig = _eeg()
    for name in ("Fz", "Cz", "Pz"):
        i, j = plain.ch_names.index(name), orig.ch_names.index(name)
        assert np.allclose(plain.info["chs"][i]["loc"][:3], orig.info["chs"][j]["loc"][:3], atol=1e-9)
    assert plain.get_channel_types()[plain.ch_names.index("M1")] == "misc"  # no position: left out


def _eeg_annotation_at_end():
    raw = _eeg(n=2000)  # 4 s at 500 Hz: samples 0..1999
    # MNE keeps an annotation that starts exactly at the end of the data (sample 2000); pybv rejects it
    raw.set_annotations(mne.Annotations([1.0, 4.0], [0.5, 0.0], ["keep", "at_end"]), verbose="ERROR")
    return raw


def test_annotation_at_the_end_of_the_data_no_longer_fails_the_trial(tmp_path):
    assert "at_end" in _eeg_annotation_at_end().annotations.description  # the case MNE lets through
    rec = TrialRecord(1, 1, 1, "c", "eeg", _stims(1)[:1], _eeg_annotation_at_end)
    sink = _write(tmp_path, [rec])
    assert not sink.failed
    stem = tmp_path / "sub-001/ses-001/eeg/sub-001_ses-001_task-speechInQuiet_run-001"
    side = json.loads((stem.parent / (stem.name + "_eeg.json")).read_text())
    assert side["CnspAnnotationsClipped"] == {"truncated": 0, "dropped": 1}
    ev = pd.read_csv(stem.parent / (stem.name + "_events.tsv"), sep="\t")
    assert set(ev.trial_type) == {ds.STIMULUS, "keep"}
    raw = reader.load_neural(str(stem) + "_eeg.vhdr")
    assert list(raw.annotations.description) == ["keep"]


def test_clip_annotations_helper():
    raw = _eeg(n=2000)
    assert ds._clip_annotations(raw)[1] is None  # nothing to clip: same object back
    raw.set_annotations(mne.Annotations([0.5, 3.999, 4.0], [1.0, 0.5, 0.0], ["a", "b", "c"]), verbose="ERROR")
    clipped, counts = ds._clip_annotations(raw)
    assert counts["dropped"] == 1 and list(clipped.annotations.description) == ["a", "b"]
    n_b = int(clipped.annotations.duration[1] * 500) + clipped.time_as_index(3.999)[0]
    assert n_b <= raw.n_times  # pybv's onset + duration rule
    assert len(raw.annotations) == 3  # the input is not modified


def test_two_trials_with_the_same_file_name_fail_instead_of_being_skipped(tmp_path):
    a = TrialRecord(1, 1, 1, "quiet", "eeg", _stims(1)[:1], _eeg)
    b = TrialRecord(1, 1, 1, "noise", "eeg", _stims(2)[:1], _eeg)  # same subject/session/trial, other condition
    sink = ds.DefaultSink(tmp_path, dataset_name="toy", default_task="speech_in_quiet")
    assert sink.save_record(a)
    assert not sink.save_record(b) and len(sink.failed) == 1
    resumed = ds.DefaultSink(tmp_path, dataset_name="toy", default_task="speech_in_quiet")
    assert not resumed.save_record(b) and len(resumed.failed) == 1  # on resume too
    assert resumed.save_record(a) and len(resumed.failed) == 1  # the trial already written is skipped, no error
    assert resumed.n_skipped == 1


def test_template_positions_reference_and_fiducials(tmp_path):
    """A montage with a REF entry and fiducials: electrodes.tsv gets the reference row, coordsystem.json the
    fiducials and the position source, and the reader restores all three (2026-11-28, thornton2025)."""
    def raw_fn():
        info = mne.create_info(["left_ear", "right_ear"], FS, "eeg")
        raw = mne.io.RawArray(np.random.default_rng(3).standard_normal((2, 500)) * 1e-6, info, verbose="ERROR")
        fid = dict(nasion=[0, 0.11, 0], lpa=[-0.08, 0, 0], rpa=[0.08, 0, 0])
        raw.set_montage(mne.channels.make_dig_montage(
            ch_pos={"left_ear": [-0.07, -0.01, -0.005], "right_ear": [0.07, -0.01, -0.005],
                    "REF": [-0.08, 0.045, 0.028]}, coord_frame="head", **fid), verbose="ERROR")
        raw.info["description"] = provenance("hw_trigger", "hardware", "t", reference="FT7",
                                             positions="template (in-ear; approximate)")
        return raw
    _write(tmp_path, [_rec(raw_fn)])
    eeg = tmp_path / "sub-001/ses-001/eeg"
    tsv = pd.read_csv(next(eeg.glob("*_electrodes.tsv")), sep="\t")
    assert tsv.name.tolist() == ["left_ear", "right_ear", "FT7"]
    assert tsv.cnsp_role.tolist() == ["recording", "recording", "reference"]
    coords = json.loads(next(eeg.glob("*_coordsystem.json")).read_text())
    assert coords["CnspPositionSource"] == "template" and "approximate" in coords["CnspPositionNote"]
    assert np.allclose(coords["AnatomicalLandmarkCoordinates"]["NAS"], [0, 0.11, 0])
    raw = reader.load_neural(next(eeg.glob("*.vhdr")))
    assert np.allclose(raw.info["chs"][0]["loc"][:3], [-0.07, -0.01, -0.005], atol=1e-6)
    assert np.allclose(raw.info["chs"][1]["loc"][3:6], [-0.08, 0.045, 0.028], atol=1e-6)
    lpa = [d for d in raw.info["dig"] if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_CARDINAL
           and d["ident"] == mne.io.constants.FIFF.FIFFV_POINT_LPA]
    assert np.allclose(lpa[0]["r"], [-0.08, 0, 0])
    plain = mne.io.read_raw_brainvision(next(eeg.glob("*.vhdr")), verbose="ERROR")  # [Coordinates] alone
    assert np.allclose(plain.info["chs"][0]["loc"][:3], [-0.07, -0.01, -0.005], atol=1e-5)
