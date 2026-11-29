"""The session layout (standardise/session_sink.py) reads back as the same trials as the default layout."""
import json

import mne
import numpy as np
import pandas as pd
import pytest

from cnsp_datasets import reader
from cnsp_datasets.standardise import format_dataset as fd
from cnsp_datasets.standardise.default_sink import DefaultSink
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.session_sink import SessionSink
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord
from cnsp_datasets.validate import group_by_subject, validate
from tests.test_standardise.test_default_sink import _meg
from tests.test_validate import _records as _validation_records

FS = 500.0
CHANNELS = ["Fz", "Cz", "Pz", "M1", "VEOG"]


def _eeg(trial, n):
    """A trial with its own data, length, bads, annotations and drift (provenance)."""
    info = mne.create_info(CHANNELS, FS, ["eeg", "eeg", "eeg", "misc", "eog"])
    raw = mne.io.RawArray(np.random.default_rng(trial).standard_normal((5, n)) * 1e-5, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    raw.info["bads"] = ["Cz"] if trial == 2 else []
    raw.set_annotations(mne.Annotations([0.5 * trial], [0.25], [f"cue{trial}"]))
    raw.info["description"] = provenance("hw_trigger", "hardware", "test", drift_ppm=24.0 + trial % 2,
                                         reference="M1")
    return raw


def _stims(trial):
    audio = {"fs": 1000, "data": np.random.default_rng(100 + trial).standard_normal((1, 2000)).astype(np.float32)}
    env = {"fs": 64, "data": np.ones((1, 128), np.float32)}
    return [StimulusRecord("audio", f"s{trial}", lambda: audio, is_attended=True),
            StimulusRecord("audio", f"s{trial}", lambda: env, is_attended=True, feature_name="envelope"),
            StimulusRecord("audio", "masker", lambda: env, feature_name="envelope")]


def _records(lengths=(1000, 1200, 1000)):
    out = []
    for subject in (1, 2):
        for t, n in enumerate(lengths, 1):
            out.append(TrialRecord(subject, 1, 10 + t, f"snr{t}", "eeg", _stims(t), lambda t=t, n=n: _eeg(t, n),
                                   task="speech_in_noise", factors={"snr_db": float(t), "noise_type": "babble"}))
    return out


def _write(root, sink, records):
    s = sink(root, dataset_name="toy", default_task="speech_in_quiet", adaptor_options={}, metadata={})
    for r in records:
        assert s.save_record(r), s.failed
    s.finalize()
    assert not s.failed, s.failed
    return s


@pytest.fixture
def both(tmp_path):
    records = _records()
    _write(tmp_path / "trial", DefaultSink, records)
    _write(tmp_path / "session", SessionSink, records)
    return tmp_path / "trial", tmp_path / "session"


def test_one_file_per_session_with_trial_events(both):
    _, root = both
    eeg = root / "sub-001/ses-001/eeg"
    assert sorted(p.name for p in eeg.glob("*_eeg.vhdr")) == ["sub-001_ses-001_task-speechInNoise_eeg.vhdr"]
    stem = eeg / "sub-001_ses-001_task-speechInNoise"
    side = json.loads(open(f"{stem}_eeg.json").read())
    assert side["RecordingType"] == "discontinuous" and side["CnspNTrials"] == 3 and "EpochLength" not in side
    assert side["RecordingDuration"] == pytest.approx(3200 / FS)
    assert side["Provenance"]["alignment_method"] == "hw_trigger" and "drift_ppm" not in side["Provenance"]
    ev = pd.read_csv(f"{stem}_events.tsv", sep="\t")
    trials = ev[ev.cnsp_kind == "trial"]
    assert trials["sample"].tolist() == [0, 1000, 2200] and trials.cnsp_trial.tolist() == [11, 12, 13]
    assert (ev.cnsp_kind == "boundary").sum() == 4 and (ev.cnsp_kind == "stimulus").sum() == 6
    assert json.loads(trials.cnsp_provenance.iloc[1]) == {"drift_ppm": 24.0}
    assert pd.read_csv(f"{stem}_channels.tsv", sep="\t").set_index("name").status["Cz"] == "bad"  # any trial
    scans = pd.read_csv(root / "sub-001/ses-001/sub-001_ses-001_scans.tsv", sep="\t")
    assert len(scans) == 1 and scans.cnsp_n_trials[0] == 3
    assert json.loads((root / "events.json").read_text())["snr_db"]["CnspType"] == "float"
    assert json.loads((root / "dataset_description.json").read_text())["CnspLayout"] == "session"


def test_reader_table_is_the_same_in_both_layouts(both):
    a, b = (reader.read_dataset(r) for r in both)
    assert b.attrs["layout"] == "session" and a.attrs["layout"] == "trial"
    assert ("trial", "start") in b.columns and ("trial", "start") not in a.columns
    b = b.drop(columns=[("trial", "start")])
    assert list(a.columns) == list(b.columns)
    for c in a.columns:
        if c[1] in ("neural_path", "audio", "envelope"):  # absolute paths under the two roots
            assert all(p.relative_to(r).name for p, r in zip(b[c].dropna(), [both[1]] * len(b))) or c
            continue
        pd.testing.assert_series_equal(a[c], b[c], check_names=False, obj=str(c))
    assert b["condition", "snr_db"].dtype == np.float64
    ev_a, ev_b = reader.read_events(both[0]), reader.read_events(both[1])
    assert ev_a.trial_type.tolist() == ev_b.trial_type.tolist()
    assert np.allclose(ev_a.onset, ev_b.onset)


def test_records_are_sample_identical(both):
    ra, rb = (list(reader.DefaultSource(r).iter_trials()) for r in both)
    assert [repr(r) for r in ra] == [repr(r) for r in rb]
    for x, y in zip(ra, rb):
        p, q = x.neural_data_fn(), y.neural_data_fn()
        p.load_data(verbose="ERROR")
        assert np.array_equal(p.get_data(), q.get_data())  # same float32 samples, same scaling
        assert p.info["bads"] == q.info["bads"] and p.get_channel_types() == q.get_channel_types()
        assert np.allclose([c["loc"] for c in p.info["chs"]], [c["loc"] for c in q.info["chs"]], equal_nan=True)
        assert json.loads(p.info["description"]) == json.loads(q.info["description"])
        assert list(p.annotations.description) == list(q.annotations.description)
        assert np.allclose(p.annotations.onset - p.first_time, q.annotations.onset)
        assert x.factors == y.factors and x.condition == y.condition
    df = reader.read_dataset(both[1])
    assert np.array_equal(reader.load_trial(df.iloc[1]).get_data(), rb[1].neural_data_fn().get_data())


def test_whole_session_marks_trials_and_joins(both):
    path = next((both[1] / "sub-002/ses-001/eeg").glob("*_eeg.vhdr"))
    raw = reader.load_neural(path)
    assert raw.n_times == 3200 and raw.info["bads"] == ["Cz"]
    desc = list(raw.annotations.description)
    assert desc.count("EDGE boundary") == 2 and "trial/12" in desc and "cue2" in desc
    plain = mne.io.read_raw_brainvision(path, verbose="ERROR")  # what a BIDS / MNE user gets without the reader
    assert "trial/12" in " ".join(plain.annotations.description)


def test_validator_gives_the_same_result(tmp_path):
    records = _validation_records(n_trials=3)
    results = []
    for name, sink in (("trial", DefaultSink), ("session", SessionSink)):
        _write(tmp_path / name, sink, records)
        source = reader.open_source(tmp_path / name)
        results.append(validate(group_by_subject(source.iter_trials()), picks="eeg", n_jobs=2,
                                tiers=["low", "brainstem"]))
    a, b = (r["summary"] for r in results)
    assert a["low"]["pass"] and json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True,
                                                                                        default=str)


def test_epoched_when_all_trials_are_equally_long(tmp_path):
    _write(tmp_path, SessionSink, _records(lengths=(1000, 1000, 1000)))
    side = json.loads(next(tmp_path.glob("sub-001/ses-001/eeg/*_eeg.json")).read_text())
    assert side["RecordingType"] == "epoched" and side["EpochLength"] == 2.0


def test_resume_skips_written_sessions(tmp_path):
    _write(tmp_path, SessionSink, _records())
    sink = _write(tmp_path, SessionSink, _records())
    assert sink.n_saved == 0 and sink.n_skipped == 6


def test_trials_that_cannot_share_a_file_fail_the_session(tmp_path):
    records = _records()
    records[1].neural_data_fn = lambda: _eeg(2, 1000).rename_channels({"Pz": "Oz"})
    sink = SessionSink(tmp_path, dataset_name="toy", adaptor_options={}, metadata={})
    for r in records:
        sink.save_record(r)
    sink.finalize()
    assert len(sink.failed) == 2 and sink.failed[1].startswith("session sub-001_ses-001"), sink.failed
    assert not list(tmp_path.glob("sub-001/ses-001/eeg/*.vhdr")) and list(tmp_path.glob("sub-002/ses-001/eeg/*.vhdr"))


def test_a_session_must_be_given_together(tmp_path):
    records = _records()
    sink = SessionSink(tmp_path, dataset_name="toy", adaptor_options={}, metadata={})
    for r in records[3:4] + records[:1] + records[4:5]:  # sub-002, then sub-001, then sub-002 again
        sink.save_record(r)
    assert len(sink.failed) == 1


def test_meg_session(tmp_path):
    records = [TrialRecord("S2a", 2, t, "quiet", "meg", _stims(t)[:1], _meg, task="speech_in_quiet")
               for t in (1, 2)]
    _write(tmp_path / "t", DefaultSink, records)
    _write(tmp_path / "s", SessionSink, records)
    assert len(list(tmp_path.glob("s/sub-S2a/ses-002/meg/*_meg.fif"))) == 1
    for x, y in zip(*(reader.DefaultSource(tmp_path / r).iter_trials() for r in ("t", "s"))):
        p, q = x.neural_data_fn(), y.neural_data_fn()
        assert np.array_equal(p.get_data(), q.get_data()) and p.info["bads"] == q.info["bads"] == ["MEG0112"]


def test_layout_option(monkeypatch):
    assert fd.dataset_layout("anything", "session") == "session"
    with pytest.raises(ValueError):
        fd.dataset_layout("anything", "epochs")
    assert fd.LAYOUTS["session"] is SessionSink
