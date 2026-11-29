"""The continuous layout (standardise/continuous_sink.py): recordings stored whole, trials sliced at read time."""
import json

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfiltfilt

from cnsp_datasets import reader
from cnsp_datasets.standardise import format_dataset as fd
from cnsp_datasets.standardise.clock import crop_on_audio_clock
from cnsp_datasets.standardise.continuous_sink import ContinuousSink
from cnsp_datasets.standardise.default_sink import DefaultSink
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import RecordingRef, StimulusRecord, TrialRecord
from cnsp_datasets.validate import group_by_subject, validate
from tests.test_validate import _records as _validation_records

FS = 1000.0
CHANNELS = ["Fz", "Cz", "Pz", "M1", "VEOG"]
ONSETS = (1.2345, 5.67891, 11.0)  # s; sub-sample except the last
DURATION = 3.0
DRIFT = 25e-6


def _recording(subject):
    """20 s of band-limited EEG (< 200 Hz) with markers and a pause, as an adaptor's RecordingRef.data_fn gives it."""
    info = mne.create_info(CHANNELS, FS, ["eeg", "eeg", "eeg", "misc", "eog"])
    x = np.random.default_rng(subject).standard_normal((5, int(20 * FS)))
    x = sosfiltfilt(butter(8, 200, fs=FS, output="sos"), x) * 1e-5
    raw = mne.io.RawArray(x, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    raw.info["bads"] = ["M1"]
    raw.set_annotations(mne.Annotations([1.0, 8.0, 8.0], [0.0, 0.0, 0.0],
                                        ["Stimulus/S  1", "BAD boundary", "EDGE boundary"]))
    raw.info["description"] = provenance("hw_trigger", "hardware", "test", reference="M1")
    return raw


def _stims(t):
    audio = {"fs": 1000, "data": np.random.default_rng(100 + t).standard_normal((1, 3000)).astype(np.float32)}
    return [StimulusRecord("audio", f"s{t}", lambda: audio, is_attended=True),
            StimulusRecord("audio", "masker", lambda: {"fs": 64, "data": np.ones((1, 192), np.float32)},
                           feature_name="envelope")]


def _records(drift=0.0):
    """Trials as the default layout gets them (cut by the package resampler) and with their RecordingRef."""
    out = []
    for subject in (1, 2):
        recording = _recording(subject)
        for t, onset in enumerate(ONSETS, 1):
            bads = ["M1", "Cz"] if t == 2 else None
            prov = {"drift_ppm": 25.0, "run_note": f"trial {t}" if t == 3 else "same"}

            def trial(onset=onset, bads=bads, prov=prov, recording=recording):
                raw = crop_on_audio_clock(recording, onset * FS, int(DURATION * FS), drift=drift)
                raw.info["bads"] = bads or ["M1"]
                raw.set_annotations(None)
                raw.info["description"] = json.dumps({**json.loads(recording.info["description"]), **prov})
                return raw

            ref = RecordingRef(f"rec{subject}.vhdr", 1, lambda r=recording: r.copy(), onset, DURATION, DRIFT, bads,
                               prov)
            out.append(TrialRecord(subject, 1, 10 + t, f"snr{t}", "eeg", _stims(t), trial, task="speech_in_noise",
                                   factors={"snr_db": float(t)}, recording=ref))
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
    _write(tmp_path / "trial", DefaultSink, _records())
    _write(tmp_path / "cont", ContinuousSink, _records())
    return tmp_path / "trial", tmp_path / "cont"


def test_one_file_per_recording_with_trials_as_events(both):
    root = both[1]
    eeg = root / "sub-001/ses-001/eeg"
    assert [p.name for p in eeg.glob("*_eeg.vhdr")] == ["sub-001_ses-001_task-speechInNoise_run-001_eeg.vhdr"]
    stem = eeg / "sub-001_ses-001_task-speechInNoise_run-001"
    side = json.loads(open(f"{stem}_eeg.json").read())
    assert side["RecordingType"] == "continuous" and side["RecordingDuration"] == 20.0
    assert side["CnspDriftPpm"] == 25.0 and side["CnspDriftApplied"] is False and side["CnspNTrials"] == 3
    assert side["Provenance"]["drift_ppm"] == 25.0 and "run_note" not in side["Provenance"]
    ev = pd.read_csv(f"{stem}_events.tsv", sep="\t")
    trials = ev[ev.cnsp_kind == "trial"]
    assert trials.onset.tolist() == list(ONSETS) and trials["sample"].tolist() == [1234, 5679, 11000]
    assert json.loads(trials.cnsp_provenance.iloc[2]) == {"run_note": "trial 3"}
    assert json.loads(trials.cnsp_bads.iloc[0]) == ["M1"] and json.loads(trials.cnsp_bads.iloc[1]) == ["Cz", "M1"]
    assert set(ev[ev.cnsp_kind == "annotation"].trial_type) == {"BAD boundary", "EDGE boundary"}  # no triggers
    assert (ev.cnsp_kind == "stimulus").sum() == 6
    assert ev.onset.is_monotonic_increasing
    assert json.loads((root / "events.json").read_text())["snr_db"]["CnspType"] == "float"
    scans = pd.read_csv(root / "sub-001/ses-001/sub-001_ses-001_scans.tsv", sep="\t")
    assert len(scans) == 1 and scans.cnsp_recording[0] == "rec1.vhdr"


def test_reader_table_is_the_same_in_both_layouts(both):
    a, b = (reader.read_dataset(r) for r in both)
    assert b.attrs["layout"] == "continuous"
    extra = [("trial", "onset_s"), ("trial", "start"), ("trial", "recording_run")]
    assert b["trial", "onset_s"].tolist() == list(ONSETS) * 2
    b = b.drop(columns=extra)
    assert list(a.columns) == list(b.columns)
    for c in a.columns:
        if c[1] in ("neural_path", "audio", "envelope"):  # paths under the two roots
            continue
        if c == ("trial", "bads"):  # the default layout keeps the order the adaptor gave
            assert a[c].map(sorted).tolist() == b[c].tolist()
            continue
        pd.testing.assert_series_equal(a[c], b[c], check_names=False, obj=str(c))


@pytest.mark.parametrize("align, drift", [("shift", 0.0), ("drift", DRIFT)])
def test_sliced_trials_equal_the_per_trial_layout(tmp_path, align, drift):
    _write(tmp_path / "trial", DefaultSink, _records(drift))
    _write(tmp_path / "cont", ContinuousSink, _records(drift))
    ra = list(reader.DefaultSource(tmp_path / "trial").iter_trials())
    rb = list(reader.DefaultSource(tmp_path / "cont", align=align).iter_trials())
    assert [repr(r) for r in ra] == [repr(r) for r in rb]
    for x, y in zip(ra, rb):
        p, q = x.neural_data_fn(), y.neural_data_fn()
        p.load_data(verbose="ERROR")
        scale = np.abs(p.get_data()).max()
        # both are stored as float32 (one before, one after the interpolation): differences at float32 precision
        assert np.abs(p.get_data() - q.get_data()).max() < 1e-6 * scale
        assert sorted(p.info["bads"]) == q.info["bads"] and p.get_channel_types() == q.get_channel_types()
        assert np.allclose([c["loc"] for c in p.info["chs"]], [c["loc"] for c in q.info["chs"]], equal_nan=True)
        prov = json.loads(q.info["description"])
        assert prov.pop("cnsp_align") == align and json.loads(p.info["description"]) == prov
        assert x.factors == y.factors


def test_round_slices_the_stored_samples(both):
    whole = reader.load_neural(next(both[1].glob("sub-002/ses-001/eeg/*_eeg.vhdr")), preload=True)
    df = reader.read_dataset(both[1])
    row = df[(df["trial", "subject"] == 2) & (df["trial", "run"] == 12)].iloc[0]
    trial = reader.load_trial(row, align="round")
    assert np.array_equal(trial.get_data(), whole.get_data(start=5679, stop=5679 + 3000))
    shifted = reader.load_trial(row).get_data()  # the 0.91-sample shift: larger than float32, far below the signal
    err = np.abs(shifted - trial.get_data()).max() / np.abs(trial.get_data()).max()
    assert 1e-4 < err < 1


def test_whole_recording_and_what_plain_mne_sees(both):
    path = next((both[1] / "sub-002/ses-001/eeg").glob("*_eeg.vhdr"))
    raw = reader.load_neural(path)
    assert raw.n_times == 20000 and raw.info["bads"] == ["Cz", "M1"]
    desc = list(raw.annotations.description)
    assert "trial/12" in desc and "EDGE boundary" in desc and not any("S  1" in d for d in desc)
    plain = mne.io.read_raw_brainvision(path, verbose="ERROR")
    assert plain.n_times == 20000 and any("trial/12" in d for d in plain.annotations.description)
    assert not any("S  1" in d for d in plain.annotations.description)  # the data file's markers agree
    ev = reader.read_events(both[1])
    assert set(ev.trial_type) == {"BAD boundary", "EDGE boundary"}


def test_trial_keeps_overlapping_bad_and_edge_marks(both):
    df = reader.read_dataset(both[1])
    trial = reader.load_trial(df[(df["trial", "subject"] == 1) & (df["trial", "run"] == 12)].iloc[0])  # 5.68-8.68
    assert list(trial.annotations.description) == ["BAD boundary", "EDGE boundary"]
    assert trial.annotations.onset == pytest.approx([8.0 - 5.67891] * 2)


def test_validator_gives_the_same_result(tmp_path):
    """Trials at whole-sample onsets: the sliced trials are the stored ones, so the validation is identical."""
    trials = _validation_records(n_trials=3)
    records = []
    for subject in sorted({r.subject for r in trials}):
        own = [r for r in trials if r.subject == subject]
        raws = [r.neural_data_fn() for r in own]
        gap = np.zeros((raws[0].info["nchan"], 1000))
        data = np.concatenate([np.concatenate([gap, r.get_data()], axis=1) for r in raws], axis=1)
        whole = mne.io.RawArray(data, raws[0].info, verbose="ERROR")
        onset = 0.0
        for r, raw in zip(own, raws):
            onset += 1.0
            r.recording = RecordingRef(f"r{subject}", 1, lambda w=whole: w.copy(), onset, raw.n_times / 1000.0)
            onset += raw.n_times / 1000.0
            records.append(r)
    results = []
    for name, sink in (("trial", DefaultSink), ("cont", ContinuousSink)):
        _write(tmp_path / name, sink, records)
        results.append(validate(group_by_subject(reader.open_source(tmp_path / name).iter_trials()), picks="eeg",
                                n_jobs=2, tiers=["low", "brainstem"]))
    a, b = (json.dumps(r["summary"], sort_keys=True, default=str) for r in results)
    assert results[0]["summary"]["low"]["pass"] and a == b


def test_resume_skips_written_recordings(tmp_path):
    _write(tmp_path, ContinuousSink, _records())
    sink = _write(tmp_path, ContinuousSink, _records())
    assert sink.n_saved == 0 and sink.n_skipped == 6


def test_a_failed_trial_fails_its_recording(tmp_path):
    records = _records()
    records[1].factors = {"snr_db": "loud"}  # wrong type
    sink = ContinuousSink(tmp_path, dataset_name="toy", adaptor_options={}, metadata={})
    for r in records:
        sink.save_record(r)
    sink.finalize()
    assert len(sink.failed) == 2 and sink.failed[1].startswith("recording sub-001_ses-001"), sink.failed
    assert not list(tmp_path.glob("sub-001/ses-001/eeg/*.vhdr")) and list(tmp_path.glob("sub-002/ses-001/eeg/*.vhdr"))


def test_trials_must_come_together_and_have_a_recording(tmp_path):
    records = _records()
    sink = ContinuousSink(tmp_path, dataset_name="toy", adaptor_options={}, metadata={})
    for r in records[3:4] + records[:1] + records[4:5]:  # sub-002, then sub-001, then sub-002 again
        sink.save_record(r)
    assert len(sink.failed) == 1
    records[0].recording = None
    with pytest.raises(ValueError, match="RecordingRef"):
        sink.neural_path(records[0])


def test_trial_outside_the_recording_fails(tmp_path):
    records = _records()[:3]
    records[2].recording.onset = 18.0
    sink = ContinuousSink(tmp_path, dataset_name="toy", adaptor_options={}, metadata={})
    for r in records:
        sink.save_record(r)
    sink.finalize()
    assert len(sink.failed) == 1 and "could not be written" in sink.failed[0]


def test_meg_recording(tmp_path):
    info = mne.create_info(["MEG0111", "MEG0112"], 1000.0, ["mag", "grad"])
    whole = mne.io.RawArray(np.random.default_rng(2).standard_normal((2, 5000)) * 1e-12, info, verbose="ERROR")
    records = [TrialRecord("S2a", 2, t, "quiet", "meg", _stims(t)[:1], None, task="speech_in_quiet",
                           recording=RecordingRef("m", 1, lambda: whole.copy(), float(t), 1.0)) for t in (1, 2)]
    _write(tmp_path, ContinuousSink, records)
    assert len(list(tmp_path.glob("sub-S2a/ses-002/meg/*_run-001_meg.fif"))) == 1
    r = list(reader.DefaultSource(tmp_path).iter_trials())[1]
    assert np.allclose(r.neural_data_fn().get_data(), whole.get_data(start=2000, stop=3000), rtol=1e-6)


def test_layout_option():
    assert fd.dataset_layout("anything", "continuous") == "continuous"
    with pytest.raises(ValueError):
        fd.dataset_layout("anything", "session")
    assert fd.LAYOUTS["continuous"] is ContinuousSink
    with pytest.raises(ValueError):
        reader.DefaultSource(".", align="nearest")


def test_validator_slices_with_the_drift(both, monkeypatch):
    """The validator CLI reads continuous-layout trials with align="drift" (comparable with per-trial results)."""
    from cnsp_datasets.validate import __main__ as cli
    seen = {}

    def fake_validate(subjects, *args, **kwargs):
        record = next(iter(subjects.values()))[0]
        seen["align"] = json.loads(record.neural_data_fn().info["description"])["cnsp_align"]
        return {"config": {}, "summary": {}}

    monkeypatch.setattr(cli, "validate", fake_validate)
    monkeypatch.setattr(cli.report, "save", lambda *a, **k: None)
    cli.main(["toy", "--standardised-dir", str(both[1]), "--json", str(both[1] / "v.json")])
    assert seen["align"] == "drift"
