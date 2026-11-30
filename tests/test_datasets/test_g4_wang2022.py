"""wang2022: annotation lookup, merged TextGrid intervals, triggers of the NO_BEG runs (synthetic)."""
import mne
import numpy as np
import pytest

from cnsp_datasets.datasets.wang2022.adaptor import annotation_files, beg_end, copied_lead, merged_intervals


def _raw(pulses, n=20000, first_samp=6000, boundary=None):
    """STI101 with 10-sample pulses {sample: code} at 1000 Hz; optional BAD boundary (s from the first sample)."""
    sti = np.zeros((1, n))
    for t, code in pulses.items():
        sti[0, t:t + 10] = code
    raw = mne.io.RawArray(sti, mne.create_info(["STI101"], 1000.0, "stim"), first_samp=first_samp, verbose="ERROR")
    raw.set_meas_date(0)  # FIF annotations are relative to meas_date
    if boundary is not None:
        raw.set_annotations(mne.Annotations([boundary + raw.first_time] * 2, 0.0, ["BAD boundary", "EDGE boundary"],
                                            orig_time=raw.info["meas_date"]))
    return raw


def test_merged_intervals():
    out = merged_intervals(np.array([0.0, 1.0, 1.0, 2.0]), np.array([1.0, 1.5, 1.5, 2.0]), ["a", ",", "。", "x"])
    assert out == [(0.0, 1.0, "a"), (1.0, 1.5, ",。")]  # zero-length "x" dropped


def test_annotation_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "story_1_word_time.mat").write_bytes(b"")
    assert list(annotation_files(str(tmp_path))) == ["story_1_word_time.mat"]
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "story_1_word_time.mat").write_bytes(b"")
    with pytest.raises(ValueError, match="twice"):
        annotation_files(str(tmp_path))


def test_beg_end_normal_run():
    assert beg_end(_raw({1000: 1, 15000: 2, 16000: 3})) == (1000.0, 15000)
    with pytest.raises(ValueError, match="Beg trigger missing"):
        beg_end(_raw({15000: 2, 16000: 3}))


def test_beg_end_no_beg_run_ignores_added_pulse():
    # sub-08 run-16 pattern: a code 1 the authors added, 6 s off End - interval -> reconstructed from End
    raw = _raw({7888 - 6000: 1, 15000: 2, 16000: 3})
    assert beg_end(raw, interval=11000.0) == (4000.0, 15000)
    assert beg_end(_raw({15000: 2}), interval=11000.0) == (4000.0, 15000)
    with pytest.raises(ValueError, match="consistent"):
        beg_end(_raw({4000: 1, 15000: 2}), interval=11000.0)


def test_copied_lead():
    assert copied_lead(_raw({}, boundary=10.001)) == 10001
    with pytest.raises(ValueError, match="0 BAD boundary"):
        copied_lead(_raw({}))
