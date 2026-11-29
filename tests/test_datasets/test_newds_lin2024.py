"""lin2024 adaptor on a synthetic release (per-trial .fif cut from trail<k>S to trail<k>E, as the authors wrote it)."""
import json
from datetime import datetime, timezone

import mne
import numpy as np
import pytest

from cnsp_datasets.datasets.lin2024 import adaptor as mod

CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz",
      "Pz", "Oz", "FC1", "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6", "TP9", "TP10", "POz", "ECG", "F1", "F2",
      "C1", "C2", "P1", "P2", "AF3", "AF4", "FC3", "FC4", "CP3", "CP4", "PO3", "PO4", "F5", "F6", "C5", "C6", "P5",
      "P6", "AF7", "AF8", "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "FT9", "FT10", "Fpz", "CPz"]
FS = 500.0
DUR_S = 0.1


def _trial(path, k, marks=None, onsets=None):
    """One trial as crop.py saves it: S marker at the first sample, E marker at the last (crop includes tmax)."""
    start_s = 3.32 + 100 * k
    raw = mne.io.RawArray(np.random.default_rng(k).standard_normal((64, round(DUR_S * FS) + 1)) * 1e-5,
                          mne.create_info(CH, FS, "eeg"), first_samp=round(start_s * FS), verbose="ERROR")
    raw.set_meas_date(datetime(2022, 11, 30, tzinfo=timezone.utc))
    with raw.info._unlock():
        raw.info["highpass"] = 1.0
    marks = marks or [f"STIM/trail{k}S", f"STIM/trail{k}E"]
    onsets = onsets or [start_s, start_s + DUR_S]
    raw.set_annotations(mne.Annotations(onsets, [0.002] * len(marks), marks, orig_time=raw.info["meas_date"]))
    raw.save(path, overwrite=True, verbose="ERROR")


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("lin2024")
    for sub in mod.SUBJECTS:
        d = root / sub / "E1"
        d.mkdir(parents=True)
        for k in range(1, mod.N_TRIALS + 1):
            _trial(d / f"{sub}_E1_Trial{k}_raw.fif", k)
    (root / "__MACOSX" / "S001").mkdir(parents=True)  # unzip leftovers are ignored
    (root / "__MACOSX" / "S001" / "._S001_E1_Trial1_raw.fif").write_bytes(b"")
    return root


def _records(root):
    return {(r.subject, r.trial): r for r in mod.ADAPTOR(str(root)).parse()}


def test_records(release):
    recs = _records(release)
    assert sorted(recs) == [(s, k) for s in range(1, 21) for k in range(1, 21)]
    assert all(r.stimulus == [] and r.session == 1 for r in recs.values())
    assert [recs[1, k].condition for k in (1, 2, 3, 4, 5, 20)] == [
        "attend-90", "attend+90", "attend+90", "attend-90", "attend-60", "attend-5"]
    assert recs[3, 5].factors == dict(attend_side="left", attend_azimuth_deg=-60.0, n_talkers=2,
                                      spatialisation="hrtf")


def test_loader(release):
    recs = _records(release)
    raw = recs[2, 2].neural_data
    assert raw.n_times == round(DUR_S * FS) and raw.info["sfreq"] == FS and raw.info["highpass"] == 1.0
    assert len(raw.annotations) == 0
    assert raw.get_channel_types(["ECG"]) == ["ecg"] and raw.get_channel_types().count("eeg") == 63
    assert raw.info["bads"] == ["CPz", "TP9"]
    assert not np.isnan(raw.info["chs"][0]["loc"][:3]).any()  # template position
    prov = json.loads(raw.info["description"])
    assert prov["alignment_method"] == "sw_trigger" and prov["validation_tier"] is None
    assert prov["participant"] == "S002" and prov["shared_response"] is False
    assert prov["inter_subject_offset_ms"] is None and prov["positions"] == "template (MNE standard_1020)"
    prov = json.loads(recs[14, 1].neural_data.info["description"])
    assert prov["inter_subject_offset_ms"] == 19.9 and prov["shared_response"] is True


@pytest.mark.parametrize("marks, onsets, match", [
    (["STIM/trail4S", "STIM/trail4E"], None, "expected"),  # another trial's markers
    (["STIM/trail3S", "STIM/trail3S", "STIM/trail3E"], [303.32, 303.32, 303.42], "expected"),  # duplicate
    (None, [303.32 + 2 / FS, 303.42], "samples"),  # S marker 2 samples late
])
def test_wrong_markers_raise(tmp_path, marks, onsets, match):
    path = tmp_path / "x_raw.fif"
    _trial(path, 3, marks, onsets)
    loader = mod._eeg_loader(str(path), 3, [], {})
    with pytest.raises(ValueError, match=match):
        loader()


def test_missing_trial_raises(release, tmp_path):
    for p in release.glob("S0*/E1/*.fif"):
        if p.name != "S020_E1_Trial20_raw.fif":
            dest = tmp_path / p.relative_to(release)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(p)
    with pytest.raises(ValueError, match="S020_E1_Trial20_raw.fif"):
        mod.ADAPTOR(str(tmp_path))
