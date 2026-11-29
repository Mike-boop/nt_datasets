"""lin2024 adaptor on a synthetic release (per-trial .fif cut from trail<k>S to trail<k>E, as the authors wrote it)."""
import json
from datetime import datetime, timezone

import mne
import numpy as np
import pytest

from cnsp_datasets.datasets.lin2024 import adaptor as mod

CH = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz',
      'Pz', 'Oz', 'FC1', 'FC2', 'CP1', 'CP2', 'FC5', 'FC6', 'CP5', 'CP6', 'TP9', 'TP10', 'POz', 'ECG', 'F1', 'F2',
      'C1', 'C2', 'P1', 'P2', 'AF3', 'AF4', 'FC3', 'FC4', 'CP3', 'CP4', 'PO3', 'PO4', 'F5', 'F6', 'C5', 'C6', 'P5',
      'P6', 'AF7', 'AF8', 'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'FT9', 'FT10', 'Fpz', 'CPz']
FS = 500.0


def _trial(path, k, start_s=3.32, dur_s=1.0, marks=None):
    """One trial as crop.py saves it: S marker at the first sample, E marker at the last (crop includes tmax)."""
    first = round(start_s * FS)
    n = round(dur_s * FS) + 1
    info = mne.create_info(CH, FS, "eeg")
    raw = mne.io.RawArray(np.random.default_rng(k).standard_normal((64, n)) * 1e-5, info, first_samp=first,
                          verbose="ERROR")
    raw.set_meas_date(datetime(2022, 11, 30, tzinfo=timezone.utc))
    with raw.info._unlock():
        raw.info["highpass"] = 1.0
    marks = marks or [f"STIM/trail{k}S", f"STIM/trail{k}E"]
    raw.set_annotations(mne.Annotations([start_s, start_s + dur_s], [0.002, 0.002], marks,
                                        orig_time=raw.info["meas_date"]))
    raw.save(path, overwrite=True, verbose="ERROR")


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "N_SUBJECTS", 2)
    monkeypatch.setattr(mod, "N_TRIALS", 5)
    for sub in (1, 2):
        d = tmp_path / f"S{sub:03d}" / "E1"
        d.mkdir(parents=True)
        for k in range(1, 6):
            _trial(d / f"S{sub:03d}_E1_Trial{k}_raw.fif", k, start_s=3.32 + 100 * k)
    (tmp_path / "__MACOSX" / "S001").mkdir(parents=True)  # unzip leftovers are ignored
    (tmp_path / "__MACOSX" / "S001" / "._S001_E1_Trial1_raw.fif").write_bytes(b"")
    return tmp_path


def test_records(release):
    recs = list(mod.ADAPTOR(str(release)).parse())
    assert [(r.subject, r.trial) for r in recs] == [(s, k) for s in (1, 2) for k in range(1, 6)]
    assert all(r.stimulus == [] and r.session == 1 for r in recs)
    assert [r.condition for r in recs[:5]] == ["attend-90", "attend+90", "attend+90", "attend-90", "attend-60"]
    assert recs[4].factors == dict(attend_side="left", attend_azimuth_deg=-60.0, n_talkers=2, spatialisation="hrtf")


def test_loader(release):
    recs = list(mod.ADAPTOR(str(release)).parse())
    raw = recs[6].neural_data  # S002 trial 2
    assert raw.n_times == 500 and raw.info["sfreq"] == FS and raw.info["highpass"] == 1.0
    assert len(raw.annotations) == 0
    assert raw.get_channel_types(["ECG"]) == ["ecg"] and raw.get_channel_types().count("eeg") == 63
    assert raw.info["bads"] == ["CPz", "TP9"]
    assert not np.isnan(raw.info["chs"][0]["loc"][:3]).any()  # template position
    prov = json.loads(raw.info["description"])
    assert prov["alignment_method"] == "sw_trigger" and prov["validation_tier"] is None
    assert prov["participant"] == "S002" and prov["shared_response"] is False
    assert prov["inter_subject_offset_ms"] is None
    assert json.loads(recs[0].neural_data.info["description"])["inter_subject_offset_ms"] == -4.9


def test_wrong_markers_raise(release):
    _trial(release / "S001" / "E1" / "S001_E1_Trial3_raw.fif", 3, marks=["STIM/trail4S", "STIM/trail4E"])
    recs = list(mod.ADAPTOR(str(release)).parse())
    with pytest.raises(ValueError, match="do not bound the trial"):
        recs[2].neural_data


def test_missing_trial_raises(release):
    (release / "S002" / "E1" / "S002_E1_Trial5_raw.fif").unlink()
    with pytest.raises(ValueError, match="S002: trials"):
        mod.ADAPTOR(str(release))
