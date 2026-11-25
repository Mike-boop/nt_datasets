"""The legacy flat reader (FlatSourceV1) still parses outputs written before the default format."""
import numpy as np
import pytest

from cnsp_datasets.standardise.legacy_flat import FlatSourceV1


@pytest.mark.parametrize("subject", [7, 123, 2522])
def test_parse_subject_numbers(tmp_path, subject):
    (tmp_path / "eeg").mkdir()
    stem = f"sub-{subject:03d}_-_ses-001_-_trial-001_-_cond-c_-_eeg"
    (tmp_path / "eeg" / f"{stem}.fif").touch()
    [fif] = FlatSourceV1(tmp_path)._find_fif_files()
    assert FlatSourceV1(tmp_path)._parse_tokens_from_fname(fif.stem)["subject"] == subject


@pytest.mark.parametrize("token", ["sub-07", "sub-1a3"])
def test_rejects_malformed(tmp_path, token):
    with pytest.raises(ValueError):
        FlatSourceV1(tmp_path)._parse_tokens_from_fname(f"{token}_-_ses-001_-_trial-001_-_cond-c_-_eeg")


def test_source_dedupes_old_filenames(tmp_path):
    (tmp_path / "eeg").mkdir()
    (tmp_path / "audio").mkdir()
    for name in ("story_a", "story_b"):
        for feature in ("envelope", "onsets"):
            np.savez(tmp_path / "audio" / f"{name}_-_{feature}.npz", fs=64, data=np.zeros(4))
    old = ("sub-001_-_ses-001_-_trial-001_-_cond-c_-_audio01-story_a_-_audio02-story_a_-_audio03-story_b_-_"
           "audio04-story_b_-_eeg")
    (tmp_path / "eeg" / f"{old}.fif").touch()
    trial = FlatSourceV1(tmp_path, assume_first_attended=True)._trial_from_fif_path(tmp_path / "eeg" / f"{old}.fif")
    assert sorted((s.name, s.feature_name, s.is_attended) for s in trial.stimulus) == [
        ("story_a", "envelope", True), ("story_a", "onsets", True),
        ("story_b", "envelope", False), ("story_b", "onsets", False)]
