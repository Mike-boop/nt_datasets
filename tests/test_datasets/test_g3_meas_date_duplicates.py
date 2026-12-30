"""deoisres2023, vanheusden2020: duplicate recordings and a missing meas_date raise clear errors."""
from types import SimpleNamespace

import pytest

from nt_datasets.datasets.deoisres2023 import adaptor as deoisres
from nt_datasets.datasets.vanheusden2020 import adaptor as vanheusden


def test_deoisres_duplicate_bdf_raises(tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "SIN_S01_speech.bdf").touch()
    with pytest.raises(ValueError, match="two SIN_S01_speech.bdf"):
        deoisres.Deoisres2023Adaptor(tmp_path)


def test_vanheusden_duplicate_condition_raises(tmp_path):
    (tmp_path / "S_001_Aided_Speech-Deci.bdf").touch()
    (tmp_path / "s_001_aided_speech_rep.BDF").touch()  # distinct even on a case-insensitive volume
    with pytest.raises(ValueError, match="two recordings for one condition"):
        vanheusden.Vanheusden2020Adaptor(tmp_path)


def test_vanheusden_keeps_original_spelling_and_ignores_loose_duplicate(tmp_path, monkeypatch):
    bdf = tmp_path / "s_001_UnAided_Speech-Deci.BDF"
    bdf.touch()
    (tmp_path / "S_001_Unaided_Speech_Deci.bdf").touch()
    for name in vanheusden.FIXED:
        (tmp_path / f"{name.upper()}.WAV").touch()
    monkeypatch.setattr(vanheusden, "_n_audio", lambda path: 1)
    adaptor = vanheusden.Vanheusden2020Adaptor(tmp_path)
    assert adaptor.files == {1: {"unaided": str(bdf)}}
    assert adaptor.wavs["odin_1_1"] == str(tmp_path / "ODIN_1_1.WAV")


@pytest.mark.parametrize("name", ["S_001_Aided_Speech-Deci.bdf", "odin_1_1.wav"])
def test_vanheusden_case_only_duplicates_raise(tmp_path, monkeypatch, name):
    # Simulate a case-sensitive volume even when the host cannot store both entries.
    paths = [str(tmp_path / name), str(tmp_path / name.swapcase())]
    monkeypatch.setattr(vanheusden.Vanheusden2020Adaptor, "sorted_glob", lambda *args: paths)
    with pytest.raises(ValueError, match="two recordings|two audio files"):
        vanheusden.Vanheusden2020Adaptor(tmp_path)


@pytest.mark.parametrize("module", [deoisres, vanheusden])
def test_missing_meas_date_raises(monkeypatch, module):
    monkeypatch.setattr(module, "_read", lambda bdf: SimpleNamespace(info={"meas_date": None}))
    with pytest.raises(ValueError, match="no meas_date"):
        module._meas_date("x.bdf")
