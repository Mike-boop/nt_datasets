"""xu2026 adaptor on a synthetic release (fake Curry 8 .cdt/.dpa, trial table, short wavs)."""
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from cnsp_datasets.datasets.xu2026 import adaptor as mod

N = 3000  # samples per fake recording
ONSETS = (500, 1500)  # trigger samples of trials 1 and 2
N_OUT = 500  # 0.5 s wavs at 1000 Hz


def _dpa(unit="uV"):
    keys = ("DATA_PARAMETERS START\r\n   DataByteOrder = INTEL\r\n   DataSampOrder = SAMP\r\n"
            "   NumChannels = 69\r\n   StartYear = 2024\r\n   StartMonth = 10\r\n   StartDay = 5\r\n"
            "   SampleFreqHz = 1000\r\nDATA_PARAMETERS END\r\n")
    groups = "".join(f"DEVICE_PARAMETERS START\r\n   DataUnit = {unit}\r\n   CommonOffset = 0\r\n"
                     "   CommonScale = 1\r\nDEVICE_PARAMETERS END\r\n" for _ in range(2))
    labels = "".join(f"{b} START_LIST\t# Do not edit!\r\n" + "".join(f"{c}\r\n" for c in ch) + f"{b} END_LIST\r\n"
                     for b, ch in (("LABELS", mod.LABELS[:64]), ("LABELS_OTHERS", mod.LABELS[64:])))
    return keys + groups + labels


def _write_cdt(path, codes=(1, 2), unit="uV", seed=0):
    x = np.random.default_rng(seed).standard_normal((N, 69)).astype("<f4")
    x[:, -1] = 0xFF00
    for onset, code in zip(ONSETS, codes):
        x[onset:onset + 8, -1] = 0xFF00 + code
    x.tofile(path)
    with open(f"{path}.dpa", "w", encoding="utf-8", newline="") as f:
        f.write(_dpa(unit))
    return x


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "N_TRIALS", 2)
    monkeypatch.setattr(mod, "AUTHORS_EXCLUDED", {(2, 2): (1, 2)})
    mod._recording.cache_clear()
    (tmp_path / "EEG").mkdir()
    (tmp_path / "Audio").mkdir()
    eeg = {s: _write_cdt(tmp_path / "EEG" / f"s{s}.cdt", seed=s) for s in (1, 2)}
    rows = [("s1", "1、 f1_f2_10_13.wav", "L"), (None, "2、 f1_f2_11_3.wav", "R"),
            ("s2", "1、 f1_m1_10_12.wav", "L"), (None, "2、 f1_f2_11_3.wav", "R")]  # s2 t2 repeats s1 t2
    pd.DataFrame(rows, columns=["Subject", "Trial", "attended"]).to_excel(
        tmp_path / "group1.xlsx", sheet_name="Sheet1", index=False)
    for name in ("f1_10", "f2_13", "f1_11", "f2_3", "m1_12"):
        sf.write(tmp_path / "Audio" / f"{name}.wav", np.zeros(24000), 48000, subtype="PCM_16")
    yield tmp_path, eeg
    mod._recording.cache_clear()


def test_trials(release):
    root, eeg = release
    records = list(mod.ADAPTOR(root).parse())
    assert [(r.subject, r.trial) for r in records] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    r = records[1]
    assert [(s.name, s.is_attended) for s in r.stimulus] == [("f1_11", False), ("f2_3", True)]
    assert r.condition == "competing-fR-dichotic"
    assert r.factors == dict(attend_side="right", attend_talker="f2", n_talkers=2, spatialisation="dichotic",
                             authors_excluded=False)
    assert records[3].factors["authors_excluded"]
    raw = r.neural_data
    assert raw.n_times == N_OUT and raw.info["sfreq"] == 1000
    np.testing.assert_allclose(raw.get_data(), 1e-6 * eeg[1][ONSETS[1]:ONSETS[1] + N_OUT, :68].T, rtol=1e-6)
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    assert raw.ch_names[:3] == ["Fp1", "Fpz", "Fp2"] and "CB1" in raw.ch_names and "Trigger" not in raw.ch_names
    assert (types["M1"], types["HEOG"], types["VEOG"], types["EKG"], types["EMG"], types["CPz"]) == \
           ("misc", "eog", "eog", "ecg", "emg", "eeg")
    assert raw.info["bads"] == ["CPz"]
    prov = json.loads(raw.info["description"])
    assert prov["alignment_method"] == "onset_only" and prov["trigger_sample"] == ONSETS[1]
    assert prov["file_note"].startswith("s1.cdt lacks") and prov["recording_date"] == "2024-10-05"
    assert prov["positions"] == "template (MNE standard_1005; none for CB1, CB2)"
    dup = json.loads(records[3].neural_data.info["description"])
    assert dup["duplicate_pair_of"] == "s1 trial 2" and dup["file_note"] is None


def test_wrong_trigger_codes_raise(release):
    root, _ = release
    _write_cdt(root / "EEG" / "s1.cdt", codes=(2, 1))
    with pytest.raises(ValueError, match="trigger codes"):
        next(iter(mod.ADAPTOR(root).parse())).neural_data


def test_header_unit_checked(release):
    root, _ = release
    _write_cdt(root / "EEG" / "s1.cdt", unit="mV")
    with pytest.raises(ValueError, match="DataUnit"):
        next(iter(mod.ADAPTOR(root).parse())).neural_data


def test_duplicates_must_match_authors(release, monkeypatch):
    monkeypatch.setattr(mod, "AUTHORS_EXCLUDED", {})
    with pytest.raises(ValueError, match="authors' exclusions"):
        mod.ADAPTOR(release[0])
