"""marion2021 adaptor on a synthetic release (fake ImageryData.mat and wavs)."""
import numpy as np
import pytest
import soundfile
from scipy.io import savemat

from cnsp_datasets.datasets.marion2021 import adaptor as mod

ONSETS = {"chor-019": 27, "chor-038": 28, "chor-096": 29, "chor-101": 38}


def _vector(n_onsets):
    v = np.zeros((mod.N_SAMPLES, 1))
    v[np.arange(n_onsets) * 40 + 10, 0] = 1.0 + np.arange(n_onsets)
    return v


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "N_SUBJECTS", 2)
    monkeypatch.setattr(mod, "N_TRIALS", 4)
    melodies = list(ONSETS)
    rng = np.random.default_rng(0)
    eeg = np.empty((1, 2), object)
    stim = np.empty((1, 2), object)
    for s in range(2):
        e, st = np.empty((1, 2), object), np.empty((1, 2), object)
        for c in range(2):
            e[0, c] = np.empty((1, 4), object)
            st[0, c] = np.empty((1, 4), object)
            for t in range(4):
                e[0, c][0, t] = rng.standard_normal((mod.N_SAMPLES, 64)) * 100
                st[0, c][0, t] = _vector(ONSETS[melodies[(t + s) % 4]])
        eeg[0, s], stim[0, s] = e, st
    savemat(tmp_path / mod.MAT, {"downFs": 64, "eeg": eeg, "stim": stim})
    (tmp_path / "original_stim" / "audio").mkdir(parents=True)
    for m in melodies:
        x = np.stack([np.ones(mod.AUDIO_FS * 6) * 0.5, np.linspace(-0.5, 0.5, mod.AUDIO_FS * 6)], 1)
        soundfile.write(tmp_path / "original_stim" / "audio" / f"{m}.wav", x, mod.AUDIO_FS)
    mod._load.cache_clear()
    yield tmp_path
    mod._load.cache_clear()
    mod._read_wav.cache_clear()


def test_parse(release):
    recs = list(mod.ADAPTOR(release, expectation=True).parse())
    assert len(recs) == 8
    r = recs[1]  # subject 1, trial 2 -> chor-038
    assert (r.subject, r.trial, r.condition) == (1, 2, "listening")
    assert [s.name for s in r.stimulus] == ["chor-038", "chor-038_metronome", "chor-038"]
    assert r.task is None  # music_listening from dataset.json
    audio = r.stimulus[0].data_fn()
    start = round(mod.TRIAL_START_S * mod.AUDIO_FS)
    assert audio["data"].shape == (1, mod.AUDIO_FS * 6 - start)  # right channel from 4.8 s, not cut at the end
    assert np.isclose(audio["data"][0, 0], np.linspace(-0.5, 0.5, mod.AUDIO_FS * 6)[start], atol=1e-4)
    assert np.allclose(r.stimulus[1].data_fn()["data"], 0.5, atol=1e-4)  # left channel = metronome
    raw = r.neural_data_fn()
    assert raw.info["sfreq"] == 64 and len(raw.ch_names) == 64 and raw.ch_names[0] == "Fp1"
    assert np.isclose(raw.get_data().std(), 100 * mod.LSB, rtol=0.05)  # counts -> V


def test_unknown_melody(release, monkeypatch):
    monkeypatch.setattr(mod, "MELODY_BY_ONSETS", {27: "chor-019"})
    with pytest.raises(ValueError, match="matches no melody"):
        list(mod.ADAPTOR(release).parse())


def test_options_and_missing_wavs(release):
    with pytest.raises(ValueError):
        mod.ADAPTOR(release, expectation="yes")
    (release / "original_stim" / "audio" / "chor-019.wav").unlink()
    with pytest.raises(FileNotFoundError):
        mod.ADAPTOR(release)
