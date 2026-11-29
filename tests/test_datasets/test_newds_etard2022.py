"""etard2022 adaptor on a synthetic release (EEGLAB reader patched, stimulus .mat and stimtrack table)."""
import json

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from cnsp_datasets.datasets.etard2022 import adaptor as mod

N_AUDIO = 4 * mod.AUDIO_FS  # 4-s invention
PRE = 6 * mod.FS  # stimBegin at 6 s, as shipped


def _set(files, path, n_stim, s1_lead):
    """Fake EEGLAB file: Sound, EP1, EP2 at 5 kHz; EP1 = sample index (to read the crop), stimBegin at 6 s."""
    n = PRE + n_stim + 2 * mod.FS
    data = np.stack([np.zeros(n), np.arange(n) * 1e-9, np.ones(n) * 1e-6])
    raw = mne.io.RawArray(data, mne.create_info(["Sound", "EP1", "EP2"], mod.FS, "eeg"), verbose="ERROR")
    raw.set_annotations(mne.Annotations([PRE / mod.FS - s1_lead, 6.0, (PRE + n_stim) / mod.FS], [2e-4, 0, 0],
                                        ["S  1", "stimBegin", "stimEnd"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    files[str(path)] = raw


@pytest.fixture
def release(tmp_path, monkeypatch):
    eeg = tmp_path / "EEGdata" / "processed" / "Fs-5000" / "noProc"
    n_ci, files = N_AUDIO * mod.FS // mod.AUDIO_FS, {}
    _set(files, eeg / "EBIP01" / "EBIP01_fGc_2.set", n_ci, 1.2e-3)
    _set(files, eeg / "EBIP01" / "EBIP01_fPs_2.set", n_ci // 2, 1.0e-3)
    monkeypatch.setattr(mod, "read_raw_eeglab", lambda path, **kw: files[str(path)].copy())
    stim = tmp_path / "stimuli" / "processedInventions"
    stim.mkdir(parents=True)
    savemat(stim / "invent_zv_1.25_PG_2.mat", {"guitar": np.full(N_AUDIO, 0.1), "piano": np.full(N_AUDIO, 0.2),
                                                "Fs": float(mod.AUDIO_FS)})
    pd.DataFrame([dict(sub="EBIP01", cond="fGc", part=2, onset_ms=-1.0, drift_ppm=1000.0, lag_sd_ms=0.01, n_win=8),
                  dict(sub="EBIP01", cond="fPs", part=2, onset_ms=np.nan, drift_ppm=np.nan, lag_sd_ms=np.nan, n_win=0)]
                 ).to_csv(tmp_path / "stimtrack.csv", index=False)
    monkeypatch.setattr(mod, "STIMTRACK", str(tmp_path / "stimtrack.csv"))
    mod._read_mat.cache_clear()
    yield tmp_path
    mod._read_mat.cache_clear()


@pytest.mark.parametrize("acoustic", [False, True])
def test_parse(release, acoustic):
    ci, si = list(mod.ADAPTOR(release, acoustic_onset=acoustic).parse())
    assert (ci.trial, ci.condition, si.trial, si.condition) == (32, "competing_attend_guitar", 22, "single_piano")
    assert [(s.name, s.role) for s in ci.stimulus] == [("invention2_mixture_zv", "mixture"),
                                                       ("invention2_guitar_zv", "attended"),
                                                       ("invention2_piano_zv", "ignored")]
    assert np.allclose(ci.stimulus[0].data_fn()["data"], 0.3)
    half = si.stimulus[0].data_fn()["data"]
    assert half.shape == (1, N_AUDIO // 2) and np.allclose(half, 0.2)
    raw = ci.neural_data_fn()
    assert raw.info["sfreq"] == mod.FS_OUT and raw.n_times == 4 * mod.FS_OUT
    assert raw.get_channel_types() == ["misc", "eeg", "eeg"]
    ep1 = raw.get_data(picks="EP1")[0] / 1e-9  # neural sample read at each output sample
    start = PRE - mod.FS * 1e-3 + (mod.FS * 1e-3 if acoustic else 0)
    assert np.isclose(ep1[0], start, atol=0.05)
    k = raw.n_times - 100  # drift +1000 ppm: the neural clock runs fast, positions stretch
    assert np.isclose(ep1[k], start + k * mod.FS / mod.FS_OUT * 1.001, atol=0.05)
    prov = json.loads(raw.info["description"])
    assert prov["alignment_method"] == "stimtrack_xcorr" and prov["drift_ppm"] == 1000.0
    raw = si.neural_data_fn()  # no stimtrack: S 1 trigger (6 s - 1 ms) + 0.094 ms
    expected = PRE - mod.FS * 1e-3 + mod.FS * (mod.TRIGGER_TO_SOUND_MS + (1 if acoustic else 0)) / 1e3
    assert np.isclose(raw.get_data(picks="EP1")[0, 0] / 1e-9, expected, atol=0.05)
    assert raw.n_times == 2 * mod.FS_OUT
    assert json.loads(raw.info["description"])["alignment_method"] == "hw_trigger"
