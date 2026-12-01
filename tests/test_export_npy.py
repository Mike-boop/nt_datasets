"""Numpy export: float16 encoding, layout and tables, resume (synthetic data)."""
import json

import numpy as np
import pandas as pd
import pytest

from cnsp_datasets.export.npy import ExportConfig, decode_f16, encode_f16, export_dataset, main
from tests.test_training import _toy_dataset


def test_f16_round_trip_with_dc_offset_drift_and_spikes():
    rng = np.random.default_rng(0)
    fs, n = 128.0, 128 * 60
    t = np.arange(n) / fs
    x = np.vstack([20e-6 * rng.standard_normal(n) + 0.03 + 1e-4 * t,  # BioSemi-like: 30 mV DC + drift
                   1e-12 * rng.standard_normal(n),                     # MEG-like (T), would underflow raw
                   np.zeros(n),                                        # flat
                   np.r_[1e-6 * rng.standard_normal(n - 1), 1.0]])      # one huge spike: no overflow
    stored, p = encode_f16(x, fs)
    assert stored.dtype == np.float16 and np.isfinite(stored).all()
    assert all(v.dtype == np.float32 for v in p.values()) and p["scale"][2] == 1
    back = decode_f16(stored, p, fs)
    resid = x - p["offset"][:, None] - p["slope"][:, None].astype(float) * t
    for ch in (0, 1):
        assert np.sqrt(np.mean((back[ch] - x[ch]) ** 2)) < 1e-3 * resid[ch].std()
    assert np.abs(back[2]).max() == 0 and back[3, -1] == pytest.approx(1.0, rel=1e-3)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_export_layout_tables_and_resume(tmp_path, n_jobs):
    _toy_dataset(tmp_path / "std")
    out = tmp_path / "npy"
    cfg = ExportConfig(sfreq=128, stim_fs=512, n_bands=16, f_max=6000)
    report = export_dataset(tmp_path / "std", out, cfg, n_jobs=n_jobs, extra={"alignment_grade": "good"})
    assert report["n_trials"] == 6 and report["n_stimuli"] == 2
    assert report["f16_neural_rel_rms_max"] < 1e-3 and report["f16_stimulus_rel_rms_max"] < 1e-3
    trials = pd.read_csv(out / "trials.tsv", sep="\t")
    assert set(trials["ns_type"]) == {"eeg", "ear-eeg", "meg"} and set(trials["fs"]) == {128.0}
    row = trials[trials["ns_type"] == "eeg"].iloc[0]
    x = np.load(out / row["file"])
    assert x.dtype == np.float16 and x.shape == (row["n_channels"], row["n_samples"]) and row["n_samples"] == 512
    assert json.loads(row["bads"]) == ["Cz"] and row["attended_file"] == "stimuli/talker_a_gammatone.npy"
    side = json.loads((out / row["file"].replace(".npy", ".json")).read_text())
    assert side["annotations"][0]["description"] == "BAD_blink" and side["dev_head_t"] is None
    assert len(decode_f16(x, side, side["fs"])) == row["n_channels"]
    chans = json.loads((out / "channels_eeg.json").read_text())
    s = chans["sets"]["set-01"]
    assert s["sensor_positions"]["eeg"]["source"] == "template" and s["channels"]["units"][0] == "V"
    assert chans["files"][row["file"]]["bads"] == ["Cz"]
    meg = json.loads((out / "channels_meg.json").read_text())["sets"]["set-01"]["channels"]
    assert len(meg["positions"][0]) == 12  # device-frame position + coil orientation
    stim = json.loads((out / "stimuli.json").read_text())
    g = np.array(stim["bands"]["group_delay_s"])
    assert stim["fs"] == 512 and len(g) == 16 and np.all(np.diff(g) < 0)
    a = stim["stimuli"]["talker_a"]
    assert np.allclose(a["delays_applied_s"][:3], g[:3], atol=1 / a["audio_fs"])
    coch = np.load(out / a["file"])
    assert coch.dtype == np.float16 and coch.shape == (16, 2048) and np.abs(coch).max() == 1
    onset = np.argmax(coch[:14].astype(float).mean(0) > 0.05) / 512  # tone burst at 0.5 s, delay compensated
    assert 0.49 < onset < 0.505
    desc = json.loads((out / "dataset.json").read_text())
    assert desc["alignment_grade"] == "good" and desc["config"]["compensate_delay"] == "group"
    mtime = (out / row["file"]).stat().st_mtime_ns
    export_dataset(tmp_path / "std", out, cfg, n_jobs=1)  # resume: nothing rewritten
    assert (out / row["file"]).stat().st_mtime_ns == mtime
    with pytest.raises(ValueError):
        export_dataset(tmp_path / "std", out, ExportConfig(sfreq=100), n_jobs=1)


def test_cli_pilot(tmp_path, capsys):
    _toy_dataset(tmp_path / "std")
    main([str(tmp_path / "std"), str(tmp_path / "npy"), "--bands", "8", "--subjects", "001", "--max-trials", "1"])
    assert json.loads(capsys.readouterr().out)["n_trials"] == 1


def test_stimulus_ids_unique_per_audio_file():
    """One name with two audio files (varano2022 audio/ and visual/) gets folder-qualified ids, else the name."""
    import pandas as pd

    from cnsp_datasets.export.npy import _stimulus_jobs
    cols = pd.MultiIndex.from_tuples([("attended", "name"), ("attended", "audio"), ("visual", "name"),
                                      ("visual", "audio")])
    df = pd.DataFrame([["F09", "/s/audio/F09.wav", "F09", "/s/visual/F09.wav"],
                       ["F10", "/s/audio/F10.wav", None, None]], columns=cols)
    stims = _stimulus_jobs(df)
    assert set(stims) == {"audio_F09", "visual_F09", "F10"}
    assert stims["visual_F09"]["path"] == "/s/visual/F09.wav"
