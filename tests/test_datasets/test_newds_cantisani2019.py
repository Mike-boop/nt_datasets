"""cantisani2019 adaptor on a synthetic release (fake HDF5, yamls, wavs and stems table)."""
import json

import h5py
import numpy as np
import pandas as pd
import pytest
import soundfile
import yaml

from cnsp_datasets.datasets.cantisani2019 import adaptor as mod

NAMES = ["F3", "Fz", "Cz", "O1", "ECG", "AUX1", "ESUTimestamp", "Tilt X", "STI 014"]
TYPES = ["eeg"] * 4 + ["misc"] * 5
N_AUDIO = 2 * mod.AUDIO_FS
SOLO = "classique_morceau1_solo_{}_theme1_mono_{}.wav"
DUO = "classique_morceau1_duo_CoFl_theme1_mono_Fl_{}"


@pytest.fixture
def release(tmp_path, monkeypatch):
    root, stim = tmp_path / "zenodo_4537751", tmp_path / "stimuli_extracted" / "stimuli"
    root.mkdir()
    stim.mkdir(parents=True)
    data = np.arange(len(NAMES))[:, None] * 1e-6 + np.zeros((len(NAMES), 30 * mod.FS))
    data[:, 2000:] += 1e-3  # marks the second sequence
    with h5py.File(root / "madeeg_raw.hdf5", "w") as f:
        f["0001"] = data
    with open(root / "madeeg_raw.yaml", "w") as f:
        yaml.safe_dump({"0001": {"ch_names": NAMES, "ch_types": TYPES, "sfreq": 256.0}}, f)
    seqs = {"classique_morceau1_solo_Co_theme1_mono": [100, 700], DUO[:-3]: [2000, 2600]}
    yaml_seq = {"0001": {s: {"n_ech": n, "event_id": [1, 2], "timestamps": ["0:0:0:0"] * 2,
                             "wav_files": [f"{s}_{r}.wav" for r in (1, 2)]} for s, n in seqs.items()}}
    with open(root / "madeeg_sequences_raw.yaml", "w") as f:
        yaml.safe_dump(yaml_seq, f)
    rng = np.random.default_rng(0)
    for r in (1, 2):
        co, fl = rng.uniform(-0.3, 0.3, N_AUDIO), rng.uniform(-0.3, 0.3, N_AUDIO)
        soundfile.write(stim / SOLO.format("Co", r), co, mod.AUDIO_FS, subtype="FLOAT")
        soundfile.write(stim / SOLO.format("Fl", r), fl, mod.AUDIO_FS, subtype="FLOAT")
        soundfile.write(stim / f"{DUO.format(r)}.wav", co, mod.AUDIO_FS, subtype="FLOAT")  # content not read
    stems = pd.DataFrame([dict(mixture=DUO.format(r), instrument=i, solo=SOLO.format(i, r), lag=lag, r=0.7,
                               gain=gain, resid=0.01 if r == 1 else 0.4) for r in (1, 2)
                          for i, lag, gain in (("Co", -5, 0.001), ("Fl", 128, 0.5))])
    stems.to_csv(tmp_path / "stems.csv", index=False)
    monkeypatch.setattr(mod, "STEMS", str(tmp_path / "stems.csv"))
    mod._subject_data.cache_clear()
    yield tmp_path
    mod._subject_data.cache_clear()


def test_parse(release):
    recs = list(mod.ADAPTOR(release).parse())
    assert [(r.trial, r.condition) for r in recs] == [(1, "solo_mono"), (2, "solo_mono"), (3, "duo_mono"),
                                                      (4, "duo_mono")]
    solo, duo, unexplained = recs[0], recs[2], recs[3]
    assert [(s.name, s.role) for s in solo.stimulus] == [(SOLO.format("Co", 1)[:-4], "attended")]
    assert [(s.name, s.role) for s in duo.stimulus] == [  # the faint cello takes the flute's lag
        (DUO.format(1), "mixture"), (SOLO.format("Co", 1)[:-4] + "_lag128", "ignored"),
        (SOLO.format("Fl", 1)[:-4] + "_lag128", "attended")]
    assert [s.role for s in unexplained.stimulus] == ["mixture"]  # residual > MAX_RESID: no tracks
    assert duo.factors["attend_instrument"] == "flute" and duo.factors["ensemble"] == "duo"
    fl = duo.stimulus[2].data_fn()["data"]
    assert fl.shape == (1, N_AUDIO + 128) and np.all(fl[0, :128] == 0)
    raw = duo.neural_data_fn()
    assert raw.ch_names == ["F3", "Fz", "Cz", "O1", "ECG", "AUX1", "Tilt X"]
    assert raw.get_channel_types() == ["eeg"] * 4 + ["ecg", "misc", "misc"]
    assert raw.n_times == int(np.ceil(N_AUDIO * mod.FS / mod.AUDIO_FS)) and raw.info["sfreq"] == mod.FS
    assert np.allclose(raw.get_data()[1], 1e-6 + 1e-3)  # Fz from sample 2000 on, in V
    assert raw.info["bads"] == ["O1"]
    prov = json.loads(raw.info["description"])
    assert prov["alignment_method"] == "sw_trigger" and prov["onset_sample"] == 2000 and prov["jitter_ms"] == 10.0
    with pytest.raises(ValueError, match="unknown subjects"):
        list(mod.ADAPTOR(release, subjects=["0002"]).parse())
    assert len(list(mod.ADAPTOR(release, subjects=["0001"]).parse())) == 4


def test_stem_loader_negative_lag(release):
    path = next(release.glob("stimuli_extracted/stimuli/*solo_Co*_1.wav"))
    full = soundfile.read(path, dtype="float32")[0]
    assert np.array_equal(mod._stem_loader(str(path), -5)()["data"][0], full[5:])
