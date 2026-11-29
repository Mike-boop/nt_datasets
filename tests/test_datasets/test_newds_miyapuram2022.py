"""miyapuram2022 adaptor on a synthetic release (EEGLAB reading replaced by an in-memory Raw)."""
import mne
import numpy as np
import pytest
import soundfile

from cnsp_datasets.datasets.miyapuram2022 import adaptor as mod

FS = 100.0
ORDER = [3, 1, 12, 2, 4, 5, 6, 7, 8, 9, 10, 11]


def _raw(shift=0.04):
    onsets, desc, t = [], [], 20.0
    for song in ORDER:
        onsets += [t - 10, t, t + mod.SONG_S[song] + shift]
        desc += ["fxcl", "stm+", "fxnd"]
        t += mod.SONG_S[song] + 30
    data = np.random.default_rng(0).standard_normal((129, int(t * FS))) * 1e-5
    data[128] = 0
    raw = mne.io.RawArray(data, mne.create_info([f"E{i}" for i in range(1, 130)], FS, "eeg"), verbose="ERROR")
    raw.set_annotations(mne.Annotations(onsets, [0] * len(onsets), desc))
    return raw


@pytest.fixture
def release(tmp_path, monkeypatch):
    sub = tmp_path / "sourcedata" / "sub-001" / "eeg"
    sub.mkdir(parents=True)
    (sub / "sub-001_task-ListeningandResponse_eeg.set").touch()
    (tmp_path / "Code" / "ESongs").mkdir(parents=True)
    for song in range(1, 13):
        soundfile.write(tmp_path / "Code" / "ESongs" / f"{song}.esh.wav", np.zeros((800, 2)), 8000)
    (tmp_path / "stimuli").mkdir()
    rows = "".join(f"1\t\t{s}\t\t{s % 5 + 1}\t\t3\r\n" for s in range(1, 13))
    (tmp_path / "stimuli" / "Behavioural_data").write_text("Subject\t\tSong_ID\t\tEnjoyment\tFamiliarity\r\n" + rows)
    raw = _raw()
    monkeypatch.setattr(mod.mne, "read_annotations", lambda path: raw.annotations)
    monkeypatch.setattr(mod.mne.io, "read_raw_eeglab", lambda path, **kw: raw.copy())
    return tmp_path


def test_parse(release):
    recs = list(mod.ADAPTOR(release).parse())
    assert [r.condition for r in recs] == [f"song{s:02d}" for s in ORDER]
    r = recs[0]
    assert (r.subject, r.session, r.trial) == (1, 1, 1)
    assert r.factors == {"song": 3, "genre": "Electronics", "language": None}
    raw = r.neural_data_fn()
    assert np.isclose(raw.times[-1] + 1 / FS, mod.SONG_S[3] + 0.04, atol=1.5 / FS)
    assert raw.ch_names[-1] == "Cz" and raw.info["bads"] == ["Cz", *mod.BADS["sub-001"]]
    assert raw.get_montage() is not None and not raw.annotations
    assert '"enjoyment_rating": 4' in raw.info["description"]
    assert r.stimulus[0].data_fn()["data"].shape == (2, 800)


def test_unmatched_interval(release, monkeypatch):
    raw = _raw(shift=0.5)
    monkeypatch.setattr(mod.mne, "read_annotations", lambda path: raw.annotations)
    with pytest.raises(ValueError, match="matches no song"):
        list(mod.ADAPTOR(release).parse())


def test_ratings_without_final_newline(tmp_path):
    p = tmp_path / "b"
    p.write_text("Subject\tSong_ID\tEnjoyment\tFamiliarity\r\n20\t\t12\t\t2\t\t5")
    assert mod._ratings(str(p)) == {(20, 12): (2, 5)}
