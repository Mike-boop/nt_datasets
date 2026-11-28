import mne
import numpy as np
import pytest
import soundfile

from cnsp_datasets.standardise import iohelpers as io
from cnsp_datasets.standardise.adaptor import BaseAdaptor


@pytest.mark.parametrize("subtype,scale", [("PCM_16", 2 ** 15), ("PCM_24", 2 ** 23), ("PCM_32", 2 ** 31)])
def test_read_wav_scales_any_pcm_width(tmp_path, subtype, scale):
    x = np.array([[0.5, -0.25, 0.0, -1.0]], dtype=np.float64).T
    soundfile.write(tmp_path / "a.wav", x, 16000, subtype=subtype)
    y, fs = io.read_wav(str(tmp_path / "a.wav"))
    assert fs == 16000 and y.dtype == np.float32 and y.shape == (1, 4)
    assert np.allclose(y[0], x[:, 0], atol=1 / scale)


def test_read_wav_channels(tmp_path):
    left, right = np.linspace(-0.5, 0.5, 100), np.linspace(0.5, -0.5, 100)
    soundfile.write(tmp_path / "lr.wav", np.stack([left, right], 1), 8000, subtype="FLOAT")
    soundfile.write(tmp_path / "dup.wav", np.stack([left, left], 1), 8000, subtype="FLOAT")
    assert io.read_wav(str(tmp_path / "lr.wav"))[0].shape == (2, 100)
    assert np.allclose(io.read_wav(str(tmp_path / "lr.wav"), channel=1)[0][0], right)
    assert io.read_wav(str(tmp_path / "dup.wav"), collapse_identical=True)[0].shape == (1, 100)
    assert io.read_wav(str(tmp_path / "lr.wav"), collapse_identical=True)[0].shape == (2, 100)
    with pytest.raises(ValueError, match="expected 16000"):
        io.read_wav(str(tmp_path / "lr.wav"), expect_fs=16000)


def test_to_float32():
    assert io.to_float32(np.array([-32768, 16384], np.int16)).tolist() == [-1.0, 0.5]
    assert io.to_float32(np.array([0, 128], np.uint8)).tolist() == [-1.0, 0.0]


def test_status_edges():
    status = np.array([0, 0, 3, 3, 0, 0, 1, 0] , float) + 0xFF00  # upper bits idle high
    assert io.status_edges(status, mask=0xFF).tolist() == [2, 6]
    assert io.status_edges(status, mask=0xFF, kind="fall").tolist() == [4, 7]
    assert io.status_edges(status, mask=0xFFFF, idle=None).tolist() == [2, 6]


def _raw(names=("Fz", "Cz", "EXG1")):
    return mne.io.RawArray(np.vstack([np.ones(10), np.arange(10.0), np.arange(10.0)]),
                           mne.create_info(list(names), 100.0, "eeg"), verbose="ERROR")


def test_mark_bads_keeps_channels():
    raw = _raw()
    io.mark_bads(raw, ["Fz"])
    assert raw.info["bads"] == ["Fz"] and len(raw.ch_names) == 3
    with pytest.raises(ValueError, match="not in the recording"):
        io.mark_bads(raw, ["T7"])
    io.mark_bads(raw, ["T7", "Cz"], strict=False)
    assert raw.info["bads"] == ["Fz", "Cz"]
    assert io.flat_channels(_raw()) == ["Fz"]


def test_bads_for_merges_levels():
    table = {(1, 2, "eeg"): ["A"], (1, 2): ["B"], 1: ["C", "A"]}
    assert io.bads_for(table, 1, 2, "eeg") == ["A", "B", "C"]
    assert io.bads_for(table, 3) == []


def test_rename_channels_types():
    raw = io.rename_channels(_raw(), {"EXG1": "M1", "nope": "x"})
    assert raw.ch_names[-1] == "M1" and raw.get_channel_types()[-1] == "misc"


def test_textgrid_fills_gaps_and_escapes():
    text = io.textgrid({"words": [(0.5, 1.0, 'say "hi"'), (1.2, 2.0, "x")]}, xmax=3.0)
    assert 'text = "say ""hi"""' in text and "intervals: size = 5" in text and 'File type = "ooTextFile"' in text
    with pytest.raises(ValueError, match="overlaps"):
        io.textgrid({"w": [(0, 1, "a"), (0.5, 2, "b")]}, on_overlap="raise")


def test_base_adaptor_checks(tmp_path):
    class A(BaseAdaptor):
        def __init__(self, download_dir, mode="a"):
            super().__init__(download_dir)
            self.mode = self.choice("mode", mode, {"a", "b"})

        def parse(self):
            yield from ()

    assert A(tmp_path).mode == "a"
    with pytest.raises(ValueError, match="mode='z'"):
        A(tmp_path, mode="z")
    with pytest.raises(FileNotFoundError):
        A(tmp_path).path("missing")


def test_sorted_glob_skips_hidden(tmp_path):
    for name in ("b.wav", "a.wav", "._a.wav"):
        (tmp_path / name).write_text("")
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "c.wav").write_text("")
    names = [p.rsplit("/", 1)[1] for p in BaseAdaptor.sorted_glob(tmp_path, "**/*.wav")]
    assert names == ["a.wav", "b.wav"]
    assert len(BaseAdaptor.sorted_glob(tmp_path, "**/*.wav", hidden=True)) == 4


def test_textgrid_clips_overlaps_with_a_warning_by_default(caplog):
    with caplog.at_level("WARNING", logger="cnsp_datasets"):
        text = io.textgrid({"w": [(0, 1, "a"), (0.5, 2, "b"), (1.2, 1.5, "inside")]})
    assert "xmin = 1.0" in text and "inside" not in text
    assert "overlaps the previous one" in caplog.text and "dropped" in caplog.text


def test_read_wav_expect_channels(tmp_path):
    soundfile.write(tmp_path / "s.wav", np.zeros((10, 2)), 8000)
    with pytest.raises(ValueError, match="2 channels, expected 1"):
        io.read_wav(str(tmp_path / "s.wav"), expect_channels=1)


def test_unique_index():
    paths = ["/a/x.wav", "/a/y.wav", "/b/z.txt"]
    assert io.unique_index(paths) == {"x.wav": "/a/x.wav", "y.wav": "/a/y.wav", "z.txt": "/b/z.txt"}
    assert io.unique_index(paths, key=io.path_stem) == {"x": "/a/x.wav", "y": "/a/y.wav", "z": "/b/z.txt"}
    with pytest.raises(ValueError, match=r"^x.wav found twice: /a/x.wav, /b/x.wav$"):
        io.unique_index(["/a/x.wav", "/b/x.wav"])
    with pytest.raises(ValueError, match=r"^x in /r twice: /a/x.wav and /b/x.txt$"):
        io.unique_index(["/a/x.wav", "/b/x.txt"], key=io.path_stem, message="{name} in {where} twice: {first} and "
                        "{second}", where="/r")


def test_trim_overlaps_sorted(caplog):
    ivs = [(1.0, 2.0, "b"), (0.0, 1.0005, "a"), (1.5, 1.9, "c"), (2.0, 3.0, "d"), (3.5, 2.8, "r")]
    with caplog.at_level("DEBUG", logger="cnsp_datasets.standardise.iohelpers"):
        out = io.trim_overlaps(ivs, "words", warn_s=0.02)
    assert out == [(0.0, 1.0005, "a"), (1.0005, 2.0, "b"), (2.0, 3.0, "d"), (3.5, 2.8, "r")]
    assert [r.levelname for r in caplog.records] == ["DEBUG", "WARNING"]  # 0.5 ms, then "c" inside "b"
    assert "words: 'c' overlaps the previous interval by 0.500 s" in caplog.records[1].getMessage()
    assert io.trim_overlaps(ivs, keep_reversed=False)[-1] == (2.0, 3.0, "d")


def test_trim_overlaps_in_order_from_start(caplog):
    ivs = [(-0.5, 0.0, "x"), (-0.2, 1.0, "a"), (0.8, 1.5, "b"), (1.2, 1.4, "c"), (2.0, 2.5, "d"), (0.1, 0.3, "e")]
    with caplog.at_level("DEBUG"):
        out = io.trim_overlaps(ivs, sort=False, start=0.0, keep_reversed=False)
    assert out == [(0.0, 1.0, "a"), (1.0, 1.5, "b"), (2.0, 2.5, "d")]
    assert not caplog.records  # warn_s=None: silent


def test_template_montage_positions_eeg_only(caplog):
    info = mne.create_info(["Fz", "Cz", "M1", "EP1", "VEOG", "Sound"], 1000, ["eeg", "eeg", "eeg", "eeg", "eog", "misc"])
    raw = mne.io.RawArray(np.zeros((6, 10)), info, verbose="ERROR")
    with caplog.at_level("INFO"):
        positions = io.template_montage(raw, "standard_1005")
    assert positions == "template (MNE standard_1005; none for EP1)" and "EP1" in caplog.text
    pos = {ch["ch_name"]: ch["loc"][:3] for ch in raw.info["chs"]}
    assert all(np.any(pos[c]) and np.isfinite(pos[c]).all() for c in ("Fz", "Cz", "M1"))
    assert not any(np.isfinite(pos[c]).all() and np.any(pos[c]) for c in ("EP1", "VEOG", "Sound"))
    assert sum(d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_CARDINAL for d in raw.info["dig"]) == 3
