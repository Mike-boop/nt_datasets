"""
fuglsang2018: FieldTrip's 1-based event.sample -> 0-based onsets, condition codes, wav index and the expinfo
MATLAB table read from the S<n>.mat file (synthetic; the table is written as MATLAB does, pre-R2018 layout).
"""
import struct

import numpy as np
import pytest
import soundfile
from scipy.io import savemat

from cnsp_datasets.datasets.fuglsang2018 import adaptor as fg
from cnsp_datasets.datasets.fuglsang2018.expinfo import read_table

FS = 512


def test_match_onsets_is_zero_based():
    codes = [254, 191, 192, 133, 191]  # stray 192 skipped
    samples = [1, 600, 700, 1001, 1500]  # FieldTrip: 1-based
    assert fg._match_onsets(codes, samples, [254, 133], "S") == [0, 1000]
    with pytest.raises(ValueError, match="could not match"):
        fg._match_onsets(codes, samples, [254, 135], "S")
    with pytest.raises(ValueError, match="1-based"):
        fg._match_onsets([254], [0], [254], "S")


EXPINFO = {  # a dss trial (attended male, right) and competing trials with reverb codes 2, 1, 3
    "attend_mf": [1, 2, 1, 2], "attend_lr": [2, 1, 1, 2], "acoustic_condition": [1, 2, 1, 3],
    "n_speakers": [1, 2, 2, 2], "wavfile_male": ["dss.wav", "m1.wav", "m2.wav", "m3.wav"],
    "wavfile_female": ["", "f1.wav", "f2.wav", "f3.wav"], "trigger": [254, 133, 135, 140]}


def _el(mtype, payload):
    return struct.pack("<II", mtype, len(payload)) + payload + bytes(-len(payload) % 8)


def _matrix(mclass, dims, data=b"", name=b""):
    head = _el(6, struct.pack("<II", mclass, 0))
    return _el(14, head + (b"" if dims is None else _el(5, struct.pack(f"<{len(dims)}i", *dims)) + _el(1, name)) + data)


def _double(x):
    return _matrix(6, (len(x), 1), _el(9, np.asarray(x, "<f8").tobytes()))


def _char(text):
    return _matrix(4, (1, len(text)) if text else (0, 0), _el(4, text.encode("utf-16-le")))


def _cell(items, dims):
    return _matrix(1, dims, b"".join(items))


def _opaque(name, cls, inner):
    return _matrix(17, None, _el(1, name) + _el(1, b"MCOS") + _el(1, cls) + inner)


def _table_bytes(table, name=b"expinfo"):
    """The opaque reference and the MCOS subsystem variable for one table, as MATLAB saves them (uncompressed)."""
    props = ["data", "ndims", "nrows", "rownames", "nvars", "varnames", "props"]
    names = b"".join(n.encode() + b"\0" for n in props + ["table"])
    names += bytes(-(40 + len(names)) % 8)
    classes = np.array([0, 0, 0, 0, 0, 8, 0, 0], "<u4").tobytes()
    objects = np.array([0] * 6 + [1, 0, 0, 0, 1, 1], "<u4").tobytes()
    seg2 = np.array([0, 0, len(props)] + [v for i in range(len(props)) for v in (i + 1, 1, i)] + [0], "<u4").tobytes()
    regions = [classes, b"", objects, seg2, bytes(16)]
    offsets = np.cumsum([40 + len(names)] + [len(r) for r in regions]).tolist() + [0, 0]
    meta = np.array([2, len(props) + 1] + offsets, "<u4").tobytes() + names + b"".join(regions)
    cols = [_double(v) if isinstance(v[0], int) else _cell([_char(t) for t in v], (len(v), 1)) for v in table.values()]
    cells = [_matrix(9, (len(meta), 1), _el(2, meta)), _double([]), _cell(cols, (1, len(table))), _double([2]),
             _double([len(table["trigger"])]), _cell([], (0, 0)), _double([len(table)]),
             _cell([_char(k) for k in table], (1, len(table))), _double([])]
    wrapper = _opaque(b"", b"FileWrapper__", _cell(cells, (len(cells), 1)))
    blob = b"\x00\x01IM" + bytes(4) + _matrix(2, (1, 1), _el(5, struct.pack("<i", 32)) +
                                                _el(1, b"MCOS".ljust(32, b"\0")) + wrapper)
    ref = _matrix(13, (6, 1), _el(6, struct.pack("<6I", 0xDD000000, 2, 1, 1, 1, 1)))
    return _opaque(name, b"table", ref) + _matrix(9, (1, len(blob)), _el(2, blob))


def test_read_table(tmp_path):
    savemat(tmp_path / "S1.mat", {"data": {"eeg": np.zeros((5, 2))}})
    with open(tmp_path / "S1.mat", "ab") as f:
        f.write(_table_bytes(EXPINFO))
    table = read_table(str(tmp_path / "S1.mat"))
    assert table == EXPINFO and [type(v[0]) for v in table.values()] == [int] * 4 + [str] * 2 + [int]
    with pytest.raises(KeyError, match="no MATLAB table named other"):
        read_table(str(tmp_path / "S1.mat"), "other")


def _download(tmp_path):
    """S1 with the toy expinfo table, 20 ms wavs; EEG channel Fp1 = the 0-based sample index."""
    exp = EXPINFO
    wavs = {w for w in exp["wavfile_male"] + exp["wavfile_female"] if w}
    (tmp_path / "AUDIO").mkdir()
    for w in sorted(wavs):
        soundfile.write(tmp_path / "AUDIO" / w, np.full(882, 16384, np.int16), 44100, subtype="PCM_16")
    triggers = list(exp["trigger"])
    onsets0 = [100 + 50 * i for i in range(len(triggers))]
    n = onsets0[-1] + 100
    eeg = np.zeros((n, 3))
    eeg[:, 0] = np.arange(n)
    values = [v for t in triggers for v in (t, 191)]
    samples = [s for o in onsets0 for s in (o + 1, o + 11)]  # stored 1-based
    savemat(tmp_path / "S1.mat", {"data": {
        "fsample": {"eeg": float(FS)}, "dim": {"chan": {"eeg": np.array(["Fp1", "EXG3", "Status"], dtype=object)}},
        "eeg": eeg, "event": {"eeg": {"value": np.array(values, float), "sample": np.array(samples, float)}}}})
    with open(tmp_path / "S1.mat", "ab") as f:
        f.write(_table_bytes(exp))
    return exp, onsets0


def test_parse_zero_based_onsets(tmp_path):
    exp, onsets0 = _download(tmp_path)
    trials = list(fg.ADAPTOR(str(tmp_path)).parse())
    assert len(trials) == len(onsets0)
    for trial, onset in zip(trials[:3], onsets0):
        raw = trial.neural_data
        assert raw.ch_names == ["Fp1", "EXG3"] and raw.get_channel_types() == ["eeg", "eog"]
        assert raw.n_times == round(0.02 * FS)
        assert raw.get_data()[0, 0] == pytest.approx(1e-6 * onset)  # first sample = the 0-based onset
    assert trials[0].condition == "natural-R" and len(trials[0].stimulus) == 1
    assert trials[1].condition == "competing-fL-lowRev"
    audio = trials[1].stimulus[0].stim_data
    assert audio["data"].dtype == np.float32 and audio["data"].shape == (1, 882) and audio["data"][0, 0] == 0.5


def test_unknown_acoustic_condition(tmp_path, monkeypatch):
    _download(tmp_path)
    monkeypatch.setattr(fg, "REVERB_MAP", {1: "noRev", 3: "highRev"})
    with pytest.raises(ValueError, match="acoustic_condition 2"):
        list(fg.ADAPTOR(str(tmp_path)).parse())


def test_duplicate_wav(tmp_path):
    _download(tmp_path)
    (tmp_path / "dss.wav").write_bytes((tmp_path / "AUDIO" / "dss.wav").read_bytes())
    with pytest.raises(ValueError, match="dss.wav"):
        fg.ADAPTOR(str(tmp_path))
