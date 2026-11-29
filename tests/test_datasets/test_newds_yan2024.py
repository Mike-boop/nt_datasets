"""yan2024 adaptor on a synthetic release (fake Neuracle BDF, fake TMSi Poly5, fake envelope tables)."""
import struct

import mne
import numpy as np
import pytest
from scipy.io import savemat

from cnsp_datasets.datasets.yan2024 import adaptor as mod

SCALP = [*mne.channels.make_standard_montage("standard_1005").ch_names[:59], "ECG", "HEOR", "HEOL", "VEOU", "VEOL"]
T = 2.0  # trial length in the fake release (s)


def _write_bdf(path, data_uv, fs):
    """Minimal BDF (24 bit), one-second records, physical range +-375000 uV labelled '?V' as Neuracle writes it."""
    n_ch, n = data_uv.shape
    n_rec = n // fs

    def field(v, w):
        return str(v).ljust(w)[:w].encode("latin-1")
    h = b"\xffBIOSEMI" + field("", 80) * 2 + field("01.01.24", 8) + field("00.00.00", 8)
    h += field(256 * (n_ch + 1), 8) + field("24BIT", 44) + field(n_rec, 8) + field(1, 8) + field(n_ch, 4)
    h += b"".join(field(c, 16) for c in SCALP) + field("", 80) * n_ch + field("?V", 8) * n_ch
    h += field(-375000, 8) * n_ch + field(375000, 8) * n_ch + field(-8388608, 8) * n_ch + field(8388607, 8) * n_ch
    h += field("", 80) * n_ch + field(fs, 8) * n_ch + field("", 32) * n_ch
    digital = np.round(data_uv / 375000 * 8388607).astype(np.int32)
    with open(path, "wb") as f:
        f.write(h)
        for r in range(n_rec):
            block = digital[:, r * fs:(r + 1) * fs].astype("<i4").view(np.uint8).reshape(n_ch, fs, 4)[:, :, :3]
            f.write(block.tobytes())


def _write_poly5(path, data, names, fs):
    """Minimal Poly5 v2.03 (float32 samples, two 136-byte descriptions per channel)."""
    n_ch, n = data.shape
    per = 10
    n_blocks = -(-n // per)
    h = b"POLY SAMPLE FILEversion 2.03\r\n\x1a" + struct.pack("<H", 203) + b"\0" + b"\0" * 80
    h += struct.pack("<HH", fs, fs) + b"\0" + struct.pack("<HI", 2 * n_ch, n) + b"\0" * 4 + b"\0" * 14
    h += struct.pack("<IHHH", n_blocks, per, 4 * n_ch * per, 0) + b"\0" * 64
    assert len(h) == 217
    desc = b""
    for name in names:
        for lohi in ("(Lo) ", "(Hi) "):
            label = (lohi + name).encode()
            unit = "µVolt".encode()
            d = bytes([len(label)]) + label.ljust(40, b"\0") + b"\0" * 4 + bytes([len(unit)]) + unit.ljust(10, b"\0")
            desc += d.ljust(136, b"\0")
    x = np.zeros((n_ch, n_blocks * per), np.float32)
    x[:, :n] = data
    with open(path, "wb") as f:
        f.write(h + desc)
        for b in range(n_blocks):
            f.write(b"\0" * 86 + x[:, b * per:(b + 1) * per].T.astype("<f4").tobytes())


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "TRIAL_S", T)
    monkeypatch.setattr(mod, "PAIR_S", (T - 0.1, T + 0.1))
    monkeypatch.setattr(mod.ADAPTOR, "BADS", {1: {"eeg": ["Cz"], "around-ear-eeg": ["UNI 02"]}})
    rng = np.random.default_rng(0)
    # scalp: trials 3 and 25, an aborted start of trial 12; ear clock 2 s later and 20 ppm fast
    events = [(1.0, 3), (1.0 + T + 0.01, 3), (5.0, 12), (7.0, 25), (7.0 + T + 0.012, 25)]
    annotations = mne.Annotations([t for t, _ in events], [0] * len(events), [str(c) for _, c in events])
    monkeypatch.setattr(mod.mne, "read_annotations", lambda path, *a, **k: annotations)
    sub = tmp_path / "EEG_raw" / "sub1"
    sub.mkdir(parents=True)
    scalp = rng.standard_normal((64, 12000)) * 10
    scalp[:, 1000] = 300  # marker at the first trial onset
    _write_bdf(sub / "data.bdf", scalp, 1000)
    (sub / "evt.bdf").write_bytes(b"")
    ear_dir = tmp_path / "ear" / "sub1"
    ear_dir.mkdir(parents=True)
    names = [f"UNI {k:02d}" for k in range(1, 33)] + ["TRIGGERS"]
    ear = np.zeros((33, 7000), np.float32)
    ear[:20] = rng.standard_normal((20, 7000)) * 5
    ear[32] = 255
    for t, c in events:
        s = round((t + 2.0) * (1 + 20e-6) * 500)
        ear[32, s:s + 2] = 255 - c
    ear[0, round(3.0 * (1 + 20e-6) * 500)] = 999  # marker at the first trial onset
    ear[32, -3:] = 0  # end of recording
    _write_poly5(ear_dir / "sub1.Poly5", ear, names, 500)
    env = tmp_path / "code" / "code_env"
    env.mkdir(parents=True)
    savemat(env / "space_envall.mat", {"space_env": np.tile(np.arange(80.0)[:, None], (1, round(T * 64)))})
    savemat(env / "space_num.mat", {"space_num": np.tile([[41, 20, 61, 40]], (40, 1)).astype(np.uint8)})
    mod._read_envelopes.cache_clear()
    yield tmp_path
    mod._read_envelopes.cache_clear()


def test_presentations():
    done, aborted = mod.presentations(np.array([1.0, 61.01, 70.0, 80.0, 140.0, 200.0, 260.02]),
                                      [3, 3, 7, 12, 12, 12, 12])
    assert [(c, s, r) for c, s, _, r in done] == [(3, 1.0, 0), (12, 80.0, 1), (12, 200.0, 0)]
    assert aborted == [(7, 70.0)]


def test_trigger_events_and_azimuths():
    trig = np.full(100, 255.0)
    trig[[10, 11, 50]] = [255 - 7, 255 - 7, 255 - 31]
    trig[-2:] = 0
    s, c = mod.trigger_events(trig)
    assert s.tolist() == [10, 50] and c.tolist() == [7, 31]
    assert mod._ignored_azimuths(1) == [-30, 90, -90] and mod._ignored_azimuths(35) == [30, -30, 90]


def test_parse(release):
    recs = list(mod.ADAPTOR(release).parse())
    assert [(r.trial, r.ns_type) for r in recs] == [(3, "eeg"), (3, "around-ear-eeg"), (25, "eeg"),
                                                     (25, "around-ear-eeg")]
    r = recs[0]
    assert r.condition == "attend+30" and r.factors["attend_side"] == "right"
    assert recs[2].factors["attend_azimuth_deg"] == 90.0
    assert [s.name for s in r.stimulus] == ["talker3_seg01", "talker1_seg20", "talker4_seg01", "talker2_seg20"]
    assert [s.role for s in r.stimulus] == ["attended", "ignored", "ignored", "ignored"]
    env = r.stimulus[1].data_fn()
    assert env["fs"] == 64 and env["data"].shape == (1, round(T * 64)) and env["data"][0, 0] == 19
    raw = r.neural_data_fn()
    assert raw.info["sfreq"] == 1000 and raw.n_times == round(T * 1000)
    assert raw.ch_names[-4:] == ["HEOG_right", "HEOG_left", "VEOG_upper", "VEOG_lower"]
    assert raw.get_channel_types()[-5:] == ["misc", "eog", "eog", "eog", "eog"] and raw.info["bads"] == ["Cz"]
    assert np.isclose(raw.get_data()[0, 0], 300e-6, rtol=1e-3)  # uV -> V, onset sample
    ear = recs[1].neural_data_fn()
    assert ear.info["sfreq"] == 500 and ear.ch_names == mod.EAR and ear.info["bads"] == ["UNI 02"]
    assert np.isclose(ear.get_data()[0, 0], 999e-6)  # its own trigger
