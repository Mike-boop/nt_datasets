"""NMED adaptors (nmed_base + losorelli2017, kaneshiro2020, dauer2021, kaneshiro2024) on synthetic raw files."""
import json

import numpy as np
import pytest
from scipy.io import savemat

from cnsp_datasets.datasets.nmed_base import adaptor as base
from cnsp_datasets.datasets.nmed_base import clicks

DRIFT = -40e-6  # EEG samples per audio sample - 1


def _din(events):
    din = np.empty((4, len(events)), object)
    for j, (code, ms) in enumerate(events):
        name = f"D{code}" if code >= 100 else (f"DI{code}" if code >= 10 else f"DIN{code}")
        din[:, j] = [name, float(ms), 1.0, float(ms)]
    return din


def _trial(trigger_ms, length_s, code, end_code=11, lead_ms=70):
    """Trial trigger, clicks at 1 + 60 k s of audio (on the drifting EEG clock), then end_code."""
    onset = trigger_ms + lead_ms
    ks = np.arange(int((length_s - 1) // 60) + 1)
    ev = [(code, trigger_ms)] + [(128, int(round(onset + (1 + 60 * k) * 1000 * (1 + DRIFT)))) for k in ks]
    return ev + [(end_code, int(onset + length_s * 1000 + 1500))], onset


def _write(path, events, n_ms, fs, rng):
    n = int(n_ms * fs / 1000)
    x = rng.standard_normal((129, n)) * 10.0  # uV
    x[128] = 0
    x[5] *= 100  # a noisy channel -> bad
    savemat(path, {"X": x, "fs": float(fs), "DIN_1": _din(events)})


def test_clicks_fit_and_onset():
    ev, onset = _trial(10_000, 250.0, 21)
    (p,) = clicks.presentations(sorted(ev, key=lambda e: e[1]), {21})
    drift, _, sd = p.fit()
    assert len(p.clicks_ms) == 5 and abs(drift - DRIFT * 1e6) < 3 and sd < 1
    assert abs(p.onset_ms(DRIFT) - onset) < 1
    assert abs(clicks.pooled_drift([p]) - DRIFT * 1e6) < 3


def test_clicks_missing_click_raises():
    with pytest.raises(ValueError, match="no click"):
        clicks.presentations([(21, 1000), (11, 2000)], {21})


@pytest.fixture
def nmedh(tmp_path, monkeypatch):
    from cnsp_datasets.datasets.kaneshiro2020 import adaptor as mod
    monkeypatch.setattr(mod, "SONGS", {s: (t, 44100 * 130) for s, (t, _) in mod.SONGS.items()})
    monkeypatch.setattr(mod.Kaneshiro2020Adaptor, "STIMULI", mod._stimuli())
    rng = np.random.default_rng(0)
    assign = np.empty((16, 1), object)
    for i in range(16):
        assign[i, 0] = "S3" if i in (0, 5) else "S9"
    savemat(tmp_path / "stimAssignment.mat", {"stimAssignment": assign})
    (tmp_path / "x").mkdir()
    for rec in ("1", "2"):
        ev1, _ = _trial(5_000, 130, 21)
        ev2, _ = _trial(150_000, 130, 26)
        _write(tmp_path / "x" / f"S3_{rec}_raw.mat", [(126, 1000)] + ev1 + ev2, 300_000, 125, rng)
    base._read.cache_clear()
    return tmp_path, mod


def test_kaneshiro2020(nmedh):
    root, mod = nmedh
    recs = list(mod.ADAPTOR(root).parse())
    assert [(r.subject, r.trial, r.condition, r.factors["listen"], r.factors["song"]) for r in recs] == [
        ("S3", 1, "intact", "a", 1), ("S3", 2, "reversed", "a", 2), ("S3", 3, "intact", "b", 1),
        ("S3", 4, "reversed", "b", 2)]
    raw = recs[1].neural_data_fn()
    assert raw.info["sfreq"] == 125 and raw.n_times == 130 * 125 and raw.ch_names[-1] == "VREF"
    assert raw.info["bads"] == ["E6"] and not raw.get_data(picks="VREF").any()
    assert np.isclose(np.median(raw.get_data()[:128].std(1)), 10e-6, rtol=0.1)  # uV -> V
    prov = json.loads(raw.info["description"])
    assert prov["alignment_method"] == "hw_trigger" and abs(prov["drift_corrected_ppm"] - DRIFT * 1e6) < 3
    assert abs(prov["onset_ms"] - 150_070) < 1 and prov["n_clicks"] == 3
    none = list(mod.ADAPTOR(root, drift="none").parse())[1].neural_data_fn()
    assert json.loads(none.info["description"])["drift_corrected_ppm"] == 0


def test_kaneshiro2020_unassigned(nmedh):
    root, mod = nmedh
    ev, _ = _trial(5_000, 130, 22)
    _write(root / "x" / "S3_2_raw.mat", ev, 140_000, 125, np.random.default_rng(1))
    with pytest.raises(ValueError, match="not all assigned"):
        list(mod.ADAPTOR(root).parse())


def test_audio_hook_not_implemented(nmedh):
    root, mod = nmedh
    with pytest.raises(ValueError, match="not implemented"):
        mod.ADAPTOR(root, audio_dir="/x")
