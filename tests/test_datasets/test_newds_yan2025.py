"""yan2025 adaptor (the yan2024 adaptor with yan2025's file layout) on a synthetic release."""
import mne
import numpy as np
from scipy.io import savemat

from cnsp_datasets.datasets.yan2024 import adaptor as base
from cnsp_datasets.datasets.yan2025 import adaptor as mod
from tests.test_datasets.test_newds_yan2024 import T, _write_bdf, _write_poly5


def test_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "TRIAL_S", T)
    monkeypatch.setattr(base, "PAIR_S", (T - 0.1, T + 0.1))
    events = [(1.0, 33), (1.0 + T + 0.01, 33), (4.0, 2), (4.0 + T + 0.02, 2)]  # non-block order
    annotations = mne.Annotations([t for t, _ in events], [0] * 4, [str(c) for _, c in events])
    monkeypatch.setattr(base.mne, "read_annotations", lambda path, *a, **k: annotations)
    scalp = tmp_path / "scalpeeg" / "sub003"
    scalp.mkdir(parents=True)
    _write_bdf(scalp / "data.bdf", np.zeros((64, 8000)), 1000)
    (scalp / "evt.bdf").write_bytes(b"")
    ear = tmp_path / "eareeg" / "sub003"
    ear.mkdir(parents=True)
    x = np.zeros((33, 4000), np.float32)
    x[32] = 255
    for t, c in events:
        x[32, round((t + 0.5) * 500)] = 255 - c
    _write_poly5(ear / "sub003.DATA.Poly5", x, [f"UNI {k:02d}" for k in range(1, 33)] + ["TRIGGERS"], 500)
    env = tmp_path / "code_env"
    env.mkdir()
    savemat(env / "space_envall.mat", {"space_env": np.zeros((80, round(T * 64)))})
    savemat(env / "space_num.mat", {"space_num": np.tile([[41, 20, 61, 40]], (40, 1)).astype(np.uint8)})
    base._read_envelopes.cache_clear()
    recs = list(mod.ADAPTOR(tmp_path).parse())
    base._read_envelopes.cache_clear()
    assert [(r.subject, r.trial, r.ns_type, r.condition) for r in recs] == [
        (3, 33, "eeg", "attend-90"), (3, 33, "around-ear-eeg", "attend-90"),
        (3, 2, "eeg", "attend+30"), (3, 2, "around-ear-eeg", "attend+30")]
    raw = recs[1].neural_data_fn()
    assert raw.n_times == round(T * 500) and '"participant": "sub003"' in raw.info["description"]
