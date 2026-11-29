import numpy as np
import pytest

from cnsp_datasets.preprocess import GammatoneEnvelope
from cnsp_datasets.preprocess.stimulus.envelope import gammatone_sos

SR = 16000


def _bank(**kw):
    return GammatoneEnvelope(target_fs=SR, n_channels=16, f_min=50.0, f_max=7000.0, **kw)


@pytest.mark.parametrize("method", ["iir", "fft"])
def test_causal_impulse(method):
    """An impulse at t0 gives zero output before t0 (exactly for the IIR, FFT round-off for the FIR)."""
    x = np.zeros(SR)
    t0 = 4000
    x[t0] = 1.0
    y = _bank(method=method).subbands(x.astype(np.float32), SR)
    assert y.shape == (16, SR)
    tol = 0.0 if method == "iir" else 1e-6
    assert np.abs(y[:, :t0]).max() <= tol
    assert np.all(np.abs(y[:, t0:t0 + SR // 10]).max(axis=1) > 0.5)


@pytest.mark.parametrize("order", [1, 2, 4, 5])
def test_iir_equals_fir_reference(order):
    """The IIR filters reproduce the (truncated) FIR impulse responses, the gain at CF included."""
    for normalize in ("peak", "l2"):
        bank = GammatoneEnvelope(44100, n_channels=32, f_min=50.0, f_max=8000.0, order=order, normalize=normalize)
        *_, h = bank.filters(44100)
        imp = np.zeros(h.shape[1])
        imp[0] = 1.0
        y = bank.subbands(imp, 44100)
        err = np.abs(y - h).max(axis=1) / np.abs(h).max(axis=1)
        assert err.max() < 1e-4, (normalize, err.max())


def test_iir_matches_fft_on_noise():
    x = np.random.default_rng(0).standard_normal(3 * SR).astype(np.float32)
    a = _bank(method="iir").subbands(x, SR)
    b = _bank(method="fft").subbands(x, SR)
    corr = [np.corrcoef(a[i], b[i])[0, 1] for i in range(len(a))]
    assert min(corr) > 0.99999
    # gain at the centre frequency: a tone at CF has the same steady-state amplitude
    fc = _bank().filters(SR)[0][8]
    tone = np.sin(2 * np.pi * fc * np.arange(SR) / SR).astype(np.float32)
    ga = np.abs(_bank(method="iir").subbands(tone, SR)[8, SR // 2:]).max()
    gb = np.abs(_bank(method="fft").subbands(tone, SR)[8, SR // 2:]).max()
    assert abs(ga / gb - 1) < 1e-3


def test_threads_identical():
    x = np.random.default_rng(1).standard_normal(SR).astype(np.float32)
    np.testing.assert_array_equal(_bank().subbands(x, SR), _bank(workers=3).subbands(x, SR))


def test_same_mode_is_early_and_causal_is_not():
    """Envelope of a tone burst: causal rises after the burst onset; the legacy 'same' rises ~50 ms before it."""
    fs = 16000
    onset = fs
    x = np.zeros(2 * fs, dtype=np.float32)
    t = np.arange(fs // 2) / fs
    x[onset:onset + fs // 2] = np.sin(2 * np.pi * 1000 * t)
    kw = dict(target_fs=1000, n_channels=8, f_min=500.0, f_max=2000.0)
    out = {}
    for mode in ("causal", "same"):
        res = GammatoneEnvelope(mode=mode, **kw).run({"fs": fs, "data": x[None]})
        assert res["fs"] == 1000 and res["data"].shape == (8, 2000)
        env = res["data"].max(axis=0)
        out[mode] = np.argmax(env > 0.1 * env.max())  # first sample above 10 % of the peak (ms)
    assert 1000 <= out["causal"] <= 1010
    assert out["same"] < 970


def test_gammatone_sos_delay():
    sos, delay = gammatone_sos(1000.0, 130.0, SR, order=4)
    assert delay == 1 and sos.shape == (4, 6)
    _, delay1 = gammatone_sos(1000.0, 130.0, SR, order=1)
    assert delay1 == 0


def test_bad_options():
    with pytest.raises(ValueError):
        GammatoneEnvelope(128, mode="centre")
    with pytest.raises(ValueError):
        GammatoneEnvelope(128, method="gpu")
