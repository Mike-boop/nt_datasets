import mne
import numpy as np
import pytest

from cnsp_datasets.standardise.clock import crop_on_audio_clock


@pytest.mark.parametrize("drift", [0.0, 8e-6, -46e-6])
def test_crop_on_audio_clock_applies_small_drift(drift):
    """Output sample k must be the recording at onset + k (1 + drift), also for drifts of a few ppm."""
    t = np.arange(200_000) / 1000
    raw = mne.io.RawArray(np.sin(2 * np.pi * 3 * t)[None, :], mne.create_info(1, 1000.0, "mag"), verbose="ERROR")
    y = crop_on_audio_clock(raw, 6, 190_000, drift).get_data()[0]
    k = np.arange(190_000)
    assert len(y) == 190_000
    assert np.abs(y - np.sin(2 * np.pi * 3 * (6 + k * (1 + drift)) / 1000)).max() < 1e-9


def test_crop_on_audio_clock_decimates():
    raw = mne.io.RawArray(np.random.default_rng(0).standard_normal((2, 12_000)), mne.create_info(2, 1200.0, "mag"),
                          verbose="ERROR")
    out = crop_on_audio_clock(raw, 100.5, 5000, 5.7e-6, sfreq_out=1000)
    assert out.info["sfreq"] == 1000 and out.n_times == 5000


def test_truncated_trial_is_logged_or_raises(caplog):
    raw = mne.io.RawArray(np.zeros((1, 1000)), mne.create_info(1, 1000.0, "eeg"), verbose="ERROR")
    with caplog.at_level("WARNING", logger="cnsp_datasets"):
        out = crop_on_audio_clock(raw, 900, 200)
    assert out.n_times == 100 and "ends 100 of 200" in caplog.text
    with pytest.raises(ValueError, match="ends 100 of 200"):
        crop_on_audio_clock(raw, 900, 200, strict=True)


def test_large_positions_are_interpolated_not_snapped():
    """maddox_base used np.allclose, which rounded fractional positions near 1e6 to the nearest sample."""
    from cnsp_datasets.standardise.clock import resample_on_audio_clock
    n = 1_200_000
    x = np.sin(2 * np.pi * 0.37 * np.arange(n) / 1000)[None, :]
    onset = 1_000_000.3
    y = resample_on_audio_clock(lambda a, b: x[:, a:b], n, 1000.0, onset, 1000)[0]
    expected = np.sin(2 * np.pi * 0.37 * (onset + np.arange(1000)) / 1000)
    assert np.abs(y - expected).max() < 1e-9


def test_to_audio_clock_matches_positions():
    from cnsp_datasets.standardise.clock import to_audio_clock
    x = np.sin(2 * np.pi * 2 * np.arange(10_000) / 1000)[None, :]
    drift = 50e-6
    y = to_audio_clock(x, drift)[0]
    k = np.arange(len(y))
    assert np.abs(y - np.sin(2 * np.pi * 2 * k * (1 + drift) / 1000)).max() < 1e-9


def _read(x):
    return lambda a, b: x[:, a:b]


def test_spline_is_the_default_interpolation():
    from cnsp_datasets.standardise.clock import resample_on_audio_clock, to_audio_clock
    x = np.random.default_rng(1).standard_normal((3, 20_000))
    for args in [(x.shape[1], 1024.0, 100.3, 15_000, -4e-5), (x.shape[1], 1200.0, 50.5, 10_000, 7e-6, 1000.0)]:
        assert np.array_equal(resample_on_audio_clock(_read(x), *args),
                              resample_on_audio_clock(_read(x), *args, interpolation="spline"))
    assert np.array_equal(to_audio_clock(x, 3e-5), to_audio_clock(x, 3e-5, interpolation="spline"))


@pytest.mark.parametrize("onset, drift, sfreq_out", [(100.3, -4e-5, None), (6, 8e-6, None), (50.5, 7e-6, 1000.0)])
def test_linear_interpolation_shape_and_accuracy(onset, drift, sfreq_out):
    """Linear: same shape as spline, exact on a line, less accurate than the spline on a smooth signal."""
    from cnsp_datasets.standardise.clock import positions_on_audio_clock, resample_on_audio_clock
    sfreq, n, n_out = 1200.0, 40_000, 20_000
    t = np.arange(n)
    smooth = np.sin(2 * np.pi * 40 * t / sfreq)
    x = np.vstack([smooth, 1e-3 * t])
    spline = resample_on_audio_clock(_read(x), n, sfreq, onset, n_out, drift, sfreq_out)
    linear = resample_on_audio_clock(_read(x), n, sfreq, onset, n_out, drift, sfreq_out, interpolation="linear")
    assert linear.shape == spline.shape == (2, n_out)
    pos = positions_on_audio_clock(onset, n_out, sfreq, sfreq_out or sfreq, drift)
    if sfreq_out is None:  # no anti-alias filter: compare with the true signal
        assert np.abs(linear[1] - 1e-3 * pos).max() < 1e-9
        truth = np.sin(2 * np.pi * 40 * pos / sfreq)
        err_lin, err_spl = np.abs(linear[0] - truth).max(), np.abs(spline[0] - truth).max()
        assert err_spl < err_lin < 0.02
    else:
        assert np.abs(linear - spline).max() < 0.02


def test_linear_reaches_the_last_sample_without_extrapolating():
    from cnsp_datasets.standardise.clock import resample_on_audio_clock
    x = np.arange(10.0)[None, :]
    y = resample_on_audio_clock(_read(x), 10, 1.0, 0.5, 20, interpolation="linear")[0]
    assert np.allclose(y, 0.5 + np.arange(9))  # positions 0.5 .. 8.5; 9.5 onwards lie outside and are dropped
    z = resample_on_audio_clock(_read(x), 10, 1.0, 0.0, 10, -1e-12, interpolation="linear")[0]
    assert np.allclose(z, np.arange(10.0))


def test_unknown_interpolation_raises():
    from cnsp_datasets.standardise.clock import resample_on_audio_clock, to_audio_clock
    x = np.zeros((1, 100))
    with pytest.raises(ValueError, match="interpolation"):
        resample_on_audio_clock(_read(x), 100, 1.0, 0.0, 50, interpolation="cubic")
    with pytest.raises(ValueError, match="interpolation"):
        to_audio_clock(x, 1e-5, interpolation="nearest")
    raw = mne.io.RawArray(x, mne.create_info(1, 100.0, "eeg"), verbose="ERROR")
    with pytest.raises(ValueError, match="interpolation"):
        crop_on_audio_clock(raw, 0, 50, interpolation="Linear")


def test_crop_and_to_audio_clock_pass_interpolation_through():
    from cnsp_datasets.standardise.clock import resample_on_audio_clock, to_audio_clock
    x = np.random.default_rng(2).standard_normal((2, 5000))
    raw = mne.io.RawArray(x, mne.create_info(2, 1000.0, "eeg"), verbose="ERROR")
    direct = resample_on_audio_clock(_read(x), 5000, 1000.0, 10.25, 4000, 2e-5, interpolation="linear")
    assert np.allclose(crop_on_audio_clock(raw, 10.25, 4000, 2e-5, interpolation="linear").get_data(), direct)
    lin = to_audio_clock(x, 2e-5, interpolation="linear")
    assert lin.shape == to_audio_clock(x, 2e-5).shape and not np.allclose(lin, to_audio_clock(x, 2e-5))
