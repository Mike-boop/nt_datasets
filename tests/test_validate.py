import mne
import numpy as np
from scipy.signal import resample_poly

from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord
from cnsp_datasets.validate import group_by_subject, validate
from cnsp_datasets.validate.load import stimulus_feature
from cnsp_datasets.validate.models import peak_shift

FS_AUDIO, FS, DUR = 8000, 1000, 40


def _records(offset=0.0, jitter=0.0, drift_ppm=0.0, gain=1.0, dc=0.0, silence=0.0, n_subjects=3, n_trials=4,
             seed=0):
    """
    Synthetic EEG with an envelope response at 100 ms and a rectified-waveform response at 7 ms.

    offset: constant delay (s); jitter: SD of an extra per-trial delay (s); drift_ppm: EEG clock running fast;
    gain: response amplitude; dc: per-channel DC offset (V); silence: silent lead-in and tail of the audio (s).
    """
    rng = np.random.default_rng(seed)
    stories = []
    for _ in range(n_trials):
        env = np.repeat(rng.random(DUR * 4) ** 2, FS_AUDIO // 4)
        audio = env * rng.standard_normal(DUR * FS_AUDIO)
        quiet = int(silence * FS_AUDIO)
        if quiet:
            audio[:quiet] = audio[-quiet:] = 0
        stories.append(audio)
    info = mne.create_info([f"E{i}" for i in range(8)], FS, "eeg")
    records = []
    for sub in range(n_subjects):
        for trial, audio in enumerate(stories):
            hwr = resample_poly(np.maximum(audio, 0), 1, FS_AUDIO // FS)
            env = resample_poly(np.abs(audio), 1, FS_AUDIO // FS)
            sig = 2 * np.roll(env - env.mean(), 100) / env.std() + 0.5 * np.roll(hwr - hwr.mean(), 7) / hwr.std()
            sig *= gain
            sig = np.roll(sig, int((offset + jitter * rng.standard_normal()) * FS))
            t = np.arange(len(sig))
            sig = np.interp(t / (1 + drift_ppm * 1e-6), t, sig)  # sample k of the EEG is stimulus time k / (1 + d)
            eeg = 1e-6 * (sig + 3 * rng.standard_normal((8, len(sig)))) + dc * rng.standard_normal((8, 1))
            stim = StimulusRecord("audio", f"story{trial}", lambda a=audio: {"fs": FS_AUDIO, "data": a[None]})
            records.append(TrialRecord(sub, 1, trial, "c", "eeg", stim,
                                       lambda d=eeg: mne.io.RawArray(d, info, verbose="ERROR")))
    return records


def test_aligned_passes_all_tiers():
    result = validate(group_by_subject(_records()), picks="eeg", n_jobs=3)
    s = result["summary"]
    assert s["low"]["pass"] and s["mlr"]["pass"] and s["brainstem"]["pass"], s
    assert abs(s["low"]["trf_peak_s"] - 0.1) < 0.03, s["low"]["trf_peak_s"]
    assert s["low"]["jitter_sd_ms"] < 10, s["low"]["jitter_sd_ms"]
    assert not any(t["flags"] for sub in result["subjects"] for t in sub["trials"])


def test_constant_offset_shifts_trf_peak():
    s = validate(group_by_subject(_records(offset=0.3)), picks="eeg", n_jobs=3, tiers=["low"])["summary"]
    assert abs(s["low"]["trf_peak_s"] - 0.4) < 0.03, s["low"]["trf_peak_s"]


def test_low_tier_at_native_rate_below_64_hz():
    """EEG kept at 50 Hz (not upsampled to 64): lags in seconds still match the 50 Hz samples."""
    records = _records(offset=0.2, n_subjects=2)
    for r in records:
        r.neural_data_fn = lambda f=r.neural_data_fn: f().resample(50, verbose="ERROR")
    s = validate(group_by_subject(records), picks="eeg", n_jobs=2, tiers=["low"])["summary"]
    assert abs(s["low"]["trf_peak_s"] - 0.3) < 0.03, s["low"]["trf_peak_s"]


def test_jitter_and_drift_are_estimated():
    s = validate(group_by_subject(_records(jitter=0.04, n_trials=8)), picks="eeg", n_jobs=3, tiers=["low"])["summary"]
    assert 25 < s["low"]["jitter_sd_ms"] < 60, s["low"]["jitter_sd_ms"]
    s = validate(group_by_subject(_records(drift_ppm=2000)), picks="eeg", n_jobs=3, tiers=["low"])["summary"]
    assert abs(s["low"]["drift_ppm_median"] - 2000) < 500, s["low"]["drift_ppm_median"]


def test_no_response_does_not_pass():
    """Null calibration: offsets that ring when filtered, silent stimulus edges, and no response at all."""
    records = _records(gain=0.0, dc=1e-3, silence=2.0, n_subjects=4)
    s = validate(group_by_subject(records), picks="eeg", n_jobs=4)["summary"]
    assert s["validation_tier"] == "none", s


def test_load_neural_excludes_bads():
    """Bad channels are left out of the picks and of the average reference."""
    import mne
    from types import SimpleNamespace
    from cnsp_datasets.validate.load import load_neural
    data = np.vstack([np.ones(100), 3 * np.ones(100), np.zeros(100)])  # C is a dead (all-zero) channel
    raw = mne.io.RawArray(data, mne.create_info(["A", "B", "C"], 100.0, "eeg"), verbose=False)
    raw.info["bads"] = ["C"]
    out = load_neural(SimpleNamespace(neural_data_fn=lambda: raw.copy()), "eeg", "average")
    assert out.ch_names == ["A", "B"]
    np.testing.assert_allclose(out.get_data()[:, 0], [-1.0, 1.0])  # reference = mean of A and B only


def test_hf_feature_from_envelope_needs_a_high_rate():
    env = np.random.default_rng(0).random(DUR * FS)
    fast = StimulusRecord("audio", "a", lambda: {"fs": FS, "data": env[None]}, feature_name="envelope")
    slow = StimulusRecord("audio", "b", lambda: {"fs": 100, "data": env[None, :DUR * 100]}, feature_name="envelope")
    assert np.allclose(stimulus_feature(fast, "hf", FS, {}), env)
    assert stimulus_feature(slow, "hf", FS, {}) is None


def test_peak_shift_interior_and_edge():
    rng = np.random.default_rng(0)
    pred = rng.standard_normal((2, 2000))
    assert abs(peak_shift(np.roll(pred, 7, axis=-1), pred, 20) - 7) < 0.5
    ramp = np.tile(np.linspace(0, 1, 2000), (2, 1))  # correlation keeps rising towards one edge: no interior peak
    assert np.isnan(peak_shift(ramp, ramp[:, ::-1], 20))


def test_score_from_statistics_equals_prediction_correlation():
    from cnsp_datasets.validate.models import autocorr, convolve, corr, score, xcorr
    rng = np.random.default_rng(1)
    n, lags = 5003, np.arange(-13, 40)  # odd length: the padded FFT path
    s = np.convolve(rng.standard_normal(n), np.ones(5), "same") + 0.3  # non-zero mean
    x = rng.standard_normal((4, n)) + convolve(s, rng.standard_normal((4, len(lags))), lags, n)
    W = rng.standard_normal((3, 4, len(lags)))
    expected = np.array([corr(convolve(s, w, lags, n).T, x.T) for w in W])
    got = score(W, xcorr(x, s, lags, [0])[0], autocorr(s, len(lags)), s.sum(), x.sum(1), (x ** 2).sum(1), n)
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_circular_xcorr_matches_np_roll():
    from cnsp_datasets.validate.models import xcorr
    rng = np.random.default_rng(2)
    for n in (997, 1024):  # prime (padded and folded) and fast lengths
        x, s = rng.standard_normal((2, n)), rng.standard_normal(n)
        lags, shifts = np.arange(-5, 6), np.array([0, 3, 400])
        expected = np.array([[[x[c] @ np.roll(s, k + d) for d in lags] for c in range(2)] for k in shifts])
        np.testing.assert_allclose(xcorr(x, s, lags, shifts), expected, atol=1e-9)


def test_known_trf_is_recovered_by_both_solvers():
    from cnsp_datasets.validate.models import autocorr, convolve, forward_trf, xcorr
    rng = np.random.default_rng(3)
    n, fs = 64 * 600, 64
    lags = np.arange(round(-0.2 * fs), round(0.6 * fs) + 1)
    t = lags / fs
    true = np.stack([np.exp(-((t - 0.1) / 0.03) ** 2), -0.5 * np.exp(-((t - 0.25) / 0.05) ** 2)])  # 2 channels
    s = rng.standard_normal(n)
    x = convolve(s, true, lags, n) + 0.5 * rng.standard_normal((2, n))
    ac, xc = autocorr(s, len(lags)), xcorr(x, s, lags, [0])[0]
    direct, pcg = forward_trf(ac, xc, 1e-3, "direct"), forward_trf(ac, xc, 1e-3, "pcg")
    np.testing.assert_allclose(pcg, direct, atol=1e-6 * np.abs(direct).max())
    assert np.abs(direct - true).max() < 0.05, np.abs(direct - true).max()


def test_coherence_matches_scipy_and_a_known_linear_system():
    """|coherency|^2 equals scipy's Welch coherence; for y = h * x + noise it follows |H|^2 Sxx / Syy."""
    from scipy.signal import coherence as msc, lfilter
    from cnsp_datasets.validate.coherence import COH, trial_coherency
    rng = np.random.default_rng(4)
    fs, n = 128, 128 * 600
    x = rng.standard_normal(n)
    y = np.stack([lfilter([1.0, 0.5], [1.0], x) + rng.standard_normal(n), rng.standard_normal(n)])
    c = trial_coherency(x, y, fs, rng)
    nperseg = int(COH["window"] * fs)
    f, expected = msc(x, y, fs, nperseg=nperseg, noverlap=int(COH["overlap"] * nperseg))
    np.testing.assert_allclose(c["freqs"], f[1:])
    np.testing.assert_allclose(np.abs(c["coh"]) ** 2, expected[:, 1:].T, atol=1e-5)
    h2 = np.abs(1 + 0.5 * np.exp(-2j * np.pi * f[1:] / fs)) ** 2  # white x: Sxx = 1, noise variance 1
    err = np.abs(np.abs(c["coh"][:, 0]) ** 2 - h2 / (h2 + 1))  # estimation error: ~600 overlapping windows
    assert err.mean() < 0.03 and err.max() < 0.15, (err.mean(), err.max())
    assert np.abs(c["null"]).mean() < 0.08 and np.abs(c["coh"][:, 1]).mean() < 0.08  # bias only (nulls, unrelated)


def test_coherence_is_reported_and_trfs_saved(tmp_path):
    from cnsp_datasets.validate import report
    result = validate(group_by_subject(_records(n_subjects=2)), picks="eeg", n_jobs=2,
                      tiers=["low", "mlr", "coherence"], save_trfs=True)
    s = result["summary"]
    assert s["coherence"]["pass"] and s["coherence"]["frac_subjects_sig"] == 1.0, s["coherence"]
    assert s["validation_tier"] == "mlr"
    report.save(result, tmp_path / "validation.json", tmp_path)
    arrays = np.load(tmp_path / "validation_trfs.npz")
    assert arrays["0/low"].shape == (8, len(arrays["0/low_lags_s"]))
    assert arrays["1/mlr"].shape == (8, len(arrays["1/mlr_lags_s"]))
    assert arrays["0/coherence"].shape == (len(arrays["0/coherence_freqs"]), 8)
    assert list(arrays["0/channels"]) == [f"E{i}" for i in range(8)]
    assert (tmp_path / "validation.png").exists()


def test_low_tier_nulls_do_not_depend_on_other_tiers():
    records = group_by_subject(_records(n_subjects=1))
    a = validate(records, picks="eeg", n_jobs=1, tiers=["low"])["subjects"][0]["low"]
    b = validate(records, picks="eeg", n_jobs=1, tiers=["low", "mlr", "coherence"])["subjects"][0]["low"]
    assert a["null_circ"] == b["null_circ"] and a["p_circ"] == b["p_circ"]


def test_all_shifts_equals_shifted_cross():
    from cnsp_datasets.validate.coherence import all_shifts, shifted_cross
    rng = np.random.default_rng(5)
    S = rng.standard_normal((7, 23)) + 1j * rng.standard_normal((7, 23))
    X = rng.standard_normal((7, 23, 3)) + 1j * rng.standard_normal((7, 23, 3))
    G = all_shifts(S, X)
    for k in (0, 1, 5, 22):
        np.testing.assert_allclose(G[:, k], shifted_cross(S, X, k), atol=1e-10)
