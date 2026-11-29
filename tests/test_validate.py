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
    for sub in result["subjects"]:
        c = sub["coherence"]
        assert c["n_windows"] > 0 and 0 <= c["frac_rejected"] <= max(c["frac_rejected_neural"], 0.5)
    assert s["coherence"]["reject_neural"] == 5.0 and "mean_frac_rejected" in s["coherence"]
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


def _shifts(fs, n, seed, cfg):
    """The window count and the null shifts trial_coherency draws with this seed."""
    from cnsp_datasets.validate.coherence import COH
    nperseg = round(COH["window"] * fs)
    hop = nperseg - round(COH["overlap"] * nperseg)
    n_frames = 1 + (n - nperseg) // hop
    m = min(int(np.ceil(cfg["min_shift"] * fs / hop)), n_frames // 4)
    rng = np.random.default_rng(seed)
    return nperseg, hop, np.concatenate([[0], rng.integers(m, n_frames - m + 1, cfg["n_null"])])


def _bursts(rng, fs=128, n=128 * 300, starts=(40, 150, 260)):
    """Unrelated stimulus and EEG noise, plus a common broadband 2 s burst (loud in both) at three times."""
    x = rng.standard_normal(n)
    y = rng.standard_normal((4, n))
    for s0 in starts:
        burst = rng.standard_normal(2 * fs) * np.hanning(2 * fs)
        x[s0 * fs:s0 * fs + len(burst)] += 15 * burst
        y[:, s0 * fs:s0 * fs + len(burst)] += 40 * burst
    return x, y


def test_coherence_rejection_matches_reference_and_never_reuses_rejected_windows():
    """Fast masked nulls equal the direct pair-wise computation: rejected windows never enter any shift."""
    from cnsp_datasets.validate.coherence import (COH, keep_windows, masked_shifted_coherency, trial_coherency,
                                                  windowed_fft)
    fs = 128
    x, y = _bursts(np.random.default_rng(6), fs)
    cfg = {**COH, "n_null": 10}
    c = trial_coherency(x, y, fs, np.random.default_rng(1), cfg)
    nperseg, hop, shifts = _shifts(fs, len(x), 1, cfg)
    S = windowed_fft(x[None], nperseg, hop)[..., 0]
    X = windowed_fft(y, nperseg, hop)
    band = np.fft.rfftfreq(nperseg, 1 / fs) >= 0.5
    keep_s = keep_windows((np.abs(S[band]) ** 2).mean(0), cfg["reject_stim"])
    keep_x = keep_windows((np.abs(X[band]) ** 2).sum((0, 2)), cfg["reject_neural"])
    assert (~keep_x).sum() == c["n_rejected_neural"] >= 3 and c["n_rejected"] == (~(keep_s & keep_x)).sum()
    assert c["weight"] == (keep_s & keep_x).sum()
    for i, k in enumerate(shifts):
        ref = masked_shifted_coherency(S, X, keep_s, keep_x, k)[1:]
        got = c["coh"] if i == 0 else c["null"][i - 1]
        np.testing.assert_allclose(got, ref, atol=2e-5)
    assert np.abs(c["null"]).max() <= 1 + 1e-5 and np.abs(c["coh"]).max() <= 1 + 1e-5


def test_coherence_rejection_removes_spurious_outlier_coherence():
    """
    A few loud windows in both signals create coherence far above the shift null; rejection removes most of it (the
    windows that only touch a burst's edge stay below the threshold and leave a small residue).
    """
    from cnsp_datasets.validate.coherence import COH, trial_coherency
    from cnsp_datasets.validate.models import p_value
    x, y = _bursts(np.random.default_rng(7))
    res = {}
    for key, cfg in (("off", {**COH, "reject_neural": None, "reject_stim": None}), ("on", COH)):
        c = trial_coherency(x, y, 128, np.random.default_rng(2), cfg)
        true, null = np.abs(c["coh"]).mean(), np.abs(c["null"]).mean((1, 2))
        res[key] = (true / np.median(null), p_value(true, null), c["n_rejected"])
    assert res["off"][0] > 5 and res["off"][1] < 0.05 and res["off"][2] == 0, res
    assert res["on"][0] < 1.2 and res["on"][2] >= 3, res


def test_coherence_rejection_leaves_a_genuine_linear_system_unchanged():
    """Speech-like power fluctuations (up to ~4x) are not rejected: the coherency equals the unrejected one."""
    from scipy.signal import lfilter

    from cnsp_datasets.validate.coherence import COH, trial_coherency
    rng = np.random.default_rng(8)
    fs, n = 128, 128 * 400
    slow = np.repeat(0.5 + 1.5 * rng.random(n // (2 * fs) + 1), 2 * fs)[:n]  # amplitude 0.5-2 in 2 s steps
    x = slow * rng.standard_normal(n)
    y = np.stack([lfilter([1.0, 0.5], [1.0], x) + rng.standard_normal(n) for _ in range(3)])
    on = trial_coherency(x, y, fs, np.random.default_rng(3), COH)
    off = trial_coherency(x, y, fs, np.random.default_rng(3), {**COH, "reject_neural": None, "reject_stim": None})
    assert on["n_rejected"] == 0
    np.testing.assert_array_equal(on["coh"], off["coh"])
    np.testing.assert_array_equal(on["null"], off["null"])
    assert np.abs(on["coh"]).mean() > 0.5


def test_offset_against_a_template_recovers_a_known_shift(tmp_path):
    import json
    from cnsp_datasets.validate import report
    from cnsp_datasets.validate.make_templates import build
    from cnsp_datasets.validate.offset import offsets
    tiers = ["low", "brainstem"]
    ref = validate(group_by_subject(_records(n_subjects=3)), picks="eeg", n_jobs=3, tiers=tiers)
    report.save(ref, tmp_path / "ref.json")
    templates = {"ref": build(tmp_path / "ref.json", "ref")}
    assert templates["ref"]["modality"] == "eeg" and templates["ref"]["brainstem"]["n_subjects"] == 3
    self_off = offsets(ref["subjects"], templates)["eeg"]["ref"]
    assert "low" not in self_off  # the 0.5-8 Hz GFP offset is MEG-only; EEG uses the 1-15 Hz 'trf' offset
    assert abs(self_off["brainstem"]["pooled_ms"]) < 0.05
    meg = [dict(s, modality="meg") for s in ref["subjects"]]
    assert abs(offsets(meg, {"ref": dict(templates["ref"], modality="meg")})["meg"]["ref"]["low"]["pooled_ms"]) < 0.05
    shifted = validate(group_by_subject(_records(offset=0.012, n_subjects=3, seed=1)), picks="eeg", n_jobs=3,
                       tiers=tiers)
    off = offsets(shifted["subjects"], templates)["eeg"]["ref"]
    low = offsets([dict(s, modality="meg") for s in shifted["subjects"]],
                  {"ref": dict(templates["ref"], modality="meg")})["meg"]["ref"]["low"]
    assert abs(low["pooled_ms"] - 12) < 5, low
    assert abs(off["brainstem"]["pooled_ms"] - 12) < 1, off["brainstem"]
    lo, hi = off["brainstem"]["ci95_ms"]
    assert lo <= off["brainstem"]["pooled_ms"] <= hi
    assert all(abs(v - 12) < 1.5 for v in off["brainstem"]["subjects_ms"].values()), off["brainstem"]
    json.dumps(off)  # JSON-ready


def test_drift_within_and_across_trials():
    from cnsp_datasets.validate.offset import drift, subject_drift
    trials = [dict(session=1, trial=i, neural_s=600.0, offset_s=0.001 + 20e-6 * (300 + 600 * i)) for i in range(6)]
    sub = dict(subject=1, low=dict(drift_ppm=[18.0, 22.0, 20.0, 19.0, None]), trials=trials)
    d = subject_drift(sub)
    assert d["within_estimable"] and abs(d["within_ppm"] - 19.5) < 1e-9
    assert d["trend_estimable"] and abs(d["trend_ppm"] - 20) < 1e-6 and d["trend_se_ppm"] < 1e-3
    short = dict(subject=2, low=dict(drift_ppm=[1.0]), trials=trials[:2])
    s = drift([sub, short])
    assert s["trend"]["n_estimable"] == 1 and not s["subjects"]["2"]["trend_estimable"]
    assert s["subjects"]["2"]["within_ppm"] is None and s["within"]["median_ppm"] == 19.5


def test_hf_coherence_grand_trf_and_four_panel_figure(tmp_path):
    from cnsp_datasets.validate import report
    result = validate(group_by_subject(_records(n_subjects=2)), picks="eeg", n_jobs=2,
                      tiers=["low", "mlr", "brainstem", "coherence", "coherence_hf"])
    s = result["summary"]
    assert s["coherence_hf"]["pass"] and s["coherence_hf"]["band"] == [30.0, 200.0], s["coherence_hf"]
    assert "spectrum" in s["coherence_hf"] and s["coherence"]["pass"]
    g = s["low"]["grand_trf"]
    assert g["n_subjects"] == 2 and len(g["trf"]) == 8 and len(g["trf"][0]) == len(g["lags_s"])
    assert "env" in result["subjects"][0]["brainstem"] and "drift" in s and "offset" in s
    report.save(result, tmp_path / "validation.json", tmp_path)
    assert (tmp_path / "validation.png").exists()
    assert not any(k.startswith("_") for sub in result["subjects"] for k in sub)


class _Rec:
    def __init__(self, fn):
        self.neural_data_fn = fn


def _smooth_eeg(bads, positions=True):
    import mne
    names = ["Fz", "Cz", "Pz", "C3", "C4", "F3", "F4", "P3", "P4", "Oz"]
    info = mne.create_info(names, 128.0, "eeg")
    raw = mne.io.RawArray(np.zeros((len(names), 256)), info, verbose="ERROR")
    if positions:
        raw.set_montage("standard_1020", verbose="ERROR")
        pos = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
        t = np.arange(256) / 128
        raw._data = (pos[:, 2:3] * 10) * np.sin(2 * np.pi * 3 * t)  # smooth over the scalp (varies with height)
    raw.info["bads"] = list(bads)
    return raw


def test_bads_are_interpolated_so_trials_keep_the_same_channels():
    from cnsp_datasets.validate.load import load_neural
    a = load_neural(_Rec(lambda: _smooth_eeg(["Cz"])), "eeg")
    b = load_neural(_Rec(lambda: _smooth_eeg(["P3", "F4"])), "eeg")
    assert a.ch_names == b.ch_names and len(a.ch_names) == 10 and not a.info["bads"]
    truth = _smooth_eeg([]).get_data(picks="Cz")[0]
    est = a.get_data(picks="Cz")[0]
    assert np.corrcoef(truth, est)[0, 1] > 0.99


def test_bads_without_positions_are_left_out_as_before():
    from cnsp_datasets.validate.load import load_neural
    raw = load_neural(_Rec(lambda: _smooth_eeg(["Cz"], positions=False)), "eeg")
    assert "Cz" not in raw.ch_names and len(raw.ch_names) == 9
    off = load_neural(_Rec(lambda: _smooth_eeg(["Cz"])), "eeg", interpolate=False)
    assert "Cz" not in off.ch_names


def test_hf_tiers_not_run_below_min_rate():
    """At 64 Hz the 30-60 / 30-250 Hz tiers are not run (no trial errors), so the tier ladder stops at low."""
    records = _records(n_subjects=2)
    for r in records:
        r.neural_data_fn = lambda f=r.neural_data_fn: f().resample(64, verbose="ERROR")
    res = validate(group_by_subject(records), picks="eeg", n_jobs=2)
    s = res["summary"]
    assert s["validation_tier"] == "low" and "mlr" not in s and "brainstem" not in s, s
    assert not any("error" in t for sub in res["subjects"] for t in sub["trials"])


def test_unpositioned_bads_fall_back_to_the_subject_union():
    """Bads that cannot be interpolated (no positions) are merged over the subject, so trials keep one channel set."""
    import mne
    from types import SimpleNamespace
    from cnsp_datasets.validate.load import load_neural
    info = mne.create_info(["A", "B", "C", "D"], 100.0, "eeg")  # no positions: no interpolation
    rng = np.random.default_rng(0)
    trials = []
    for bad in ("B", "C"):
        raw = mne.io.RawArray(rng.standard_normal((4, 100)), info, verbose=False)
        raw.info["bads"] = [bad]
        trials.append(SimpleNamespace(neural_data_fn=lambda r=raw: r.copy()))
    out = [load_neural(t, "eeg", "average", subject_bads=["B", "C"]).ch_names for t in trials]
    assert out == [["A", "D"], ["A", "D"]]


def test_cli_selection_by_ns_type_session_and_condition():
    from cnsp_datasets.validate.__main__ import select
    from types import SimpleNamespace as N
    recs = [N(ns_type=t, session=s, condition=c) for t in ("eeg", "ear-eeg") for s in (1, 2, 4) for c in ("story", "rep")]
    assert len(list(select(recs, "ear-eeg"))) == 6
    assert len(list(select(recs, None, "1,2", "story"))) == 4
    assert len(list(select(recs))) == 12


def test_config_records_commit_and_interpolation():
    res = validate(group_by_subject(_records(n_subjects=1)), picks="eeg", n_jobs=1, tiers=["low"])
    assert res["config"]["interpolate_bads"] is True and "commit" in res["config"]


def test_empty_dataset_is_refused():
    import pytest
    with pytest.raises(ValueError, match="no trials"):
        validate({}, picks="eeg")


def test_nan_statistic_never_passes():
    from cnsp_datasets.validate.models import p_value
    assert p_value(float("nan"), [0.1, 0.2, 0.3]) == 1.0


def _tier(peak_lag_s, pre=1.0):
    lags = np.arange(-0.075, 0.0751, 0.001)
    gfp = np.ones_like(lags) + 4 * np.exp(-0.5 * ((lags - peak_lag_s) / 0.0015) ** 2)
    gfp[(lags >= -0.010) & (lags <= -0.002)] = np.maximum(gfp[(lags >= -0.010) & (lags <= -0.002)], pre)
    return dict(snr=2.0, null_snr=[1.0] * 20, p=0.01, lags_s=lags.tolist(), gfp=gfp.tolist(),
                null_gfp_50=[1.0] * len(lags), null_gfp_95=[1.5] * len(lags))


def _tier_subject(peak_lag_s, pre=1.0, fs_hf=1000, modality="eeg"):
    """Synthetic per-subject tier results: brainstem peaking at peak_lag_s, a clean mlr peak at 30 ms."""
    return dict(subject=0, modality=modality, fs_hf=fs_hf, brainstem=_tier(peak_lag_s, pre), mlr=_tier(0.030))


def test_tier_artefact_flags_zero_ms_and_pre_stimulus_responses():
    from cnsp_datasets.validate.checks import tier_summaries
    assert not tier_summaries([_tier_subject(0.006)])["brainstem"]["artefact"]  # wave V-like, 6 ms
    assert tier_summaries([_tier_subject(0.0)])["brainstem"]["artefact"]  # stimulus pickup at 0 ms
    assert tier_summaries([_tier_subject(0.006, pre=3.0)])["brainstem"]["artefact"]  # response before the sound


def test_retier_drops_low_rate_nan_and_artefact_tiers():
    from cnsp_datasets.validate.checks import retier
    for subject, expected in ((_tier_subject(0.006, fs_hf=100), "low"), (_tier_subject(0.0), "mlr"),
                              (_tier_subject(0.006), "brainstem")):
        result = dict(config=dict(tiers=["low", "mlr", "brainstem"]), subjects=[subject],
                      summary=dict(validation_tier="brainstem", low={"pass": True},
                                   tiers_run=["low", "mlr", "brainstem"]))
        assert retier(result)["summary"]["validation_tier"] == expected, subject
        assert result["summary"]["pre_retier"]["validation_tier"] == "brainstem"
    nan = _tier_subject(0.006)
    nan["brainstem"]["snr"] = float("nan")
    result = dict(config={}, subjects=[nan], summary=dict(low={"pass": True}, tiers_run=["low", "mlr", "brainstem"]))
    assert retier(result)["summary"]["validation_tier"] == "mlr"


def test_single_long_trial_is_cut_into_cv_segments():
    records = [r for r in _records(n_subjects=1, n_trials=1)]
    res = validate(group_by_subject(records), picks="eeg", n_jobs=1, tiers=["low"])
    assert "low" not in res["subjects"][0]  # 40 s: too short for two 60 s segments, no cross-validation
    from cnsp_datasets.validate.checks import LOW, segments
    x, s = np.zeros((2, 64 * 300)), np.zeros(64 * 300)
    xs, ss, names = segments(x, s, "a", 64)
    assert len(xs) == LOW["n_folds"] and sum(v.shape[1] for v in xs) == 64 * 300 and names == ["a"] * 5


def test_trials_with_every_channel_bad_are_skipped_with_a_message(capsys):
    """A montage whose channels are all bad (nguyen2025 / geirnaert2025 ear-EEG) is skipped, not an MNE pick error."""
    import pytest
    from cnsp_datasets.validate.load import NoGoodChannels, load_neural
    with pytest.raises(NoGoodChannels, match="all 10 channels picked by 'eeg' are bad"):
        load_neural(_Rec(lambda: _smooth_eeg(_smooth_eeg([]).ch_names, positions=False)), "eeg")
    records = _records(n_subjects=2)
    bad = records[0]
    bad.neural_data_fn = lambda f=bad.neural_data_fn: _all_bad(f())
    res = validate(group_by_subject(records), picks="eeg", n_jobs=1, tiers=("low",))
    trials = [t for sub in res["subjects"] for t in sub["trials"]]
    assert not any("error" in t for t in trials)
    assert sum("skipped" in t for t in trials) == 1 and "are bad" in next(t["skipped"] for t in trials if "skipped" in t)
    assert "1 skipped: all" in capsys.readouterr().out


def _all_bad(raw):
    raw.info["bads"] = list(raw.copy().pick("eeg").ch_names)
    return raw


def _trf_records(offset=0.0, n_subjects=3, n_trials=4, seed=0, dur=60, fs=256):
    """
    Synthetic 16-channel EEG (BioSemi 10-20 names and positions) responding to the envelope with a ringing kernel
    (5 Hz oscillation under a 60-250 ms window, the cycle-ambiguous case) whose polarity and size vary over the
    scalp; offset (s) delays the response.
    """
    names = ["Fp1", "Fpz", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "Oz", "O2", "FCz"]
    info = mne.create_info(names, fs, "eeg")
    info.set_montage(mne.channels.make_standard_montage("biosemi64"))
    rng = np.random.default_rng(seed)
    t = np.arange(round(0.4 * fs)) / fs
    kernel = np.sin(2 * np.pi * 5 * (t - 0.06)) * np.exp(-((t - 0.15) / 0.06) ** 2)
    gains = np.linspace(-1, 1.5, len(names))
    records = []
    for sub in range(n_subjects):
        for trial in range(n_trials):
            env = np.repeat(rng.random(dur * 8) ** 2, FS_AUDIO // 8)
            audio = env * rng.standard_normal(dur * FS_AUDIO)
            e = resample_poly(np.abs(audio), 1, FS_AUDIO // fs)
            resp = np.convolve(e - e.mean(), kernel)[:len(e)]
            resp = np.roll(resp / resp.std(), round(offset * fs))
            eeg = 1e-6 * (gains[:, None] * resp + 2 * rng.standard_normal((len(names), len(e))))
            stim = StimulusRecord("audio", f"s{sub}t{trial}", lambda a=audio: {"fs": FS_AUDIO, "data": a[None]})
            records.append(TrialRecord(sub, 1, trial, "c", "eeg", stim,
                                       lambda d=eeg: mne.io.RawArray(d, info.copy(), verbose="ERROR")))
    return records


def test_trf_offset_recovers_known_shifts_without_cycle_jumps(tmp_path):
    from cnsp_datasets.validate import report
    from cnsp_datasets.validate.make_templates import build_trf
    from cnsp_datasets.validate.offset import trf_offsets
    ref = validate(group_by_subject(_trf_records()), picks="eeg", reference="average", n_jobs=3, tiers=["offset"])
    report.save(ref, tmp_path / "ref.json")
    tpl = build_trf({"ref": tmp_path / "ref.json"}, "ref")["trf"]
    assert len(tpl["channels"]) == 16 and tpl["regressor"] == "env"
    for shift in (0.0, 0.086, -0.15, 0.2):  # beyond a 5 Hz cycle (200 ms) and at the edge of a half cycle
        res = validate(group_by_subject(_trf_records(offset=shift, seed=1)), picks="eeg", reference="average",
                       n_jobs=3, tiers=["offset"])
        off = trf_offsets(res["subjects"], tpl)
        assert abs(off["pooled_ms"] - 1e3 * shift) < 8, (shift, off["pooled_ms"])  # noise: ~5 ms
        assert all(abs(v - 1e3 * shift) < 30 for v in off["subjects_ms"].values()), off["subjects_ms"]  # no jumps
        assert off["ci95_ms"][0] <= off["pooled_ms"] <= off["ci95_ms"][1]
        assert off["label"] == "trusted" and off["flag_offset"] == (shift != 0), off


def test_trf_offset_channel_mapping_and_whitening():
    from cnsp_datasets.validate.offset import canonical_map, whiten
    m = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    # 10-05 names absent from BioSemi 64 map to their nearest neighbour; BioSemi names map by name
    cmap = canonical_map(["FFC1h", "Cz", "TP9"], {k: m[k] for k in ("FFC1h", "Cz", "TP9")})
    assert cmap["Cz"] == 1 and set(cmap) >= {"Cz"} and all(i in (0, 1, 2) for i in cmap.values())
    s = np.abs(np.random.default_rng(0).standard_normal(128 * 60)) + 1
    for kind in ("env", "phase", "psd"):
        y = whiten(s, (1.0, 15.0), 128, kind)
        assert abs(y.std() - 1) < 1e-9 and np.isfinite(y).all()
    X = np.abs(np.fft.rfft(whiten(s, (1.0, 15.0), 128, "phase")))
    f = np.fft.rfftfreq(len(s), 1 / 128)
    inb = X[(f > 3) & (f < 12)]
    assert inb.std() / inb.mean() < 0.05  # flat magnitude inside the band


def test_trf_offset_trust_label_flag_and_untrusted_subjects():
    from cnsp_datasets.validate.offset import TRUST, trust
    good = dict(pooled_ms=23.0, pooled_r=0.74, ci95_ms=[18.0, 28.0], frac_boot_jump=0.0, secondary_ratio=0.3,
                subjects_r={"1": 0.8, "2": 0.45, "3": None})
    res = trust(good)
    assert res["label"] == "trusted" and res["flag_offset"] and not res["label_reasons"] and not res["warnings"]
    assert res["subjects_untrusted"] == ["2", "3"] and res["n_subjects_trusted"] == 1
    assert not trust(dict(good, pooled_ms=-TRUST["flag_ms"]))["flag_offset"]  # |offset| <= 20 ms: no evidence
    for bad in (dict(pooled_r=0.59), dict(ci95_ms=[0.0, 31.0]), dict(frac_boot_jump=0.06), dict(pooled_ms=None),
                dict(ci95_ms=[None, None])):
        res = trust(dict(good, **bad))
        assert res["label"] == "inconclusive" and len(res["label_reasons"]) == 1 and not res["flag_offset"], bad
    res = trust(dict(good, pooled_r=0.42, ci95_ms=[-172.0, 20.0], frac_boot_jump=0.12, secondary_ratio=0.74))
    assert len(res["label_reasons"]) == 3 and "cycle ambiguity" in res["warnings"][0]


def test_trf_offset_montage_precheck():
    from cnsp_datasets.validate.offset import MONTAGE_ERROR, montage_error
    m = mne.channels.make_standard_montage("biosemi64").get_positions()["ch_pos"]
    scalp = ["Fp1", "Fz", "Cz", "Pz", "Oz", "C3", "C4", "T7"]
    assert montage_error(scalp, {}) is None  # by name, no positions needed
    assert montage_error([f"E{i}" for i in range(8)], {f"E{i}": m[c] for i, c in enumerate(scalp)}) is None
    ear = [f"{s}{i}" for s in "LR" for i in range(1, 9)]  # cEEGrid: no 10-20 names, no positions
    assert montage_error(ear, {}).startswith(MONTAGE_ERROR)
    assert montage_error(scalp[:7], {}).startswith(MONTAGE_ERROR)  # fewer than min_channels


def _write_std(tmp_path, names, montage=None, n_subjects=2):
    """A default-format dataset of n_subjects one-trial subjects with these EEG channels (positions if montage)."""
    from cnsp_datasets.standardise.default_sink import DefaultSink
    sink = DefaultSink(tmp_path / "std", dataset_name="toy", default_task="competing_speakers")
    for sub in range(1, n_subjects + 1):
        raw = mne.io.RawArray(np.random.default_rng(sub).standard_normal((len(names), 2000)) * 1e-6,
                              mne.create_info(names, 100.0, "eeg"), verbose="ERROR")
        if montage:
            raw.set_montage(montage)
        stim = StimulusRecord("audio", f"s{sub}", lambda: {"fs": 1000, "data": np.zeros((1, 20000), np.float32)})
        assert sink.save_record(TrialRecord(subject=sub, session=1, trial=1, condition="c", ns_type="eeg",
                                            stimulus=[stim], neural_data_fn=lambda r=raw: r))
    return tmp_path / "std"


def test_trf_offset_montage_decided_from_sidecars_without_reading_data(tmp_path):
    import json
    from cnsp_datasets.reader import open_source
    from cnsp_datasets.validate.__main__ import main
    from cnsp_datasets.validate.load import sidecar_montage
    scalp = _write_std(tmp_path / "scalp", ["Fp1", "Fz", "Cz", "Pz", "Oz", "C3", "C4", "T7", "T8"], "biosemi64")
    names, pos = sidecar_montage(next(open_source(scalp).iter_trials()), "eeg")
    assert len(names) == 9 and len(pos) == 9 and sidecar_montage(next(open_source(scalp).iter_trials()), "meg") is None
    ear = _write_std(tmp_path / "ear", [f"{s}{i}" for s in "LR" for i in range(1, 9)])
    for f in ear.rglob("*.eeg"):  # any read of the data now fails
        f.unlink()
    path = tmp_path / "validation.json"
    old = dict(config={}, summary={"offset": {}}, subjects=[dict(subject=s, modality="eeg", trials=[]) for s in (1, 2)])
    path.write_text(json.dumps(old))
    main(["toy", "--standardised-dir", str(ear), "--picks", "eeg", "--reference", "average", "--json", str(path),
          "--update-offset"])
    res = json.loads(path.read_text())
    trf = res["summary"]["offset"]["eeg"]["eeg_hw"]["trf"]
    assert trf["label"] == "not estimable" and trf["note"].startswith("not estimable: montage"), trf
    assert all(s["offset_trf"]["error"].startswith("not estimable: montage") for s in res["subjects"])
    full = validate(group_by_subject(open_source(ear).iter_trials()), picks="eeg", n_jobs=1, tiers=["low", "offset"])
    assert all(s["offset_trf"]["error"].startswith("not estimable: montage") for s in full["subjects"])
    other = validate(group_by_subject(_records(n_subjects=1)), picks="eeg", n_jobs=1, tiers=["offset"])
    sub = other["subjects"][0]  # adaptor records (no sidecars): decided on the first trial's channels, then stopped
    assert sub["offset_trf"]["error"].startswith("not estimable: montage") and len(sub["trials"]) == 1
