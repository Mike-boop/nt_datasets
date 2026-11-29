"""
pkueeg2025 drift re-estimation: one subject x day x applied drift (ppm) per process, cached.

Trials come from the dev adaptor (onset shift 23.02 ms) with the module's DRIFT_APPLIED_PPM patched in memory to the
candidate drift for that day's system (0 = uncorrected), i.e. exactly the adaptor's crop_on_audio_clock warp.
Per story:
  dnn  accou2023 fs128_1020-64_broadband classifier (dnn_offsets.py preprocessing), lag_scores 5 s windows, 1 s hop,
       lags +-500 ms (positive lag = neural data early; lag slope = -drift)
  dec  57 common scalp channels - bads, average ref, 64 Hz, 0.5-8 Hz; envelope 0.5-8 Hz; leave-one-story-out ridge
       backward decoder (lags 0-250 ms, lambda 0.1 x mean eigenvalue); held-out r; held-out prediction and envelope
       upsampled to 512 Hz and scored in 30 s and 60 s windows (hop = window) over shifts +-150 ms (1.95 ms steps;
       positive = stimulus delayed; shift slope = +drift)
  trf  same channels, 1000 Hz, 30-60 Hz; half-wave-rectified audio 30-60 Hz; summed circular auto/cross-correlations
       over the subject-day (validate.models), fitted lags -150..+250 ms, 50 circular-shift nulls (>= 1 s)
Usage: run.py <subject> <day> <drift_ppm>
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = os.environ.get("NTHREADS", "2")  # two processes at a time: <= 4 threads in total
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import paths  # noqa: E402  (puts the repository on sys.path)
import runpy  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import butter, resample_poly, sosfiltfilt  # noqa: E402
from scipy.stats import zscore  # noqa: E402

torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
import cnsp_datasets.datasets.pkueeg2025.adaptor as A  # noqa: E402
from cnsp_datasets.preprocess.base import get_stim_array  # noqa: E402
from cnsp_datasets.preprocess.neural import ResampleNeural  # noqa: E402
from cnsp_datasets.validate.load import bandpass, pick_stimulus, stimulus_feature  # noqa: E402
from cnsp_datasets.validate.models import autocorr, xcorr  # noqa: E402

D = str(paths.R / "pkueeg2025")
OUT = f"{D}/drift_reestimate"
m = runpy.run_path(str(paths.REPO / "data_campaign/scripts/dnn_offsets.py"))
COMMON = runpy.run_path(str(paths.REPO / "data_campaign/scripts/investigation/pkueeg2025_validate.py"))["COMMON"]
FS_DNN, SEG, LAGS_DNN, spec = m["FS"], m["SEG"], m["LAGS"], m["spec"]
FS, UP = 64, 8
LAGS_DEC = np.arange(0, 17)
SHIFTS = np.arange(-round(0.15 * FS * UP), round(0.15 * FS * UP) + 1)  # at 512 Hz
WINS_S = (30, 60)
TLAGS = np.arange(-150, 251)  # ms at 1000 Hz
N_NULL = 50
SOS = butter(4, [0.5, 8], "bandpass", fs=FS, output="sos")


def stim_features(record, story):
    """DNN envelope (128 Hz), validator envelope (64 Hz) and half-wave-rectified audio (1000 Hz), cached on disk."""
    path = f"{OUT}/stimcache/story-{story:02d}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z["env128"], z["env64"], z["hwr"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    stim = pick_stimulus(record)
    data = stim.data_fn()
    data = {"fs": data["fs"], "data": np.atleast_2d(get_stim_array(data)).astype(float)}
    for step in spec.stim_steps():
        data = step.run(data)
    env128 = np.atleast_2d(get_stim_array(data)).mean(0)
    cache = {}
    env64, hwr = stimulus_feature(stim, "low", FS, cache), stimulus_feature(stim, "hf", 1000, cache)
    np.savez(path + ".tmp.npz", env128=env128.astype(np.float32), env64=env64, hwr=hwr.astype(np.float32))
    os.replace(path + ".tmp.npz", path)
    return env128, env64, hwr


def dnn_eeg(raw):
    """EEG part of dnn_offsets.prepare."""
    raw = raw.copy().pick("eeg")
    nopos = [c["ch_name"] for c in raw.info["chs"] if not np.isfinite(c["loc"][:3]).all() or not np.any(c["loc"][:3])]
    raw.drop_channels(nopos)
    raw = ResampleNeural(FS_DNN).run(raw)
    for step in spec.eeg_steps():
        raw = step.run(raw)
    return raw.get_data()


def lagged(x, lags):
    n, c = x.shape
    X = np.zeros((n, c * len(lags)))
    for i, l in enumerate(lags):
        X[: n - l, i * c:(i + 1) * c] = x[l:]
    return X


def window_curves(p, y, win_s):
    """r(window, shift) of the prediction p with the envelope y delayed by shift (both 512 Hz); window centres (s)."""
    fs, w, smax = FS * UP, win_s * FS * UP, SHIFTS.max()
    out, centres = [], []
    for a in range(smax, len(p) - w - smax + 1, w):
        pw = p[a:a + w] - p[a:a + w].mean()
        rs = []
        for s in SHIFTS:
            yw = y[a - s:a - s + w]
            yw = yw - yw.mean()
            rs.append(pw @ yw / np.sqrt((pw @ pw) * (yw @ yw)))
        out.append(rs)
        centres.append((a + w / 2) / fs)
    return np.array(out, dtype=np.float32), np.array(centres)


def main(sub, day, drift):
    path = f"{OUT}/cache/sub-{sub:02d}_day-{day}_drift-{drift:g}.npz"
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    A.DRIFT_APPLIED_PPM = {"NeuroScan": drift, "Neuracle": drift}
    ad = A.ADAPTOR(f"{D}/download")
    recs = [r for r in ad.parse() if r.subject == sub and r.session == day]
    assert recs, (sub, day)
    rng = np.random.default_rng(sub * 10 + day)
    res = dict(stories=[], n_samples=[])
    eeg, env, hf_acc, hf_xc = [], [], 0, 0
    dnn = {}
    for r in recs:
        story = int(r.stimulus[0].name.split("-")[1])
        env128, env64, hwr = stim_features(r, story)
        raw = r.neural_data_fn()
        res["stories"].append(story)
        res["n_samples"].append(raw.n_times)
        # dnn
        e = dnn_eeg(raw)
        n = min(e.shape[1], len(env128))
        sc, st = m["lag_scores"](m["model"], zscore(e[:, :n], axis=-1).astype(np.float32),
                                 zscore(env128[:n])[None].astype(np.float32), LAGS_DNN, SEG, FS_DNN,
                                 device=m["device"])
        dnn[f"dnn_scores_{story}"], dnn[f"dnn_starts_{story}"] = sc.astype(np.float32), st
        # channels for decoder / TRF
        picks = [c for c in COMMON if c not in raw.info["bads"]]
        x = raw.get_data(picks=picks)
        x -= x.mean(0)
        # trf 30-60 Hz
        n = min(x.shape[1], len(hwr))
        xb = bandpass(x[:, :n], (30, 60), 1000)
        sb = zscore(bandpass(hwr[:n], (30, 60), 1000))
        shifts = np.concatenate([[0], rng.integers(1000, n - 1000, N_NULL)])
        hf_acc = hf_acc + autocorr(sb, len(TLAGS))
        xc = xcorr(xb, sb, TLAGS, shifts)
        hf_xc = hf_xc + xc
        del xb, sb, xc
        # decoder input (validator's `resampled`: mne resample)
        info_raw = raw.copy().pick(picks)
        info_raw._data = x
        x64 = info_raw.resample(FS, verbose="ERROR").get_data()
        x64 = zscore(sosfiltfilt(SOS, x64, axis=-1), axis=-1).T
        n = min(len(x64), len(env64))
        eeg.append(x64[:n])
        env.append(zscore(sosfiltfilt(SOS, env64)[:n]))
        del raw, x, info_raw
        print(f"sub {sub} day {day} drift {drift:g}: story {story} loaded", flush=True)
    res["picks"] = picks
    # decoder
    xtx, xty = [], []
    for x, y in zip(eeg, env):
        X = lagged(x, LAGS_DEC)
        xtx.append(X.T @ X)
        xty.append(X.T @ y)
        del X
    dec_r = []
    for k in range(len(eeg)):
        XtX = sum(xtx[i] for i in range(len(eeg)) if i != k)
        Xty = sum(xty[i] for i in range(len(eeg)) if i != k)
        w = np.linalg.solve(XtX + 0.1 * np.trace(XtX) / len(XtX) * np.eye(len(XtX)), Xty)
        p, y = lagged(eeg[k], LAGS_DEC) @ w, env[k]
        dec_r.append(float(np.corrcoef(p, y)[0, 1]))
        pu, yu = resample_poly(p, UP, 1), resample_poly(y, UP, 1)
        for ws in WINS_S:
            c, t = window_curves(pu, yu, ws)
            dnn[f"dec{ws}_curves_{res['stories'][k]}"], dnn[f"dec{ws}_t_{res['stories'][k]}"] = c, t
    np.savez(path + ".tmp.npz", stories=res["stories"], n_samples=res["n_samples"], dec_r=dec_r,
             hf_acorr=hf_acc, hf_xcorr=hf_xc.astype(np.float32), tlags_ms=TLAGS, dnn_lags=LAGS_DNN,
             shifts_ms=SHIFTS / (FS * UP) * 1e3, picks=np.array(picks), **dnn)
    os.replace(path + ".tmp.npz", path)
    print(f"sub {sub} day {day} drift {drift:g}: done, mean held-out r {np.mean(dec_r):.4f}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
