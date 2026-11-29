"""
Bias check of estimators B and C on a reference dataset with a stimtrack-measured drift of ~0 (weissbart2019: 1.2 ppm,
not corrected; 13 subjects x 15 stories of ~160 s). Same pipeline as run.py (DNN lag scan; LOSO backward decoder with
30/60 s window shift scans), all EEG channels, average reference. Optional injected drift (ppm) applied to the EEG
in memory (quintic spline, as crop_on_audio_clock: output sample k read at k (1 + drift)).
Usage: refcheck.py <subject> <injected drift ppm>
"""
import os
import sys

sys.argv, SUB, INJ = sys.argv[:1], int(sys.argv[1]), float(sys.argv[2])
import numpy as np  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402
from scipy.signal import resample_poly, sosfiltfilt  # noqa: E402
from scipy.stats import zscore  # noqa: E402

import pkueeg2025_drift_run as run  # noqa: E402
import paths  # noqa: E402
from cnsp_datasets.preprocess.base import get_stim_array  # noqa: E402
from cnsp_datasets.standardise.legacy_flat import FlatSourceV1  # noqa: E402
from cnsp_datasets.validate.load import pick_stimulus, stimulus_feature  # noqa: E402

STD = str(paths.R / "weissbart2019/standardised")
OUTD = f"{run.OUT}/refcheck"


def main():
    path = f"{OUTD}/cache/sub-{SUB:02d}_inj-{INJ:g}.npz"
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    recs = sorted([r for r in FlatSourceV1(STD, assume_first_attended=True).iter_trials() if r.subject == SUB],
                  key=lambda r: (r.session, r.trial))
    out, eeg, env, names = {}, [], [], []
    for i, r in enumerate(recs):
        stim = pick_stimulus(r)
        data = stim.data_fn()
        data = {"fs": data["fs"], "data": np.atleast_2d(get_stim_array(data)).astype(float)}
        for step in run.spec.stim_steps():
            data = step.run(data)
        env128 = np.atleast_2d(get_stim_array(data)).mean(0)
        env64 = stimulus_feature(stim, "low", run.FS, {})
        raw = r.neural_data_fn()
        raw.load_data(verbose="ERROR")
        raw.pick("eeg")
        if INJ:
            n = int((raw.n_times - 1) / (1 + INJ * 1e-6))
            raw._data = make_interp_spline(np.arange(raw.n_times), raw._data, k=5, axis=1)(
                np.arange(n) * (1 + INJ * 1e-6))
            raw = raw.copy().crop(0, (n - 1) / raw.info["sfreq"])
        e = run.dnn_eeg(raw)
        n = min(e.shape[1], len(env128))
        sc, st = run.m["lag_scores"](run.m["model"], zscore(e[:, :n], axis=-1).astype(np.float32),
                                     zscore(env128[:n])[None].astype(np.float32), run.LAGS_DNN, run.SEG,
                                     run.FS_DNN, device=run.m["device"])
        out[f"dnn_scores_{i}"], out[f"dnn_starts_{i}"] = sc.astype(np.float32), st
        x = raw.get_data()
        raw._data = x - x.mean(0)
        x64 = zscore(sosfiltfilt(run.SOS, raw.resample(run.FS, verbose="ERROR").get_data(), axis=-1), axis=-1).T
        n = min(len(x64), len(env64))
        eeg.append(x64[:n])
        env.append(zscore(sosfiltfilt(run.SOS, env64)[:n]))
        names.append(i)
    xtx, xty = [], []
    for x, y in zip(eeg, env):
        X = run.lagged(x, run.LAGS_DEC)
        xtx.append(X.T @ X)
        xty.append(X.T @ y)
    dec_r = []
    for k in range(len(eeg)):
        XtX = sum(xtx[i] for i in range(len(eeg)) if i != k)
        Xty = sum(xty[i] for i in range(len(eeg)) if i != k)
        w = np.linalg.solve(XtX + 0.1 * np.trace(XtX) / len(XtX) * np.eye(len(XtX)), Xty)
        p, y = run.lagged(eeg[k], run.LAGS_DEC) @ w, env[k]
        dec_r.append(float(np.corrcoef(p, y)[0, 1]))
        pu, yu = resample_poly(p, run.UP, 1), resample_poly(y, run.UP, 1)
        for ws in run.WINS_S:
            c, t = run.window_curves(pu, yu, ws)
            out[f"dec{ws}_curves_{k}"], out[f"dec{ws}_t_{k}"] = c, t
    np.savez(path + ".tmp.npz", stories=np.arange(len(recs)), dec_r=dec_r, dnn_lags=run.LAGS_DNN,
             shifts_ms=run.SHIFTS / (run.FS * run.UP) * 1e3, **out)
    os.replace(path + ".tmp.npz", path)
    print(f"weissbart2019 sub {SUB} inj {INJ:g}: done, r {np.mean(dec_r):.3f}", flush=True)


if __name__ == "__main__":
    main()
