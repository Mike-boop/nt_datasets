"""
diliberto2023 BAD-FIT investigation (2026-11-28): per age group (4mo, 7mo, 11mo, adults; the validator pools an
infant's three sessions into one model), regressors (shipped envelope = Sgram band sum; the authors' half-wave
rectified envelope derivative; the video's visual motion, from dataStim.mat, not standardised), r vs shift, wide TRF
GFP vs null, mapping test, and for adults (and each age) the multichannel match against fuglsang2018 (0.5-8 Hz TRF,
interpolated onto the 50 Hz lag grid; channels paired by position). Also the stimulus side: envelope
autocorrelation and the visual-motion vs envelope cross-correlation per rhyme (does the picture lead the sound?).

    python -I diliberto2023_inv.py [shift|match|stim|all]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

import inv_lib as L  # noqa: E402
import shift_feats  # noqa: E402

D = "diliberto2023"
OUT = L.R / D / "investigation"
STIM = L.R / D / "run2/download/eegCND/dataStim.mat"
FS = 50
_STIM = {}


def stim_mat():
    if not _STIM:
        st = sio.loadmat(STIM, simplify_cells=True)["stim"]
        for k in range(18):
            _STIM[f"rhyme{k + 1:02d}"] = dict(sgram=np.asarray(st["data"][0][k], float),
                                               d=np.asarray(st["data"][1][k], float),
                                               vis=np.asarray(st["data"][3][k], float))
    return _STIM


def load_aug(dataset, cache="cache"):
    """Cache with extra regressors appended to env_raw: [envelope, envelope derivative (HWR), visual motion]."""
    sm = stim_mat()
    for sub in _orig_load(dataset, cache):
        for t in sub["trials"]:
            s = sm[t["stim_names"][0]]
            t["env_raw"] = list(t["env_raw"][:1]) + [np.clip(s["d"], 0, None).astype(np.float32),
                                                     s["vis"].astype(np.float32)]
        yield sub


_orig_load = L.load_cache


def shift():
    feats = {"envelope": lambda t: (0, 0.0), "env_deriv_hwr": lambda t: (1, 0.0), "visual_motion": lambda t: (2, 0.0)}
    shift_feats.L.load_cache = load_aug
    shift_feats.run(D, feats, lambda s, t: t["condition"], max_shift=1.0, n_null=50)


def match():
    """Group TRFs (envelope, 0.5-8 Hz, 50 Hz) vs fuglsang2018 per subject x age and pooled per age."""
    rng = np.random.default_rng(0)
    M = 0.3
    win = (-0.05, 0.3)
    lags_s = (-0.2 - M, 0.6 + M)
    rchs, rlags, rtrfs = L.reference("cache", (0.5, 8.0), lags_s, 0, fs_out=FS)
    ref = np.mean(list(rtrfs.values()), 0)
    rpos = L.electrodes(L.REF)
    tpos = L.electrodes(D)
    lags = L.lag_idx(lags_s, FS)
    res = dict(subjects=[], pooled={}, calibration_loso_s=L.loso_calibration(rchs, rlags, rtrfs, win, M, FS))
    pooled, grand = {}, {}
    for sub in load_aug(D):
        by = {}
        for t in sub["trials"]:
            by.setdefault(t["condition"], []).append(t)
        for cond, trials in by.items():
            chs = trials[0]["ch_names"]
            pairs = L.channel_pairs(chs, tpos, rchs, rpos)
            for k, feat in enumerate(["envelope", "env_deriv_hwr"]):
                st = [L.stats(*L.prep(t, k, (0.5, 8.0)), lags) for t in trials]
                m, d, c = L.boot_match(st, lags, pairs, ref, rlags, win, M, FS, rng, n_boot=100)
                res["subjects"].append(dict(subject=sub["subject"], age=cond, feature=feat, n_trials=len(st), **m))
                pooled.setdefault((cond, feat), []).extend(st)
                trf = L.solve(st)
                grand.setdefault((cond, feat), []).append(trf)
    for (cond, feat), st in pooled.items():
        m, d, c = L.boot_match(st, lags, pairs, ref, rlags, win, M, FS, rng, n_boot=100)
        res["pooled"][f"{cond}/{feat}"] = m
        print(cond, feat, round(1e3 * m["peak_s"]), m["ci"] and [round(1e3 * v) for v in m["ci"]],
              round(m["peak_r"], 2), round(m["r_at0"], 2), flush=True)
    (OUT / "match.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(OUT / "match.npz", lags=lags, rlags=rlags, ref=ref, rchs=np.array(rchs),
                        pairs=np.array(pairs), chs=np.array(chs),
                        **{f"grand/{c}/{f}": np.mean(v, 0) for (c, f), v in grand.items()})


def stim():
    """Envelope autocorrelation, and visual motion vs envelope cross-correlation (lag of the peak, + = picture first)."""
    sm = stim_mat()
    from cnsp_datasets.validate.load import bandpass
    from scipy.stats import zscore
    lags = np.arange(-50, 51)
    out = {}
    acs, xcs = [], []
    for name, s in sm.items():
        env = zscore(bandpass(s["sgram"].sum(1), (0.5, 8.0), FS))
        vis = zscore(bandpass(s["vis"], (0.5, 8.0), FS))
        n = len(env)
        ac = np.array([np.dot(env[max(0, -k):n - max(0, k)], env[max(0, k):n - max(0, -k)]) / n for k in lags])
        # xc[k] = corr(vis(t), env(t + k)): peak at k > 0 means the visual signal leads the sound by k samples
        xc = np.array([np.dot(vis[max(0, -k):n - max(0, k)], env[max(0, k):n - max(0, -k)]) / n for k in lags])
        acs.append(ac)
        xcs.append(xc)
        out[name] = dict(dur_s=n / FS, xc_peak_lag_s=float(lags[np.argmax(xc)] / FS), xc_peak=float(xc.max()),
                         ac_first_peak_s=float(lags[51:][np.argmax(ac[51 + 10:]) + 10] / FS))
    (OUT / "stim.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(OUT / "stim.npz", lags=lags / FS, ac=np.array(acs), xc=np.array(xcs))
    print(json.dumps(out, indent=0))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("stim", stim), ("match", match), ("shift", shift)):
        if what in (name, "all"):
            fn()
