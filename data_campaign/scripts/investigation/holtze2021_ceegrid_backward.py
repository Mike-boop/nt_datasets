"""holtze2021 backward model, lag sweep, AAD and latency TRFs (method of herrmann2025_backward.py /
harshaiyahav2025_backward.py) on the standardised (FlatSinkV1) data. Cache per subject (resumable).

Per subject: EEG (47 scalp channels, average reference; repo load_neural), resampled to 64 Hz (repo resampled),
0.5-8 Hz, z-scored; stimuli = repo stimulus_feature(.., 'low', 64) of the dry narrative audio (Hilbert envelope ->
64 Hz), 0.5-8 Hz, z-scored; the authors' 500 Hz onset envelope resampled the same way (repo ResampleStimulus).
Leave-one-block-out ridge backward decoders, lags 0-250 ms, lambda 0.1 x mean eigenvalue, trained separately on
  att: attended audio envelope    ign: ignored audio envelope    envauth: attended authors' onset envelope
Per held-out block: r; nulls with the decoder fixed: 50 circular shifts of the target (>= 5 s from 0) and the 8
envelopes of the other blocks (both stories; np.resize to the block length), each at 5 random circular shifts
(40 samples; 8 alone cap p at 1/9), as mismatched stimuli; lag sweep r vs
a global circular shift -1..+1 s in 1-sample steps (positive = stimulus delayed), r over the block minus 100 samples
at each end.
AAD: attended decoder on the held-out block, non-overlapping 10/30/60 s windows, correct if r(pred, attended) >
r(pred, ignored). Also the label-free check: r_att (attended decoder vs attended) against r_ign (ignored decoder vs
ignored) per block.
Latency TRFs: forward TRF (repo models.forward_trf, alpha 1), 128 Hz, 1-15 Hz, lags -200..600 ms, of the attended and
the ignored envelope, all 47 channels (GFP and central cluster E01 + E21..E26), summed per condition.
v2: only records of <ns_type> (eeg = scalp, around-ear-eeg = cEEGrid; average reference over that file's eeg
channels minus bads); cEEGrid: TRF GFP only, no authors' envelope (envauth) model.
Usage: backward.py <standardised> <out> <ns_type>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import zscore

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate import group_by_subject  # noqa: E402
from cnsp_datasets.validate.load import load_neural, resampled, stimulus_feature  # noqa: E402
from cnsp_datasets.validate.models import autocorr, forward_trf, xcorr  # noqa: E402

std, out, NS = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
FS, FS_T = 64, 128
LAGS = np.arange(0, 17)  # 0-250 ms
SHIFTS = np.arange(-64, 65)  # +-1 s
TLAGS = np.arange(round(-0.2 * FS_T), round(0.6 * FS_T) + 1)
CENTRAL = ["E01", "E21", "E22", "E23", "E24", "E25", "E26"]
WINDOWS_S = (10, 30, 60)
sos = butter(4, [0.5, 8], "bandpass", fs=FS, output="sos")
sos_t = butter(4, [1, 15], "bandpass", fs=FS_T, output="sos")


def lagged(x, lags):
    n, c = x.shape
    X = np.zeros((n, c * len(lags)))
    for i, l in enumerate(lags):
        X[: n - l, i * c:(i + 1) * c] = x[l:]
    return X


def fit(Xs, ys, lam):
    XtX = sum(X.T @ X for X in Xs)
    Xty = sum(X.T @ y for X, y in zip(Xs, ys))
    return np.linalg.solve(XtX + lam * np.trace(XtX) / XtX.shape[0] * np.eye(XtX.shape[0]), Xty)


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def prep(s, n):
    return zscore(sosfiltfilt(sos, s)[:n])


def union_bads(recs):
    """Mark each subject's bads of any trial as bad in all its trials (the models need one channel set)."""
    bads = set().union(*(r.neural_data_fn().info["bads"] for r in recs))
    for r in recs:
        def fn(f=r.neural_data_fn):
            raw = f()
            raw.info["bads"] = sorted(set(raw.info["bads"]) | bads)
            return raw
        r.neural_data_fn = fn
    return sorted(bads)


subjects = group_by_subject([t for t in open_source(std, assume_first_attended=True).iter_trials() if t.ns_type == NS])
bads_used = {sub: union_bads(rs) for sub, rs in subjects.items()}
cache = {}
for sub, trials in subjects.items():
    cf = f"{out}/S{sub:03d}.json"
    if os.path.exists(cf):
        continue
    rng = np.random.default_rng(sub)
    eeg, att, ign, env, names, info = [], [], [], [], [], []
    tacc, txc = {}, {}
    for t in trials:
        raw = load_neural(t, "eeg", "average")
        d = json.loads(raw.info["description"])
        x, _ = resampled(raw, FS)
        x = zscore(sosfiltfilt(sos, x, axis=-1), axis=-1).T
        sa = next(s for s in t.stimulus if s.is_attended and s.feature_name == "audio")
        su = next(s for s in t.stimulus if not s.is_attended and s.feature_name == "audio")
        a, u = stimulus_feature(sa, "low", FS, cache), stimulus_feature(su, "low", FS, cache)
        n = min(len(x), len(a), len(u))
        eeg.append(x[:n]); att.append(prep(a, n)); ign.append(prep(u, n))
        names.append((sa.name, su.name))
        cond = t.condition.split("-", 2)[2]
        info.append(dict(trial=t.trial, block=d["block"], condition=cond, n_s=n / FS))
        # latency TRFs, 128 Hz, 1-15 Hz, all channels
        xt, _ = resampled(raw, FS_T)
        xt = sosfiltfilt(sos_t, xt, axis=-1)
        for role, st in (("att", sa), ("ign", su)):
            s = stimulus_feature(st, "low", FS_T, cache)
            nt = min(xt.shape[1], len(s))
            s = zscore(sosfiltfilt(sos_t, s)[:nt])
            key = f"{role}_{cond}"
            tacc[key] = tacc.get(key, 0) + autocorr(s, len(TLAGS))
            txc[key] = txc.get(key, 0) + xcorr(zscore(xt[:, :nt], axis=-1), s, TLAGS, [0])[0]
        ch_names = raw.ch_names
        del raw, xt
    Xs = [lagged(x, LAGS) for x in eeg]
    K = len(Xs)
    res = dict(subject=sub, incl=d.get("incl"), attended_side=d["attended_side"], condition_order=d.get("condition_order"),
               original_id=d.get("original_id"), half="jaeger" if sub >= 100 else "holtze",
               trials=info, shifts_s=(SHIFTS / FS).tolist(), trf_lags_s=(TLAGS / FS_T).tolist())
    for role, ys in (("att", att), ("ign", ign)):
        rr = dict(r=[], null_circ=[], null_mismatch=[], sweep=[])
        if role == "att":
            rr.update(r_on_ign=[], aad={str(w): [] for w in WINDOWS_S})
        for k in range(K):
            tr = [i for i in range(K) if i != k]
            w = fit([Xs[i] for i in tr], [ys[i] for i in tr], 1e-1)
            p, y = Xs[k] @ w, ys[k]
            n = len(y)
            rr["r"].append(r(p, y))
            rr["null_circ"].append([r(p, np.roll(y, s)) for s in rng.integers(5 * FS, n - 5 * FS, 50)])
            mm = [z[i] for i in tr for z in (att, ign)]  # both stories of the other blocks
            rr["null_mismatch"].append([r(p, np.roll(np.resize(m, n), sh)) for m in mm  # 8 x 5 random shifts
                                        for sh in rng.integers(0, n, 5)])
            rr["sweep"].append([r(p[100:-100], np.roll(y, s)[100:-100]) for s in SHIFTS])
            if role == "att":
                rr["r_on_ign"].append(r(p, ign[k]))
                for wl in WINDOWS_S:
                    L = wl * FS
                    rr["aad"][str(wl)].append([[r(p[j:j + L], att[k][j:j + L]), r(p[j:j + L], ign[k][j:j + L])]
                                               for j in range(0, n - L + 1, L)])
        res[role] = rr
    ci = [ch_names.index(c) for c in CENTRAL if c in ch_names]
    res["trf"] = {}
    for key in tacc:
        w = forward_trf(tacc[key], txc[key], 1.0)  # (C, L)
        res["trf"][key] = dict(gfp=np.sqrt((w ** 2).mean(0)).tolist(), central=w[ci].mean(0).tolist() if ci else None,
                                channels=w.tolist() if not ci else None)
    res["ch_names"] = ch_names
    json.dump(res, open(cf + ".tmp", "w"))
    os.replace(cf + ".tmp", cf)
    aad30 = np.mean([a > b for blk in res["att"]["aad"]["30"] for a, b in blk])
    print(sub, f"r_att {np.mean(res['att']['r']):.3f} r_ign {np.mean(res['ign']['r']):.3f} "
               f"aad30 {aad30:.2f}", flush=True)
print("=== done", flush=True)
