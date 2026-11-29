"""
Condition-label check for broderick2019_av (audio-only a / visual-only v / audiovisual av runs). The dataset ships
content-word timings only, so the checks use (1) the EEG at trial onset (auditory vs visual onset response),
(2) word-onset TRFs per condition with a mismatched-text null, (3) per-run classification against the other
subjects' condition templates, (4) the video mapping (run i of each condition = Stimuli/Run<i>) by EEG similarity
across subjects and conditions.

usage: python -I broderick2019_av_labels.py cache <standardised> <work>   # per-subject npz (resumable)
       python -I broderick2019_av_labels.py trf <work>                    # word-onset TRFs, mismatched-text null
       python -I broderick2019_av_labels.py onset <work>                  # onset responses, per-run classification
       python -I broderick2019_av_labels.py isc <work>                    # video-mapping matrices
Results go to <work>/*.npz / *.json.
"""
import json
import os
import re
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the checkout this script is in

COND = {"sin": "A", "V-natural": "V", "AV-sin": "AV"}
CONDS = ("A", "V", "AV")
FS = 64          # TRF / ISC rate
FS_ON = 128      # onset-response rate
ONSET_S = 1.5    # onset segment length
LAGS = (-0.2, 0.8)
ALPHA = 1e3      # ridge on standardised lagged design (stimulus is an impulse train)


# ------------------------------------------------------------------ cache

def words(textgrid: Path) -> np.ndarray:
    """Onsets (s) of the non-empty intervals of a long-format TextGrid."""
    txt = textgrid.read_text()
    iv = re.findall(r"xmin = ([\d.]+)\s+xmax = [\d.]+\s+text = \"([^\"]*)\"", txt)
    return np.array([float(a) for a, t in iv if t.strip()])


def cache(root: Path, work: Path):
    import pandas as pd
    from cnsp_datasets.reader import load_neural
    out = work / "cache"
    out.mkdir(parents=True, exist_ok=True)
    tg = root / "derivatives/cnsp_features/audio/textgrid"
    np.savez(work / "words.npz", **{p.stem: words(p) for p in sorted(tg.glob("Run*.TextGrid"))})
    for sub in sorted(root.glob("sub-*")):
        f = out / f"{sub.name}.npz"
        if f.exists():
            continue
        scans = pd.read_csv(next(sub.glob("ses-*/*_scans.tsv")), sep="\t")
        lf, on, cond, run, stim = [], [], [], [], []
        for _, row in scans.iterrows():
            vhdr = next(sub.glob("ses-*")) / row.filename
            ev = pd.read_csv(str(vhdr).replace("_eeg.vhdr", "_events.tsv"), sep="\t")
            raw = load_neural(vhdr, preload=True).pick("eeg")
            if raw.info["bads"]:
                raw.interpolate_bads(reset_bads=True, verbose="ERROR")
            raw.set_eeg_reference("average", verbose="ERROR")
            names = raw.ch_names
            pos = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
            o = raw.copy().filter(None, 20.0, verbose="ERROR").resample(FS_ON, verbose="ERROR").get_data()
            on.append(o[:, :int(ONSET_S * FS_ON)])
            x = raw.filter(1.0, 8.0, verbose="ERROR").resample(FS, verbose="ERROR").get_data()
            lf.append(x[:, :60 * FS])
            cond.append(COND[row.condition])
            run.append(int(row.trial))
            stim.append(str(ev.stim_name[ev.trial_type == "stimulus"].iloc[0]))
        np.savez(f, lf=np.array(lf, np.float32), onset=np.array(on, np.float32), cond=cond, run=run, stim=stim,
                 ch_names=names, pos=pos)
        print(sub.name, len(run), flush=True)


def load(work: Path):
    subs = []
    for f in sorted((work / "cache").glob("sub-*.npz")):
        d = dict(np.load(f))
        d["subject"] = f.stem
        subs.append(d)
    return subs


def zs(x, axis=-1):
    return (x - x.mean(axis, keepdims=True)) / (x.std(axis, keepdims=True) + 1e-20)


# ------------------------------------------------------------------ TRF

def impulses(onsets, n, fs=FS):
    s = np.zeros(n)
    i = np.round(onsets * fs).astype(int)
    s[i[(i >= 0) & (i < n)]] = 1.0
    return s


def lagged(s, fs=FS, lags=LAGS):
    ls = np.arange(int(round(lags[0] * fs)), int(round(lags[1] * fs)) + 1)
    X = np.zeros((len(s), len(ls)))
    for k, lag in enumerate(ls):
        if lag >= 0:
            X[lag:, k] = s[:len(s) - lag]
        else:
            X[:lag, k] = s[-lag:]
    return X, ls / fs


def fit(Xs, Ys, alpha=ALPHA):
    """Ridge TRF from lists of (time x lags) designs and (time x channels) EEG."""
    XtX = sum(X.T @ X for X in Xs)
    XtY = sum(X.T @ Y for X, Y in zip(Xs, Ys))
    return np.linalg.solve(XtX + alpha * np.eye(len(XtX)), XtY)


def colr(a, b):
    a = zs(a, 0)
    b = zs(b, 0)
    return (a * b).mean(0)


def trf(work: Path):
    """Per subject x condition: leave-one-run-out word-onset TRF; CV r (per channel) with the run's own text and
    with each of the 14 other texts (mismatch null); the TRF on all runs."""
    W = dict(np.load(work / "words.npz"))
    res = {}
    for d in load(work):
        n = d["lf"].shape[-1]
        Y = [zs(x, 1).T for x in d["lf"]]
        X = {k: zs(lagged(impulses(v, n))[0], 0) for k, v in W.items()}
        out = {}
        for c in CONDS:
            idx = [i for i in range(len(d["cond"])) if d["cond"][i] == c]
            stims = [str(d["stim"][i]) for i in idx]
            r_true, r_null = [], []
            for k, i in enumerate(idx):
                tr = [j for j in idx if j != i]
                w = fit([X[str(d["stim"][j])] for j in tr], [Y[j] for j in tr])
                r_true.append(colr(X[stims[k]] @ w, Y[i]))
                r_null.append([colr(X[s] @ w, Y[i]) for s in W if s != stims[k]])
            w_all = fit([X[s] for s in stims], [Y[i] for i in idx])
            out[c] = dict(r_true=np.array(r_true), r_null=np.array(r_null), w=w_all,
                          runs=np.array([int(d["run"][i]) for i in idx]))
        res[d["subject"]] = out
        print(d["subject"], {c: round(float(out[c]["r_true"].mean() - out[c]["r_null"].mean()), 4) for c in CONDS},
              flush=True)
    names = list(np.load(next((work / "cache").glob("sub-*.npz")))["ch_names"])
    lags = lagged(np.zeros(FS * 2))[1]
    np.savez(work / "trf.npz", subjects=list(res), ch_names=names, lags=lags,
             **{f"{s}|{c}|{k}": v for s, o in res.items() for c, oo in o.items() for k, v in oo.items()})


# ------------------------------------------------------------------ onset responses + per-run classification

def onset(work: Path):
    """Trial-onset responses (0-1.5 s, 0-20 Hz, first 16 ms as baseline) per subject and condition; each run is
    classified by correlation of its onset response (all channels x 0.05-0.5 s) and of its word-onset TRF
    prediction pattern with leave-one-subject-out condition templates."""
    subs = load(work)
    names = list(subs[0]["ch_names"])
    t = np.arange(int(ONSET_S * FS_ON)) / FS_ON
    on = np.array([d["onset"] - d["onset"][:, :, :2].mean(-1, keepdims=True) for d in subs])  # subj x run x ch x t
    cond = np.array([[str(c) for c in d["cond"]] for d in subs])
    win = (t >= 0.05) & (t <= 0.5)
    avg = {c: np.array([on[s][cond[s] == c].mean(0) for s in range(len(subs))]) for c in CONDS}
    pred, score = [], []
    for s in range(len(subs)):
        tmpl = {c: np.delete(avg[c], s, 0).mean(0)[:, win].ravel() for c in CONDS}
        ps, ss = [], []
        for i in range(on.shape[1]):
            v = on[s, i][:, win].ravel()
            rr = [np.corrcoef(v, tmpl[c])[0, 1] for c in CONDS]
            ps.append(CONDS[int(np.argmax(rr))])
            ss.append(rr)
        pred.append(ps)
        score.append(ss)
    pred = np.array(pred)
    conf = {c: {p: int(((cond == c) & (pred == p)).sum()) for p in CONDS} for c in CONDS}
    # per-subject classification on the condition means (15-run averages) against LOSO templates
    sub_pred = []
    for s in range(len(subs)):
        tmpl = {c: np.delete(avg[c], s, 0).mean(0)[:, win].ravel() for c in CONDS}
        sub_pred.append({c: [round(float(np.corrcoef(avg[c][s][:, win].ravel(), tmpl[k])[0, 1]), 3)
                             for k in CONDS] for c in CONDS})
    wrong = [(subs[s]["subject"], int(subs[s]["run"][i]), str(cond[s, i]), str(pred[s, i]))
             for s in range(len(subs)) for i in range(on.shape[1]) if pred[s, i] != cond[s, i]]
    np.savez(work / "onset.npz", t=t, ch_names=names, subjects=[d["subject"] for d in subs], cond=cond, pred=pred,
             score=np.array(score), **{f"avg_{c}": v for c, v in avg.items()})
    (work / "onset.json").write_text(json.dumps(dict(confusion=conf, misclassified=wrong, subject_means=dict(
        zip([d["subject"] for d in subs], sub_pred))), indent=1))
    print(json.dumps(conf), len(wrong), "misclassified runs")


# ------------------------------------------------------------------ video mapping (ISC)

def isc(work: Path):
    """For subject s, condition c, run with video i: r (mean over channels, 1-8 Hz, 64 Hz, first 2 s dropped)
    with the leave-one-out mean EEG of the other subjects for condition c', video j. Output M[s, c, c', i, j];
    per channel, D[s, c, c', i, ch] (same video) and O[s, c, c', ch] (mean over the other videos)."""
    subs = load(work)
    nv = 15
    data = {}
    for c in CONDS:
        arr = []
        for d in subs:
            idx = {int(str(d["stim"][i])[3:]): i for i in range(len(d["cond"])) if d["cond"][i] == c}
            arr.append(np.array([zs(d["lf"][idx[v + 1]][:, 2 * FS:]) for v in range(nv)], np.float32))
        data[c] = np.array(arr)  # subjects x video x ch x time
    n, nch, nt = len(subs), data["A"].shape[2], data["A"].shape[3]
    tot = {c: data[c].sum(0) for c in CONDS}
    M = np.zeros((n, 3, 3, nv, nv), np.float32)
    D = np.zeros((n, 3, 3, nv, nch), np.float32)
    O = np.zeros((n, 3, 3, nch), np.float32)
    off = ~np.eye(nv, dtype=bool)
    for s in range(n):
        for a, c in enumerate(CONDS):
            x = data[c][s]
            for b, c2 in enumerate(CONDS):
                g = zs((tot[c2] - data[c2][s]) / (n - 1)).astype(np.float32)
                P = np.einsum("ict,jct->ijc", x, g) / nt
                M[s, a, b] = P.mean(-1)
                D[s, a, b] = P[np.arange(nv), np.arange(nv)]
                O[s, a, b] = P[off].mean(0)
        print(subs[s]["subject"], flush=True)
    np.savez(work / "isc.npz", M=M, D=D, O=O, subjects=[d["subject"] for d in subs])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    cmds = {"cache": cache, "trf": trf, "onset": onset, "isc": isc}
    if len(sys.argv) < 3 or cmd not in cmds:
        sys.exit(__doc__)
    cmds[cmd](*(Path(a) for a in sys.argv[2:]))
