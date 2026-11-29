"""Group the shipped envelopes (no-CamEQ version: woa for hi, the only one for nh) into canonical audio segments and
measure, per subject and trial, the lag of each envelope's content against its segment's reference (first member),
plus the leading silence. Masker delay = shipped t[0] (+ any content lag).
Usage: fuglsang2020_canonical.py <ds-eeg-snhl root> <timing_table.csv> <out.csv>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import os
import numpy as np
import pandas as pd
from pymatreader import read_mat
from scipy.signal import fftconvolve

root, tt, out = sys.argv[1:4]
d = pd.read_csv(tt)
ev = {}
for sub in d["sub"].unique():
    e = pd.read_csv(os.path.join(root, sub, "eeg", f"{sub}_task-selectiveattention_events.tsv"), sep="\t", dtype=str)
    if os.path.exists(os.path.join(root, sub, "eeg", f"{sub}_task-selectiveattention_run-2_events.tsv")):
        e = pd.concat([e, pd.read_csv(os.path.join(root, sub, "eeg", f"{sub}_task-selectiveattention_run-2_events.tsv"),
                                      sep="\t", dtype=str)])
    ev[sub] = e[e.type == "STATUS"]
rows = []
for sub, e in ev.items():
    for _, r in e[e.trigger_type.isin(["targetonset", "maskeronset"])].iterrows():
        f = r.stim_file_without_cambridge_eq
        x = read_mat(os.path.join(root, "derivatives/stimuli", f[:-4] + ".mat"))["dat"]
        rows.append(dict(sub=sub, role="target" if "target" in f else "masker", trial=int(f.split("/")[-1][1:4]),
                         talker=(r.attend_male_female[6:] if "target" in f else None), x=np.ravel(x["feat"]).astype(float),
                         t0=float(np.ravel(x["t"])[0])))
df = pd.DataFrame(rows)
# talker of the masker = the other talker of the trial
tal = {(r["sub"], r["trial"]): r["talker"] for _, r in df[df.role == "target"].iterrows()}
df.loc[df.role == "masker", "talker"] = [{"male": "female", "female": "male"}[tal[(s, t)]]
                                         for s, t in zip(df[df.role == "masker"]["sub"], df[df.role == "masker"].trial)]


def z(v):
    return (v - v.mean()) / v.std()


def match(a, b, maxlag=512 * 6):
    """Peak normalised xcorr of b against a over +-maxlag samples (first 20 s of b): (r, lag of b's content in a)."""
    w = z(b[:512 * 20])
    c = fftconvolve(z(a), w[::-1], mode="full") / len(w)
    lags = np.arange(-len(w) + 1, len(a))
    k = np.abs(lags) <= maxlag
    i = np.argmax(np.where(k, c, -np.inf))
    return float(c[i]), int(lags[i])


segs = []  # (talker, reference envelope)
seg_id, lag, rr = [], [], []
for _, r in df.iterrows():
    best = (0, None, 0)
    for j, (tk, ref) in enumerate(segs):
        if tk != r.talker:
            continue
        c, l = match(ref, r.x)
        if c > best[0]:
            best = (c, j, l)
    if best[0] > 0.95:
        seg_id.append(best[1]); lag.append(best[2]); rr.append(best[0])
    else:
        segs.append((r.talker, r.x)); seg_id.append(len(segs) - 1); lag.append(0); rr.append(1.0)
df["segment"], df["lag_samples"], df["r"] = seg_id, lag, rr
df["n"] = df.x.apply(len)
q = df.x.apply(lambda v: np.percentile(v, 5) + 0.15 * (np.percentile(v, 90) - np.percentile(v, 5)))
df["lead_silence_s"] = [np.argmax(v > t) / 512 for v, t in zip(df.x, q)]
df.drop(columns="x").to_csv(out, index=False)
print(len(segs), "segments;", df.groupby("role").segment.nunique().to_dict())
print("subjects per segment:", df.groupby("segment")["sub"].nunique().describe().to_dict())
print("match r:", df.r.describe().to_dict())
print("content lag (samples) by role:", df.groupby("role").lag_samples.describe())
print("lead silence by role:", df.groupby("role").lead_silence_s.describe())
