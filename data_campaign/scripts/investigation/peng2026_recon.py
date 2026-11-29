"""Reconstruct sub-01..09 onsets from Net Station log arrival times; calibrate and test on sub-10..30 (LOSO) and sub-09.

Model: arrival (Mac log s since START) = (1 + eps) * (OnsetTime + c) + L, onset = OnsetTime + c (E-Prime clock ~ amp
clock, as for the sub-10+ ECI markers). eps, L per run type from sub-10..30 (markers = events.tsv onsets).
"""
import sys
import re
import glob
import mne
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

X, OUT = sys.argv[1], sys.argv[2]
TS = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d{3})\.(\d{3}):")


def ts(m):
    h, mi, s, ms, us = map(int, m.groups())
    return h * 3600 + mi * 60 + s + ms / 1e3 + us / 1e6


def arrivals(mff):
    """TBEG eventData arrival times (s since EEG START) and their E-Prime payload (s)."""
    lines = open(glob.glob(f"{mff}/log_*.txt")[0], encoding="utf-8", errors="ignore").read().splitlines()
    start = next(ts(TS.match(ln)) for ln in lines if "EEG START RECORDING" in ln)
    out = [(ts(TS.match(ln)) - start, int(re.search(r"eventData: (\d+) \+", ln).group(1)) / 1e6)
           for ln in lines if "PLTECIEvents:eventData" in ln and ln.rstrip().split(":")[-1].startswith(" TBEG")]
    return np.array(out)


def match(t_ep, arr, lat):
    """Arrival nearest to each E-Prime onset after removing the run's dominant offset (as the authors' histogram)."""
    d = (arr[:, None] - t_ep[None, :]).ravel()
    h, e = np.histogram(d, np.arange(d.min(), d.max() + 0.1, 0.1))
    off = e[np.argmax(h)] + 0.05
    idx = [np.argmin(np.abs(arr - (t + off))) for t in t_ep]
    ok = np.abs(arr[idx] - (t_ep + off)) < 0.5
    return np.array(idx), ok


rows = []
for mff in sorted(glob.glob(f"{X}/sub-*/eeg/*_eeg.mff")):
    sub, run = int(mff.split("sub-")[1][:2]), int(mff.split("_run-")[1][:2])
    ev = pd.read_csv(mff.replace("_eeg.mff", "_events.tsv"), sep="\t")
    t_ep = ev["SoundOut1.OnsetTime"].values / 1000
    a = arrivals(mff)
    idx, ok = match(t_ep, a[:, 0], None)
    raw = mne.io.read_raw_egi(mff, verbose="error")
    tb = raw.annotations.onset[raw.annotations.description == "TBEG"]
    for i, (t, o) in enumerate(zip(t_ep, ev.onset)):
        mk = tb[np.argmin(np.abs(tb - o))] if len(tb) else np.nan
        rows.append(dict(sub=sub, run=run, trial=i, t_ep=t, onset_authors=o, arrival=a[idx[i], 0] if ok[i] else np.nan,
                         payload=a[idx[i], 1] if ok[i] else np.nan, mff_tbeg=mk))
df = pd.DataFrame(rows)
df["grp"] = np.where(df["sub"] < 10, "A", "B")
B = df[df.grp == "B"].copy()


def calib(d):
    """eps and L per run from arrival vs marker (sub-10+), then the median over runs."""
    out = {}
    for run, g in d.groupby("run"):
        fits = [np.polyfit(x.onset_authors, x.arrival, 1) for _, x in g.groupby("sub") if x.arrival.notna().sum() > 2]
        fits = np.array([f for f in fits])
        out[run] = (np.median(fits[:, 0]) - 1, np.median(fits[:, 1]))
    return out


def predict(g, eps, lat):
    """Onsets on the E-Prime clock with the run offset c from the arrivals."""
    c = np.nanmedian((g.arrival - lat) / (1 + eps) - g.t_ep)
    return g.t_ep + c


cal = calib(B)
print("calibration (eps ppm, L ms):", {k: (round(v[0] * 1e6, 1), round(v[1] * 1e3, 1)) for k, v in cal.items()})
# LOSO on sub-10..30
err = []
for s in B["sub"].unique():
    c = calib(B[B["sub"] != s])
    for run, g in B[B["sub"] == s].groupby("run"):
        err.append(pd.DataFrame(dict(sub=s, run=run, t=g.onset_authors, err_ms=(predict(g, *c[run]) - g.onset_authors) * 1e3)))
err = pd.concat(err)
print("LOSO sub-10..30 error ms: mean %.1f std %.1f MAE %.1f max %.1f" % (
    err.err_ms.mean(), err.err_ms.std(), err.err_ms.abs().mean(), err.err_ms.abs().max()))
print(err.groupby("run").err_ms.agg(["mean", "std"]).round(1))
# Group A reconstruction
A = df[df.grp == "A"].copy()
A["onset_recon"] = np.nan
for (s, run), g in A.groupby(["sub", "run"]):
    A.loc[g.index, "onset_recon"] = predict(g, *cal[run])
A["recon_minus_authors_ms"] = (A.onset_recon - A.onset_authors) * 1e3
A["authors_minus_mff_ms"] = (A.onset_authors - A.mff_tbeg) * 1e3
A["recon_minus_mff_ms"] = (A.onset_recon - A.mff_tbeg) * 1e3
pd.set_option("display.width", 200, "display.max_rows", 400)
print(A.groupby(["sub", "run"]).recon_minus_authors_ms.agg(["first", "last", "min", "max"]).round(1))
v = A[(A["sub"] == 9) & (np.abs(A.authors_minus_mff_ms) < 500)]
print("sub-09 trials with a valid MFF TBEG:")
print(v[["run", "trial", "t_ep", "authors_minus_mff_ms", "recon_minus_mff_ms"]].round(1).to_string())
df.to_csv(f"{OUT}/onsets_all.csv", index=False)
A[["sub", "run", "trial", "t_ep", "onset_authors", "onset_recon", "arrival", "mff_tbeg"]].to_csv(
    f"{OUT}/onsets_sub01-09.csv", index=False)
err.to_csv(f"{OUT}/loso_sub10-30.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for s, g in A.groupby("sub"):
    ax[0].plot(g.onset_authors, g.recon_minus_authors_ms, "o-", ms=3, label=f"sub-{s:02d}")
ax[0].set(xlabel="trial onset in run (s)", ylabel="reconstructed - authors (ms)", title="sub-01..09: log reconstruction vs shipped")
ax[0].legend(fontsize=7, ncol=3)
ax[1].scatter(err.t, err.err_ms, s=6)
ax[1].set(xlabel="trial onset in run (s)", ylabel="predicted - ECI marker (ms)", title="LOSO on sub-10..30 (same method)")
ax[2].plot(v.t_ep, v.authors_minus_mff_ms, "o", label="authors - MFF TBEG")
ax[2].plot(v.t_ep, v.recon_minus_mff_ms, "s", label="reconstruction - MFF TBEG")
ax[2].set(xlabel="E-Prime time (s)", ylabel="ms", title="sub-09 trials with a valid MFF marker")
ax[2].legend()
for a_ in ax:
    a_.axhline(0, color="k", lw=0.5)
fig.tight_layout()
fig.savefig(f"{OUT}/onset_reconstruction_sub01-09.png", dpi=120)
