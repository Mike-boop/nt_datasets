"""Summarise peng2026_dnn.py caches: pooled DNN offset per onset group, and early vs late trials within runs, for the
corrected onsets and for the shipped (authors') onsets (curve shifted by onset_minus_authors).
Usage: peng2026_dnn_plot.py <dnn dir>"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository
from cnsp_datasets.align.scan import peak_offset  # noqa: E402

FS, MAXLAG = 128, 64
LAGS = np.arange(-MAXLAG, MAXLAG + 1)
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{d}/cache/*.npz")):
    z = np.load(f)
    sub = int(f.split("sub-")[1][:2])
    rows.append(dict(sub=sub, n=int(z["n"]), curve=z["curve"], onset=float(z["onset_s"]), shift=float(z["shift_ms"]),
                     scene=str(z["scene"]), group="sub-01..08 (log)" if sub <= 8 else "sub-09..30 (markers)"))


def curve(r, version):
    """Lag curve for the corrected onsets, or shifted to the authors' onsets (peak moves by -shift)."""
    if version == "corrected":
        return r["curve"]
    return np.interp(LAGS + r["shift"] * FS / 1e3, LAGS, r["curve"], left=np.nan, right=np.nan)


def pooled(sel, version, boot=200):
    """Offset (ms) of the subject-averaged curve, with a subject bootstrap 95% CI."""
    subs = sorted({r["sub"] for r in sel})
    per = np.array([np.nanmean([curve(r, version) for r in sel if r["sub"] == s], 0) for s in subs])
    off = lambda c: 1e3 * (LAGS[0] + peak_offset(np.nan_to_num(c, nan=np.nanmin(c)))) / FS  # noqa: E731
    rng = np.random.default_rng(0)
    b = [off(per[rng.integers(0, len(subs), len(subs))].mean(0)) for _ in range(boot)]
    return off(per.mean(0)), np.percentile(b, [2.5, 97.5]).tolist(), per.mean(0)


out = {}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for gi, grp in enumerate(["sub-01..08 (log)", "sub-09..30 (markers)"]):
    for version, ls in (("corrected", "-"), ("authors", "--")):
        sel = [r for r in rows if r["group"] == grp]
        o, ci, c = pooled(sel, version)
        out[f"{grp} {version}"] = dict(offset_ms=o, ci95=ci, n_trials=len(sel))
        ax[0].plot(1e3 * LAGS / FS, (c - np.nanmedian(c)) / (np.nanmax(c) - np.nanmedian(c)), ls, color=f"C{gi}",
                   label=f"{grp} {version}: {o:+.0f} ms")
        for part, keep in (("early", lambda r: r["onset"] < 500), ("late", lambda r: r["onset"] > 900)):
            o2, ci2, _ = pooled([r for r in sel if keep(r)], version)
            out[f"{grp} {version} {part}"] = dict(offset_ms=o2, ci95=ci2)
for i, (grp, version) in enumerate([(g, v) for g in ["sub-01..08 (log)", "sub-09..30 (markers)"]
                                    for v in ("corrected", "authors")]):
    e, la = out[f"{grp} {version} early"], out[f"{grp} {version} late"]
    for j, (k, v) in enumerate((("early", e), ("late", la))):
        ax[1].errorbar(i + 0.15 * (2 * j - 1), v["offset_ms"], yerr=[[v["offset_ms"] - v["ci95"][0]],
                       [v["ci95"][1] - v["offset_ms"]]], fmt="o", color="C0" if k == "early" else "C3", capsize=3,
                       label=k if i == 0 else None)
ax[1].set_xticks(range(4), ["01-08 corr", "01-08 authors", "09-30 corr", "09-30 authors"])
ax[1].set(ylabel="DNN offset (ms; - = EEG late)", title="early (onset < 500 s) vs late (> 900 s) trials in a run")
ax[1].legend()
for s in ("restaurant", "tv", "meeting"):
    o, ci, c = pooled([r for r in rows if r["scene"] == s], "corrected")
    out[f"scene {s}"] = dict(offset_ms=o, ci95=ci)
    ax[2].plot(1e3 * LAGS / FS, c, label=f"{s}: {o:+.0f} ms")
o, ci, _ = pooled(rows, "corrected")
out["all corrected"] = dict(offset_ms=o, ci95=ci, n_trials=len(rows), n_subjects=len({r["sub"] for r in rows}))
ax[2].set(xlabel="lag (ms)", ylabel="classifier score", title="per scene (corrected onsets)")
ax[0].set(xlabel="lag (ms; - = EEG late vs accou2023)", ylabel="score (scaled)", title="pooled lag scans")
for a in (ax[0], ax[2]):
    a.axvline(0, color="k", lw=0.5)
    a.legend(fontsize=7)
fig.suptitle("peng2026: accou2023 DNN lag scans (binaural mixture envelope)")
fig.tight_layout()
fig.savefig(f"{d}/dnn_offsets.png", dpi=120)
print(json.dumps(out, indent=1))
json.dump(out, open(f"{d}/summary.json", "w"), indent=1)
