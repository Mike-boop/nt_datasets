"""
Extra time at the joins between concatenated CGN files in bentum2023? Plots for review (no correction applied).

Only st_sample / et_sample are measured. fid_st / fid_et are nominal: each file's wav duration rounded to whole ms,
with gaps of exactly 0 or 900 ms. Block duration can therefore be taken as
    nominal = fid_et[-1] - fid_st[0]                (sum of rounded file durations + gaps; what drift.py uses)
    exact   = sum of wav durations + gaps           (what the adaptor actually concatenates)
and the end discrepancy e = (et_sample - st_sample) - duration is modelled per block as
    e = c + drift_rec * duration + k * joins        (one drift per recording; c fixed at -1.18 unless stated)
Usage: join_delay.py <out_dir>    (writes blocks.csv and join_delay.png)
"""
import glob
import os
import sys
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402
from cnsp_datasets.datasets.bentum2023.adaptor import Bentum2023Adapter  # noqa: E402

out = sys.argv[1]
INK, MUTED, BLUE, ORANGE, GREEN = "#52514e", "#a3a29c", "#2a78d6", "#eb6834", "#3a9a5b"
A = Bentum2023Adapter(str(paths.R.parents[1] / "bentum2023/downloaded"), drift_correction=None)
index = A._get_audio_index("CGN")
sp = lambda v: [x for x in v.split(",") if x and x != "NA"]  # noqa: E731
wav_ms = {}


def wdur(f):
    if f not in wav_ms:
        w = wave.open(index[f])
        wav_ms[f] = w.getnframes() / w.getframerate() * 1000
    return wav_ms[f]


rows = []
for p in glob.glob(os.path.join(A.root, "**", "blocks.xml"), recursive=True):
    for b in A._read_xml_list(p):
        s, e = [int(v) for v in sp(b["fid_st"])], [int(v) for v in sp(b["fid_et"])]
        if not s or not e or not b["et_sample"] or b["corpus"] != "CGN":
            continue
        gaps = np.array(s[1:]) - np.array(e[:-1])
        rows.append(dict(recording=b["vhdr_fn"], fids=b["fids"], joins=len(s) - 1,
                         nominal=e[-1] - s[0], exact=sum(wdur(f) for f in sp(b["fids"])) + gaps.sum(),
                         measured=int(b["et_sample"]) - int(b["st_sample"])))
d = pd.DataFrame(rows)
d["cond"] = np.where(d.recording.str.contains("_k"), "news", "story")
d["rounding"] = d.nominal - d.exact
for v in ("nominal", "exact"):
    d[f"e_{v}"] = d.measured - d[v]
    d[f"centred_{v}"] = d[f"e_{v}"] - d.groupby("recording")[f"e_{v}"].transform("mean")
d["joins_centred"] = d.joins - d.groupby("recording").joins.transform("mean")
d.to_csv(f"{out}/blocks.csv", index=False)


def fit(x, version, terms, c=-1.18):
    recs = sorted(x.recording.unique())
    X = np.zeros((len(x), len(recs) + len(terms)))
    X[np.arange(len(x)), [recs.index(r) for r in x.recording]] = x[version]
    for i, t in enumerate(terms):
        X[:, len(recs) + i] = x[t]
    y = x[f"e_{version}"].to_numpy(float) - (c or 0)
    if c is None:
        X = np.c_[X, np.ones(len(x))]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = res @ res / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    return beta[len(recs):len(recs) + len(terms)], se[len(recs):len(recs) + len(terms)], res, beta[:len(recs)]


est = {}
for v in ("nominal", "exact"):
    k, se, res0, drift0 = fit(d, v, [])
    k1, se1, res1, drift1 = fit(d, v, ["joins"])
    kf, sef, _, _ = fit(d, v, ["joins"], c=None)
    kn, sen, _, _ = fit(d[d.cond == "news"].reset_index(drop=True), v, ["joins"])
    est[v] = {"all CGN, c fixed": (k1[0], se1[0]), "all CGN, c free": (kf[0], sef[0]), "news only": (kn[0], sen[0])}
    print(f"{v:8s}: per join {k1[0]:+.3f} +/- {se1[0]:.3f} (c free {kf[0]:+.3f}, news {kn[0]:+.3f}) ms; residual SD "
          f"{res0.std():.2f} -> {res1.std():.2f} ms; median drift {np.median(drift0) * 1e6:.1f} -> {np.median(drift1) * 1e6:.1f} ppm")
news = d[d.cond == "news"]
stim = news.groupby("fids").agg(joins=("joins", "first"), rounding=("rounding", "first"), n=("joins", "size"),
                                nominal=("centred_nominal", "mean"), exact=("centred_exact", "mean"))
print(f"news stimuli: corr(mean centred discrepancy, -rounding) {np.corrcoef(stim.nominal, -stim.rounding)[0, 1]:.2f}; "
      f"between-stimulus SD {stim.nominal.std():.2f} -> {stim.exact.std():.2f} ms")

fig, axs = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
rng = np.random.default_rng(0)

ax = axs[0, 0]
ax.scatter(-stim.rounding, stim.nominal, s=40, color=BLUE, zorder=3)
lim = np.array([-2.5, 2.5])
ax.plot(lim, lim, color=ORANGE, linewidth=1.5, label="identity: offset = rounding error")
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.set_xlabel("exact - nominal duration of the stimulus (ms): rounding of its files' durations", color=INK)
ax.set_ylabel("end discrepancy vs nominal duration (ms),\nmean over ~48 subjects, centred per recording", color=INK)
ax.set_title(f"A. Each news stimulus ({len(stim)}) has its own end offset: the XML's ms rounding "
             f"(r = {np.corrcoef(stim.nominal, -stim.rounding)[0, 1]:.2f})", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axs[0, 1]
for v, col, dx in (("nominal", MUTED, -0.15), ("exact", BLUE, 0.15)):
    g = news.groupby(news.joins_centred.round()).agg(m=(f"centred_{v}", "mean"), s=(f"centred_{v}", "sem"), n=("joins", "size"))
    g = g[g.n >= 20]
    slope = np.polyfit(news.joins_centred, news[f"centred_{v}"], 1)[0]
    ax.errorbar(g.index + dx, g.m, yerr=1.96 * g.s, fmt="o", color=col, capsize=3,
                label=f"{v} durations: slope {slope:+.2f} ms/join")
    xs = np.array([news.joins_centred.min(), news.joins_centred.max()])
    ax.plot(xs, slope * xs, color=col, linewidth=1.5)
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.set_xlabel("joins, relative to the recording's mean (news blocks, all ~255 s)", color=INK)
ax.set_ylabel("end discrepancy, centred per recording (ms)", color=INK)
ax.set_title("B. Within recordings: more joins -> later end marker? (mean, 95% CI)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axs[1, 0]
names = list(est["nominal"])
y = np.arange(len(names))[::-1]
for v, col, dy in (("nominal", MUTED, 0.12), ("exact", BLUE, -0.12)):
    k = np.array([est[v][n][0] for n in names])
    se = np.array([est[v][n][1] for n in names])
    ax.errorbar(k, y + dy, xerr=1.96 * se, fmt="o", color=col, capsize=3, label=f"{v} durations")
ax.axvline(0, color=INK, linewidth=0.8)
ax.axvline(1 / 16, color=MUTED, linewidth=1.2, linestyle="--")
ax.text(1 / 16, y.min() - 0.45, " 1 audio sample (16 kHz)", color=MUTED, fontsize=8)
ax.set_yticks(y, names, fontsize=9)
ax.set_xlabel("extra time per join (ms), 95% CI", color=INK)
ax.set_title("C. Per-join estimate, drift model with a join term", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="lower right")

ax = axs[1, 1]
for v, col, dx in (("nominal", MUTED, -0.15), ("exact", BLUE, 0.15)):
    _, _, res, _ = fit(d, v, [])
    g = pd.Series(res).groupby(d.joins).agg(["mean", "sem", "size"])
    g = g[g["size"] >= 20]
    ax.errorbar(g.index + dx, g["mean"], yerr=1.96 * g["sem"], fmt="o", color=col, capsize=3,
                label=f"{v} durations (residual SD {res.std():.2f} ms)")
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.set_xlabel("joins in the block (stories: 0-1, gap 0 ms; news: 9-14, gaps 900 ms)", color=INK)
ax.set_ylabel("residual of the drift-only model (ms)", color=INK)
ax.set_title("D. Drift-only model (as drift.py): what is left, by number of joins", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

for a in axs.flat:
    a.grid(alpha=0.25, linewidth=0.5)
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("bentum2023 CGN blocks: extra time at file joins, or rounding of the nominal durations? (end markers only)",
             x=0.01, ha="left", fontsize=12)
fig.savefig(f"{out}/join_delay.png", dpi=120)
