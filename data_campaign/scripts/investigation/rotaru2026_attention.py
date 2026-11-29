"""
rotaru2026: attended vs ignored forward models (0.5-8 Hz, 64 Hz, lags -0.2..0.6 s), all trials.

Attended envelope = left wav inside `attend/left` spans and right wav inside `attend/right` spans (ignored: the
other); SKIP s after each cued switch are left out of fit and score. Per subject-session, leave-one-trial-out over
all its trials; per-trial channel-mean prediction r (average reference, bads excluded), summarised per condition.
Also a lag sweep of the attended model (global stimulus shift). Writes attention.json, r-attended-vs-r-ignored.png.
usage: rotaru2026_attention.py <standardised dir> <out dir> [skip_s]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json
from collections import defaultdict

import matplotlib
import numpy as np
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate.load import bandpass, load_neural, resampled, stimulus_feature  # noqa: E402
from cnsp_datasets.validate.models import autocorr, convolve, corr, forward_trf, xcorr  # noqa: E402

FS, LAGS = 64, np.arange(round(-0.2 * 64), round(0.6 * 64) + 1)
SHIFTS = np.arange(-64, 65, 4)  # lag sweep, samples at 64 Hz (+-1 s)
CONDS = ["OL-CAL", "OL", "CLV", "CLA", "psCLA"]
std, out = sys.argv[1], sys.argv[2]
SKIP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
cache = {}


def zs(s):
    return (s - s.mean()) / s.std()


def labels(raw, n):
    """+1 attend left, -1 attend right, 0 left out (SKIP s after each switch), per 64-Hz sample."""
    lab = np.zeros(n)
    for i, a in enumerate(raw.annotations):
        skip = SKIP if i else 0.0
        i0, i1 = round((a["onset"] + skip) * FS), round((a["onset"] + a["duration"]) * FS)
        lab[i0:i1] = 1 if a["description"] == "attend/left" else -1
    return lab


def loo(neural, stims, masks, shifts=(0,)):
    """Leave-one-trial-out channel-mean prediction r per trial (rows) and shift (columns)."""
    stims = [s * m for s, m in zip(stims, masks)]
    ac = [autocorr(s, len(LAGS)) for s in stims]
    xc = [xcorr(x * m, s, LAGS, [0])[0] for x, s, m in zip(neural, stims, masks)]
    r = np.zeros((len(neural), len(shifts)))
    for i in range(len(neural)):
        tr = [j for j in range(len(neural)) if j != i]
        w = forward_trf(sum(ac[j] for j in tr), sum(xc[j] for j in tr), 1.0)
        m = masks[i] > 0
        for k, sh in enumerate(shifts):
            pred = convolve(np.roll(stims[i], sh), w, LAGS, neural[i].shape[1])
            r[i, k] = corr(pred[:, m].T, neural[i][:, m].T).mean()
    return r


groups = defaultdict(list)
for t in open_source(std).iter_trials():
    groups[(t.subject, t.session)].append(t)
res = {}
for (sub, ses), trials in sorted(groups.items()):
    neural, att, ign, masks, conds = [], [], [], [], []
    for t in sorted(trials, key=lambda r: r.trial):
        raw = load_neural(t, "eeg", reference="average")
        d = json.loads(raw.info["description"])
        x, fs = resampled(raw, FS)
        x = bandpass(x, (0.5, 8.0), fs)
        x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        n = x.shape[1]
        by = {s.name: s for s in t.stimulus}
        L = zs(stimulus_feature(by[d["left_stimulus"]], "low", FS, cache)[:n])
        R = zs(stimulus_feature(by[d["right_stimulus"]], "low", FS, cache)[:n])
        lab = labels(raw, n)
        neural.append(x)
        att.append(np.where(lab > 0, L, R))
        ign.append(np.where(lab > 0, R, L))
        masks.append((lab != 0).astype(float))
        conds.append(t.condition)
    ra = loo(neural, att, masks, SHIFTS)
    ri = loo(neural, ign, masks)[:, 0]
    i0 = int(np.flatnonzero(SHIFTS == 0)[0])
    key = f"sub-{sub:02d}_ses-{ses:02d}"
    res[key] = dict(attended=float(ra[:, i0].mean()), ignored=float(ri.mean()),
                    sweep=ra.mean(0).tolist(),
                    per_condition={c: dict(attended=float(ra[[k for k, cc in enumerate(conds) if cc == c], i0].mean()),
                                           ignored=float(ri[[k for k, cc in enumerate(conds) if cc == c]].mean()),
                                           n_trials=conds.count(c)) for c in CONDS if c in conds},
                    trials=[dict(condition=c, attended=float(a), ignored=float(b)) for c, a, b in
                            zip(conds, ra[:, i0], ri)])
    print(key, round(res[key]["attended"], 4), round(res[key]["ignored"], 4),
          "sweep peak", int(SHIFTS[np.argmax(ra.mean(0))]) / FS, flush=True)

a = np.array([v["attended"] for v in res.values()])
i = np.array([v["ignored"] for v in res.values()])
sweep = np.mean([v["sweep"] for v in res.values()], 0)
summary = dict(n=len(a), attended_mean=float(a.mean()), ignored_mean=float(i.mean()),
               n_attended_higher=int((a > i).sum()), wilcoxon_p=float(wilcoxon(a, i).pvalue), skip_s=SKIP,
               sweep_shifts_s=(SHIFTS / FS).tolist(), sweep_mean=sweep.tolist(),
               sweep_peak_s=float(SHIFTS[np.argmax(sweep)] / FS), per_condition={})
for c in CONDS:
    pa = np.array([v["per_condition"][c]["attended"] for v in res.values() if c in v["per_condition"]])
    pi = np.array([v["per_condition"][c]["ignored"] for v in res.values() if c in v["per_condition"]])
    summary["per_condition"][c] = dict(n=len(pa), attended_mean=float(pa.mean()), ignored_mean=float(pi.mean()),
                                       n_attended_higher=int((pa > pi).sum()),
                                       wilcoxon_p=float(wilcoxon(pa, pi).pvalue) if len(pa) > 5 else None)
summary["subjects"] = res
tag = f"_skip{SKIP:g}" if SKIP else ""
json.dump(summary, open(f"{out}/attention{tag}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("subjects", "sweep_mean", "sweep_shifts_s")},
                 indent=1))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
lim = [min(a.min(), i.min()) - 0.005, max(a.max(), i.max()) + 0.005]
ax[0].scatter(i, a)
for s, x_, y_ in zip(res, i, a):
    ax[0].annotate(s.replace("_ses-0", "/"), (x_, y_), fontsize=7)
ax[0].plot(lim, lim, "k--", lw=0.8)
ax[0].set(xlabel="r ignored stream", ylabel="r attended stream", xlim=lim, ylim=lim,
          title=f"all trials: {(a > i).sum()}/{len(a)} attended > ignored, p={summary['wilcoxon_p']:.2g}")
w = 0.38
for k, c in enumerate(CONDS):
    pc = summary["per_condition"][c]
    ax[1].bar(k - w / 2, pc["attended_mean"], w, color="C0", label="attended" if not k else None)
    ax[1].bar(k + w / 2, pc["ignored_mean"], w, color="C3", label="ignored" if not k else None)
    ax[1].text(k, max(pc["attended_mean"], pc["ignored_mean"]) * 1.03, f"{pc['n_attended_higher']}/{pc['n']}",
               ha="center", fontsize=8)
ax[1].set_xticks(range(len(CONDS)), CONDS)
ax[1].set(ylabel="mean prediction r", title="per condition (attended > ignored count)")
ax[1].legend(fontsize=8)
ax[2].plot(SHIFTS / FS, sweep, "o-")
ax[2].axvline(0, color="k", lw=0.8)
ax[2].set(xlabel="stimulus shift (s)", ylabel="mean r (attended model)",
          title=f"lag sweep, peak {summary['sweep_peak_s'] * 1000:.0f} ms")
fig.suptitle(f"rotaru2026 forward models 0.5-8 Hz, average reference (skip {SKIP:g} s after switches)")
fig.tight_layout()
fig.savefig(f"{out}/r-attended-vs-r-ignored{tag}.png", dpi=120)
