"""
rotaru2024: attended vs ignored forward models (0.5-8 Hz, 64 Hz, lags -0.2..0.6 s), shipped envelopes for both.

The attended talker is fixed per trial (is_attended). Per subject, leave-one-trial-out over all its trials;
per-trial channel-mean prediction r (average reference, bads excluded), summarised per condition, and again
without the timing-flagged trials. Lag sweep of the attended model. Writes attention.json,
r-attended-vs-r-ignored.png.
usage: rotaru2024_attention.py <standardised dir> <out dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json
import os
from collections import defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "4")
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate.load import bandpass, load_neural, resampled, stimulus_feature  # noqa: E402
from cnsp_datasets.validate.models import autocorr, convolve, corr, forward_trf, xcorr  # noqa: E402

FS, LAGS = 64, np.arange(round(-0.2 * 64), round(0.6 * 64) + 1)
SHIFTS = np.arange(-64, 65, 4)
CONDS = ["MovingVideo", "MovingTargetNoise", "NoVisuals", "FixedVideo"]
std, out = sys.argv[1], sys.argv[2]
cache = {}


def zs(s):
    return (s - s.mean()) / s.std()


def loo(neural, stims, shifts=(0,)):
    """Leave-one-trial-out channel-mean prediction r per trial (rows) and shift (columns)."""
    ac = [autocorr(s, len(LAGS)) for s in stims]
    xc = [xcorr(x, s, LAGS, [0])[0] for x, s in zip(neural, stims)]
    r = np.zeros((len(neural), len(shifts)))
    for i in range(len(neural)):
        tr = [j for j in range(len(neural)) if j != i]
        w = forward_trf(sum(ac[j] for j in tr), sum(xc[j] for j in tr), 1.0)
        for k, sh in enumerate(shifts):
            pred = convolve(np.roll(stims[i], sh), w, LAGS, neural[i].shape[1])
            r[i, k] = corr(pred.T, neural[i].T).mean()
    return r


def stats(a, i):
    return dict(n=len(a), attended_mean=float(a.mean()), ignored_mean=float(i.mean()),
                n_attended_higher=int((a > i).sum()), wilcoxon_p=float(wilcoxon(a, i).pvalue) if len(a) > 5 else None)


groups = defaultdict(list)
for t in open_source(std, assume_first_attended=True).iter_trials():  # audio01 = attended
    groups[t.subject].append(t)
res, rows = {}, []
for sub, trials in sorted(groups.items()):
    neural, att, ign, conds, flags = [], [], [], [], []
    for t in sorted(trials, key=lambda r: r.trial):
        raw = load_neural(t, "eeg", reference="average")
        d = json.loads(raw.info["description"])
        x, fs = resampled(raw, FS)
        x = bandpass(x, (0.5, 8.0), fs)
        x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        n = x.shape[1]
        env = {s.is_attended: s for s in t.stimulus if s.feature_name == "envelope"}
        assert env[True].name == d["attended_stimulus"] and env[False].name == d["unattended_stimulus"]
        neural.append(x)
        att.append(zs(stimulus_feature(env[True], "low", FS, cache)[:n]))
        ign.append(zs(stimulus_feature(env[False], "low", FS, cache)[:n]))
        conds.append(t.condition)
        flags.append(d.get("timing_flag") is not None)
    ra = loo(neural, att, SHIFTS)
    ri = loo(neural, ign)[:, 0]
    i0 = int(np.flatnonzero(SHIFTS == 0)[0])
    ok = ~np.array(flags)
    res[f"sub-{sub:02d}"] = dict(attended=float(ra[:, i0].mean()), ignored=float(ri.mean()),
                                 attended_unflagged=float(ra[ok, i0].mean()), ignored_unflagged=float(ri[ok].mean()),
                                 sweep=ra.mean(0).tolist())
    rows += [dict(subject=sub, condition=c, flagged=f, attended=float(a), ignored=float(b))
             for c, f, a, b in zip(conds, flags, ra[:, i0], ri)]
    print(sub, round(res[f"sub-{sub:02d}"]["attended"], 4), round(res[f"sub-{sub:02d}"]["ignored"], 4),
          "sweep peak", int(SHIFTS[np.argmax(ra.mean(0))]) / FS, flush=True)

a = np.array([v["attended"] for v in res.values()])
i = np.array([v["ignored"] for v in res.values()])
au = np.array([v["attended_unflagged"] for v in res.values()])
iu = np.array([v["ignored_unflagged"] for v in res.values()])
sweep = np.mean([v["sweep"] for v in res.values()], 0)
summary = dict(all=stats(a, i), unflagged=stats(au, iu), sweep_shifts_s=(SHIFTS / FS).tolist(),
               sweep_mean=sweep.tolist(), sweep_peak_s=float(SHIFTS[np.argmax(sweep)] / FS), per_condition={})
for c in CONDS:  # per subject: mean over its trials of condition c
    pa, pi = [], []
    for sub in sorted(groups):
        rr = [r for r in rows if r["subject"] == sub and r["condition"] == c]
        if rr:
            pa.append(np.mean([r["attended"] for r in rr]))
            pi.append(np.mean([r["ignored"] for r in rr]))
    summary["per_condition"][c] = stats(np.array(pa), np.array(pi))
tr_a = np.array([r["attended"] for r in rows])
tr_i = np.array([r["ignored"] for r in rows])
summary["trials"] = dict(n=len(rows), n_attended_higher=int((tr_a > tr_i).sum()))
summary["subjects"], summary["trial_rows"] = res, rows
json.dump(summary, open(f"{out}/attention.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("subjects", "sweep_mean", "sweep_shifts_s",
                                                                "trial_rows")}, indent=1))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
lim = [min(a.min(), i.min()) - 0.005, max(a.max(), i.max()) + 0.005]
ax[0].scatter(i, a)
for s, x_, y_ in zip(res, i, a):
    ax[0].annotate(s, (x_, y_), fontsize=7)
ax[0].plot(lim, lim, "k--", lw=0.8)
ax[0].set(xlabel="r ignored talker", ylabel="r attended talker", xlim=lim, ylim=lim,
          title=f"per subject: {(a > i).sum()}/{len(a)} attended > ignored, p={summary['all']['wilcoxon_p']:.2g}")
w = 0.38
for k, c in enumerate(CONDS):
    pc = summary["per_condition"][c]
    ax[1].bar(k - w / 2, pc["attended_mean"], w, color="C0", label="attended" if not k else None)
    ax[1].bar(k + w / 2, pc["ignored_mean"], w, color="C3", label="ignored" if not k else None)
    ax[1].text(k, max(pc["attended_mean"], pc["ignored_mean"]) * 1.03, f"{pc['n_attended_higher']}/{pc['n']}",
               ha="center", fontsize=8)
ax[1].set_xticks(range(len(CONDS)), CONDS, fontsize=8)
ax[1].set(ylabel="mean prediction r", title="per condition (subjects attended > ignored)")
ax[1].legend(fontsize=8)
ax[2].plot(SHIFTS / FS, sweep, "o-")
ax[2].axvline(0, color="k", lw=0.8)
ax[2].set(xlabel="stimulus shift (s)", ylabel="mean r (attended model)",
          title=f"lag sweep, peak {summary['sweep_peak_s'] * 1000:.0f} ms")
fig.suptitle("rotaru2024 forward models 0.5-8 Hz, shipped envelopes, average reference, leave-one-trial-out")
fig.tight_layout()
fig.savefig(f"{out}/r-attended-vs-r-ignored.png", dpi=120)
