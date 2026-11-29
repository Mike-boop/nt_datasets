"""holtze2021 v2: summarise validate.py caches (repo validator) and backward.py results per montage and half.
Usage: validation_summary.py <validation root> <json out>; validation root has <ns_type>/{run,backward}/."""
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binom, wilcoxon  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
from cnsp_datasets.validate import checks  # noqa: E402

V, jout = sys.argv[1:3]
FIG = str(paths.R / "holtze2021_v2/figures")
HALVES = {"all": lambda s: True, "holtze": lambda s: s < 100, "jaeger": lambda s: s >= 100}
rng = np.random.default_rng(0)


def peak(sh, y):
    i = int(np.argmax(y))
    d = (y[i - 1] - y[i + 1]) / (2 * (y[i - 1] - 2 * y[i] + y[i + 1])) if 0 < i < len(y) - 1 else 0
    return float((sh[i] + d * (sh[1] - sh[0])) * 1e3)


def r4(x):
    return None if x is None else float(np.round(x, 4))


out = {}
for ns in sorted(os.listdir(V)):
    if not os.path.isdir(f"{V}/{ns}/run"):
        continue
    out[ns] = fw = {}
    for sub in sorted(os.listdir(f"{V}/{ns}/run/cache")):
        res = [json.load(open(f)) for f in sorted(glob.glob(f"{V}/{ns}/run/cache/{sub}/S*.json"))]
        tiers = [t for t in checks.ALL_TIERS if any(t in s for s in res)]
        fw[sub] = {}
        for h, f in HALVES.items():
            rs = [s for s in res if f(s["subject"])]
            if not rs:
                continue
            summ = checks.group_summary(rs, tiers)
            low = [s["low"] for s in rs if "low" in s]
            if low:
                summ["low"]["n_sig_both"] = int(sum(s["p_circ"] < .05 and (s["p_mismatch"] or 0) < .05 for s in low))
                summ["low"]["n"] = len(low)
            fw[sub][h] = {t: {k: (r4(v) if isinstance(v, float) else v) for k, v in d.items()} if isinstance(d, dict) else d
                          for t, d in summ.items()}
    # backward
    bres = [json.load(open(f)) for f in sorted(glob.glob(f"{V}/{ns}/backward/S*.json"))]
    if not bres:
        continue
    bw = out[ns]["backward"] = {}
    sh = np.array(bres[0]["shifts_s"])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for k, (h, f) in enumerate(HALVES.items()):
        rs = [x for x in bres if f(x["subject"])]
        if not rs:
            continue
        d = dict(n=len(rs))
        for role in ("att", "ign"):
            r = np.array([np.mean(x[role]["r"]) for x in rs])
            pc = [np.mean([np.mean(np.array(n) >= v) for v, n in zip(x[role]["r"], x[role]["null_circ"])]) for x in rs]
            sig = [np.mean(x[role]["r"]) > np.percentile(np.ravel(x[role]["null_circ"]), 95) and
                   np.mean(x[role]["r"]) > np.percentile(np.ravel(x[role]["null_mismatch"]), 95) for x in rs]
            sw = np.array([np.mean(x[role]["sweep"], 0) for x in rs])
            boots = [peak(sh, sw[rng.integers(0, len(sw), len(sw))].mean(0)) for _ in range(2000)]
            d[role] = dict(median_r=r4(np.median(r)), mean_r=r4(r.mean()), n_above_both_nulls=int(sum(sig)),
                           sweep_peak_ms=r4(peak(sh, sw.mean(0))), sweep_ci_ms=np.round(np.percentile(boots, [2.5, 97.5]), 1).tolist())
            if h == "all":
                ax[0].plot(sh * 1e3, sw.mean(0), label=f"{role} peak {d[role]['sweep_peak_ms']:+.1f} ms")
        ra = np.array([np.mean(x["att"]["r"]) for x in rs]); ri = np.array([np.mean(x["ign"]["r"]) for x in rs])
        d["att_gt_ign"] = int(sum(ra > ri))
        d["wilcoxon_p"] = r4(wilcoxon(ra, ri).pvalue) if len(rs) > 5 else None
        d["aad"] = {}
        for w in ("10", "30", "60"):
            acc, nsig = [], 0
            for x in rs:
                dec = [a > b for blk in x["att"]["aad"][w] for a, b in blk]
                acc.append(np.mean(dec))
                nsig += binom.sf(sum(dec) - 1, len(dec), 0.5) < .05
            d["aad"][w] = dict(median_acc=r4(np.median(acc)), mean_acc=r4(np.mean(acc)), n_above_chance=int(nsig))
        lags = np.array(rs[0]["trf_lags_s"]) * 1e3
        d["trf_gfp_peak_ms"] = {}
        for key in sorted(rs[0]["trf"]):
            g = np.mean([x["trf"][key]["gfp"] for x in rs if key in x["trf"]], 0)
            w1, w2 = (lags >= 20) & (lags <= 80), (lags > 80) & (lags <= 250)
            d["trf_gfp_peak_ms"][key] = [float(lags[w1][np.argmax(g[w1])]), float(lags[w2][np.argmax(g[w2])])]
            if key.startswith("att"):
                ax[2].plot(lags, g, label=f"{h} {key}")
        bw[h] = d
        if h != "all":
            ax[1].scatter(ri, ra, s=14, label=f"{h}: att>ign {d['att_gt_ign']}/{len(rs)}")
    lim = ax[1].get_xlim()
    ax[1].plot(lim, lim, "k", lw=0.5)
    ax[1].set(xlabel="r ignored", ylabel="r attended", title=f"{ns}: backward decoder (LOBO)")
    ax[0].set(xlabel="stimulus shift (ms)", ylabel="r", title=f"{ns}: lag sweep (all subjects)")
    ax[2].set(xlabel="lag (ms)", ylabel="GFP", title=f"{ns}: forward TRF GFP (attended, 128 Hz, 1-15 Hz)")
    for a in ax:
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/r-attended-vs-r-ignored_{ns}.png", dpi=110)
    plt.close(fig)
    # per-subject sweeps
    n = len(bres)
    fig, axs = plt.subplots(int(np.ceil(n / 6)), 6, figsize=(18, 2.4 * np.ceil(n / 6)), sharex=True)
    for a, x in zip(axs.ravel(), bres):
        for role in ("att", "ign"):
            a.plot(sh * 1e3, np.mean(x[role]["sweep"], 0), lw=0.8)
        a.axvline(0, color="k", lw=0.4)
        a.set_title(f"{x['subject']} {x.get('original_id') or ''} att {np.mean(x['att']['r']):.3f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/lag_sweep_per_subject_{ns}.png", dpi=80)
    plt.close(fig)
json.dump(out, open(jout, "w"), indent=1)
print(json.dumps(out, indent=1)[:6000])
