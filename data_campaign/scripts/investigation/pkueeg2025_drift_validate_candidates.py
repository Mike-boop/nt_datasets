"""
Validation of candidate drift corrections (run.py caches with the candidate applied by the adaptor's own warp).
Per subject-day and candidate: (a) residual drift with B and C30 (pooled blocks, as estimate.py), (b) mean held-out
backward-decoder r over stories, (c) 30-60 Hz forward-TRF SNR (validate.models.forward_trf, alpha 1, fitted lags
-150..+250 ms, scored -100..+200 ms): RMS over channels in the latency window vs the -75..-20 ms noise window, for
the standard MLR window 18-45 ms and for the window shifted by the system's constant DNN offset (notes 13).
Paired Wilcoxon tests across subjects (NeuroScan: days 1+2 averaged per subject).
Usage: validate_candidates.py <NeuroScan candidates, comma-sep> <Neuracle candidates, comma-sep>
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import paths  # noqa: E402  (puts the repository on sys.path)
import pkueeg2025_drift_estimate as E  # noqa: E402
from cnsp_datasets.validate.models import forward_trf  # noqa: E402

R = f"{E.OUT}/results"
OFFSET_MS = {"NeuroScan": 77, "Neuracle": 42}  # notes 13: DNN offsets days 1-2 -74/-79 ms, day 3 -42 ms
NOISE = (-75, -20)
VALID = (-100, 200)


def trf_snr(z, system):
    lags = z["tlags_ms"]
    trf = forward_trf(z["hf_acorr"], z["hf_xcorr"].astype(float), 1.0)  # (1 + nulls, ch, lags)
    keep = (lags >= VALID[0]) & (lags <= VALID[1])
    trf, lags = trf[..., keep], lags[keep]

    def snr(w):
        a = (lags >= w[0]) & (lags <= w[1])
        n = (lags >= NOISE[0]) & (lags <= NOISE[1])
        return np.sqrt((trf[..., a] ** 2).mean((-1, -2))) / np.sqrt((trf[..., n] ** 2).mean((-1, -2)))
    std, sh = snr((18, 45)), snr((18 + OFFSET_MS[system], 45 + OFFSET_MS[system]))
    gfp = np.sqrt((trf[0] ** 2).mean(0))
    return dict(snr_std=std[0], snr_std_null=np.median(std[1:]), snr_shift=sh[0], snr_shift_null=np.median(sh[1:]),
                snr_shift_p=(1 + np.sum(sh[1:] >= sh[0])) / len(sh)), gfp, lags


def main(cands):
    rng = np.random.default_rng(0)
    rows, gfps = [], {}
    for system, ds in cands.items():
        days = (1, 2) if system == "NeuroScan" else (3,)
        for d in ds:
            keys = [k for k in E.available(d) if k[1] in days]
            for k in keys:
                z = E.load(*k, d)
                row = dict(system=system, candidate=d, subject=k[0], day=k[1], dec_r=float(np.mean(z["dec_r"])))
                for m in ("B", "C30"):
                    bl, axis = E.blocks(z, m)
                    centre = E.day_centre(bl, axis, m, k[1])
                    row[f"resid_{m}"] = E.pooled_fit(bl, axis, m, centre)[0][0]
                s, gfp, lags = trf_snr(z, system)
                row.update(s)
                gfps[(system, d, k)] = gfp
                rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{R}/validation_subject_day.tsv", sep="\t", index=False, float_format="%.4f")
    # per subject (mean over days), paired tests
    subj = tab.groupby(["system", "candidate", "subject"]).mean(numeric_only=True).reset_index()
    out = {}
    for system, ds in cands.items():
        s = subj[subj.system == system]
        piv = {c: s.pivot(index="subject", columns="candidate", values=c) for c in
               ("dec_r", "snr_std", "snr_shift", "resid_B", "resid_C30")}
        for c, p in piv.items():
            p = p.dropna()
            ent = {f"{d:g}": dict(median=float(p[d].median()), mean=float(p[d].mean())) for d in ds}
            for i, a in enumerate(ds):
                for b in ds[i + 1:]:
                    diff = p[b] - p[a]
                    ent[f"{b:g}_minus_{a:g}"] = dict(median_diff=float(diff.median()), n_pos=int((diff > 0).sum()),
                                                    n=int(len(diff)),
                                                    wilcoxon_p=float(wilcoxon(p[b], p[a]).pvalue))
            out[f"{system}_{c}"] = ent
        # pooled residual (system) with B and C30
        for m in ("B", "C30"):
            for d in ds:
                rs = {k: E.subject_day(*k, d, m, rng) for k in E.available(d) if k[1] in ((1, 2) if system == "NeuroScan" else (3,))}
                us = {}
                for k in rs:
                    us.setdefault(k[0], []).append(k)
                p = E.system_pool(rs, us, m, rng)
                out[f"{system}_resid_pooled_{m}_{d:g}"] = dict(ppm=p["pooled_ppm"], ci=p["pooled_ci"].tolist())
    json.dump(out, open(f"{R}/validation.json", "w"), indent=1, default=float)
    figure(subj, cands, gfps, lags)
    return out


def figure(subj, cands, gfps, lags):
    cols = ("resid_B", "resid_C30", "dec_r", "snr_shift", "snr_std")
    title = {"resid_B": "residual drift, B (ppm)", "resid_C30": "residual drift, C30 (ppm)",
             "dec_r": "held-out decoder r (mean over stories)", "snr_shift": "30-60 Hz TRF SNR, offset window",
             "snr_std": "30-60 Hz TRF SNR, 18-45 ms"}
    fig, axs = plt.subplots(2, len(cols) + 1, figsize=(22, 8), layout="constrained")
    for row, system in enumerate(cands):
        s = subj[subj.system == system]
        ds = cands[system]
        for ax, c in zip(axs[row], cols):
            p = s.pivot(index="subject", columns="candidate", values=c)[ds]
            for sub, v in p.iterrows():
                ax.plot(range(len(ds)), v.values, "-o", color="grey", alpha=0.5, ms=3)
            ax.plot(range(len(ds)), p.median().values, "-o", color="r", lw=2, label="median")
            ax.set_xticks(range(len(ds)), [f"{d:g}" for d in ds])
            ax.set_title(f"{system}: {title[c]}", fontsize=9)
            if c.startswith("resid"):
                ax.axhline(0, color="k", lw=0.8)
            ax.set_xlabel("applied drift (ppm)")
            ax.grid(alpha=0.3)
        ax = axs[row, -1]
        for d in ds:
            g = np.mean([v for (sy, dd, k), v in gfps.items() if sy == system and dd == d], 0)
            ax.plot(lags, g, label=f"{d:g} ppm")
        o = OFFSET_MS[system]
        ax.axvspan(18 + o, 45 + o, color="y", alpha=0.2)
        ax.axvspan(18, 45, color="g", alpha=0.1)
        ax.axvspan(*NOISE, color="grey", alpha=0.2)
        ax.set_title(f"{system}: grand-mean 30-60 Hz TRF GFP", fontsize=9)
        ax.set_xlabel("lag (ms)")
        ax.legend(fontsize=7)
    fig.suptitle("pkueeg2025: validation of candidate drift corrections (per subject; NeuroScan = mean of days 1-2)")
    fig.savefig(f"{R}/validation_candidates.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    ns = [float(x) for x in sys.argv[1].split(",")]
    nc = [float(x) for x in sys.argv[2].split(",")]
    out = main({"NeuroScan": ns, "Neuracle": nc})
    for k, v in out.items():
        print(k, json.dumps(v, default=float))
