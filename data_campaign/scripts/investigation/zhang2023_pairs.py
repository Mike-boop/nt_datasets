"""
zhang2023: compare the fixed-model (accou2023 grand TRF) per-trial offsets (+-3 s, analyse.py) with the DNN pair
offsets of the adaptor (alignment/pair_offsets.csv; DNN sign: negative = EEG later, here flipped), and test whether
the two presentations of a pair agree more often than neighbouring trials of different pairs.

    python -I zhang2023_pairs.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import REPO, R  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = R / "zhang2023" / "investigation"
PAIRS = REPO / "cnsp_datasets/datasets/zhang2023/alignment/pair_offsets.csv"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def main():
    res = json.loads((OUT / "analysis.json").read_text().replace("NaN", "null"))
    off = {}
    for s in res["subjects"]:
        for t, v, h in zip(s["trials"], s["fixed_accou2023"]["trial_peaks_s"], s["fixed_accou2023"]["half_peaks_s"]):
            off[(int(s["subject"]), int(t["trial"]))] = (np.nan if v is None else v, h)
    rows = list(csv.DictReader(PAIRS.open()))
    conf, agree_pair, agree_null = [], [], []
    for r in rows:
        sub = int(r["subject"][1:])
        a, b = int(r["trial_a"]), int(r["trial_b"])
        oa, ob = off.get((sub, a), (np.nan,))[0], off.get((sub, b), (np.nan,))[0]
        if np.isfinite(oa) and np.isfinite(ob):
            agree_pair.append(abs(oa - ob))
        nb = off.get((sub, b + 1), (np.nan,))[0]
        if np.isfinite(ob) and np.isfinite(nb):
            agree_null.append(abs(ob - nb))
        if r["confident"] == "True":
            conf.append((r["subject"], a, b, -float(r["lag_s"]), oa, ob))
    agree_pair, agree_null = np.array(agree_pair), np.array(agree_null)
    summary = dict(
        n_pairs=len(agree_pair), n_null=len(agree_null),
        frac_pair_within_250ms=float(np.mean(agree_pair < 0.25)),
        frac_null_within_250ms=float(np.mean(agree_null < 0.25)),
        confident=[dict(subject=c[0], trials=[c[1], c[2]], dnn_s=c[3], fixed_a_s=c[4], fixed_b_s=c[5]) for c in conf])
    conf_arr = np.array([c[3:] for c in conf], float)
    err = np.concatenate([conf_arr[:, 1] - conf_arr[:, 0], conf_arr[:, 2] - conf_arr[:, 0]])
    summary["confident_abs_err_median_s"] = float(np.nanmedian(np.abs(err)))
    summary["confident_frac_within_250ms"] = float(np.nanmean(np.abs(err) < 0.25))
    (OUT / "pairs_vs_dnn.json").write_text(json.dumps(summary, indent=1))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    ax.plot(conf_arr[:, 0], conf_arr[:, 1], "o", color=C[0], label="presentation a")
    ax.plot(conf_arr[:, 0], conf_arr[:, 2], "s", color=C[1], label="presentation b")
    lim = [-3, 3]
    ax.plot(lim, lim, color="#8a8a8a", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("DNN pair offset (s, sign flipped: + = EEG later)")
    ax.set_ylabel("fixed accou2023-TRF offset per trial (s)")
    ax.set_title(f"16 DNN-confident pairs: {summary['confident_frac_within_250ms']:.0%} of trials within 0.25 s",
                 fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[1]
    bins = np.linspace(0, 6, 49)
    ax.hist(agree_null, bins=bins, color=C[2], alpha=0.6, label=f"neighbouring trials, other pair (n={len(agree_null)})",
            density=True)
    ax.hist(agree_pair, bins=bins, color=C[0], alpha=0.6, label=f"two presentations of a pair (n={len(agree_pair)})",
            density=True)
    ax.set_xlabel("|offset difference| (s)")
    ax.set_title(f"within 0.25 s: pairs {summary['frac_pair_within_250ms']:.0%}, "
                 f"neighbours {summary['frac_null_within_250ms']:.0%}", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "pairs_vs_dnn.png", dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if k != "confident"}, indent=1))


if __name__ == "__main__":
    main()
