"""
wang2025 pilot with onset="dnn" (default since 2026-11-29) vs the run-2 copy with the onsets.csv onsets:
1. applied onsets: per trial, the sidecar's onset_correction_s against alignment/dnn_onsets.csv, and the shift
   measured from the data (lag maximising the correlation of pilot vs run-2 EEG, all channels, 500 Hz);
2. 1-15 Hz TRF (128 Hz, played sound) of the pilot subjects: run-2 copy (shipped onsets), run-2 copy re-paired by
   the table's shifts (the investigation's apply test) and the pilot itself; match against fuglsang2018 and the
   fronto-central N1 / P2 latencies. Figure + json in <pilot>/../pilot_check/.

    python -I wang2025_pilot_check.py <pilot standardised dir>

Moved 2026-11-29 from tmp/review/scripts/dataset_defaults/ (paths via paths.py; logic unchanged).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import extract_multi as E  # noqa: E402  (puts the repository on sys.path for the readers)
import inv_lib as L  # noqa: E402
import paths  # noqa: E402

DNN_ONSETS = paths.REPO / "cnsp_datasets/datasets/wang2025/alignment/dnn_onsets.csv"
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cnsp_datasets.reader import load_neural, open_source, read_dataset  # noqa: E402
from cnsp_datasets.validate.load import group_by_subject  # noqa: E402

PILOT = Path(sys.argv[1])
RUN2 = L.R / "wang2025" / "run2" / "standardised"
OUT = PILOT.parent / "pilot_check"
OUT.mkdir(exist_ok=True)
dnn = pd.read_csv(DNN_ONSETS).set_index(["sub", "pos"])

# 1. applied onsets
rows = []
ref = read_dataset(RUN2)
for _, t in read_dataset(PILOT).iterrows():
    sub, pos = int(t[("trial", "subject")]), int(t[("trial", "run")])
    table = float(dnn.loc[(f"sub-{sub:02d}", pos), "onset_shift_s"])
    side = float(t[("provenance", "onset_correction_s")])
    other = ref[(ref[("trial", "subject")] == sub) & (ref[("trial", "run")] == pos)].iloc[0]
    a = load_neural(t[("trial", "neural_path")]).get_data(start=0, stop=60 * 500)
    b = load_neural(other[("trial", "neural_path")]).get_data(start=0, stop=61 * 500)
    good = np.std(a, 1) > 0
    a, b = a[good], b[good]
    lags = np.arange(0, 501)  # pilot sample 0 = run-2 sample k (shift k / 500 s, 0..1 s)
    r = [np.corrcoef(a[:, :25000].ravel(), b[:, k:k + 25000].ravel())[0, 1] for k in lags]
    k = int(lags[int(np.argmax(r))])
    rows.append(dict(sub=sub, pos=pos, method=t[("provenance", "alignment_method")], table_s=table, sidecar_s=side,
                     measured_s=k / 500, r_at_measured=float(np.max(r))))
    print(rows[-1], flush=True)
onsets = pd.DataFrame(rows)
onsets.to_csv(OUT / "applied_onsets.csv", index=False)

# 2. TRFs
cache = OUT / "cache128"
if not cache.exists():
    outs = [OUT / "cache64", cache]
    for o in outs:
        o.mkdir(exist_ok=True)
    for s, recs in group_by_subject(open_source(PILOT).iter_trials(), None).items():
        print(E.one_subject(s, recs, PILOT, outs), flush=True)
pilot = {d["subject"]: d for d in (L.pickle.load(open(f, "rb")) for f in sorted(cache.glob("sub-*.pkl")))}
shipped = {d["subject"]: d for d in L.load_cache("wang2025", "cache128") if d["subject"] in pilot}
M = 0.3
lags_s = (-0.2 - M, 0.6 + M)
rchs, rlags, rtrfs = L.reference("cache128", (1.0, 15.0), lags_s, 0)
reftrf = np.mean(list(rtrfs.values()), 0)
rpos, tpos = L.electrodes(L.REF), L.electrodes("wang2025")
lags = L.lag_idx(lags_s, 128)
shift = {(int(s[4:]), int(p)): v for (s, p), v in dnn.onset_shift_s.items()}
variants = {"shipped onsets (run-2 copy)": (shipped, lambda s, p: 0.0),
            "run-2 copy + table shifts": (shipped, lambda s, p: shift[(s, p)]),
            "pilot, onset=dnn": (pilot, lambda s, p: 0.0)}
fc = [rchs.index(c) for c in ("Fz", "FCz", "Cz", "FC1", "FC2")]
res, curves = {}, {}
for name, (subs, fn) in variants.items():
    grand = []
    for sub in subs.values():
        pairs = L.channel_pairs(sub["trials"][0]["ch_names"], tpos, rchs, rpos)
        st = [L.stats(*L.prep(t, 0, (1.0, 15.0), fn(int(sub["subject"]), int(t["trial"]))), lags)
              for t in sub["trials"]]
        trf = L.solve(st)
        T = np.full((len(rchs), len(lags)), np.nan)
        T[[p[1] for p in pairs]] = trf[[p[0] for p in pairs]]
        grand.append(T)
    g = np.nanmean(grand, 0)
    ok = np.where(np.isfinite(g[:, 0]))[0]
    d, c = L.match(np.nan_to_num(g), lags, [(j, j) for j in ok], reftrf, rlags, (-0.05, 0.3), M, 128)
    w = np.nanmean(g[fc], 0)
    t_ms = 1e3 * lags / 128
    n1 = (t_ms >= 50) & (t_ms <= 150)
    p2 = (t_ms >= 150) & (t_ms <= 300)
    sign = np.sign(reftrf[fc].mean(0)[(1e3 * rlags / 128 >= 150) & (1e3 * rlags / 128 <= 300)].max())
    res[name] = dict(match_shift_ms=1e3 * L.peak(d, c), match_r=float(np.nanmax(c)),
                     n1_ms=float(t_ms[n1][np.argmin(sign * w[n1])]), p2_ms=float(t_ms[p2][np.argmax(sign * w[p2])]),
                     gfp_peak_over_mean=float(np.sqrt(np.nanmean(g ** 2, 0)).max() / np.sqrt(np.nanmean(g ** 2, 0)).mean()))
    curves[name] = (t_ms, w, d, c)
w = reftrf[fc].mean(0)
res["fuglsang2018"] = dict(n1_ms=float((1e3 * rlags / 128)[(1e3 * rlags / 128 >= 50) & (1e3 * rlags / 128 <= 150)][
    np.argmin(sign * w[(1e3 * rlags / 128 >= 50) & (1e3 * rlags / 128 <= 150)])]))
fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
for i, (name, (t_ms, wv, d, c)) in enumerate(curves.items()):
    axs[0].plot(t_ms, wv / np.nanmax(np.abs(wv)), color=L.C[i], ls="--" if i == 1 else "-",
                label=f"{name}: match {res[name]['match_shift_ms']:+.0f} ms, r {res[name]['match_r']:.2f}")
    axs[1].plot(1e3 * d, c, color=L.C[i], ls="--" if i == 1 else "-", label=name)
axs[0].plot(1e3 * rlags / 128, w / np.abs(w).max(), color="#555555", ls=":", label="fuglsang2018 (hardware triggers)")
axs[0].set_xlim(-200, 600)
axs[0].set_xlabel("lag (ms)")
axs[0].set_title(f"wang2025 pilot subjects {sorted(pilot)}: grand 1-15 Hz TRF, fronto-central, normalised",
                 fontsize=8, loc="left")
axs[0].legend(fontsize=7, frameon=False)
axs[1].set_xlabel("shift (ms)")
axs[1].set_ylabel("corr with fuglsang2018 grand TRF")
axs[1].legend(fontsize=7, frameon=False)
for ax in axs[:2]:
    ax.axvline(0, color="#8a8a8a", lw=0.8)
lab = [f"{r.sub}-{r.pos}" for r in onsets.itertuples()]
axs[2].scatter(1e3 * onsets.table_s, 1e3 * onsets.measured_s, color=L.C[0])
for x, y, s in zip(1e3 * onsets.table_s, 1e3 * onsets.measured_s, lab):
    axs[2].annotate(s, (x, y), fontsize=6)
lim = [1e3 * onsets[["table_s", "measured_s"]].min().min() - 20, 1e3 * onsets[["table_s", "measured_s"]].max().max() + 20]
axs[2].plot(lim, lim, color="#8a8a8a", lw=0.8)
axs[2].set_xlabel("dnn_onsets.csv onset_shift_s (ms)")
axs[2].set_ylabel("shift measured from the data (pilot vs run-2 EEG, ms)")
axs[2].set_title("applied onset shift per section", fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(OUT / "pilot_trf_onsets.png", dpi=130)
res["onsets_max_abs_err_ms"] = float(1e3 * np.abs(onsets.measured_s - onsets.table_s).max())
res["sidecar_equals_table"] = bool((onsets.sidecar_s == onsets.table_s).all())
(OUT / "pilot_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
