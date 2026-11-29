"""wang2025: what would a correction do? Grand 1-15 Hz TRF (played sound) with (a) shipped onsets, (b) one constant
+0.19 s, (c) per-section DNN offsets (dnn_drift/per_trial.json, sign flipped), (d) per-position medians of the DNN.
Match vs fuglsang2018 and the fronto-central waveform sharpness (peak-to-peak of the normalised TRF).
Note (c) is circular in the sense that the offsets come from the same EEG (a different model: accou2023 DNN).
Figure apply_test.png, apply_test.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402

OUT = L.R / "wang2025" / "investigation"
dnn = {(int(s), int(p)): -o / 1e3 for s, p, c, o, z in json.loads((L.R / "wang2025/dnn_drift/per_trial.json").read_text())}
posmed = {p: float(np.median([v for (s, q), v in dnn.items() if q == p])) for p in range(1, 5)}
M = 0.3
lags_s = (-0.2 - M, 0.6 + M)
rchs, rlags, rtrfs = L.reference("cache128", (1.0, 15.0), lags_s, 0)
ref = np.mean(list(rtrfs.values()), 0)
rpos, tpos = L.electrodes(L.REF), L.electrodes("wang2025")
lags = L.lag_idx(lags_s, 128)
variants = {"shipped": lambda s, p: 0.0, "constant_+190ms": lambda s, p: 0.19,
            "per_position_dnn": lambda s, p: posmed[p], "per_section_dnn": lambda s, p: dnn.get((s, p), 0.19)}
grand = {k: [] for k in variants}
for sub in L.load_cache("wang2025", "cache128"):
    chs = sub["trials"][0]["ch_names"]
    pairs = L.channel_pairs(chs, tpos, rchs, rpos)
    for k, fn in variants.items():
        st = [L.stats(*L.prep(t, 0, (1.0, 15.0), fn(int(sub["subject"]), int(t["prov"]["position"]))), lags)
              for t in sub["trials"]]
        trf = L.solve(st)
        T = np.full((len(rchs), len(lags)), np.nan)
        T[[p[1] for p in pairs]] = trf[[p[0] for p in pairs]]
        grand[k].append(T)
res = {}
fc = [rchs.index(c) for c in ("Fz", "FCz", "Cz", "FC1", "FC2")]
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for i, (k, v) in enumerate(grand.items()):
    g = np.nanmean(v, 0)
    ok = np.where(np.isfinite(g[:, 0]))[0]
    d, c = L.match(np.nan_to_num(g), lags, [(j, j) for j in ok], ref, rlags, (-0.05, 0.3), M, 128)
    gg = np.sqrt(np.nanmean(g ** 2, 0))
    w = np.nanmean(g[fc], 0)
    res[k] = dict(peak_s=L.peak(d, c), peak_r=float(np.nanmax(c)), r_at0=float(c[np.argmin(abs(d))]),
                  gfp_peak_over_mean=float(gg.max() / gg.mean()))
    axs[0].plot(1e3 * lags / 128, w / np.nanmax(np.abs(w)), color=L.C[i], label=f"{k}: match {1e3 * res[k]['peak_s']:.0f} ms, r {res[k]['peak_r']:.2f}")
    axs[1].plot(1e3 * d, c, color=L.C[i], label=k)
w = ref[fc].mean(0)
axs[0].plot(1e3 * rlags / 128, w / np.abs(w).max(), color="#555555", ls="--", label="fuglsang2018")
axs[0].set_xlim(-200, 600)
axs[0].axvline(0, color="#8a8a8a")
axs[0].set_xlabel("lag (ms)")
axs[0].set_title("wang2025 grand 1-15 Hz TRF, fronto-central, normalised: correction variants", fontsize=8, loc="left")
axs[0].legend(fontsize=7, frameon=False)
axs[1].axvline(0, color="#8a8a8a")
axs[1].set_xlabel("shift (ms)")
axs[1].set_ylabel("corr with fuglsang2018 grand TRF")
axs[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "apply_test.png", dpi=130)
res["per_position_dnn_s"] = posmed
(OUT / "apply_test.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
