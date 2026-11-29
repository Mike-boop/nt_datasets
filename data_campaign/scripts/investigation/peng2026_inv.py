"""
peng2026 BAD-FIT investigation (2026-11-28): stimulus choice (mixture mean / left / right / cued ear / other ear) and
onsets (corrected = default vs the shipped 'authors' onsets for sub-01..09), per subject, scene and trial position.

    python -I peng2026_inv.py

Caches from extract_multi.py (cache: 64 Hz 0.5-8 Hz; cache128: 128 Hz 1-15 Hz). Stimulus layout per trial:
env_raw = [channel mean (validator), ch0 (left), ch1 (right)].
Reference: fuglsang2018 (hardware triggers), 1-15 Hz grand TRF (attended-talker regressor, all trials; and the
mixture regressor on its competing-talker trials), channels paired by position (EGI -> 10-20, nearest <= 15 deg).
Writes tmp/review/peng2026/investigation/{inv.json, *.png}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402

D = "peng2026"
OUT = L.R / D / "investigation"
BAND_HF, BAND_LF = (1.0, 15.0), (0.5, 8.0)
M = 0.3
WIN = (-0.05, 0.3)
FEATS = ["mean", "left", "right", "cued", "other"]


def feat_index(t, f):
    cue = t["prov"].get("cue_direction")
    if f == "mean":
        return 0
    if f == "left":
        return 1
    if f == "right":
        return 2
    if cue not in ("left", "right"):
        return None
    return 1 if (cue == "left") == (f == "cued") else 2


def delta_authors(t):
    """Seconds by which the authors' onset is later than the default one (re-pairing for onset='authors')."""
    return -t["prov"].get("onset_minus_authors_ms", 0.0) / 1e3


def run_positions(trials):
    """Rank of each trial within its BIDS run by onset (0 = first trial of the run)."""
    pos = {}
    for run in {t["prov"]["bids_run"] for t in trials}:
        idx = sorted([i for i, t in enumerate(trials) if t["prov"]["bids_run"] == run],
                     key=lambda i: trials[i]["prov"]["onset_s"])
        for r, i in enumerate(idx):
            pos[i] = r
    return [pos[i] for i in range(len(trials))]


def main():
    rng = np.random.default_rng(0)
    res = dict(config=dict(band_hf=BAND_HF, max_shift=M, window=WIN, reference=L.REF), subjects=[])
    # references at 128 Hz
    lags_s = (-0.2 - M, 0.6 + M)
    rchs, rlags, rtrfs = L.reference("cache128", BAND_HF, lags_s, 0)
    _, _, rtrfs_mix = L.reference("cache128", BAND_HF, lags_s, -1)
    ref = {"att": np.mean(list(rtrfs.values()), 0), "mix": np.mean(list(rtrfs_mix.values()), 0)}
    res["calibration_loso_s"] = L.loso_calibration(rchs, rlags, rtrfs, WIN, M, 128)
    rpos = L.electrodes(L.REF)
    tpos = L.electrodes(D)
    subs = L.load_cache(D, "cache128")
    lags = L.lag_idx(lags_s, 128)
    grand = {f: [] for f in FEATS + ["mean_authors"]}
    pooled = {}  # (group, key) -> list of stats, for trial-position / scene pooling over subjects
    curves = {}
    for sub in subs:
        trials = sub["trials"]
        chs = trials[0]["ch_names"]
        trials = [t for t in trials if t["ch_names"] == chs]
        pairs = L.channel_pairs(chs, tpos, rchs, rpos)
        sid = int(sub["subject"])
        grp = "s01-08" if sid <= 8 else ("s09" if sid == 9 else "s10-30")
        rp = run_positions(trials)
        out = dict(subject=sid, group=grp, n_trials=len(trials), n_pairs=len(pairs))
        for f in FEATS + ["mean_authors"]:
            ff = "mean" if f == "mean_authors" else f
            sel = [(i, t) for i, t in enumerate(trials) if feat_index(t, ff) is not None]
            st = [L.stats(*L.prep(t, feat_index(t, ff), BAND_HF, delta_authors(t) if f == "mean_authors" else 0.0),
                          lags) for _, t in sel]
            for refname in ("att", "mix"):
                m, d, c = L.boot_match(st, lags, pairs, ref[refname], rlags, WIN, M, 128, rng, n_boot=100)
                out[f"{f}/{refname}"] = m
                curves[f"{sid}/{f}/{refname}"] = c
            trf = L.solve(st)
            grand[f].append(np.array([trf[i] for i, _ in pairs]))
            if f in ("mean", "mean_authors"):
                for (i, t), s_ in zip(sel, st):
                    for key in (f"pos{rp[i] // 5}", t["condition"], "all"):  # run position in blocks of 5 trials
                        pooled.setdefault((grp, f, key), []).append(s_)
            if f == "mean":
                per_scene = {}
                for cond in sorted({t["condition"] for t in trials}):
                    st_c = [s_ for (i, t), s_ in zip(sel, st) if t["condition"] == cond]
                    dd, cc = L.match(L.solve(st_c), lags, pairs, ref["att"], rlags, WIN, M, 128)
                    per_scene[cond] = L.peak(dd, cc)
                out["mean/att/per_scene_s"] = per_scene
        res["subjects"].append(out)
        print(sid, grp, {k: (round(1e3 * v["peak_s"]), round(v["peak_r"], 2)) for k, v in out.items()
                         if isinstance(v, dict) and "peak_s" in v and k.endswith("/att")}, flush=True)
    # pooled over subjects per group: run position, scene
    pool_res = {}
    for (grp, f, key), st in sorted(pooled.items()):
        # pairs differ per subject only through bads interpolation: channel set identical (interpolated); use last
        m, d, c = L.boot_match(st, lags, pairs, ref["att"], rlags, WIN, M, 128, rng, n_boot=100)
        pool_res[f"{grp}/{f}/{key}"] = m
    res["pooled"] = pool_res
    # grand TRFs
    gt = {f: np.mean(v, 0) for f, v in grand.items() if v}
    res["grand_match"] = {}
    gpairs = [(k, j) for k, (_, j) in enumerate(pairs)]
    for f, g in gt.items():
        for refname in ("att", "mix"):
            d, c = L.match(g, lags, gpairs, ref[refname], rlags, WIN, M, 128)
            res["grand_match"][f"{f}/{refname}"] = dict(peak_s=L.peak(d, c), peak_r=float(np.nanmax(c)))
    (OUT / "inv.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(OUT / "inv.npz", d=d, lags=lags, rlags=rlags, ref_att=ref["att"], ref_mix=ref["mix"],
                        pairs=np.array(pairs), rchs=np.array(rchs), **{f"grand_{f}": g for f, g in gt.items()},
                        **{f"curve/{k}": v for k, v in curves.items()})
    print(json.dumps(res["grand_match"], indent=1))
    print(json.dumps({k: (round(1e3 * v["peak_s"]), v["ci"] and [round(1e3 * x) for x in v["ci"]],
                          round(v["peak_r"], 2)) for k, v in pool_res.items()}, indent=0))


if __name__ == "__main__":
    main()
