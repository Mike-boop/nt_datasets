"""
wang2025 BAD-FIT investigation (2026-11-28): per-section (position 1-4) onset offsets, their consistency across
subjects and within sections, from the 1-15 Hz multichannel TRF match against fuglsang2018 (hardware triggers).

Each ~600-s section is cut into 60-s segments (EEG and stimulus cut identically); a group's TRF is solved from its
segments' summed statistics and bootstrapped over segments. Regressor: the played sound (single talker, or the mix in
mixed sections; matched against fuglsang's attended-talker grand TRF and, for mixed sections, its mixture TRF).
Groups: subject x position; position x segment index (pooled over subjects: residual drift within sections);
position (pooled); condition (pooled); trigger vs timeline onsets (pooled).

    python -I wang2025_inv.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

import inv_lib as L  # noqa: E402

D = "wang2025"
OUT = L.R / D / "investigation"
BAND = (1.0, 15.0)
M = 0.5
WIN = (-0.05, 0.3)
SEG = 60.0


def segments(t, k, fs):
    x, s = L.prep(t, k, BAND)
    n = int(SEG * fs)
    return [(x[:, i:i + n], s[i:i + n]) for i in range(0, x.shape[1] - n // 2, n)]


def main():
    rng = np.random.default_rng(0)
    lags_s = (-0.2 - M, 0.6 + M)
    rchs, rlags, rtrfs = L.reference("cache128", BAND, lags_s, 0)
    _, _, rtrfs_mix = L.reference("cache128", BAND, lags_s, -1)
    ref = {"att": np.mean(list(rtrfs.values()), 0), "mix": np.mean(list(rtrfs_mix.values()), 0)}
    lags = L.lag_idx(lags_s, 128)
    rpos = L.electrodes(L.REF)
    tpos = L.electrodes(D)
    res = dict(config=dict(band=BAND, max_shift=M, window=WIN, seg_s=SEG), subjects=[], pooled={})
    pooled = {}
    grand = {}
    pairs_by_chs = {}
    for sub in L.load_cache(D, "cache128"):
        sid = sub["subject"]
        for t in sub["trials"]:
            chs = t["ch_names"]
            key = tuple(chs)
            if key not in pairs_by_chs:
                pairs_by_chs[key] = L.channel_pairs(chs, tpos, rchs, rpos)
            pairs = pairs_by_chs[key]
            fs = t["fs"]
            pos = int(t["prov"].get("position", t["trial"]))
            src = t["prov"].get("onset_source", "?")
            mixed = t["condition"] == "mixed"
            st = [L.stats(x, s, lags) for x, s in segments(t, 0, fs)]
            row = dict(subject=sid, position=pos, condition=t["condition"], onset_source=src, n_seg=len(st),
                       n_ch=len(chs), group=t["prov"].get("group"), group_confidence=t["prov"].get("group_confidence"))
            for refname in (["att", "mix"] if mixed else ["att"]):
                m, d, c = L.boot_match(st, lags, pairs, ref[refname], rlags, WIN, M, 128, rng, n_boot=100)
                row[refname] = m
            res["subjects"].append(row)
            print(sid, pos, t["condition"], src, {k: (round(1e3 * row[k]["peak_s"]), round(row[k]["peak_r"], 2),
                                                      row[k]["ci"] and [round(1e3 * v) for v in row[k]["ci"]])
                                                  for k in ("att", "mix") if k in row}, flush=True)
            # pooled stats on the reference channels (same pairs order -> map to ref channel space)
            ri = [p[1] for p in pairs]
            for j, (A, X) in enumerate(st):
                Xr = np.full((len(rchs), X.shape[1]), np.nan)
                Xr[ri] = X[[p[0] for p in pairs]]
                for gk in (f"pos{pos}", f"pos{pos}/seg{j}", t["condition"], f"src_{'trigger' if src.startswith('S') else 'timeline'}",
                           "all", f"seg{j}"):
                    pooled.setdefault(gk, []).append((A, Xr))
            trf = L.solve(st)
            Tr = np.full((len(rchs), len(lags)), np.nan)
            Tr[ri] = trf[[p[0] for p in pairs]]
            grand.setdefault(t["condition"], []).append(Tr)
            grand.setdefault("all", []).append(Tr)
    # pooled matches on channels present in every entry (live in all subjects)
    for gk, st in sorted(pooled.items()):
        ok = np.all([np.isfinite(X[:, 0]) for _, X in st], 0)
        st2 = [(A, X[ok]) for A, X in st]
        pairs = [(k, j) for k, j in enumerate(np.where(ok)[0])]
        m, d, c = L.boot_match(st2, lags, pairs, ref["att"], rlags, WIN, M, 128, rng, n_boot=100)
        res["pooled"][gk] = m
        res["pooled"][gk]["n_seg"] = len(st)
    gt = {}
    for k, v in grand.items():
        g = np.nanmean(v, 0)
        gt[k] = g
        ok = np.isfinite(g[:, 0])
        pairs = [(j, j) for j in np.where(ok)[0]]
        d, c = L.match(np.nan_to_num(g), lags, pairs, ref["att"], rlags, WIN, M, 128)
        res.setdefault("grand_match", {})[k] = dict(peak_s=L.peak(d, c), peak_r=float(np.nanmax(c)),
                                                     r_at0=float(c[np.argmin(abs(d))]))
    res["calibration_loso_s"] = L.loso_calibration(rchs, rlags, rtrfs, WIN, M, 128)
    (OUT / "inv.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(OUT / "inv.npz", lags=lags, rlags=rlags, ref_att=ref["att"], ref_mix=ref["mix"],
                        rchs=np.array(rchs), **{f"grand_{k}": v for k, v in gt.items()})
    print(json.dumps(res["grand_match"], indent=1))
    for gk, m in res["pooled"].items():
        print(gk, round(1e3 * m["peak_s"]), m["ci"] and [round(1e3 * v) for v in m["ci"]], round(m["peak_r"], 2),
              m["n_seg"])


if __name__ == "__main__":
    main()
