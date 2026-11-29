"""
Reliability of offset templates for envelope vs phase-only regressors (phase_lib), per band, with the
multichannel TRF match ('multi') and the validator's GFP-curve match ('gfp').

    python -I analyse.py <band: 1-15 | 0.5-8> [--n-boot 100]

Writes tmp/review/phase_offsets/results_<band>.json (+ curves npz for the figures).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402

from phase_lib import BANDS, KINDS, R, fine, gfp_rel, match_curve, peak, secondary, solve  # noqa: E402

HW = ["accou2023", "fuglsang2018", "etard2019"]  # hardware-aligned: template sources and tests
TEST = ["rotaru2026", "broderick2019_natural_openneuro"]  # test only, truth 0: rotaru2026 hardware but 3 subjects left; broderick medium
KNOWN = {"das2019": 0.0815, "li2022": 0.0}  # das2019: DNN +81.5 ms; li2022: DNN-corrected onset (truth ~0)
SHIFT_SETS = ["accou2023", "fuglsang2018", "etard2019"]
JUMP = 0.05  # |error| above this = a cycle jump (a quarter cycle at 5 Hz)
MODES = ("multi", "gfp")


def load(dataset, band):
    out = []
    for f in sorted((R / "stats" / dataset / band).glob("sub-*.pkl")):
        with open(f, "rb") as fh:
            out.append(pickle.load(fh))
    return out


def feat(A, X, null_X, mode):
    """Fine-grid feature: (64, G) TRF for 'multi', the GFP / median-null-GFP curve (G,) for 'gfp'."""
    w = solve(A, X)
    if mode == "multi":
        return fine(w)
    return fine(gfp_rel(w, solve(A, null_X)))


def template(feats):
    """Mean over subjects; channels present in fewer than half of them dropped (NaN)."""
    F = np.array(feats)
    if F.ndim == 2:
        return np.nanmean(F, 0)
    cnt = np.isfinite(F).all(-1).sum(0)
    m = np.nanmean(F, 0)
    m[cnt < len(F) / 2] = np.nan
    return m


def est(f, tpl, mode):
    d, c = match_curve(f, tpl, mode, fine_in=True)
    return peak(d, c), c


def tcorr(a, b, mode):
    """Template-template agreement: (peak corr, lag of the peak) of b matched against a."""
    d, c = match_curve(b, a, mode, fine_in=True)
    return float(np.nanmax(c)) if np.isfinite(c).any() else np.nan, peak(d, c)


def stats_err(e):
    e = np.asarray(e, float)
    ok = np.isfinite(e)
    return dict(n=int(len(e)), n_edge=int((~ok).sum()), median_abs_ms=float(1e3 * np.median(np.abs(e[ok]))) if ok.any()
                else None, robust_sd_ms=float(1e3 * 1.4826 * np.median(np.abs(e[ok] - np.median(e[ok]))))
                if ok.any() else None, bias_ms=float(1e3 * np.median(e[ok])) if ok.any() else None,
                jump_rate=float(np.mean(~ok | (np.abs(np.nan_to_num(e, nan=1.0)) > JUMP))))


def run(band, kind, mode, data, n_boot, rng):
    res = dict(band=band, kind=kind, mode=mode)
    F = {ds: {s["subject"]: feat(s["trials"][kind]["A"].astype(float).sum(0), s["trials"][kind]["X"].astype(float)
                                  .sum(0), s["null"][kind].astype(float), mode) for s in subs}
         for ds, subs in data.items()}
    T = {ds: template(list(f.values())) for ds, f in F.items()}
    # (a) LOSO within dataset, split-half
    loso, split = {}, {}
    for ds in HW + TEST:
        if ds not in F:
            continue
        keys = list(F[ds])
        loso[ds] = {str(k): est(F[ds][k], template([F[ds][j] for j in keys if j != k]), mode)[0] for k in keys}
        cs, offs = [], []
        for _ in range(50):
            p = rng.permutation(keys)
            a, b = template([F[ds][k] for k in p[: len(p) // 2]]), template([F[ds][k] for k in p[len(p) // 2:]])
            cs.append(tcorr(a, b, mode)[0])
            d, c = match_curve(b, a, mode, fine_in=True)
            cs[-1] = float(c[np.argmin(np.abs(d))])  # agreement at lag 0
            offs.append(peak(d, c))
        split[ds] = dict(corr_at0=float(np.nanmean(cs)), offset_sd_ms=float(1e3 * np.nanstd(offs)),
                         jump_rate=float(np.mean([not np.isfinite(o) or abs(o) > JUMP for o in offs])))
    res["loso"] = dict(subjects=loso, per_dataset={ds: stats_err(list(v.values())) for ds, v in loso.items()},
                       pooled=stats_err([e for ds, v in loso.items() if ds in HW for e in v.values()]))
    res["split_half"] = split
    # (b) across datasets: templates against each other; leave-one-dataset-out (template from the other HW sets)
    pairs = {}
    for i, a in enumerate(HW):
        for b in HW[i + 1:]:
            if a in T and b in T:
                c, lag = tcorr(T[a], T[b], mode)
                pairs[f"{a}|{b}"] = dict(corr=c, lag_ms=1e3 * lag)
    res["template_pairs"] = pairs

    def combo(sets):
        ts = [T[s] / np.sqrt(np.nanmean(T[s] ** 2)) for s in sets if s in T]
        return template(ts) if ts else None

    lodo = {}
    for ds in F:
        tpl = combo([s for s in HW if s != ds])
        per = {str(k): est(f, tpl, mode) for k, f in F[ds].items()}
        mean = template(list(F[ds].values()))
        pooled, curve = est(mean, tpl, mode)
        keys = list(F[ds])
        boot = [est(template([F[ds][keys[i]] for i in rng.integers(0, len(keys), len(keys))]), tpl, mode)[0]
                for _ in range(200)]
        sec = [secondary(*match_curve(f, tpl, mode, fine_in=True)) for f in F[ds].values()]
        lodo[ds] = dict(subjects_ms={k: 1e3 * v[0] for k, v in per.items()}, pooled_ms=1e3 * pooled,
                        ci95_ms=[1e3 * float(np.nanpercentile(boot, q)) for q in (2.5, 97.5)],
                        boot_edge=int(np.sum(~np.isfinite(boot))),
                        median_subject_ms=float(1e3 * np.nanmedian([v[0] for v in per.values()])),
                        secondary_ratio=float(np.nanmedian([s[0] for s in sec])),
                        mean_curve=curve.tolist())
        truth = KNOWN.get(ds, 0.0)
        lodo[ds]["subject_err"] = stats_err([v[0] - truth for v in per.values()])
    res["lodo"] = lodo
    res["lodo_pooled_hw"] = stats_err([v / 1e3 for ds in HW + TEST if ds in lodo
                                       for v in lodo[ds]["subjects_ms"].values()])
    # (c) per-subject bootstrap over trials against the LOSO template (HW) / the all-HW template (others)
    boot = {}
    for ds, subs in data.items():
        keys = list(F[ds])
        out = {}
        for s in subs:
            k = s["subject"]
            tpl = (template([F[ds][j] for j in keys if j != k]) if ds in HW + TEST else combo(HW))
            st = s["trials"][kind]
            n = len(st["A"])
            if n < 2:
                continue
            full = est(F[ds][k], tpl, mode)[0]
            b = []
            for _ in range(n_boot):
                i = rng.integers(0, n, n)
                b.append(est(feat(st["A"][i].astype(float).sum(0), st["X"][i].astype(float).sum(0),
                                  s["null"][kind].astype(float), mode),
                             tpl, mode)[0])
            b = np.array(b)
            ok = np.isfinite(b)
            out[str(k)] = dict(full_ms=1e3 * full, ci_width_ms=float(1e3 * np.subtract(*np.percentile(b[ok], [97.5, 2.5])))
                               if ok.sum() > 10 else None,
                               frac_jump=float(np.mean(~ok | (np.abs(np.nan_to_num(b - full, nan=1.0)) > JUMP))))
        boot[ds] = out
    res["boot"] = {ds: dict(subjects=v, median_ci_width_ms=float(np.nanmedian(
        [x["ci_width_ms"] for x in v.values() if x["ci_width_ms"] is not None] or [np.nan])),
        mean_frac_jump=float(np.mean([x["frac_jump"] for x in v.values()])) if v else None) for ds, v in boot.items()}
    # (d) known-shift recovery (stimulus delayed by delta -> expected estimate -delta), LOSO template
    rec = {}
    for ds in SHIFT_SETS:
        if ds not in data or data[ds][0].get("shift") is None:
            continue
        keys = list(F[ds])
        errs = {}
        for s in data[ds]:
            tpl = template([F[ds][j] for j in keys if j != s["subject"]])
            for delta, (A, X) in s["shift"][kind].items():
                f = feat(A, X, s["null"][kind].astype(float), mode)  # null at delay 0 (circular shifts: same)
                errs.setdefault(f"{delta:+.3f}", []).append(est(f, tpl, mode)[0] + delta)
        rec[ds] = {d: stats_err(v) for d, v in errs.items()}
    res["recovery"] = rec
    res["templates"] = {ds: (t.tolist() if mode == "gfp" else None) for ds, t in T.items()}
    np.savez_compressed(R / f"templates_{band}_{kind}_{mode}.npz", **T)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("band", choices=list(BANDS))
    p.add_argument("--n-boot", type=int, default=100)
    a = p.parse_args()
    sets = HW + TEST + list(KNOWN)
    data = {ds: load(ds, a.band) for ds in sets}
    data = {ds: v for ds, v in data.items() if v}
    print({ds: len(v) for ds, v in data.items()}, flush=True)
    out = []
    for kind in KINDS:
        for mode in MODES:
            r = run(a.band, kind, mode, data, a.n_boot, np.random.default_rng(0))
            out.append(r)
            print(a.band, kind, mode, "LOSO", r["loso"]["pooled"], "LODO", r["lodo_pooled_hw"],
                  {ds: (round(v["pooled_ms"], 1), [round(c) for c in v["ci95_ms"]]) for ds, v in r["lodo"].items()},
                  flush=True)
    (R / f"results_{a.band}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
