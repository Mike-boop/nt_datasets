"""
Summary table over `<review>/<dataset>/run2/validation*/validation.json` -> `<review>/run_summary.tsv` (and stdout):
tier, per-tier checks, the EEG 'trf' offset (eeg_hw template, with its trust label) and the curve offsets vs the
accou2023 / schueller2024 templates, drift, failed/skipped trials, figure path.
usage: summary.py [--recompute] [--out FILE] [--review-tsv FILE]
--recompute: offsets/drift from the current templates.json, written back into each json (validator repo on sys.path:
$CNSP_VALIDATOR_REPO). --review-tsv: optional table (columns dataset, folder, verdict) of figure-review verdicts.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402

SKIPPED_KINDS = ("no speech audio or envelope stimulus", "Wn[0] must be less than Wn[1]")


def fmt_off(r):
    if not r:
        return "n/a"
    if r.get("pooled_ms") is None:  # pooled curve peaks at the search edge (or too few subjects)
        med = r.get("median_subject_ms")
        return "edge" + (f" (median subj {med:+.1f}, {r['n_estimated']}/{r['n_subjects']})" if med is not None else "")
    lo, hi = r.get("ci95_ms") or [None, None]
    ci = f" [{lo:+.1f}, {hi:+.1f}]" if lo is not None and hi is not None else ""
    return f"{r['pooled_ms']:+.1f}{ci} ({r['n_estimated']}/{r['n_subjects']})"


def fmt_trf(r):
    """The EEG 'trf' offset (template eeg_hw): value [CI] (n), trust label, flag and warnings."""
    if not r:
        return "n/a"
    if r.get("label") == "not estimable":
        return r.get("note") or "not estimable"
    out = fmt_off(r) + (f" {r['label']}" if r.get("label") else "") + (" OFFSET" if r.get("flag_offset") else "")
    return out + "".join(f"; {w}" for w in r.get("warnings", []))


def fmt_drift(r):
    if not r or r.get("median_ppm") is None:
        return "not estimable"
    lo, hi = r.get("ci95_ppm") or [None, None]
    ci = f" [{lo:+.0f}, {hi:+.0f}]" if lo is not None and hi is not None else ""
    return f"{r['median_ppm']:+.0f}{ci} (n={r['n_estimable']})"


def row(label, path):
    j = json.loads(path.read_text())
    s, subs, cfg = j["summary"], j["subjects"], j["config"]
    hours = sum(t.get("neural_s", 0) for sub in subs for t in sub["trials"]) / 3600
    errs = [t["error"] for sub in subs for t in sub["trials"] if "error" in t]
    n_skip = sum(any(k in e for k in SKIPPED_KINDS) for e in errs)
    checks = []
    for k in ("low", "mlr", "brainstem", "coherence", "coherence_hf"):
        if k in s:
            frac = s[k].get("frac_subjects_sig")
            checks.append(f"{k}:{'pass' if s[k].get('pass') else 'fail'}" + (f" {frac:.2f}" if frac is not None else ""))
    tier = s.get("validation_tier")
    fs_hf = sorted(sub["fs_hf"] for sub in subs if "fs_hf" in sub)
    if fs_hf and fs_hf[len(fs_hf) // 2] < 500 and tier in ("mlr", "brainstem"):
        tier = "low (hf tiers n/a < 500 Hz)"  # results from before the validator's min_fs rule
    mods = sorted(s.get("offset", {}))
    out = dict(dataset=label, subjects=len(subs), hours=f"{hours:.1f}", reference=cfg.get("reference"),
               picks=cfg.get("picks"), tier=tier, checks="; ".join(checks),
               low_r=f"{s['low']['mean_r']:.4f}" if "low" in s else "")
    out["offset_eeg_hw_trf_ms"] = fmt_trf(s.get("offset", {}).get("eeg", {}).get("eeg_hw", {}).get("trf"))
    for tpl in ("accou2023", "schueller2024"):  # 'low' only for MEG (EEG before the 'trf' offset: older jsons)
        for t in ("low", "brainstem"):
            vals = [f"{m}:{fmt_off(s['offset'][m].get(tpl, {}).get(t))}" for m in mods]
            out[f"offset_{tpl}_{t}_ms"] = "; ".join(vals) if vals else "n/a"
    out["drift_within_ppm"] = fmt_drift(s.get("drift", {}).get("within"))
    out["drift_trend_ppm"] = fmt_drift(s.get("drift", {}).get("trend"))
    out["failed_trials"] = len(errs) - n_skip  # real errors
    out["skipped_trials"] = n_skip  # intended: no speech stimulus, or a filter band above Nyquist
    out["artefact_tiers"] = ",".join(t for t in ("mlr", "brainstem") if s.get(t, {}).get("artefact"))
    pre = s.get("pre_retier", {}).get("validation_tier")
    out["tier_before_retier"] = pre if pre and pre != s.get("validation_tier") else ""
    out["interp_bads"] = {True: "yes", False: "no"}.get(cfg.get("interpolate_bads"), "unknown")
    out["figure"] = str(path.with_name("validation.png"))
    return out


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    review = Path(runlib.settings()["CNSP_REVIEW"])
    out_file = Path(args[args.index("--out") + 1]) if "--out" in args else review / "run_summary.tsv"
    verdicts = {}
    if "--review-tsv" in args:
        with open(args[args.index("--review-tsv") + 1]) as fh:
            verdicts = {(r["dataset"], r["folder"]): r["verdict"] for r in csv.DictReader(fh, delimiter="\t")}
    if "--recompute" in args:
        sys.path.insert(0, runlib.settings()["CNSP_VALIDATOR_REPO"])
        from cnsp_datasets.validate.offset import main as offset_main
    rows = []
    for path in sorted(review.glob(f"*/{runlib.RUN}/validation*/validation.json")):
        name, folder = path.parts[-4], path.parts[-2]
        label = name if folder == "validation" else f"{name} [{folder}]"
        if "--recompute" in args:
            offset_main([str(path), "--retier", "--write", "--fig-dir", str(path.parent)])
        try:
            r = row(label, path)
            r["review"] = verdicts.get((name, folder), "not reviewed")
            rows.append(r)
        except Exception as e:  # noqa: BLE001 - one broken json must not hide the others
            rows.append(dict(dataset=label, checks=f"summary failed: {type(e).__name__}: {e}"))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    lines = ["\t".join(keys)] + ["\t".join(str(r.get(k, "")) for k in keys) for r in rows]
    out_file.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
