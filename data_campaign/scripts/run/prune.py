"""
Prune a raw download in tmp once its standardised copies have validated (user approval 2026-11-27: keep a few
subjects in place for testing adaptor changes). Archives are deleted (byte-identical copies stay on woody / the user's
folder; md5-checked at fetch); subject folders/files not in the keep list are deleted; metadata, stimuli and code stay.
Only ever deletes inside the download dir, and only if that is under the review root (never a user's copy).

usage: prune.py <dataset> [--download-dir DIR] [--go] [--skip-check]   (dry run without --go)
The keep rule: PRUNE_RULES[dataset] (folder holding subject entries, subject-entry regex, kept entries), else the
generic rule (the folder holding the most subject data, first three subjects). `--skip-check` skips the "validated"
assertion (prune_watch.py has already checked every dataset sharing the download).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402

PRUNE_RULES = {
    # dataset: (folder holding subject entries or None, subject-entry regex, kept entries)
    "zhang2025": (None, None, []),  # zips only (extracted data 5.5 GB kept: trial mapping is subject-agnostic)
    # S9 (attention labels flipped from S9), S13 (order issue in the notes), S1 (reference subject)
    "li2022": (".", r"^S\d+$", ["S1", "S9", "S13"]),
    # S14 (CNT table 48 ms early in the notes), S1, S2
    "wang2026": ("Original EEG", r"^S\d+$", ["S1", "S2", "S14"]),
    # S18, S21 pass the low tier with the shipped timing (notes); S01 reference
    "zhang2023": ("NJUNCA_preprocessed_arte_removed", r"^S\d+\.mat$", ["S01.mat", "S18.mat", "S21.mat"]),
    # ds004408 (download dir = .../ds004408): sub-001 / sub-015 have no speech response (notes), sub-003 the reference
    "broderick2019_natural_openneuro": (".", r"^sub-\d+$", ["sub-001", "sub-003", "sub-015"]),
    "fuglsang2018": (".", r"^S\d+\.mat$", ["S1.mat", "S2.mat", "S3.mat"]),
    "geirnaert2025": ("bids_dataset", r"^sub-\d+$", ["sub-01", "sub-02", "sub-03"]),
    # one PreData folder per experiment kept (exp1 subjects 1-, exp2, exp3)
    "gao2024": (".", r"^exp\d_PreData_\d+$", ["exp1_PreData_1", "exp2_PreData_1", "exp3_PreData_1"]),
    # sub-007: ear amplifier bad (notes)
    "nguyen2025": (".", r"^sub-\d+$", ["sub-001", "sub-002", "sub-007"]),
    "rogachev2024": ("dataCND", r"^dataParticipant_.*\.mat$",
                     ["dataParticipant_NP012301.mat", "dataParticipant_NP022301.mat", "dataParticipant_NP022302.mat"]),
    "calderondepalma2023": ("spectrotemporalModulationsEEG/dataCND", r"^dataSub\d+\.mat$",
                            ["dataSub1.mat", "dataSub2.mat", "dataSub7.mat"]),
    # sub04 / sub07: first-buffer stalls flagged in the notes
    "rotaru2024": (".", r"^2024-AV-GC-AAD-sub\d+_preprocessed\.mat$",
                   ["2024-AV-GC-AAD-sub01_preprocessed.mat", "2024-AV-GC-AAD-sub04_preprocessed.mat",
                    "2024-AV-GC-AAD-sub07_preprocessed.mat"]),
    # sub-01..08: onsets rebuilt from the Net Station log (notes); sub-09 shipped onsets
    "peng2026": (".", r"^sub-\d+$", ["sub-01", "sub-08", "sub-09"]),
}
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".rar")
SUBJECT = r"^(sub-[A-Za-z0-9]+|S_?\d+|R\d{4}|[Ss]ub(ject)?_?\d+)(\.[A-Za-z0-9.]+)?$"


def size(path) -> int:
    path = str(path)
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


def generic(raw):
    """
    The folder (download root or up to two levels down) holding the most subject-like entries (sub-XX, SNN, RNNNN,
    subjectNN; folders or files) by size, keeping the first three in sort order: (folder, pattern, keep) or
    (None, None, []) when there are only archives.
    """
    best = (0, None, [])
    for d, dirs, files in os.walk(raw):
        if os.path.relpath(d, raw).count(os.sep) > 1 or "__MACOSX" in d:
            continue
        hits = sorted(e for e in dirs + files if re.match(SUBJECT, e) and not e.endswith(ARCHIVES))
        if len(hits) < 4:
            continue
        nbytes = sum(size(os.path.join(d, e)) for e in hits)
        if nbytes > best[0]:
            best = (nbytes, os.path.relpath(d, raw), hits)
    _, folder, hits = best
    return (folder, SUBJECT, hits[:3]) if hits else (None, None, [])


def plan(raw, rule=None):
    """(victims, keep): archives directly in `raw`, plus the subject entries of the rule's folder not in its keep list."""
    raw = Path(raw)
    folder, pattern, keep = rule or generic(str(raw))
    victims = [raw / f for f in sorted(os.listdir(raw)) if f.endswith(ARCHIVES) and not f.startswith(".")]
    if folder is not None:
        base = raw / folder
        for k in keep:
            if not (base / k).exists():
                raise FileNotFoundError(f"kept entry missing: {k}")
        victims += [base / e for e in sorted(os.listdir(base)) if re.match(pattern, e) and e not in keep]
    return victims, keep


def validated(review, dataset) -> bool:
    """validation/ and every validation_<ns>/ folder that exists hold a validation.json (spec-less check)."""
    folders = sorted(runlib.run_dir(review, dataset).glob("validation*"))
    return bool(folders) and (runlib.run_dir(review, dataset) / "validation").is_dir() and \
        all((f / "validation.json").exists() for f in folders if f.is_dir())


def prune(raw, rule=None, go=False, review=None, out=print) -> float:
    """Delete (or list) the victims of `plan`; returns GB. Refuses a download dir outside the review root."""
    raw = Path(raw).resolve()
    review = Path(review or runlib.settings()["CNSP_REVIEW"]).resolve()
    if review not in raw.parents:
        raise SystemExit(f"refusing: {raw} is not under {review} (only tmp copies are pruned)")
    victims, keep = plan(raw, rule)
    total = 0
    for v in victims:
        s = size(v)
        total += s
        out(("DELETE " if go else "would delete ") + f"{v.relative_to(raw)} ({s / 1e9:.2f} GB)")
        if go:
            if v.is_dir():
                shutil.rmtree(v)
            else:
                v.unlink()
    out(f"{raw}: {'deleted' if go else 'would delete'} {total / 1e9:.1f} GB; "
        f"kept {keep or 'all extracted data'}")
    return total / 1e9


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("dataset")
    p.add_argument("--download-dir")
    p.add_argument("--go", action="store_true")
    p.add_argument("--skip-check", action="store_true")
    a = p.parse_args(argv)
    review = runlib.settings()["CNSP_REVIEW"]
    if not a.skip_check and not validated(review, a.dataset):
        raise SystemExit(f"{a.dataset}: not validated (no validation/validation.json)")
    raw = a.download_dir or runlib.run_dir(review, a.dataset) / "download"
    prune(raw, PRUNE_RULES.get(a.dataset), a.go, review)
    return 0


if __name__ == "__main__":
    sys.exit(main())
