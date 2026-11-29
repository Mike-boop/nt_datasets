"""
Fusion of two word aligners (MFA and the Scicom Whisper boundary aligner): per word, each aligner's onset and offset
minus its bias, then their weighted mean. Phones come from MFA, shifted by their word's onset correction. Pure
Python.

The bias constants (fusion_bias.json, next to this file) are per language: the signed median error of each aligner
against hand-checked references, learned in the annotation benchmark of 2026-11-27 by
data_campaign/scripts/annotate_fusion_bias.py (provenance in the file). English: the mean of ds004408 (Broderick,
Prosodylab) and MEG-MASC (gwilliams, gentle); Dutch: CGN comp-o. Other languages: no correction (bias 0, equal
weights).
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

Interval = Tuple[float, float, str]

BIAS_FILE = Path(__file__).with_name("fusion_bias.json")
NO_CORRECTION = {k: {"mfa_bias_s": 0.0, "scicom_bias_s": 0.0, "mfa_weight": 0.5} for k in ("onset", "offset")}
MIN_WORD = 0.01  # s: shortest word interval after fusion
QC_TIER = "aligners"


def norm_word(w: str) -> str:
    """Lower case, punctuation stripped (apostrophes inside a word kept): the token both aligners are matched on."""
    return re.sub(r"[^\w']+", "", w.lower().replace("’", "'")).strip("'")


@lru_cache(maxsize=1)
def _table() -> dict:
    return json.loads(BIAS_FILE.read_text(encoding="utf-8"))


def constants(language: Optional[str], reference: Optional[str] = None) -> Tuple[dict, str]:
    """
    ({"onset": {...}, "offset": {...}}, description) for a language: the pooled constants, or those of one
    benchmark reference corpus (e.g. "broderick" for the Prosodylab convention). Languages without constants get no
    correction.
    """
    entry = _table().get(language or "")
    if entry is None:
        if reference:
            raise ValueError(f"no fusion bias constants for language {language!r}")
        return NO_CORRECTION, "none"
    if reference:
        if reference not in entry["per_corpus"]:
            raise ValueError(f"no fusion bias constants for {reference!r} ({language}); "
                             f"have {sorted(entry['per_corpus'])}")
        return entry["per_corpus"][reference], f"{language}:{reference}"
    return {k: entry[k] for k in ("onset", "offset")}, f"{language}:{'+'.join(entry['words'])}"


def match(a: Sequence[str], b: Sequence[str]) -> Dict[int, int]:
    """Index pairs (a -> b) of equal, non-empty tokens on the matching path."""
    out = {}
    for tag, i1, i2, j1, _ in SequenceMatcher(None, list(a), list(b), autojunk=False).get_opcodes():
        if tag == "equal":
            out.update({i1 + k: j1 + k for k in range(i2 - i1) if a[i1 + k]})
    return out


def _non_overlapping(items: List[dict]) -> None:
    """Sorted by onset; an interval that runs into the next one ends where the next starts."""
    items.sort(key=lambda w: w["start"])
    for prev, cur in zip(items, items[1:]):
        if prev["end"] > cur["start"]:
            prev["end"] = max(cur["start"], prev["start"] + 1e-4)
            cur["start"] = max(cur["start"], prev["end"])
            cur["end"] = max(cur["end"], cur["start"] + 1e-4)


def fuse(mfa_words: Sequence[Interval], mfa_phones: Sequence[Interval], scicom_words: Sequence[Interval],
         bias: Optional[dict] = None) -> Tuple[Dict[str, List[Interval]], List[dict]]:
    """
    Fused tiers {"words", "phones", "aligners"} and per-word records. Words are MFA's (labels too). A word both
    aligners have (equal normalised token on the matching path) gets the weighted mean of the bias-corrected
    onsets/offsets; a word only MFA has gets MFA's corrected times; a word only Scicom has (e.g. an utterance MFA
    could not align) is added with Scicom's corrected times where it overlaps no MFA word. Records:
    {"word", "start", "end", "aligners": "mfa+scicom" | "mfa" | "scicom", "mfa": [on, off] | None,
    "scicom": [on, off] | None, "onset_disagreement_ms", "offset_disagreement_ms"} (corrected Scicom minus
    corrected MFA; None unless both). The `aligners` tier labels each word "<aligners> <|onset disagreement| ms>".
    """
    on, off = (bias or NO_CORRECTION)["onset"], (bias or NO_CORRECTION)["offset"]
    a = [norm_word(t) for _, _, t in mfa_words]
    b = [norm_word(t) for _, _, t in scicom_words]
    pairs = match(a, b)
    words: List[dict] = []
    for i, (s0, e0, label) in enumerate(mfa_words):
        ms, me = s0 - on["mfa_bias_s"], e0 - off["mfa_bias_s"]
        rec = {"word": label, "mfa": [s0, e0], "scicom": None, "aligners": "mfa", "start": ms, "end": me,
               "onset_disagreement_ms": None, "offset_disagreement_ms": None, "_mfa_start": s0}
        if i in pairs:
            s1, e1, _ = scicom_words[pairs[i]]
            ss, se = s1 - on["scicom_bias_s"], e1 - off["scicom_bias_s"]
            rec.update(scicom=[s1, e1], aligners="mfa+scicom",
                       start=on["mfa_weight"] * ms + (1 - on["mfa_weight"]) * ss,
                       end=off["mfa_weight"] * me + (1 - off["mfa_weight"]) * se,
                       onset_disagreement_ms=round((ss - ms) * 1e3, 1),
                       offset_disagreement_ms=round((se - me) * 1e3, 1))
        words.append(rec)
    used = set(pairs.values())
    spans = sorted((s, e) for s, e, _ in mfa_words)
    for j, (s1, e1, label) in enumerate(scicom_words):
        if j in used or not b[j] or any(s < e1 and s1 < e for s, e in spans):
            continue
        words.append({"word": b[j], "mfa": None, "scicom": [s1, e1], "aligners": "scicom",
                      "start": s1 - on["scicom_bias_s"], "end": e1 - off["scicom_bias_s"],
                      "onset_disagreement_ms": None, "offset_disagreement_ms": None, "_mfa_start": None})
    for w in words:
        w["start"] = max(0.0, w["start"])
        w["end"] = max(w["end"], w["start"] + MIN_WORD)
    _non_overlapping(words)

    # phones: shifted with the onset correction of the MFA word they belong to (midpoint inside the word)
    shift = sorted((w["mfa"][0], w["mfa"][1], w["start"] - w["_mfa_start"]) for w in words if w["mfa"])
    phones: List[dict] = []
    k = 0
    for p0, p1, label in sorted(mfa_phones):
        mid = (p0 + p1) / 2
        while k < len(shift) and shift[k][1] < mid:
            k += 1
        d = shift[k][2] if k < len(shift) and shift[k][0] <= mid <= shift[k][1] else 0.0
        phones.append({"start": max(0.0, p0 + d), "end": max(0.0, p1 + d), "label": label})
    _non_overlapping(phones)

    r6 = lambda x: round(float(x), 6)  # noqa: E731
    records = [{k: (r6(v) if k in ("start", "end") else v) for k, v in w.items() if k != "_mfa_start"} for w in words]
    tiers = {
        "words": [(r["start"], r["end"], r["word"]) for r in records],
        "phones": [(r6(p["start"]), r6(p["end"]), p["label"]) for p in phones],
        QC_TIER: [(r["start"], r["end"], r["aligners"] if r["onset_disagreement_ms"] is None else
                   f"{r['aligners']} {abs(r['onset_disagreement_ms']):.0f}") for r in records],
    }
    return tiers, records


def summary(records: Sequence[dict]) -> dict:
    """Counts per aligner combination and the median |onset disagreement| (ms), for annotations.tsv."""
    import numpy as np

    dis = [abs(r["onset_disagreement_ms"]) for r in records if r["onset_disagreement_ms"] is not None]
    return {"n_words_both": sum(r["aligners"] == "mfa+scicom" for r in records),
            "n_words_mfa_only": sum(r["aligners"] == "mfa" for r in records),
            "n_words_scicom_only": sum(r["aligners"] == "scicom" for r in records),
            "onset_disagreement_median_ms": round(float(np.median(dis)), 1) if dis else None,
            "onset_disagreement_gt50ms": sum(d > 50 for d in dis)}
