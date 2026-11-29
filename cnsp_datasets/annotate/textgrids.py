"""
TextGrid reading and the conversion of MFA output into the repository's convention (tiers `words` and `phones`,
times in seconds from the start of the stimulus file). Pure Python: no whisperx, MFA or praatio needed.
"""
from __future__ import annotations

import re
from typing import Dict, List, Mapping, Sequence, Tuple

from cnsp_datasets.standardise.iohelpers import textgrid

Interval = Tuple[float, float, str]

# a quoted string ("" escapes a quote), a bracketed index (long format: item [1], intervals [3]; skipped), a number,
# or the tiers flag
_TOKEN = re.compile(r'"((?:[^"]|"")*)"|\[\d*\]|(<exists>|<absent>)|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)')
# labels MFA writes for silence (empty) and for words/phones it could not model
SILENCE = {"", "sil", "sp", "<eps>"}
UNKNOWN_WORD = "<unk>"
UNKNOWN_PHONE = "spn"


def _tokens(text: str) -> List[str | float]:
    out: List[str | float] = []
    for m in _TOKEN.finditer(text):
        if m.group(1) is not None:
            out.append(m.group(1).replace('""', '"'))
        elif m.group(2) is not None:
            out.append(m.group(2))
        elif m.group(3) is not None:
            out.append(float(m.group(3)))
    return out


def read_textgrid(text: str) -> Dict[str, List[Interval]]:
    """
    The interval tiers of a Praat TextGrid (long or short text format) as {name: [(xmin, xmax, label), ...]},
    empty intervals included. Point tiers are skipped.
    """
    tok = _tokens(text.lstrip("﻿"))
    if tok[:2] != ["ooTextFile", "TextGrid"]:
        raise ValueError("not a Praat TextGrid text file")
    i = 4  # file type, object class, xmin, xmax
    if tok[i] == "<absent>":
        return {}
    n_tiers = int(tok[i + 1])
    i += 2
    tiers: Dict[str, List[Interval]] = {}
    for _ in range(n_tiers):
        cls, name, n = tok[i], tok[i + 1], int(tok[i + 4])
        i += 5
        if cls == "IntervalTier":
            tiers[str(name)] = [(float(tok[i + 3 * k]), float(tok[i + 3 * k + 1]), str(tok[i + 3 * k + 2]))
                                for k in range(n)]
            i += 3 * n
        else:  # TextTier: (time, mark) pairs
            i += 2 * n
    return tiers


def find_tier(tiers: Mapping[str, Sequence[Interval]], kind: str) -> Sequence[Interval]:
    """The `kind` tier ("words" or "phones"): named exactly so, or MFA's "<speaker> - words"."""
    if kind in tiers:
        return tiers[kind]
    matches = [k for k in tiers if k.endswith(f" - {kind}")]
    if len(matches) != 1:
        raise KeyError(f"no unique {kind!r} tier in {sorted(tiers)}")
    return tiers[matches[0]]


def labelled(intervals: Sequence[Interval], silence: set = SILENCE) -> List[Interval]:
    """The intervals with a label (silences and empty fillers dropped), sorted by onset."""
    return sorted((a, b, t) for a, b, t in intervals if t.strip() not in silence)


def mfa_tiers(text: str) -> Dict[str, List[Interval]]:
    """An MFA output TextGrid -> {"words": [...], "phones": [...]} without silences; unknown words kept as <unk>."""
    tiers = read_textgrid(text)
    return {kind: labelled(find_tier(tiers, kind)) for kind in ("words", "phones")}


def stimulus_textgrid(tiers: Mapping[str, Sequence[Interval]], duration: float) -> str:
    """
    The repository's TextGrid for one stimulus: tiers `words` then `phones`, then any others (e.g. the fused
    aligner's QC tier `aligners`), spanning 0..duration.
    """
    end = max([duration] + [b for ivs in tiers.values() for _, b, _ in ivs])
    ordered = {"words": list(tiers.get("words", [])), "phones": list(tiers.get("phones", []))}
    ordered.update({k: list(v) for k, v in tiers.items() if k not in ordered})
    return textgrid(ordered, xmax=round(end, 6))
