"""
Utterances for the forced aligner from whisperx segments. MFA aligns utterance by utterance and works best on
sentence-length stretches, so long segments are split at their largest pause between words, every utterance is
padded a little (the aligner needs some silence around the speech) and neighbours never overlap. Pure Python.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Sequence

MAX_DURATION = 20.0  # s: longer segments are split at a pause between words
MIN_DURATION = 1.0   # s: no piece of a split shorter than this
PAD = 0.15           # s: silence added around each utterance (less where the neighbours are closer)


@dataclass(frozen=True)
class Utterance:
    start: float
    end: float
    text: str


def _timed(words: Sequence[Mapping]) -> List[dict]:
    """whisperx words with their timings; an untimed word (digits, symbols) joins the previous timed one."""
    out: List[dict] = []
    for w in words:
        text = str(w.get("word", "")).strip()
        if not text:
            continue
        if "start" in w and "end" in w and w["start"] is not None and w["end"] is not None:
            out.append({"word": text, "start": float(w["start"]), "end": float(w["end"])})
        elif out:
            out[-1]["word"] += " " + text
        else:  # untimed first word: carried by the next timed one
            out.append({"word": text, "start": None, "end": None})
    if out and out[0]["start"] is None:
        first = out.pop(0)["word"]
        if not out:
            return []
        out[0]["word"] = first + " " + out[0]["word"]
    return out


def _split(words: List[dict], max_duration: float, min_duration: float) -> List[List[dict]]:
    """Split a run of timed words at the largest pause until every piece is <= max_duration (if possible)."""
    if len(words) < 2 or words[-1]["end"] - words[0]["start"] <= max_duration:
        return [words]
    best, gap = None, -1.0
    for k in range(1, len(words)):
        left, right = words[k - 1]["end"] - words[0]["start"], words[-1]["end"] - words[k]["start"]
        g = words[k]["start"] - words[k - 1]["end"]
        if left >= min_duration and right >= min_duration and g > gap:
            best, gap = k, g
    if best is None:
        return [words]
    return _split(words[:best], max_duration, min_duration) + _split(words[best:], max_duration, min_duration)


def utterances(segments: Sequence[Mapping], duration: float, max_duration: float = MAX_DURATION,
               min_duration: float = MIN_DURATION, pad: float = PAD) -> List[Utterance]:
    """
    Utterances (file time, s) from whisperx segments {"start", "end", "text", "words": [{"word", "start", "end"}]}.
    Segments without word timings are kept whole. Padding is `pad` on each side, reduced to the midpoint of the
    pause where neighbours are closer (or overlap), and clipped to [0, duration].
    """
    raw: List[List[float | str]] = []
    for seg in segments:
        words = _timed(seg.get("words") or [])
        if words:
            for piece in _split(words, max_duration, min_duration):
                raw.append([piece[0]["start"], piece[-1]["end"], " ".join(w["word"] for w in piece)])
        elif str(seg.get("text", "")).strip() and seg.get("start") is not None:
            raw.append([float(seg["start"]), float(seg["end"]), str(seg["text"]).strip()])
    raw.sort(key=lambda r: r[0])
    out: List[Utterance] = []
    for i, (a, b, text) in enumerate(raw):
        lo = a - pad if i == 0 else max(a - pad, (raw[i - 1][1] + a) / 2)
        hi = b + pad if i == len(raw) - 1 else min(b + pad, (b + raw[i + 1][0]) / 2)
        lo, hi = max(0.0, lo), min(float(duration), hi)
        if out and lo < out[-1].end:  # overlapping segments: meet in the middle of the overlap
            lo = out[-1].end
        if hi - lo >= 0.05:
            out.append(Utterance(round(lo, 4), round(hi, 4), text))
    return out
