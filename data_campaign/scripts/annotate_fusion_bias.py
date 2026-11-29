"""
Per-language bias constants for the fused aligner (cnsp_datasets/annotate/fusion_bias.json) from the cached
benchmark results (annotate_benchmark.py), and how well they do per corpus.

    python -I data_campaign/scripts/annotate_fusion_bias.py <benchmark folder> [--write]

For each language, words matched to the reference in both MFA and Scicom (same matching as the benchmark's fusion)
give, per corpus, aligner and boundary (onset, offset), bias = median of (aligner - reference) and the weight of MFA
in the mean = inverse robust variance (as the benchmark's fusion); the constants are their means over the corpora of
the language (each corpus weighted equally). The printed table scores, per corpus, MFA, Scicom and the fused
estimate with the pooled constants (in-sample), with the corpus's own constants and with those of the other corpora
of the language (leave-one-corpus-out). The gwilliams references are rebuilt from the shipped events when the
standardised copy the benchmark read is gone.
--write stores the constants (with their provenance) in the package.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate_benchmark import CORPORA, REPO, REVIEW, Item  # noqa: E402
from annotate_benchmark_eval import load_results, pairs, stats, timed_words  # noqa: E402
from cnsp_datasets.annotate.textgrids import find_tier, labelled, read_textgrid  # noqa: E402
from cnsp_datasets.standardise.iohelpers import textgrid  # noqa: E402

SETS = {"en": ("mfa-arpa:large-v3", "scicom-turbo:large-v3", ("broderick", "gwilliams")),
        "nl": ("mfa-cv:large-v3", "scicom-turbo:large-v3", ("cgn",))}
TARGET = REPO / "cnsp_datasets/annotate/fusion_bias.json"


def gwilliams_items():
    """
    MEG-MASC items with the reference TextGrids rebuilt from the shipped events of sub-01 (as the adaptor does), in
    <benchmark>/refs/gwilliams, for when the standardised copy the benchmark read is gone.
    """
    import ast

    import pandas as pd

    root = REVIEW / "gwilliams2023/download"
    refs = REVIEW / "annotate_benchmark/refs/gwilliams"
    refs.mkdir(parents=True, exist_ok=True)
    for ev in sorted(root.glob("sub-01/ses-0/meg/*_events.tsv")):
        df = pd.read_csv(ev, sep="\t")
        rows = [dict(ast.literal_eval(t), duration=d) for t, d in zip(df.trial_type, df.duration)]
        for name in {Path(r["sound"]).name.replace(".0.wav", "").replace(".wav", "").lower()
                     for r in rows if r["kind"] == "sound"}:
            mine = [r for r in rows if r["kind"] in ("word", "phoneme")
                    and Path(r["sound"]).name.replace(".wav", "").lower() == name]
            (refs / f"{name}.TextGrid").write_text(textgrid(
                {tier: [(r["start"], r["start"] + r["duration"], str(r[key])) for r in mine if r["kind"] == kind]
                 for kind, tier, key in (("word", "words", "word"), ("phoneme", "phones", "phoneme"))}))
    return [Item("gwilliams", tg.stem, root / f"stimuli/audio/{tg.stem}.wav", 0.0, "en", tg)
            for tg in sorted(refs.glob("*.TextGrid"))]


def items(corpus):
    return gwilliams_items() if corpus == "gwilliams" else CORPORA[corpus]()


def triples(res, items, base, other):
    """[(ref_on, ref_off, base_on, base_off, other_on, other_off)] for words matched in all three."""
    out = []
    for it in items:
        if it.key not in res.get(base, {}) or it.key not in res.get(other, {}):
            continue
        rw = timed_words(labelled(find_tier(read_textgrid(it.ref_textgrid.read_text(encoding="utf-8")), "words")))
        bw, ow = timed_words(res[base][it.key]["words"]), timed_words(res[other][it.key]["words"])
        to_ref = {j: i for i, j in pairs([w[2] for w in rw], [w[2] for w in bw])}
        to_oth = {j: k for j, k in pairs([w[2] for w in bw], [w[2] for w in ow])}
        out += [(*rw[to_ref[j]][:2], *bw[j][:2], *ow[to_oth[j]][:2]) for j in sorted(set(to_ref) & set(to_oth))]
    return np.asarray(out)


def _one(t):
    out = {}
    for k, (r, b, o) in {"onset": (0, 2, 4), "offset": (1, 3, 5)}.items():
        eb, eo = t[:, b] - t[:, r], t[:, o] - t[:, r]
        bb, bo = np.median(eb), np.median(eo)
        vb = (1.4826 * np.median(np.abs(eb - bb))) ** 2  # robust variances, as in the benchmark's fusion
        vo = (1.4826 * np.median(np.abs(eo - bo))) ** 2
        out[k] = {"mfa_bias_s": float(bb), "scicom_bias_s": float(bo),
                  "mfa_weight": float((1 / vb) / (1 / vb + 1 / vo))}
    return out


def constants(blocks):
    """Per-corpus constants (signed medians, inverse robust variance weight), averaged over the corpora."""
    per = [_one(t) for t in blocks.values()]
    return {k: {f: round(float(np.mean([p[k][f] for p in per])), 4 if f.endswith("_s") else 3) for f in per[0][k]}
            for k in per[0]}


def fused_onset_errors(t, c):
    on = c["onset"]
    f = on["mfa_weight"] * (t[:, 2] - on["mfa_bias_s"]) + (1 - on["mfa_weight"]) * (t[:, 4] - on["scicom_bias_s"])
    return f - t[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    res = load_results(Path(a.benchmark))
    table = {}
    for lang, (base, other, corpora) in SETS.items():
        blocks = {c: triples(res, items(c), base, other) for c in corpora}
        pooled = constants(blocks)
        table[lang] = {**pooled, "mfa": base.split(":")[0], "scicom": other.split(":")[0],
                       "words": {c: len(b) for c, b in blocks.items()},
                       "per_corpus": {c: constants({c: b}) for c, b in blocks.items()}}
        print(f"== {lang}: pooled {json.dumps(pooled)}")
        for c, t in blocks.items():
            rows = {"mfa": t[:, 2] - t[:, 0], "scicom": t[:, 4] - t[:, 0],
                    "fused (pooled)": fused_onset_errors(t, pooled),
                    "fused (own corpus)": fused_onset_errors(t, constants({c: t}))}
            if len(blocks) > 1:
                rows["fused (other corpora)"] = fused_onset_errors(t, constants({k: v for k, v in blocks.items()
                                                                                  if k != c}))
            rows["mean, no bias"] = (t[:, 2] + t[:, 4]) / 2 - t[:, 0]
            for name, e in rows.items():
                print(f"  {c:10s} {name:22s} {json.dumps(stats(e))} signed {np.median(e) * 1e3:+.1f} ms")
    if a.write:
        doc = {"_provenance": (
            "Signed median errors (aligner - reference) of word onsets/offsets from the annotation benchmark of "
            f"2026-11-27 (tmp/review/annotate_benchmark), computed by data_campaign/scripts/annotate_fusion_bias.py "
            f"on {datetime.date.today().isoformat()}. Transcript: whisperx large-v3; same utterances for both "
            "aligners. English: MFA english_us_arpa (acoustic + dictionary + G2P) and Scicom turbo against "
            "ds004408 (Broderick, Prosodylab, checked by eye) and MEG-MASC (gwilliams, gentle), each corpus "
            "weighted equally (the mean of the per-corpus values). Dutch: MFA dutch_cv with a G2P trained from its "
            "dictionary and Scicom turbo against CGN comp-o (bentum2023 XML). mfa_weight: inverse robust variance "
            "weight of MFA in the mean. "
            "The two English references disagree in sign (Broderick +10 ms, gwilliams -10 ms for MFA), so the "
            "pooled English bias is near zero and mostly a convention; per_corpus holds the per-corpus values."),
            **table}
        TARGET.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
