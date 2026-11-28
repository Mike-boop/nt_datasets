"""Scoring for annotate_benchmark.py (see its docstring): metrics, tables and figures from the cached variants."""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import soundfile
from rapidfuzz.distance import Levenshtein
from scipy.signal import butter, resample_poly, sosfiltfilt

from annotate_benchmark import Item, norm_word, tokens
from cnsp_datasets.annotate.textgrids import find_tier, labelled, read_textgrid

# english_mfa (IPA, english_us_mfa dictionary) -> ARPAbet without stress, for phone comparisons with ARPAbet
# references (Prosodylab, gentle). Allophones (aspirated, palatalised, labialised, dental, flap, glottal stop) go
# to their phoneme; syllabic consonants stay one phone (ARPAbet has AH + consonant, so those words do not count).
IPA2ARPA = {
    "p": "P", "pʰ": "P", "pʲ": "P", "pʷ": "P", "b": "B", "bʲ": "B", "t": "T", "tʰ": "T", "tʲ": "T", "tʷ": "T",
    "t̪": "T", "ɾ": "T", "ɾʲ": "T", "ɾ̃": "N", "ʔ": "T", "d": "D", "dʲ": "D", "d̪": "D", "k": "K", "kʰ": "K",
    "kʷ": "K", "c": "K", "cʰ": "K", "cʷ": "K", "ɡ": "G", "ɡʷ": "G", "ɟ": "G", "ɟʷ": "G", "tʃ": "CH", "dʒ": "JH",
    "f": "F", "fʲ": "F", "v": "V", "vʲ": "V", "θ": "TH", "ð": "DH", "s": "S", "z": "Z", "ʃ": "SH", "ʒ": "ZH",
    "h": "HH", "ç": "HH", "m": "M", "mʲ": "M", "m̩": "M", "ɱ": "M", "n": "N", "n̩": "N", "ɲ": "N", "ŋ": "NG",
    "l": "L", "ɫ": "L", "ɫ̩": "L", "ʎ": "L", "ɹ": "R", "j": "Y", "w": "W",
    "i": "IY", "iː": "IY", "ɪ": "IH", "ej": "EY", "ɛ": "EH", "æ": "AE", "ɑ": "AA", "ɑː": "AA", "ɒ": "AA",
    "ɒː": "AA", "aj": "AY", "aw": "AW", "ɔj": "OY", "ow": "OW", "ə": "AH", "ɐ": "AH", "ʌ": "AH", "ɚ": "ER",
    "ɝ": "ER", "ʊ": "UH", "u": "UW", "uː": "UW", "ʉ": "UW", "ʉː": "UW", "ɔ": "AO", "spn": "SPN",
}
SILENT = {"", "sil", "sp", "spn", "<eps>"}
FS_ENV = 1000


def arpa(label: str, phone_set: Optional[str]) -> str:
    if phone_set == "ipa":
        return IPA2ARPA.get(label, label)
    return re.sub(r"\d", "", label.split("_")[0]).upper()  # Prosodylab AH0 / gentle ah_B -> AH


def load_results(out: Path) -> Dict[str, Dict[str, dict]]:
    """{variant: {item key: result}}."""
    res: Dict[str, Dict[str, dict]] = {}
    for p in sorted((out / "variants").glob("*/*/*.json")):
        res.setdefault(p.parts[-3].replace("__", ":"), {})[f"{p.parts[-2]}/{p.stem}"] = json.loads(p.read_text())
    return res


def timed_words(words) -> List[tuple]:
    return [(float(a), float(b), norm_word(t)) for a, b, t in words if norm_word(t)]


def pairs(ref: List[str], hyp: List[str]) -> List[tuple]:
    """Index pairs of equal tokens on the edit path."""
    out = []
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag == "equal":
            out += [(op.src_start + k, op.dest_start + k) for k in range(op.src_end - op.src_start)]
    return out


def word_phones(phones, a, b):
    return [p for p in phones if (p[0] + p[1]) / 2 >= a and (p[0] + p[1]) / 2 <= b]


def stats(x) -> dict:
    x = np.abs(np.asarray(x, float))
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median_ms": round(float(np.median(x)) * 1e3, 1),
            "p95_ms": round(float(np.percentile(x, 95)) * 1e3, 1),
            "within_20ms": round(float((x <= 0.02).mean()), 3), "within_50ms": round(float((x <= 0.05).mean()), 3)}


_ENV: Dict[str, tuple] = {}


def envelope_slope(item: Item) -> np.ndarray:
    """Slope of the broadband envelope (|x| low-passed at 30 Hz, 1 kHz)."""
    if item.key not in _ENV:
        x, fs = soundfile.read(str(item.audio), dtype="float32", always_2d=True)
        env = resample_poly(np.abs(x.mean(1)), FS_ENV, fs)
        env = sosfiltfilt(butter(4, 30, fs=FS_ENV, output="sos"), env)
        _ENV.clear()  # one file at a time (accou files are long)
        _ENV[item.key] = (np.gradient(env),)
    return _ENV[item.key][0]


def rise_lags(item: Item, onsets) -> np.ndarray:
    """Per word: time from the annotated onset to the steepest envelope rise within -100..+200 ms."""
    slope = envelope_slope(item)
    out = []
    for t in onsets:
        i0, i1 = int(round((t - 0.1) * FS_ENV)), int(round((t + 0.2) * FS_ENV))
        if i0 >= 0 and i1 < len(slope):
            out.append((i0 + np.argmax(slope[i0:i1])) / FS_ENV - t)
    return np.asarray(out)


def score(item: Item, r: dict) -> dict:
    hw = timed_words(r["words"])
    out = {"variant_words": len(hw), "duration": item.duration,
           "asr_seconds": r.get("asr_seconds"), "align_seconds": r.get("align_seconds"),
           "oov": r.get("oov"), "n_tokens": r.get("n_tokens"), "lags": rise_lags(item, [w[0] for w in hw])}
    if item.ref_text:
        ref, hyp = tokens(item.ref_text), tokens(r["transcript"])
        out.update(wer_edits=Levenshtein.distance(ref, hyp), ref_tokens=len(ref),
                   cer_edits=Levenshtein.distance(" ".join(ref), " ".join(hyp)), ref_chars=len(" ".join(ref)))
    if item.ref_textgrid:
        tg = read_textgrid(item.ref_textgrid.read_text(encoding="utf-8"))
        rw = timed_words(labelled(find_tier(tg, "words")))
        rp = [(a, b, arpa(t, "arpabet")) for a, b, t in labelled(find_tier(tg, "phones"), SILENT)]
        hp = [(float(a), float(b), arpa(t, r.get("phone_set"))) for a, b, t in (r.get("phones") or [])
              if t not in SILENT]
        on, off, ph, same_label, n_phone_words = [], [], [], [], 0
        for i, j in pairs([w[2] for w in rw], [w[2] for w in hw]):
            on.append(hw[j][0] - rw[i][0])
            off.append(hw[j][1] - rw[i][1])
            if r.get("phones"):
                a, b = word_phones(rp, *rw[i][:2]), word_phones(hp, *hw[j][:2])
                if a and len(a) == len(b):
                    n_phone_words += 1
                    ph += [y[0] - x[0] for x, y in zip(a, b)]
                    same_label += [x[2] == y[2] for x, y in zip(a, b)]
        out.update(onset=on, offset=off, phone=ph, same_label=same_label, matched=len(on), ref_words=len(rw),
                   phone_words=n_phone_words, ref_lags=rise_lags(item, [w[0] for w in rw]))
    return out


def summarise(scores: List[dict]) -> dict:
    cat = lambda k: np.concatenate([np.asarray(s.get(k, []), float) for s in scores])  # noqa: E731
    dur = sum(s["duration"] for s in scores)
    out = {"files": len(scores), "hours": round(dur / 3600, 3)}
    asr = [s["asr_seconds"] for s in scores if s["asr_seconds"] is not None]
    aln = [s["align_seconds"] for s in scores if s["align_seconds"] is not None]
    out["rtf_asr_gpu"] = round(sum(asr) / dur, 3) if len(asr) == len(scores) else None
    out["rtf_align_cpu"] = round(sum(aln) / dur, 3) if len(aln) == len(scores) else None
    if all(s["oov"] is not None for s in scores):
        out["oov_rate"] = round(sum(s["oov"] for s in scores) / max(sum(s["n_tokens"] for s in scores), 1), 4)
    if "wer_edits" in scores[0]:
        out["wer"] = round(sum(s["wer_edits"] for s in scores) / sum(s["ref_tokens"] for s in scores), 4)
        out["cer"] = round(sum(s["cer_edits"] for s in scores) / sum(s["ref_chars"] for s in scores), 4)
    if "onset" in scores[0]:
        out["matched_words"] = f"{sum(s['matched'] for s in scores)}/{sum(s['ref_words'] for s in scores)}"
        out["word_onset"] = stats(cat("onset"))
        out["word_offset"] = stats(cat("offset"))
        out["word_onset_signed_median_ms"] = round(float(np.median(cat("onset"))) * 1e3, 1)
        if len(cat("phone")):
            out["phone_onset"] = stats(cat("phone"))
            out["phone_words"] = sum(s["phone_words"] for s in scores)
            out["phone_label_agreement"] = round(float(cat("same_label").mean()), 3)
            out["phone_onset_signed_median_ms"] = round(float(np.median(cat("phone"))) * 1e3, 1)
        out["ref_envelope_lag_ms"] = _lag(cat("ref_lags"))
    out["envelope_lag_ms"] = _lag(cat("lags"))
    return out


def _lag(x) -> dict:
    if not len(x):
        return {}
    q = np.percentile(x, [25, 50, 75]) * 1e3
    return {"q25": round(q[0], 1), "median": round(q[1], 1), "q75": round(q[2], 1),
            "before_onset": round(float((x < -0.01).mean()), 3)}


def agreement(res: Dict[str, Dict[str, dict]], items: List[Item]) -> List[dict]:
    """Pairwise word-onset agreement between variants (corpora without reference)."""
    rows = []
    variants = [v for v in res if all(it.key in res[v] for it in items)]
    for v1, v2 in itertools.combinations(variants, 2):
        d, n1 = [], 0
        for it in items:
            w1, w2 = timed_words(res[v1][it.key]["words"]), timed_words(res[v2][it.key]["words"])
            n1 += len(w1)
            d += [w2[j][0] - w1[i][0] for i, j in pairs([w[2] for w in w1], [w[2] for w in w2])]
        rows.append({"a": v1, "b": v2, "matched": f"{len(d)}/{n1}", **stats(d),
                     "signed_median_ms": round(float(np.median(d)) * 1e3, 1) if d else None})
    return rows


def qc_flag(res: Dict[str, Dict[str, dict]], items: List[Item], target: str, checker: str,
            big: float = 0.04) -> List[dict]:
    """
    How well disagreement between `target` (e.g. MFA) and `checker` (e.g. MMS_FA) flags target words whose onset
    is more than `big` s from the reference: precision and recall per threshold on |checker - target - median|.
    """
    err, dis = [], []
    for it in items:
        if it.key not in res.get(target, {}) or it.key not in res.get(checker, {}) or not it.ref_textgrid:
            continue
        rw = timed_words(labelled(find_tier(read_textgrid(it.ref_textgrid.read_text(encoding="utf-8")), "words")))
        hw, mw = timed_words(res[target][it.key]["words"]), timed_words(res[checker][it.key]["words"])
        to_ref = {j: i for i, j in pairs([w[2] for w in rw], [w[2] for w in hw])}
        to_chk = {j: k for j, k in pairs([w[2] for w in hw], [w[2] for w in mw])}
        for j in set(to_ref) & set(to_chk):
            err.append(abs(hw[j][0] - rw[to_ref[j]][0]))
            dis.append(mw[to_chk[j]][0] - hw[j][0])
    if not err:
        return []
    err, dis = np.asarray(err), np.asarray(dis)
    dis = np.abs(dis - np.median(dis))
    bad = err > big
    rows = []
    for thr in (0.02, 0.03, 0.04, 0.06, 0.08, 0.12):
        flag = dis > thr
        tp = int((flag & bad).sum())
        rows.append({"target": target, "checker": checker, "threshold_ms": thr * 1e3, "words": len(err),
                     "errors_gt_ms": big * 1e3, "n_errors": int(bad.sum()), "flagged": int(flag.sum()),
                     "precision": round(tp / max(flag.sum(), 1), 3), "recall": round(tp / max(bad.sum(), 1), 3)})
    return rows


def fold_of(it: Item) -> str:
    """Held-out unit for bias estimates: the story (gwilliams), the half of the book (broderick), else the file."""
    if it.corpus == "gwilliams":
        return it.name.rpartition("_")[0]
    if it.corpus == "broderick":
        return "first half" if int(it.name[-2:]) <= 10 else "second half"
    return it.name


def fusion(res: Dict[str, Dict[str, dict]], items: List[Item], base: str, other: str,
           gate: float = 0.03) -> List[dict]:
    """
    Word onsets of `base` (MFA) and `other` (e.g. the Whisper boundary aligner) combined after removing each one's
    signed median bias, learned on the other folds (fold_of): "bias-corrected" each alone, "mean" (inverse-variance
    weighted, variance from the training folds), and "gated" (the mean where the corrected onsets are within
    `gate` s of each other, else the corrected base). Errors against the reference on the held-out fold.
    """
    rows_by_fold: Dict[str, List[tuple]] = {}
    for it in items:
        if it.key not in res.get(base, {}) or it.key not in res.get(other, {}) or not it.ref_textgrid:
            continue
        rw = timed_words(labelled(find_tier(read_textgrid(it.ref_textgrid.read_text(encoding="utf-8")), "words")))
        bw, ow = timed_words(res[base][it.key]["words"]), timed_words(res[other][it.key]["words"])
        to_ref = {j: i for i, j in pairs([w[2] for w in rw], [w[2] for w in bw])}
        to_oth = {j: k for j, k in pairs([w[2] for w in bw], [w[2] for w in ow])}
        for j in sorted(set(to_ref) & set(to_oth)):
            rows_by_fold.setdefault(fold_of(it), []).append((rw[to_ref[j]][0], bw[j][0], ow[to_oth[j]][0]))
    if len(rows_by_fold) < 2:
        return []
    errs: Dict[str, list] = {k: [] for k in ("base", "other", "base_corrected", "other_corrected", "mean", "gated")}
    biases = []
    for fold, test in rows_by_fold.items():
        train = np.array([r for f, rr in rows_by_fold.items() if f != fold for r in rr])
        test = np.array(test)
        eb, eo = train[:, 1] - train[:, 0], train[:, 2] - train[:, 0]
        bb, bo = np.median(eb), np.median(eo)
        vb = (1.4826 * np.median(np.abs(eb - bb))) ** 2  # robust variances
        vo = (1.4826 * np.median(np.abs(eo - bo))) ** 2
        wb = (1 / vb) / (1 / vb + 1 / vo)
        cb, co = test[:, 1] - bb, test[:, 2] - bo
        mean = wb * cb + (1 - wb) * co
        gated = np.where(np.abs(cb - co) <= gate, mean, cb)
        for k, v in (("base", test[:, 1]), ("other", test[:, 2]), ("base_corrected", cb), ("other_corrected", co),
                     ("mean", mean), ("gated", gated)):
            errs[k] += list(v - test[:, 0])
        biases.append({"fold": fold, "bias_base_ms": round(bb * 1e3, 1), "bias_other_ms": round(bo * 1e3, 1),
                       "weight_base": round(float(wb), 3)})
    rows = []
    for k, e in errs.items():
        rows.append({"base": base, "other": other, "estimate": k, **stats(e),
                     "signed_median_ms": round(float(np.median(e)) * 1e3, 1)})
    rows.append({"base": base, "other": other, "estimate": "folds", "biases": json.dumps(biases)})
    return rows


def asr_wer(out: Path, items: List[Item]) -> List[dict]:
    """WER/CER of every cached ASR transcript (asr/<model>/) and of their ROVER combination, text only."""
    from annotate_benchmark import ROVER_SYSTEMS, _transcript, rover

    hyps: Dict[str, Dict[str, List[str]]] = {}
    for d in sorted((out / "asr").iterdir()):
        for it in items:
            p = d / it.corpus / f"{it.name}.json"
            if p.exists():
                hyps.setdefault(d.name, {})[it.key] = tokens(_transcript(json.loads(p.read_text(encoding="utf-8"))))
    if all(it.key in hyps.get(m, {}) for m in ROVER_SYSTEMS for it in items):
        hyps["rover(" + "+".join(ROVER_SYSTEMS) + ")"] = {it.key: rover([hyps[m][it.key] for m in ROVER_SYSTEMS])
                                                          for it in items}
    rows = []
    for m, h in hyps.items():
        got = [it for it in items if it.key in h]
        ref = {it.key: tokens(it.ref_text) for it in got}
        e = sum(Levenshtein.distance(ref[it.key], h[it.key]) for it in got)
        n = sum(len(ref[it.key]) for it in got)
        ce = sum(Levenshtein.distance(" ".join(ref[it.key]), " ".join(h[it.key])) for it in got)
        cn = sum(len(" ".join(ref[it.key])) for it in got)
        rows.append({"asr": m, "files": f"{len(got)}/{len(items)}", "wer": round(e / n, 4), "cer": round(ce / cn, 4)})
    return rows


def final_table(results: Dict[str, dict]) -> pd.DataFrame:
    """One flat row per variant: the headline numbers (reference corpora)."""
    rows = []
    for v, r in results.items():
        if v.startswith("_") or "word_onset" not in r:
            continue
        w, p = r["word_onset"], r.get("phone_onset", {})
        rows.append({"variant": v, "wer": r.get("wer"), "matched": r["matched_words"],
                     "onset_median_ms": w.get("median_ms"), "onset_p95_ms": w.get("p95_ms"),
                     "within_20ms": w.get("within_20ms"), "within_50ms": w.get("within_50ms"),
                     "onset_signed_median_ms": r["word_onset_signed_median_ms"],
                     "offset_median_ms": r["word_offset"].get("median_ms"),
                     "phone_onset_median_ms": p.get("median_ms"), "phone_onset_p95_ms": p.get("p95_ms"),
                     "phone_signed_median_ms": r.get("phone_onset_signed_median_ms"),
                     "envelope_lag_median_ms": r["envelope_lag_ms"].get("median"),
                     "rtf_asr_gpu": r.get("rtf_asr_gpu"), "rtf_align": r.get("rtf_align_cpu")})
    return pd.DataFrame(rows).sort_values("onset_median_ms")


def evaluate(out: Path, corpora: Dict[str, List[Item]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = load_results(out)
    (out / "tables").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    results: Dict[str, dict] = {}
    signed: Dict[str, Dict[str, np.ndarray]] = {}
    lags: Dict[str, Dict[str, np.ndarray]] = {}
    for corpus, items in corpora.items():
        results[corpus] = {}
        for v, rv in sorted(res.items()):
            got = [it for it in items if it.key in rv]
            if not got:
                continue
            if len(got) < len(items):
                print(f"{v} {corpus}: {len(got)}/{len(items)} items (partial)")
            sc = [score(it, rv[it.key]) for it in got]
            results[corpus][v] = summarise(sc)
            if "onset" in sc[0]:
                signed.setdefault(corpus, {})[v] = np.concatenate([np.asarray(s["onset"], float) for s in sc])
                lags.setdefault(corpus, {})["reference"] = np.concatenate([s["ref_lags"] for s in sc])
            lags.setdefault(corpus, {})[v] = np.concatenate([s["lags"] for s in sc])
        flat = [{"variant": v, **{k: (json.dumps(x) if isinstance(x, dict) else x) for k, x in r.items()}}
                for v, r in results[corpus].items()]
        pd.DataFrame(flat).to_csv(out / "tables" / f"summary_{corpus}.tsv", sep="\t", index=False)
        if items[0].ref_textgrid:
            final_table(results[corpus]).to_csv(out / "tables" / f"final_{corpus}.tsv", sep="\t", index=False)
        if items[0].ref_text:
            rows = asr_wer(out, items)
            results[corpus]["_asr_wer"] = rows
            pd.DataFrame(rows).to_csv(out / "tables" / f"asr_wer_{corpus}.tsv", sep="\t", index=False)
        if not items[0].ref_textgrid:
            rows = agreement(res, items)
            results[corpus]["_agreement"] = rows
            pd.DataFrame(rows).to_csv(out / "tables" / f"agreement_{corpus}.tsv", sep="\t", index=False)
        qc = [r for t in ("mfa-arpa:large-v3", "mfa-cv:large-v3")
              for c in ("mms-fa:large-v3", "scicom-large-v3:large-v3", "wx:large-v3")
              for r in qc_flag(res, items, t, c)]
        fu = [r for b, o in (("mfa-arpa:large-v3", "scicom-large-v3:large-v3"), ("mfa-arpa:ref", "scicom-large-v3:ref"),
                             ("mfa-arpa:large-v3", "scicom-turbo:large-v3"), ("mfa-cv:large-v3", "scicom-large-v3:large-v3"),
                             ("mfa-cv:ref", "scicom-large-v3:ref"), ("mfa-cv:large-v3", "scicom-turbo:large-v3"))
              for r in fusion(res, items, b, o)]
        if fu:
            results[corpus]["_fusion"] = fu
            pd.DataFrame(fu).to_csv(out / "tables" / f"fusion_{corpus}.tsv", sep="\t", index=False)
        if qc:
            results[corpus]["_qc_flag"] = qc
            pd.DataFrame(qc).to_csv(out / "tables" / f"qc_flag_{corpus}.tsv", sep="\t", index=False)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    for corpus, d in signed.items():  # signed word-onset error distributions
        fig, ax = plt.subplots(figsize=(8, 4))
        bins = np.linspace(-0.2, 0.2, 81)
        for v, x in d.items():
            ax.hist(np.clip(x, -0.2, 0.2), bins, histtype="step", density=True,
                    label=f"{v} (median |e| {np.median(np.abs(x)) * 1e3:.0f} ms)")
        ax.set(xlabel="variant - reference word onset (s)", ylabel="density", title=f"{corpus}: word onset errors")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "figures" / f"onset_errors_{corpus}.png", dpi=120)
        plt.close(fig)
    for corpus, d in lags.items():  # onset -> steepest envelope rise
        fig, ax = plt.subplots(figsize=(8, 4))
        bins = np.linspace(-0.1, 0.2, 61)
        for v, x in d.items():
            ax.hist(x, bins, histtype="step", density=True, label=f"{v} (median {np.median(x) * 1e3:.0f} ms)",
                    lw=2 if v == "reference" else 1, color="k" if v == "reference" else None)
        ax.set(xlabel="steepest envelope rise - word onset (s)", ylabel="density",
               title=f"{corpus}: onset to envelope rise")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "figures" / f"envelope_lag_{corpus}.png", dpi=120)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))  # accuracy vs speed (reference corpora)
    for corpus, mk in (("broderick", "o"), ("gwilliams", "s")):
        for v, r in results.get(corpus, {}).items():
            if v.startswith("_") or "word_onset" not in r:
                continue
            rtf = (r["rtf_asr_gpu"] or 0) + (r["rtf_align_cpu"] or 0)
            axes[0].scatter(rtf, r["word_onset"]["median_ms"], marker=mk)
            axes[0].annotate(f"{v} ({corpus[:4]})", (rtf, r["word_onset"]["median_ms"]), fontsize=6)
            if "wer" in r:
                axes[1].scatter(rtf, r["wer"] * 100, marker=mk)
                axes[1].annotate(f"{v} ({corpus[:4]})", (rtf, r["wer"] * 100), fontsize=6)
    axes[0].set(xlabel="real-time factor (ASR on GPU + alignment on CPU)", ylabel="median |word onset error| (ms)")
    axes[1].set(xlabel="real-time factor", ylabel="WER vs reference text (%)")
    fig.suptitle("accuracy vs speed (o: broderick, s: gwilliams; 'ref' variants use the reference text)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "accuracy_vs_speed.png", dpi=120)
    print(json.dumps({c: {v: {k: r[k] for k in ("wer", "word_onset", "phone_onset") if k in r}
                          for v, r in rs.items() if not v.startswith("_")} for c, rs in results.items()}, indent=1))
