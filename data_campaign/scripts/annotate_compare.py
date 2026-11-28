"""
Check automatic annotations (python -m cnsp_datasets.annotate) against the audio and, where a dataset ships expert
alignments, against those.

    python -I data_campaign/scripts/annotate_compare.py <annotations_dir> <source_root> <out_dir> [--ref-dir DIR]
        [--ref-pattern "{name}.TextGrid"]

- envelope check (always): broadband envelope (|hilbert|, 30 Hz low-pass, 1 kHz) averaged around word and phone
  onsets, and the latency of the peak of its rectified derivative (the onset of acoustic energy; should be a few
  tens of ms after the annotated onset, never well before it). Done for MFA, the whisperx word timings and the
  reference.
- transcript check (--text-dir): word error rate of the MFA words against reference texts.
- reference check (--ref-dir): word error rate of the MFA words tier against the reference words (Levenshtein on
  normalised tokens) and onset/offset errors of matched words (MFA and whisperx), phone onset errors within
  matched words with the same number of phones (ARPAbet without stress / gentle position suffixes).
Writes <out_dir>/summary.json, per-file rows (files.tsv) and figures (envelope.png, errors.png).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnsp_datasets.annotate.textgrids import find_tier, labelled, read_textgrid  # noqa: E402

FS = 1000
WIN = (-0.2, 0.4)


def norm_word(w: str) -> str:
    return re.sub(r"[^\w']+", "", w.lower().replace("’", "'")).strip("'")


def norm_phone(p: str) -> str:
    return re.sub(r"\d", "", p.split("_")[0]).upper()


def envelope(path: Path) -> np.ndarray:
    x, fs = soundfile.read(str(path), dtype="float32", always_2d=True)
    env = np.abs(hilbert(x.mean(1)))
    env = resample_poly(env, FS, fs)
    return sosfiltfilt(butter(4, 30, fs=FS, output="sos"), env)


def locked(env: np.ndarray, onsets) -> np.ndarray:
    a, b = int(WIN[0] * FS), int(WIN[1] * FS)
    idx = [int(round(t * FS)) for t in onsets if int(round(t * FS)) + a >= 0 and int(round(t * FS)) + b < len(env)]
    if not idx:
        return np.full(b - a, np.nan)
    z = (env - env.mean()) / env.std()
    return np.mean([z[i + a:i + b] for i in idx], 0)


def rise_latency(avg: np.ndarray) -> float:
    """Latency (ms) of the steepest rise of the onset-locked envelope."""
    d = np.diff(avg)
    return float(np.argmax(d) + WIN[0] * FS + 0.5) if np.isfinite(d).all() else float("nan")


def levenshtein(ref, hyp):
    """(substitutions, deletions, insertions, matched index pairs) of the token sequences."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, dl, ins, pairs = n, m, 0, 0, 0, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] == hyp[j - 1]:
                pairs.append((i - 1, j - 1))
            else:
                s += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dl, i = dl + 1, i - 1
        else:
            ins, j = ins + 1, j - 1
    return s, dl, ins, pairs[::-1]


def words_of(tiers):
    return [(a, b, norm_word(t)) for a, b, t in labelled(find_tier(tiers, "words")) if norm_word(t)]


def phones_in(tiers, a, b):
    return [(x, norm_phone(t)) for x, y, t in labelled(find_tier(tiers, "phones"), {"", "sil", "sp", "spn"})
            if x >= a - 1e-6 and y <= b + 1e-6]


def whisperx_words(asr_json: Path):
    segs = json.loads(asr_json.read_text(encoding="utf-8"))["segments"]
    return [(w["start"], w["end"], norm_word(w["word"])) for s in segs for w in s.get("words", [])
            if w.get("start") is not None and norm_word(w["word"])]


def stats(x):
    x = np.abs(np.asarray(x, float))
    if not len(x):
        return {}
    return {"n": int(len(x)), "median_ms": round(float(np.median(x)) * 1000, 1),
            "p95_ms": round(float(np.percentile(x, 95)) * 1000, 1), "mean_ms": round(float(x.mean()) * 1000, 1),
            "within_20ms": round(float((x <= 0.02).mean()), 3), "within_50ms": round(float((x <= 0.05).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("annotations")
    ap.add_argument("source_root")
    ap.add_argument("out")
    ap.add_argument("--ref-dir")
    ap.add_argument("--ref-pattern", default="{name}.TextGrid")
    ap.add_argument("--text-dir", help="reference transcripts (WER of the MFA words against the text)")
    ap.add_argument("--text-pattern", default="{name}.txt")
    a = ap.parse_args()
    ann, src, out = Path(a.annotations), Path(a.source_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(ann / "annotations.tsv", sep="\t", dtype=str)
    if "copied_from" in index:
        index = index[index.copied_from.isna()]
    curves = {k: [] for k in ("mfa_words", "mfa_phones", "whisperx_words", "ref_words", "ref_phones")}
    rows, err = [], {k: [] for k in ("mfa_onset", "mfa_offset", "whisperx_onset", "phone_onset")}
    signed = {"mfa_onset": [], "whisperx_onset": [], "phone_onset": []}
    totals = np.zeros(4)  # S, D, I, N
    text_totals = np.zeros(4)
    for r in index.itertuples():
        hyp = read_textgrid((ann / r.textgrid).read_text(encoding="utf-8"))
        wx = whisperx_words(ann / r.asr)
        env = envelope(src / r.source_file)
        hw = words_of(hyp)
        curves["mfa_words"].append(locked(env, [w[0] for w in hw]))
        curves["mfa_phones"].append(locked(env, [p[0] for p in phones_in(hyp, 0, 1e9)]))
        curves["whisperx_words"].append(locked(env, [w[0] for w in wx]))
        row = {"name": r.name, "n_words": len(hw), "duration_s": float(r.duration_s)}
        ref_path = Path(a.ref_dir) / a.ref_pattern.format(name=r.name) if a.ref_dir else None
        if ref_path is not None and ref_path.exists():
            ref = read_textgrid(ref_path.read_text(encoding="utf-8"))
            rw = words_of(ref)
            curves["ref_words"].append(locked(env, [w[0] for w in rw]))
            curves["ref_phones"].append(locked(env, [p[0] for p in phones_in(ref, 0, 1e9)]))
            s, d, i, pairs = levenshtein([w[2] for w in rw], [w[2] for w in hw])
            totals += (s, d, i, len(rw))
            on = [hw[j][0] - rw[k][0] for k, j in pairs]
            err["mfa_onset"] += on
            signed["mfa_onset"] += on
            err["mfa_offset"] += [hw[j][1] - rw[k][1] for k, j in pairs]
            _, _, _, wpairs = levenshtein([w[2] for w in rw], [w[2] for w in wx])
            won = [wx[j][0] - rw[k][0] for k, j in wpairs]
            err["whisperx_onset"] += won
            signed["whisperx_onset"] += won
            for k, j in pairs:
                rp, hp = phones_in(ref, *rw[k][:2]), phones_in(hyp, *hw[j][:2])
                if len(rp) == len(hp) and rp:
                    po = [h[0] - q[0] for q, h in zip(rp, hp)]
                    err["phone_onset"] += po
                    signed["phone_onset"] += po
            row.update(ref_words=len(rw), wer=round((s + d + i) / max(len(rw), 1), 4), sub=s, dele=d, ins=i,
                       median_onset_ms=round(float(np.median(np.abs(on))) * 1000, 1) if on else None)
        base, _, idx = r.name.rpartition("_")  # pattern fields: {name}, {base}_{idx}
        text_path = Path(a.text_dir) / a.text_pattern.format(name=r.name, base=base, idx=idx) if a.text_dir else None
        if text_path is not None and text_path.exists():
            ref_text = [w for w in map(norm_word, re.split(r"[\s\-–—]+", text_path.read_text(encoding="utf-8"))) if w]
            s, d, i, _ = levenshtein(ref_text, [w[2] for w in hw])
            text_totals += (s, d, i, len(ref_text))
            row.update(text_words=len(ref_text), text_wer=round((s + d + i) / max(len(ref_text), 1), 4),
                       text_sub=s, text_del=d, text_ins=i)
        rows.append(row)
    lat = {k: rise_latency(np.nanmean(v, 0)) for k, v in curves.items() if v}
    summary = {"files": len(rows), "envelope_rise_latency_ms": lat}
    if totals[3]:
        summary["wer"] = round(float(totals[:3].sum() / totals[3]), 4)
        summary["wer_parts"] = dict(zip(("substitutions", "deletions", "insertions", "ref_words"),
                                        map(int, totals)))
        summary["abs_error"] = {k: stats(v) for k, v in err.items()}
        summary["median_signed_ms"] = {k: round(float(np.median(v)) * 1000, 1) for k, v in signed.items() if v}
    if text_totals[3]:
        summary["text_wer"] = round(float(text_totals[:3].sum() / text_totals[3]), 4)
        summary["text_wer_parts"] = dict(zip(("substitutions", "deletions", "insertions", "ref_words"),
                                             map(int, text_totals)))
    pd.DataFrame(rows).to_csv(out / "files.tsv", sep="\t", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(int(WIN[0] * FS), int(WIN[1] * FS))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for k, v in curves.items():
        if v:
            ax[0 if "words" in k else 1].plot(t, np.nanmean(v, 0), label=f"{k} (rise {lat[k]:.0f} ms)")
    for x, title in zip(ax, ("word onsets", "phone onsets")):
        x.axvline(0, color="k", lw=0.5)
        x.set(title=title, xlabel="time from onset (ms)")
        x.legend(fontsize=7)
    ax[0].set_ylabel("envelope (z)")
    fig.suptitle(f"{ann.name}: onset-locked audio envelope ({len(rows)} files)")
    fig.tight_layout()
    fig.savefig(out / "envelope.png", dpi=120)
    if totals[3]:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bins = np.linspace(-0.15, 0.15, 61)
        for k in ("mfa_onset", "whisperx_onset", "phone_onset"):
            if signed[k]:
                ax.hist(np.clip(signed[k], -0.15, 0.15), bins, histtype="step", density=True, label=k)
        ax.set(xlabel="annotation - reference onset (s)", title=f"{ann.name}: onset errors vs reference")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "errors.png", dpi=120)


if __name__ == "__main__":
    main()
