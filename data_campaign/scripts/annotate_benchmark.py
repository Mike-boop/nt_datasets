"""
Benchmark of transcription / forced-alignment variants on corpora with ground truth (README.md in the output folder).

    python -I data_campaign/scripts/annotate_benchmark.py run  <out> --variants wx:large-v3 mfa-arpa:large-v3 ...
    python -I data_campaign/scripts/annotate_benchmark.py eval <out>

Interface (extend by adding to CORPORA / VARIANTS):
- a corpus is a function returning Items (name, audio path, duration, language, ref_textgrid, ref_text);
- a variant is a function (items: list[Item], ctx: Ctx) -> {item.key: Result} where Result is a dict
  {"words": [[onset, offset, label], ...], "phones": [[...]] or None, "transcript": str,
   "asr_seconds": float or None (GPU), "align_seconds": float or None (CPU), "device": str, "oov": int or None,
   "n_tokens": int or None, "phone_set": "arpabet" | "ipa" | ...}.
  Results are cached as JSON in <out>/variants/<variant>/<corpus>/<name>.json; a variant is only called for items
  without a result, so runs resume. Variants that need an ASR transcript take it from ctx.asr(model, items), cached
  in <out>/asr/<model>/<corpus>/<name>.json.
- `eval` scores every cached variant: word onset/offset errors against the reference TextGrid (matched words),
  phone onset errors (matched words with as many phones; IPA mapped to ARPAbet with IPA2ARPA), WER/CER against the
  reference text, OOV rate, real-time factors, an envelope check (onset -> steepest envelope rise), and pairwise
  agreement where there is no reference (accou2023). Writes results.json, tables/*.tsv and figures/*.png.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import soundfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # annotate_benchmark_eval (python -I drops it)
from cnsp_datasets.annotate import mfa  # noqa: E402
from cnsp_datasets.annotate.chunking import utterances  # noqa: E402
from cnsp_datasets.annotate.textgrids import find_tier, labelled, mfa_tiers, read_textgrid  # noqa: E402
from cnsp_datasets.standardise.iohelpers import textgrid  # noqa: E402

REVIEW = Path("/data_storage/gu08wuvu/datasets/tmp/review")
CACHE = REVIEW / "annotate_cache"
MFA_MODELS = CACHE / "mfa" / "pretrained_models"
PILOT = REVIEW / "annotate_pilot"


# ---------------------------------------------------------------------------------------------------------------
# corpora
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Item:
    corpus: str
    name: str
    audio: Path
    duration: float
    language: str
    ref_textgrid: Optional[Path] = None  # reference word (and phone) timings
    ref_text: Optional[str] = None       # reference transcript

    @property
    def key(self) -> str:
        return f"{self.corpus}/{self.name}"


def _dur(p: Path) -> float:
    return soundfile.info(str(p)).duration


def broderick() -> List[Item]:
    """ds004408 (Broderick/Di Liberto, 'The Old Man and the Sea'): 20 x ~3 min, Prosodylab words + phones."""
    d = REVIEW / "broderick2019_natural/ds004408/stimuli"
    out = []
    for wav in sorted(d.glob("audio*.wav")):
        tg = wav.with_suffix(".TextGrid")
        words = [t for _, _, t in labelled(find_tier(read_textgrid(tg.read_text(encoding="utf-8")), "words"))]
        out.append(Item("broderick", wav.stem, wav, _dur(wav), "en", tg, " ".join(words)))
    return out


def gwilliams() -> List[Item]:
    """MEG-MASC: 30 TTS wavs; gentle words + phones (with gaps) and the produced texts (with word lists)."""
    root = REVIEW / "gwilliams2023"
    out = []
    for wav in sorted((root / "standardised/stimuli/audio").glob("*.wav")):
        base, _, idx = wav.stem.rpartition("_")
        text = (root / f"download/stimuli/text_with_wordlists/{base}_produced_{idx}.txt").read_text(encoding="utf-8")
        tg = root / f"standardised/derivatives/cnsp_features/audio/textgrid/{wav.stem}.TextGrid"
        out.append(Item("gwilliams", wav.stem, wav, _dur(wav), "en", tg, text))
    return out


ACCOU = ("audiobook_1_1", "audiobook_7_1", "podcast_1", "audiobook_7_2", "podcast_13")


def accou() -> List[Item]:
    """SparrKULee (Flemish): no reference; pairwise agreement and envelope check only."""
    d = REVIEW / "accou2023/standardised/stimuli/audio"
    return [Item("accou", n, d / f"{n}.wav", _dur(d / f"{n}.wav"), "nl") for n in ACCOU]


def cgn() -> List[Item]:
    """
    CGN comp-o (Netherlands Dutch read stories, 11 files, 1.36 h) as played in bentum2023: word + phoneme times from
    the bentum2023 XMLs (corpus segmentation; how much was hand-checked is not documented), built by
    annotate_cgn_refs.py into <benchmark>/refs/cgn.
    """
    refs = REVIEW / "annotate_benchmark/refs/cgn"
    wavs = Path("/data_storage/gu08wuvu/datasets/cgn_selected/data/audio/wav/comp-o/nl")
    out = []
    for tg in sorted(refs.glob("*.TextGrid")):
        words = [t for _, _, t in labelled(find_tier(read_textgrid(tg.read_text(encoding="utf-8")), "words"))]
        wav = wavs / f"{tg.stem}.wav"
        out.append(Item("cgn", tg.stem, wav, _dur(wav), "nl", tg, " ".join(words)))
    return out


SCHUELLER = ("audiobook1_1", "audiobook1_2", "audiobook2_1", "audiobook2_2")  # 3/4 repeat 2/1


def schueller() -> List[Item]:
    """schueller2024 (German audiobook): no reference on disk; agreement and envelope check only."""
    d = REVIEW / "schueller2024/standardised/stimuli/audio"
    return [Item("schueller", n, d / f"{n}.wav", _dur(d / f"{n}.wav"), "de") for n in SCHUELLER]


CORPORA: Dict[str, Callable[[], List[Item]]] = {"broderick": broderick, "gwilliams": gwilliams, "accou": accou,
                                                "cgn": cgn, "schueller": schueller}


# ---------------------------------------------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------------------------------------------

def norm_word(w: str) -> str:
    return re.sub(r"[^\w']+", "", w.lower().replace("’", "'")).strip("'")


def tokens(text: str) -> List[str]:
    return [t for t in (norm_word(w) for w in re.split(r"[\s\-–—]+", text)) if t]


def dictionary_words(path: Path) -> set:
    words = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = line.split("\t", 1)[0].split(" ", 1)[0].strip()
            if w:
                words.add(w.lower())
    return words


# ---------------------------------------------------------------------------------------------------------------
# context: ASR cache, MFA runs
# ---------------------------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self, out: Path, mfa_jobs: int = 4):
        self.out, self.mfa_jobs = out, mfa_jobs
        self._transcribers: Dict[str, object] = {}

    def asr_path(self, model: str, item: Item) -> Path:
        return self.out / "asr" / model / item.corpus / f"{item.name}.json"

    def asr(self, model: str, items: List[Item]) -> Dict[str, dict]:
        """
        whisperx ASR + word alignment per item (cached); {key: {"language", "segments", "asr_seconds", ...}}.
        All ASR first, then all word alignments, so each model is loaded once (the GPU holds one at a time).
        """
        todo = []
        for it in items:
            p = self.asr_path(model, it)
            if not p.exists() and model == "large-v3":
                self._seed_from_pilot(it, p)
            if not p.exists():
                todo.append(it)
        if todo:
            tr = self._transcriber(model)
            stage1 = {}
            for it in todo:
                partial = self.asr_path(model, it).with_suffix(".asr_only.json")
                if not partial.exists():
                    from cnsp_datasets.annotate.asr import load_audio

                    tr.language = it.language
                    r = tr.transcribe(load_audio(it.audio))
                    partial.parent.mkdir(parents=True, exist_ok=True)
                    partial.write_text(json.dumps(r), encoding="utf-8")
                    print(f"{model} {it.key}: {it.duration:.0f} s, ASR {r['seconds']:.0f} s", flush=True)
                stage1[it.key] = json.loads(partial.read_text(encoding="utf-8"))
            for it in todo:
                from cnsp_datasets.annotate.asr import load_audio

                r = stage1[it.key]
                words = tr.align(load_audio(it.audio), r["segments"], it.language)
                self.asr_path(model, it).write_text(json.dumps({
                    "language": it.language, "segments": words["segments"], "asr_seconds": r["seconds"],
                    "wav2vec2_seconds": words["seconds"], "model": model, "device": tr.device,
                    "compute_type": tr.compute_type, "batch_size": tr.batch_size}), encoding="utf-8")
                self.asr_path(model, it).with_suffix(".asr_only.json").unlink()
            tr._free_align()
        return {it.key: json.loads(self.asr_path(model, it).read_text(encoding="utf-8")) for it in items}

    @staticmethod
    def _seed_from_pilot(it: Item, p: Path) -> None:
        """Reuse the 2026-11-27 pilot's large-v3 caches (same settings: int8_float16, batch 2, T400)."""
        folder = {"broderick": "broderick2019", "gwilliams": "gwilliams2023", "accou": "accou2023"}.get(it.corpus)
        if folder is None:
            return
        work = PILOT / folder / "work" / "audio"
        a, w = work / f"{it.name}.asr.json", work / f"{it.name}.words.json"
        if a.exists() and w.exists():
            asr, words = json.loads(a.read_text()), json.loads(w.read_text())
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"language": words["language"], "segments": words["segments"],
                                     "asr_seconds": asr["seconds"], "wav2vec2_seconds": words["seconds"],
                                     "model": "large-v3", "device": "cuda", "compute_type": "int8_float16",
                                     "batch_size": 2, "seeded_from": str(work)}), encoding="utf-8")

    def _transcriber(self, model: str):
        from cnsp_datasets.annotate.asr import Transcriber

        if model not in self._transcribers:
            for t in self._transcribers.values():  # one model on the 4 GB GPU at a time
                t._asr = None
                t._align.clear()
                t._empty_cache()
            batch = 2 if model == "large-v3" else 8  # the largest that fits (halved on out-of-memory)
            self._transcribers = {model: Transcriber(model=model, batch_size=batch,
                                                     download_root=str(CACHE / "whisper"))}
        return self._transcribers[model]

    def mfa_align(self, tag: str, items: List[Item], utts: Dict[str, list], models: dict) -> Dict[str, dict]:
        """One `mfa align` over the items ({key: [Utterance]}); {key: {"words", "phones", "align_seconds"}}."""
        base = self.out / "mfa_work" / tag.replace("/", "_").replace(":", "_")
        corpus, aligned = base / "corpus", base / "aligned"
        shutil.rmtree(base, ignore_errors=True)
        from cnsp_datasets.annotate.asr import load_audio

        ids = {}
        for k, it in enumerate(items):
            uid = f"s{k:04d}"
            ids[uid] = it
            (corpus / uid).mkdir(parents=True, exist_ok=True)
            soundfile.write(corpus / uid / f"{uid}.wav", load_audio(it.audio), 16000, subtype="PCM_16")
            (corpus / uid / f"{uid}.TextGrid").write_text(
                textgrid({uid: [(u.start, u.end, u.text) for u in utts[it.key]]}, xmax=round(it.duration, 6)),
                encoding="utf-8")
        t = time.time()
        mfa.align(corpus, aligned, models, num_jobs=self.mfa_jobs, log_path=base / "mfa.log")
        seconds = time.time() - t
        total = sum(it.duration for it in items)
        out = {}
        for uid, it in ids.items():
            found = list(aligned.rglob(f"{uid}.TextGrid"))
            if found:
                tiers = mfa_tiers(found[0].read_text(encoding="utf-8"))
                out[it.key] = {"words": tiers["words"], "phones": tiers["phones"],
                               "align_seconds": seconds * it.duration / total}
        shutil.rmtree(corpus, ignore_errors=True)
        print(f"MFA {tag}: {len(items)} files, {total:.0f} s audio in {seconds:.0f} s", flush=True)
        return out


# ---------------------------------------------------------------------------------------------------------------
# variants
# ---------------------------------------------------------------------------------------------------------------

def _transcript(asr: dict) -> str:
    return " ".join(s["text"].strip() for s in asr["segments"])


def whisperx_words(model: str):
    """whisperx word timings alone (wav2vec2 CTC alignment), no phones."""
    def run(items: List[Item], ctx: Ctx) -> Dict[str, dict]:
        out = {}
        for key, a in ctx.asr(model, items).items():
            words = [[w["start"], w["end"], w["word"]] for s in a["segments"] for w in s.get("words", [])
                     if w.get("start") is not None]
            out[key] = {"words": words, "phones": None, "transcript": _transcript(a),
                        "asr_seconds": a["asr_seconds"] + a["wav2vec2_seconds"], "align_seconds": 0.0,
                        "device": a["device"], "oov": None, "n_tokens": None, "phone_set": None}
        return out
    return run


MFA_SETS = {
    "arpa": {"en": {"acoustic": "english_us_arpa", "dictionary": "english_us_arpa", "g2p": "english_us_arpa"}},
    "ipa": {"en": {"acoustic": "english_mfa", "dictionary": "english_us_mfa", "g2p": "english_us_mfa"}},
    "cv": {"nl": {"acoustic": "dutch_cv", "dictionary": "dutch_cv",
                  "g2p": str(CACHE / "mfa/trained/dutch_cv_g2p.zip")}},
    "fonilex": {"nl": {"acoustic": "dutch_cv", "dictionary": str(CACHE / "mfa/fonilex_cv.dict"),
                       "g2p": str(CACHE / "mfa/trained/dutch_cv_g2p.zip")}},
    "gmfa": {"de": {"acoustic": "german_mfa", "dictionary": "german_mfa", "g2p": "german_mfa"}},
}
PHONE_SET = {"arpa": "arpabet", "ipa": "ipa", "cv": "dutch_cv", "fonilex": "dutch_cv", "gmfa": "german_mfa"}


def _asr_seconds(ctx: Ctx, it: Item, transcript: str, a: dict) -> float:
    """GPU seconds of the transcript (for rover: all its systems)."""
    if transcript != "rover":
        return a["asr_seconds"] + a["wav2vec2_seconds"]
    total = 0.0
    for m in ROVER_SYSTEMS:
        r = json.loads(ctx.asr_path(m, it).read_text(encoding="utf-8"))
        total += r["asr_seconds"] + (r.get("wav2vec2_seconds") or 0.0)
    return total


def _dict_path(models: dict) -> Path:
    d = models["dictionary"]
    return Path(d) if Path(d).exists() else MFA_MODELS / "dictionary" / f"{d}.dict"


def ref_segments(item: Item, asr: dict, text: Optional[str] = None) -> List[dict]:
    """
    The reference transcript cut into the ASR's segments: each reference word takes the timing of the ASR word it
    aligns to (match or substitution); unaligned ones are untimed and join their neighbours (chunking.utterances).
    Only utterance boundaries come from the ASR, so this is the aligner's ceiling with a perfect transcript.
    """
    from rapidfuzz.distance import Levenshtein

    raw = [w for w in re.split(r"\s+", item.ref_text if text is None else text) if norm_word(w)]
    ref = [norm_word(w) for w in raw]
    hyp_words = [(si, w) for si, s in enumerate(asr["segments"]) for w in s.get("words", [])]
    hyp = [norm_word(w["word"]) for _, w in hyp_words]
    to_hyp: Dict[int, int] = {}
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag in ("equal", "replace") and op.src_end - op.src_start == op.dest_end - op.dest_start:
            for k in range(op.src_end - op.src_start):
                to_hyp[op.src_start + k] = op.dest_start + k
    segs: List[dict] = [{"start": s["start"], "end": s["end"], "text": "", "words": []} for s in asr["segments"]]
    current = 0
    for k, w in enumerate(raw):
        if k in to_hyp:
            si, hw = hyp_words[to_hyp[k]]
            current = si
            entry = {"word": w, "start": hw.get("start"), "end": hw.get("end")}
        else:
            entry = {"word": w}
        segs[current]["words"].append(entry)
    for s in segs:
        s["text"] = " ".join(w["word"] for w in s["words"])
    return [s for s in segs if s["words"]]


ROVER_SYSTEMS = ("large-v3", "large-v3-turbo", "qwen3-asr-0.6b")


def rover(hyps: List[List[str]]) -> List[str]:
    """
    ROVER-style word voting (Fiscus 1997), simplified to alignment against the first hypothesis (the pivot): every
    other hypothesis is aligned to the pivot (Levenshtein), each pivot slot takes the majority token (an empty
    token is a vote for deleting it; ties keep the pivot's), and a word inserted between pivot slots is kept
    when a majority of all systems has it there.
    """
    from rapidfuzz.distance import Levenshtein

    pivot, n = hyps[0], len(hyps)
    slots = [[w] for w in pivot]
    inserts: List[Dict[str, int]] = [dict() for _ in range(len(pivot) + 1)]
    for hyp in hyps[1:]:
        got = [""] * len(pivot)
        ins: Dict[int, List[str]] = {}
        for op in Levenshtein.opcodes(pivot, hyp):
            a, b = list(range(op.src_start, op.src_end)), list(range(op.dest_start, op.dest_end))
            for i, j in zip(a, b):
                got[i] = hyp[j]
            for j in b[len(a):]:
                ins.setdefault(op.src_end, []).append(hyp[j])
        for i, w in enumerate(got):
            slots[i].append(w)
        for i, ws in ins.items():
            key = " ".join(ws)
            inserts[i][key] = inserts[i].get(key, 0) + 1
    out = []
    for i in range(len(pivot) + 1):
        for key, c in inserts[i].items():
            if c > n / 2:
                out += key.split()
        if i < len(pivot):
            votes: Dict[str, int] = {}
            for w in slots[i]:
                votes[w] = votes.get(w, 0) + 1
            best = max(votes.values())
            winner = slots[i][0] if votes[slots[i][0]] == best else max(votes, key=votes.get)
            if winner:
                out.append(winner)
    return out


def rover_text(ctx: Ctx, it: Item, systems=ROVER_SYSTEMS) -> str:
    hyps = []
    for m in systems:
        p = ctx.asr_path(m, it)
        if not p.exists():
            raise FileNotFoundError(f"{p}: run the {m} transcription first")
        hyps.append(tokens(_transcript(json.loads(p.read_text(encoding="utf-8")))))
    return " ".join(rover(hyps))


def mfa_variant(phone_set: str, transcript: str):
    """MFA with a model set ("arpa", "ipa", "cv", "fonilex") on an ASR transcript (model name) or "ref"."""
    def run(items: List[Item], ctx: Ctx) -> Dict[str, dict]:
        asr_model = "large-v3" if transcript in ("ref", "rover") else transcript
        asr = ctx.asr(asr_model, items)
        by_lang: Dict[str, List[Item]] = {}
        for it in items:
            by_lang.setdefault(it.language, []).append(it)
        out = {}
        for lang, group in by_lang.items():
            models = MFA_SETS[phone_set][lang]
            known = dictionary_words(_dict_path(models))
            utts, meta = {}, {}
            for it in group:
                a = asr[it.key]
                segs = ref_segments(it, a) if transcript == "ref" else \
                    ref_segments(it, a, rover_text(ctx, it)) if transcript == "rover" else a["segments"]
                utts[it.key] = utterances(segs, it.duration)
                toks = tokens(" ".join(u.text for u in utts[it.key]))
                meta[it.key] = {"transcript": " ".join(u.text for u in utts[it.key]),
                                "oov": sum(t not in known for t in toks), "n_tokens": len(toks),
                                "asr_seconds": None if transcript == "ref" else _asr_seconds(ctx, it, transcript, a),
                                "device": "cpu (MFA, %d jobs)" % ctx.mfa_jobs}
            res = ctx.mfa_align(f"{phone_set}:{transcript}:{group[0].corpus}", group, utts, models)
            for key, r in res.items():
                out[key] = {**meta[key], **r, "phone_set": PHONE_SET[phone_set]}
        return out
    return run


def _roman(word: str) -> str:
    """A word in MMS_FA's alphabet (a-z and '): accents stripped, other characters dropped."""
    import unicodedata

    w = unicodedata.normalize("NFKD", word.lower().replace("ß", "ss").replace("’", "'"))
    return "".join(c for c in w if c in "abcdefghijklmnopqrstuvwxyz'")


def mms_variant(transcript: str = "large-v3", device: str = "cpu"):
    """
    torchaudio MMS_FA (CTC, 20 ms frames) on the same utterances and words as the MFA variants: a third,
    independent word aligner, meant as a quality-control flag, not for timing.
    """
    def run(items: List[Item], ctx: Ctx) -> Dict[str, dict]:
        import torch
        import torchaudio
        from cnsp_datasets.annotate.asr import load_audio

        torch.set_num_threads(4)
        bundle = torchaudio.pipelines.MMS_FA
        model = bundle.get_model(with_star=False).to(device).eval()
        tokenizer, aligner = bundle.get_tokenizer(), bundle.get_aligner()
        asr = ctx.asr(transcript, items)
        out = {}
        for it in items:
            t0 = time.time()
            audio = torch.from_numpy(load_audio(it.audio))
            words = []
            for u in utterances(asr[it.key]["segments"], it.duration):
                raw = [w for w in u.text.split() if _roman(w)]
                if not raw:
                    continue
                a, b = int(u.start * 16000), int(u.end * 16000)
                with torch.inference_mode():
                    emission, _ = model(audio[a:b][None].to(device))
                spans = aligner(emission[0].cpu(), tokenizer([_roman(w) for w in raw]))
                ratio = (b - a) / emission.shape[1] / 16000
                words += [[u.start + s[0].start * ratio, u.start + s[-1].end * ratio, w] for w, s in zip(raw, spans)]
            out[it.key] = {"words": words, "phones": None, "transcript": " ".join(w for *_, w in words),
                           "asr_seconds": None, "align_seconds": time.time() - t0, "device": device, "oov": None,
                           "n_tokens": None, "phone_set": None}
            print(f"MMS_FA {it.key}: {time.time() - t0:.0f} s", flush=True)
        return out
    return run


def scicom_variant(size: str, transcript: str):
    """
    The Whisper word-boundary aligner (annotate_scicom.py) on the same utterances as MFA (ASR transcript or the
    reference text cut into the ASR segments); words only. Device from CNSP_SCICOM_DEVICE (default cuda): bf16 and
    one window at a time on the T400 (fp16 gives NaN; large-v3 needs 3.6 GB), fp32 and 4 windows on the CPU.
    """
    def run(items: List[Item], ctx: Ctx) -> Dict[str, dict]:
        import os

        import torch
        from annotate_scicom import BoundaryAligner, units
        from cnsp_datasets.annotate.asr import load_audio

        device = os.environ.get("CNSP_SCICOM_DEVICE", "cuda")
        batch = 1 if device == "cuda" else 4
        torch.set_num_threads(4)
        asr = ctx.asr("large-v3" if transcript == "ref" else transcript, items)
        fa = BoundaryAligner(size, device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
        out = {}
        for it in items:
            t0 = time.time()
            a = asr[it.key]
            utts = utterances(ref_segments(it, a) if transcript == "ref" else a["segments"], it.duration)
            audio = load_audio(it.audio)
            chunks = [(u, units(u.text)) for u in utts]
            chunks = [(u, w) for u, w in chunks if w]
            words, failed = [], 0
            for k in range(0, len(chunks), batch):
                part = chunks[k:k + batch]
                try:
                    res = fa.align_batch([audio[int(u.start * 16000):int(u.end * 16000)] for u, _ in part],
                                         [w for _, w in part], language=it.language)
                except torch.OutOfMemoryError:  # counted as unaligned
                    torch.cuda.empty_cache()
                    res = [None] * len(part)
                for (u, w), r in zip(part, res):
                    if r is None:
                        failed += len(w)
                        continue
                    words += [[u.start + a_, u.start + b_, t] for a_, b_, t in r]
            out[it.key] = {"words": words, "phones": None, "transcript": " ".join(w for *_, w in words),
                           "asr_seconds": None, "align_seconds": time.time() - t0, "device": device,
                           "oov": None, "n_tokens": None, "phone_set": None, "unaligned_words": failed}
            print(f"scicom-{size} {it.key}: {time.time() - t0:.0f} s, {failed} words in windows that did not fit",
                  flush=True)
        del fa
        return out
    return run


def user_2026_07(items: List[Item], ctx: Ctx) -> Dict[str, dict]:
    """The user's earlier accou2023 alignments (MFA 3.4.1, dutch_cv, July 2026), read-only, for agreement."""
    d = Path("/data/gu08wuvu/forced_alignment/combined_textgrids")
    out = {}
    for it in items:
        p = d / f"{it.name}.TextGrid"
        if it.corpus == "accou" and p.exists():
            t = read_textgrid(p.read_text(encoding="utf-8"))
            words = labelled(find_tier(t, "words"), {"", "sil", "sp", "<eps>"})
            phones = labelled(find_tier(t, "phones"), {"", "sil", "sp", "spn"})
            out[it.key] = {"words": words, "phones": phones, "transcript": " ".join(w for _, _, w in words),
                           "asr_seconds": None, "align_seconds": None, "device": "unknown", "oov": None,
                           "n_tokens": None, "phone_set": "dutch_cv"}
    return out


VARIANTS: Dict[str, Callable] = {
    "wx:large-v3": whisperx_words("large-v3"),
    "wx:large-v3-turbo": whisperx_words("large-v3-turbo"),
    "wx:medium": whisperx_words("medium"),
    "mfa-arpa:large-v3": mfa_variant("arpa", "large-v3"),
    "mfa-arpa:large-v3-turbo": mfa_variant("arpa", "large-v3-turbo"),
    "mfa-arpa:medium": mfa_variant("arpa", "medium"),
    "mfa-ipa:large-v3": mfa_variant("ipa", "large-v3"),
    "mfa-arpa:ref": mfa_variant("arpa", "ref"),
    "mfa-arpa:rover": mfa_variant("arpa", "rover"),
    "mfa-cv:rover": mfa_variant("cv", "rover"),
    "mfa-cv:ref": mfa_variant("cv", "ref"),
    "mfa-ipa:ref": mfa_variant("ipa", "ref"),
    "mfa-cv:large-v3": mfa_variant("cv", "large-v3"),
    "mfa-fonilex:large-v3": mfa_variant("fonilex", "large-v3"),
    "mfa-gmfa:large-v3": mfa_variant("gmfa", "large-v3"),
    "user-2026-07": user_2026_07,
    "mms-fa:large-v3": mms_variant("large-v3"),
    "scicom-large-v3:large-v3": scicom_variant("large-v3", "large-v3"),
    "scicom-large-v3:ref": scicom_variant("large-v3", "ref"),
    "scicom-turbo:large-v3": scicom_variant("turbo", "large-v3"),
}


def run_variant(out: Path, name: str, items: List[Item], ctx: Ctx) -> None:
    def path(it):
        return out / "variants" / name.replace(":", "__") / it.corpus / f"{it.name}.json"

    todo = [it for it in items if not path(it).exists()]
    if not todo:
        return
    print(f"== {name}: {len(todo)} items", flush=True)
    for key, r in VARIANTS[name](todo, ctx).items():
        it = next(i for i in todo if i.key == key)
        path(it).parent.mkdir(parents=True, exist_ok=True)
        path(it).write_text(json.dumps(r), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "eval", "manifest"])
    ap.add_argument("out")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--corpora", nargs="+", default=["broderick", "gwilliams", "accou"])  # others on request
    ap.add_argument("--mfa-jobs", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    if a.command == "eval":
        from annotate_benchmark_eval import evaluate  # noqa: E402 (same folder)

        evaluate(out, {c: CORPORA[c]() for c in a.corpora})
        return
    if a.command == "manifest":  # items for tools that run in other environments (annotate_qwen3asr.py)
        rows = [{"corpus": it.corpus, "name": it.name, "audio": str(it.audio), "language": it.language}
                for c in a.corpora for it in CORPORA[c]()]
        (out / "manifest.json").write_text(json.dumps(rows, indent=1))
        return
    ctx = Ctx(out, a.mfa_jobs)
    items = {c: CORPORA[c]() for c in a.corpora}
    for v in a.variants:
        for c, its in items.items():
            lang = its[0].language
            if (v.startswith(("mfa-cv", "mfa-fonilex", "user-")) and lang != "nl") or \
                    (v.startswith(("mfa-arpa", "mfa-ipa")) and lang != "en") or \
                    (v.startswith("mfa-gmfa") and lang != "de") or (v.endswith(":ref") and
                                                                                 its[0].ref_text is None):
                continue
            run_variant(out, v, its, ctx)


if __name__ == "__main__":
    main()
