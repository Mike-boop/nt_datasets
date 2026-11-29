"""
Whisper word-boundary aligner of Zolkepli (2026), "Where Words Begin and End" (arXiv 2610.17782): models
Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3[-Turbo] on Hugging Face. **Licence CC BY-NC 4.0
(non-commercial use only).** Trained on English and Dutch; words only, no phones.

Ported from the align.py shipped in the model repository (read, not executed), so only the weights are loaded. The
decoder is teacher-forced on the transcript with two slot tokens after every word (<|startoflm|> = start,
<|startofprev|> = end). The hidden state at each slot is scored against the embeddings of the 1501 timestamp
tokens (20 ms grid), and the time is the expectation over +-2 tokens around the most likely one. At most 30 s and
448 decoder tokens per window: the pipeline passes it the same utterances as MFA (<= ~20 s).

torch / transformers are imported when an Aligner is made (they come with whisperx, `cnsp_datasets[annotate]`).
"""
from __future__ import annotations

import logging
import re
import time
import unicodedata
from typing import List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

SR = 16000
FRAME_S = 0.02
N_TS = 1501
MAX_DEC = 448
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿぀-ヿ]")
MARKUP = re.compile(r"\[[^\]]*\]|<[^>]*>|\{[^}]*\}")
REPOS = {"large-v3": "Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3",
         "turbo": "Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo"}
DEFAULT_SIZE = "turbo"  # as accurate as large-v3 in the benchmark, about twice as fast
LANGUAGES = ("en", "nl")  # trained on these (other languages: isolated words only)
LICENCE = "CC BY-NC 4.0"


def units(text: str) -> List[str]:
    """Whitespace words without markup; every CJK character / kana its own unit; units need a letter or digit."""
    out = []
    for tok in MARKUP.sub(" ", unicodedata.normalize("NFC", text)).split():
        run = ""
        for ch in tok:
            if CJK.match(ch):
                if run:
                    out.append(run)
                    run = ""
                out.append(ch)
            else:
                run += ch
        if run:
            out.append(run)
    return [u for u in out if any(c.isalnum() for c in u)]


class Aligner:
    """
    The boundary aligner, kept in memory. size: "turbo" or "large-v3". On CUDA it runs in bf16 (the weights are
    bf16; fp16 overflows to NaN) one window at a time (fits a 4 GB GPU); on the CPU in fp32, `batch` windows at once.
    """

    def __init__(self, size: str = DEFAULT_SIZE, device: Optional[str] = None, batch: Optional[int] = None,
                 dtype=None):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

        self.torch, self.size, self.repo = torch, size, REPOS[size]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = batch or (1 if self.device == "cuda" else 4)
        self.dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
        self.model = WhisperForConditionalGeneration.from_pretrained(self.repo, torch_dtype=self.dtype)
        self.model = self.model.to(self.device).eval()
        # The repos ship tokenizer.json only (no vocab.json) and a transformers-5 tokenizer_config.json that 4.x
        # cannot read: the tokenizer is built from tokenizer.json alone (the special tokens are in it).
        self.tok = WhisperTokenizerFast(tokenizer_file=hf_hub_download(self.repo, "tokenizer.json"),
                                        bos_token="<|endoftext|>", eos_token="<|endoftext|>",
                                        unk_token="<|endoftext|>", pad_token="<|endoftext|>")
        self.fe = WhisperFeatureExtractor.from_pretrained(self.repo)
        cfg = getattr(self.model.config, "penjajaran", None) or {}
        self.order, self.radius = cfg.get("ts_order", "post"), cfg.get("radius", 2)
        c = self.tok.convert_tokens_to_ids
        self.sot, self.transcribe, self.eot = c("<|startoftranscript|>"), c("<|transcribe|>"), c("<|endoftext|>")
        self.ph_start, self.ph_end, self.ts0 = c("<|startoflm|>"), c("<|startofprev|>"), c("<|0.00|>")
        if c("<|30.00|>") != self.ts0 + N_TS - 1:
            raise RuntimeError("unexpected timestamp token layout")

    def settings(self) -> dict:
        return {"scicom_model": self.repo, "scicom_device": self.device, "scicom_dtype": str(self.dtype)}

    def _lang(self, code):
        if not code:
            return None
        i = self.tok.convert_tokens_to_ids(f"<|{code}|>")
        return i if isinstance(i, int) and i != self.tok.unk_token_id and self.sot < i < self.sot + 120 else None

    def _sequence(self, words, lang):
        ids = [self.sot]
        li = self._lang(lang)
        if li is not None:
            ids.append(li)
        ids.append(self.transcribe)
        slots = []
        for w in words:
            wt = self.tok.encode(" " + w.strip(), add_special_tokens=False)
            if self.order == "post":
                ids += wt
            slots.append(len(ids))
            ids.append(self.ph_start)
            if self.order == "pre":
                ids += wt
            slots.append(len(ids))
            ids.append(self.ph_end)
        ids.append(self.eot)
        return ids, slots

    def _times(self, logits):
        torch = self.torch
        p = logits.float().softmax(-1)
        k = p.argmax(-1)
        idx = (k[:, None] + torch.arange(-self.radius, self.radius + 1, device=p.device)[None]).clamp(0, N_TS - 1)
        w = p.gather(1, idx)
        return ((w * idx.float()).sum(1) / w.sum(1).clamp_min(1e-9) * FRAME_S).cpu().numpy()

    def align_batch(self, audios, word_lists, language=None):
        """[16 kHz audio], [[words]] -> per item [(start, end, word)] (window time), or None if it does not fit."""
        torch = self.torch
        out, seqs, keep = [None] * len(audios), [], []
        for i, (x, words) in enumerate(zip(audios, word_lists)):
            ids, slots = self._sequence(words, language)
            if words and len(ids) <= MAX_DEC and len(x) <= 30 * SR:
                seqs.append((ids, slots))
                keep.append(i)
        if not keep:
            return out
        with torch.no_grad():
            feats = self.fe([np.asarray(audios[i], dtype=np.float32) for i in keep], sampling_rate=SR,
                            return_tensors="pt")["input_features"].to(self.device, self.dtype)
            n = max(len(s) for s, _ in seqs)
            ids = torch.full((len(seqs), n), self.eot, dtype=torch.long)
            attn = torch.zeros((len(seqs), n), dtype=torch.long)
            rows = []
            for b, (s, slots) in enumerate(seqs):
                ids[b, :len(s)] = torch.tensor(s)
                attn[b, :len(s)] = 1
                rows += [(b, p) for p in slots]
            h = self.model.model(input_features=feats, decoder_input_ids=ids.to(self.device),
                                 decoder_attention_mask=attn.to(self.device), use_cache=False).last_hidden_state
            r = torch.tensor(rows, device=self.device)
            ts_w = self.model.model.decoder.embed_tokens.weight[self.ts0: self.ts0 + N_TS]
            t = self._times(h[r[:, 0], r[:, 1]].float() @ ts_w.float().T)
        k = 0
        for i in keep:
            words = word_lists[i]
            tt = t[k: k + 2 * len(words)].reshape(len(words), 2)
            k += 2 * len(words)
            dur = len(audios[i]) / SR
            res, prev = [], 0.0
            for j, w in enumerate(words):
                s = max(float(tt[j, 0]), prev)
                e = max(float(tt[j, 1]), s + 0.01)
                prev = min(s, dur)
                res.append((min(s, dur), min(e, dur), w))
            out[i] = res
        return out

    def align_utterances(self, audio: np.ndarray, utts: Sequence, language: Optional[str]) -> dict:
        """
        Word timings (file time) for the utterances (chunking.Utterance: start, end, text) of 16 kHz audio:
        {"words": [[start, end, word], ...], "unaligned_words": n, "seconds": s}. Words of a window that does not
        fit (> 30 s or 448 tokens) or runs out of GPU memory are left out and counted.
        """
        torch = self.torch
        t0 = time.time()
        chunks = [(u, w) for u in utts for w in [units(u.text)] if w]
        words: List[Tuple[float, float, str]] = []
        failed = 0
        for k in range(0, len(chunks), self.batch):
            part = chunks[k:k + self.batch]
            try:
                res = self.align_batch([audio[int(u.start * SR):int(u.end * SR)] for u, _ in part],
                                       [w for _, w in part], language=language)
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                res = [None] * len(part)
            for (u, w), r in zip(part, res):
                if r is None:
                    failed += len(w)
                    continue
                words += [(round(u.start + a, 4), round(u.start + b, 4), t) for a, b, t in r]
        if failed:
            log.warning("Scicom aligner: %d words in windows that did not fit", failed)
        return {"words": [list(w) for w in words], "unaligned_words": failed, "seconds": time.time() - t0}

    def release(self) -> None:
        """Free the model (and the GPU memory)."""
        self.model = None
        import gc

        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
