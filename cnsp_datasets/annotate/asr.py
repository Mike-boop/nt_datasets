"""
Transcription with whisperx (faster-whisper ASR, then wav2vec2 word timing). Heavy imports happen inside the
functions (pip install "cnsp_datasets[annotate]"). Models are cached where HF_HOME / TORCH_HOME point, or in
`download_root`.
"""
from __future__ import annotations

import gc
import logging
import time
from importlib import metadata
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # whisperx input rate
DEFAULT_MODEL = "large-v3-turbo"  # as accurate as large-v3 in the benchmark (WER, onsets), ~2x faster


def versions() -> Dict[str, str]:
    """Versions of the ASR stack (for provenance)."""
    out = {}
    for pkg in ("whisperx", "faster-whisper", "ctranslate2", "torch", "transformers"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def load_audio(path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """A sound file as mono float32 at `sample_rate` (channels averaged; polyphase resampling, no ffmpeg)."""
    from math import gcd

    import soundfile
    from scipy.signal import resample_poly

    x, fs = soundfile.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if fs != sample_rate:
        g = gcd(int(fs), sample_rate)
        x = resample_poly(x, sample_rate // g, int(fs) // g)
    return np.ascontiguousarray(x, dtype=np.float32)


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class Transcriber:
    """
    whisperx ASR + word alignment, one model of each kept in memory. language=None detects the language per file
    (from its first 30 s). suppress_numerals spells numbers out (the aligners need words, not digits).
    compute_type: "int8_float16" fits large-v3 in ~3 GB of GPU memory (batch_size 4 for short files, 2 for long
    ones: the batch size is halved after a CUDA out-of-memory error); "int8" on the CPU.
    """

    def __init__(self, model: str = DEFAULT_MODEL, device: Optional[str] = None, compute_type: Optional[str] = None,
                 batch_size: int = 4, language: Optional[str] = None, threads: int = 4,
                 download_root: Optional[str] = None, suppress_numerals: bool = True):
        self.model_name, self.language, self.batch_size = model, language, batch_size
        self.device = device or default_device()
        self.compute_type = compute_type or ("int8_float16" if self.device == "cuda" else "int8")
        self.threads, self.download_root, self.suppress_numerals = threads, download_root, suppress_numerals
        self._asr = None
        self._align: Dict[str, tuple] = {}

    def settings(self) -> dict:
        return {"asr_model": self.model_name, "device": self.device, "compute_type": self.compute_type,
                "batch_size": self.batch_size, "suppress_numerals": self.suppress_numerals,
                "language_requested": self.language}

    def transcribe(self, audio: np.ndarray) -> dict:
        """{"language", "segments": [{"start", "end", "text"}], "seconds"} for 16 kHz mono audio."""
        import whisperx

        if self._asr is None:
            self._free_align()
            self._asr = whisperx.load_model(self.model_name, self.device, compute_type=self.compute_type,
                                            language=self.language, download_root=self.download_root,
                                            threads=self.threads,
                                            asr_options={"suppress_numerals": self.suppress_numerals})
        t = time.time()
        while True:
            try:
                result = self._asr.transcribe(audio, batch_size=self.batch_size, language=self.language)
                break
            except (RuntimeError, MemoryError) as e:  # CUDA out of memory: smaller batches (same result)
                if "out of memory" not in str(e).lower() and "too large" not in str(e).lower() \
                        or self.batch_size == 1:
                    raise
                self.batch_size //= 2
                self._empty_cache()
                log.warning("GPU out of memory: ASR batch size reduced to %d", self.batch_size)
        return {"language": result["language"], "segments": result["segments"], "seconds": time.time() - t}

    def align(self, audio: np.ndarray, segments: List[dict], language: str) -> dict:
        """whisperx word timings: {"segments": [{"start", "end", "text", "words": [...]}], "align_model", ...}."""
        import whisperx

        if language not in self._align:
            self._free_asr()
            model, meta = whisperx.load_align_model(language_code=language, device=self.device)
            self._align[language] = (model, meta)
        model, meta = self._align[language]
        t = time.time()
        result = whisperx.align(segments, model, meta, audio, self.device, return_char_alignments=False)
        from whisperx import alignment

        name = alignment.DEFAULT_ALIGN_MODELS_TORCH.get(language) or alignment.DEFAULT_ALIGN_MODELS_HF.get(language)
        return {"segments": result["segments"], "align_model": name, "seconds": time.time() - t}

    def _free_asr(self):
        if self._asr is not None and self.device == "cuda":  # 4 GB GPUs cannot hold both models
            self._asr = None
            self._empty_cache()

    def _free_align(self):
        if self._align and self.device == "cuda":
            self._align.clear()
            self._empty_cache()

    def release(self):
        """Free both models (before another model needs the GPU)."""
        self._asr = None
        self._align.clear()
        self._empty_cache()

    @staticmethod
    def _empty_cache():
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
