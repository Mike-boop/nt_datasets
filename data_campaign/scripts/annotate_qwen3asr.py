"""
Qwen3-ASR transcripts for annotate_benchmark.py, run in its own environment (qwen-asr pins transformers 4.57.6 and
pulls a recent torch):

    <qwen env>/bin/python -I data_campaign/scripts/annotate_qwen3asr.py <benchmark dir> <manifest.json> [model]

manifest.json: [{"corpus", "name", "audio", "language"}] (annotate_benchmark.py manifest). Writes
<benchmark>/asr/qwen3-asr-0.6b/<corpus>/<name>.json like the whisperx caches (text only: no word timings).

Files longer than CHUNK_S are cut into pieces of at most CHUNK_S at the middle of the gaps between the whisperx
large-v3 segments (asr/large-v3/...), because whole files ran out of memory on the 4 GB T400 (broderick and
gwilliams, <= 4 min per file, were transcribed whole, except gwilliams the_black_willow_9, rerun with CHUNK_ALL=1
after the whole-file pass looped: 7044 words for 441).
"""
import json
import os
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile
import torch
from scipy.signal import resample_poly

CHUNK_S = 60.0
LANGS = {"en": "English", "de": "German", "nl": "Dutch", "da": "Danish", "zh": "Chinese"}

out, manifest = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
repo = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen3-ASR-0.6B"
tag = repo.split("/")[-1].lower()
from qwen_asr import Qwen3ASRModel  # noqa: E402



def cuts(segments, duration):
    """Cut points (s): the middle of the gap before the segment that would make a piece longer than CHUNK_S."""
    out, start = [0.0], 0.0
    for prev, seg in zip(segments, segments[1:]):
        if seg["end"] - start > CHUNK_S:
            start = (prev["end"] + seg["start"]) / 2
            out.append(start)
    return out + [duration]


model = None
for m in manifest:
    path = out / "asr" / tag / m["corpus"] / f"{m['name']}.json"
    if path.exists():
        continue
    if model is None:
        model = Qwen3ASRModel.from_pretrained(repo, dtype=torch.float16, device_map="cuda:0",
                                              max_inference_batch_size=1, max_new_tokens=8192)
    x, fs = soundfile.read(m["audio"], dtype="float32", always_2d=True)
    x = x.mean(1)
    g = gcd(int(fs), 16000)
    x = resample_poly(x, 16000 // g, int(fs) // g).astype(np.float32)
    t = time.time()
    dur = len(x) / 16000
    if dur > CHUNK_S or os.environ.get("CHUNK_ALL"):
        wx = json.loads((out / "asr" / "large-v3" / m["corpus"] / f"{m['name']}.json").read_text())["segments"]
        bounds = cuts(wx, dur)
    else:
        bounds = [0.0, dur]
    texts = []
    for a, b in zip(bounds, bounds[1:]):
        r = model.transcribe(audio=(x[int(a * 16000):int(b * 16000)], 16000), language=LANGS.get(m["language"]))[0]
        texts.append(r.text)
        torch.cuda.empty_cache()
    seconds = time.time() - t
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"language": m["language"], "detected": getattr(r, "language", None),
                                "segments": [{"text": t_} for t_ in texts], "chunks_s": bounds,
                                "asr_seconds": seconds, "wav2vec2_seconds": 0.0,
                                "model": repo, "device": "cuda (fp16)", "compute_type": "float16"}), encoding="utf-8")
    print(f"{tag} {m['corpus']}/{m['name']}: {dur:.0f} s in {len(bounds) - 1} pieces, {seconds:.0f} s; {texts[0][:80]!r}", flush=True)
