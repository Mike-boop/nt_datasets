"""
python -m cnsp_datasets.annotate <standardised_dir | sound_folder> [--language de] [--out DIR] [--names GLOB ...]

Transcribes (whisperx) and aligns (default: MFA and the Scicom boundary aligner, fused) the audio stimuli into
<dir>/derivatives/cnsp_annotations/ (or --out). Resumable: stimuli with a TextGrid are skipped. See README.md in
this folder.
"""
from __future__ import annotations

import argparse
import logging
import sys

from cnsp_datasets.annotate import scicom
from cnsp_datasets.annotate.asr import DEFAULT_MODEL
from cnsp_datasets.annotate.pipeline import ALIGNERS, annotate


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m cnsp_datasets.annotate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="standardised dataset (has stimuli.tsv) or a folder of sound files")
    p.add_argument("--out", help="output folder (default <root>/derivatives/cnsp_annotations)")
    p.add_argument("--language", help="whisper language code (en, de, nl, ...); default: detected per file")
    p.add_argument("--names", nargs="+", help="glob patterns of the stimulus names to annotate (default all)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"whisper model (default {DEFAULT_MODEL})")
    p.add_argument("--device", help="cuda or cpu (default cuda if available)")
    p.add_argument("--compute-type", help="ctranslate2 compute type (default int8_float16 on cuda, int8 on cpu)")
    p.add_argument("--batch-size", type=int, default=4, help="ASR batch size (halved on GPU out-of-memory)")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for the ASR")
    p.add_argument("--download-root", help="folder for the whisper models (default: the Hugging Face cache)")
    p.add_argument("--mfa-acoustic", help="MFA acoustic model (name or path); default per language")
    p.add_argument("--mfa-dictionary", help="MFA pronunciation dictionary (name or path); default per language")
    p.add_argument("--mfa-g2p", help="MFA G2P model for out-of-vocabulary words (name or path)")
    p.add_argument("--mfa-jobs", type=int, default=4, help="MFA processes")
    p.add_argument("--aligner", choices=ALIGNERS, default="fused",
                   help="fused (default): MFA + Scicom, bias-corrected mean (MFA alone for languages Scicom is not "
                        "trained on); mfa; scicom (words only). Scicom weights: CC BY-NC 4.0")
    p.add_argument("--scicom-model", choices=sorted(scicom.REPOS), default=scicom.DEFAULT_SIZE,
                   help=f"Scicom aligner size (default {scicom.DEFAULT_SIZE})")
    p.add_argument("--scicom-device", help="cuda or cpu for the Scicom aligner (default cuda if available)")
    p.add_argument("--scicom-languages", nargs="+", default=list(scicom.LANGUAGES),
                   help="languages to use Scicom for (default: those it is trained on, en nl)")
    p.add_argument("--bias-reference", help="fused: bias constants of one benchmark corpus (e.g. broderick) instead "
                                            "of the pooled ones (fusion_bias.json)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = annotate(a.root, a.out, names=a.names, language=a.language, mfa_jobs=a.mfa_jobs,
                  mfa_models={"acoustic": a.mfa_acoustic, "dictionary": a.mfa_dictionary, "g2p": a.mfa_g2p},
                  transcriber_options={"model": a.model, "device": a.device, "compute_type": a.compute_type,
                                       "batch_size": a.batch_size, "threads": a.threads,
                                       "download_root": a.download_root},
                  aligner=a.aligner, scicom_options={"size": a.scicom_model, "device": a.scicom_device},
                  scicom_languages=a.scicom_languages, bias_reference=a.bias_reference)
    print(f"{len(df)} stimuli annotated in total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
