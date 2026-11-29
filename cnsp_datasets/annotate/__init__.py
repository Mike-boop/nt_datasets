"""
Automatic transcription (whisperx) and word/phone alignment of stimuli that ship without annotations: by default
MFA and the Scicom Whisper boundary aligner (CC BY-NC 4.0), their word times fused (bias-corrected mean), phones
from MFA. Output: TextGrids (tiers `words`, `phones`, `aligners`) in the standardised dataset's
derivatives/cnsp_annotations/, read by cnsp_datasets.reader as the feature `textgrid_asr`. Model-derived: run on
request only (python -m cnsp_datasets.annotate). Installation and limitations: README.md in this folder.

Importing this package needs neither torch nor whisperx; they are imported when transcription starts.
"""
from cnsp_datasets.annotate.chunking import Utterance, utterances  # noqa: F401
from cnsp_datasets.annotate.fusion import fuse  # noqa: F401
from cnsp_datasets.annotate.pipeline import PIPELINE, Annotator, annotate, dataset_stimuli  # noqa: F401
from cnsp_datasets.annotate.textgrids import mfa_tiers, read_textgrid, stimulus_textgrid  # noqa: F401
