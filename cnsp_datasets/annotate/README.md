# cnsp_datasets.annotate: automatic transcription and forced alignment

For datasets whose stimuli ship without a transcript or word/phone timings, this subpackage transcribes the
audio with [whisperx](https://github.com/m-bain/whisperX) and aligns words and phones with the
[Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) (MFA 3.x). The result is one Praat
TextGrid per stimulus with the repository's tiers `words` and `phones` (seconds from the start of the stimulus
file), as for shipped alignments.

The annotations are model-derived, so nothing in the standardisation produces them: they are made on request,
written next to the standardised dataset, and kept apart from shipped features.

## Installation

Two optional extras of the package, plus MFA from conda-forge:

| extra | for | installs |
|---|---|---|
| `cnsp_datasets[align]` | neural-speech synchrony (`cnsp_datasets/align/`, match-mismatch DNN; per-dataset `alignment/` scripts) | `torch`, `matplotlib` |
| `cnsp_datasets[annotate]` | transcription (this subpackage) | `whisperx` (brings `torch~=2.8`, faster-whisper/ctranslate2, transformers, pyannote.audio) |

whisperx pins its torch version (`torch~=2.8` for whisperx 3.8), so install `[annotate]` in its own
environment rather than in one whose torch you depend on:

```bash
conda create -p ~/envs/cnsp_annotate -c conda-forge python=3.11 ffmpeg
~/envs/cnsp_annotate/bin/python -m pip install -e "/path/to/cnsp_datasets[annotate]"
```

MFA needs Kaldi and OpenFst binaries, so pip alone does not give a working install. Use conda (any env; the
annotation code calls the `mfa` command line):

```bash
conda create -n mfa -c conda-forge montreal-forced-aligner      # 3.4.5 tested
export CNSP_MFA_BIN=$(conda run -n mfa which mfa)              # or {"CNSP_MFA_BIN": ...} in paths.json
export CNSP_MFA_ROOT=/somewhere/with/space/mfa                 # optional: MFA models + temp files (MFA_ROOT_DIR)
```

`CNSP_MFA_BIN` and `CNSP_MFA_ROOT` are read with `cnsp_datasets.config.get_path` (environment, then
`paths.json`). Without `CNSP_MFA_BIN`, `mfa` must be on the PATH. Without `CNSP_MFA_ROOT`, MFA uses
`~/Documents/MFA`. Pretrained MFA models are downloaded on first use. Whisper models go to the Hugging Face cache
(`HF_HOME`, or `--download-root`); whisperx's wav2vec2 models go to `TORCH_HOME` / `HF_HOME`.

## Usage

```bash
python -m cnsp_datasets.annotate <standardised_dir> --language de              # every audio stimulus
python -m cnsp_datasets.annotate <standardised_dir> --language nl --names "podcast_*" --mfa-g2p /path/g2p.zip
python -m cnsp_datasets.annotate <folder_of_wavs> --out <dir>                   # any sound files
```

In Python: `cnsp_datasets.annotate.annotate(root, out=None, names=None, language=..., ...)`.

- `--language`: a whisper language code. Without it, the language is detected per file from its first 30 s.
  The language also chooses the MFA models (`mfa.MODELS`; override with `--mfa-acoustic`, `--mfa-dictionary`,
  `--mfa-g2p`, a model name or a path):

  | language | acoustic | dictionary | G2P for OOV words |
  |---|---|---|---|
  | en | english_us_arpa | english_us_arpa | english_us_arpa |
  | de | german_mfa | german_mfa | german_mfa |
  | nl | dutch_cv | dutch_cv | none shipped: train one (below) |
  | fr | french_mfa | french_mfa | french_mfa |
  | es | spanish_mfa | spanish_mfa | spanish_spain_mfa |

  English defaults to ARPAbet (`english_us_arpa`), the phone set of most shipped English alignments (gentle,
  P2FA, Prosodylab). Use `--mfa-acoustic english_mfa --mfa-dictionary english_us_mfa --mfa-g2p english_us_mfa`
  for MFA's IPA models.
- `--model large-v3` (default), `--device`, `--compute-type`, `--batch-size`: whisperx settings. On a 4 GB GPU
  (NVIDIA T400), `large-v3` with `int8_float16` runs at batch size 2 (4 for short files). The batch size is
  halved after a CUDA out-of-memory error. `large-v3-turbo` is about twice as fast.
- Dutch has no pretrained MFA G2P model. Without one, out-of-vocabulary words are aligned as `<unk>` / `spn`.
  Train one from the dictionary (about 30 min on 4 cores):
  `mfa train_g2p -j 4 <MFA_ROOT>/pretrained_models/dictionary/dutch_cv.dict dutch_cv_g2p.zip`.

## Steps

1. whisperx ASR (VAD, then batched faster-whisper; `suppress_numerals` so numbers come out as words).
2. whisperx word alignment (wav2vec2 CTC, per language).
3. Utterances (`chunking.utterances`): the whisperx segments, split at the largest pause between words when
   longer than 20 s, padded by 150 ms (less where neighbours are closer), never overlapping. MFA aligns
   utterance by utterance, so the long audio does not have to be cut.
4. `mfa align` on a corpus of the stimuli (16 kHz copies plus an utterance TextGrid each; one speaker per
   stimulus, so speaker adaptation is per file), with the G2P model for OOV words where there is one.
5. The MFA tiers, without silences, are written as the stimulus TextGrid.

Each step is cached per stimulus under `<out>/work/`, and a stimulus whose TextGrid exists is skipped. An
interrupted run continues where it stopped. To redo a stimulus (other model, language), delete its TextGrid and
its `work/` files. Identical audio (same sha1) is annotated once and copied.

## Outputs

A BIDS derivative of the standardised dataset, default `<root>/derivatives/cnsp_annotations/`:

```
dataset_description.json           DatasetType derivative; GeneratedBy cnsp_datasets, whisperx, MFA (versions)
annotations.tsv                    one row per stimulus: files, source_file + source_sha1, duration, language,
                                   ASR model and settings, wav2vec2 model, MFA version and models, n_words,
                                   n_unknown_words, real-time factors, commit, date
<modality>/textgrid/<name>.TextGrid     tiers words, phones (MFA)
<modality>/transcript/<name>.txt        whisper transcript, one segment per line
<modality>/asr/<name>.json              provenance + whisperx segments with word timings and scores
work/                                   per-step caches, MFA log and output (can be deleted when done)
```

`cnsp_datasets.reader.read_dataset(root)` shows them as the stimulus fields `textgrid_asr` and
`transcript_asr`, next to any shipped `textgrid`. The reader drops an annotation whose `source_sha1` differs
from the audio in `stimuli.tsv`, with a warning (for example, a dataset re-standardised with other audio).
`read_dataset(root, annotations=False)` hides them. `DefaultSource` (validator, preprocessing) never passes them
on.

## Limitations

- Transcripts are not checked by a human. Whisper can hallucinate in long silences or music, drop disfluencies
  and repetitions, and normalise wording. Word error rates against shipped transcripts are in
  `data_campaign/ENGINEERING.md` (annotation).
- MFA timing resolution is 10 ms (frame shift). Words inside an utterance that whisper missed are not aligned.
  A whole utterance can fail to align (beam too narrow). It is then missing from the TextGrid; see
  `work/mfa/<language>/mfa.log`.
- One speaker per file is assumed (no diarisation). Podcasts with several talkers share one speaker
  adaptation.
- Competing-talker stimuli must be annotated per talker track, not from a mixture.
- The words tier holds MFA's normalised (lower-case, punctuation-free) words. The punctuated transcript is in
  `transcript/` and `asr/`.
