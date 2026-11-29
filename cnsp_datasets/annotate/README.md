# cnsp_datasets.annotate: automatic transcription and forced alignment

For datasets whose stimuli ship without a transcript or word/phone timings, this subpackage transcribes the
audio with [whisperx](https://github.com/m-bain/whisperX) and aligns words and phones with the
[Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) (MFA 3.x) and, for English and Dutch,
also the Whisper word-boundary aligner of
[Scicom-intl](https://huggingface.co/Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo) ("Where Words
Begin and End", Zolkepli 2026). By default the two aligners' word times are fused (bias-corrected mean). The
result is one Praat TextGrid per stimulus with the repository's tiers `words` and `phones` (seconds from the start
of the stimulus file), as for shipped alignments, plus a QC tier `aligners`.

**Licence of the Scicom weights: CC BY-NC 4.0 (non-commercial use only).** They are downloaded from Hugging Face
on first use; nothing of them is shipped here. For commercial use, run with `--aligner mfa`.

The annotations are model-derived, so nothing in the standardisation produces them: they are made on request,
written next to the standardised dataset, and kept apart from shipped features.

## Installation

Two optional extras of the package, plus MFA from conda-forge:

| extra | for | installs |
|---|---|---|
| `cnsp_datasets[align]` | neural-speech synchrony (`cnsp_datasets/align/`, match-mismatch DNN; per-dataset `alignment/` scripts) | `torch`, `matplotlib` |
| `cnsp_datasets[annotate]` | transcription and alignment (this subpackage) | `whisperx` (brings `torch~=2.8`, faster-whisper/ctranslate2, transformers, pyannote.audio). transformers also runs the Scicom aligner (weights CC BY-NC 4.0) |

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
(`HF_HOME`, or `--download-root`); whisperx's wav2vec2 models go to `TORCH_HOME` / `HF_HOME`; the Scicom
aligner to `HF_HOME`.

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
- `--model large-v3-turbo` (default), `--device`, `--compute-type`, `--batch-size`: whisperx settings. In the
  benchmark, turbo transcripts were as good as large-v3's (WER, onsets after alignment) at half the time. On a
  4 GB GPU (NVIDIA T400), `large-v3` with `int8_float16` runs at batch size 2 (4 for short files). The batch size
  is halved after a CUDA out-of-memory error.
- `--aligner fused` (default) | `mfa` | `scicom`:
  - `fused`: MFA and the Scicom aligner on the same utterances; word onsets and offsets are the weighted mean of
    the two after subtracting each aligner's bias; phones from MFA, shifted with their word's onset correction.
    Languages Scicom is not trained on (it is trained on English and Dutch; `--scicom-languages`) fall back to
    MFA alone, recorded in `annotations.tsv` (`aligner`).
  - `mfa`: MFA alone, uncorrected (the behaviour before 2026-11-29).
  - `scicom`: the Scicom aligner alone, uncorrected, words only (empty `phones` tier).
- `--scicom-model turbo` (default) or `large-v3`, `--scicom-device`. On the T400 it runs in bf16 (fp16 gives NaN)
  one utterance at a time, at about 0.9x real time (turbo); on the CPU in fp32, 4 utterances at a time.
- `--bias-reference <corpus>`: the bias constants of one benchmark reference (`broderick`, `gwilliams`, `cgn`)
  instead of the language's pooled ones (below).
- Dutch has no pretrained MFA G2P model. Without one, out-of-vocabulary words are aligned as `<unk>` / `spn`.
  Train one from the dictionary (about 30 min on 4 cores):
  `mfa train_g2p -j 4 <MFA_ROOT>/pretrained_models/dictionary/dutch_cv.dict dutch_cv_g2p.zip`.

## Steps

1. whisperx ASR (VAD, then batched faster-whisper; `suppress_numerals` so numbers come out as words).
2. whisperx word alignment (wav2vec2 CTC, per language).
3. Utterances (`chunking.utterances`): the whisperx segments, split at the largest pause between words when
   longer than 20 s, padded by 150 ms (less where neighbours are closer), never overlapping. MFA aligns
   utterance by utterance, so the long audio does not have to be cut.
4. The Scicom aligner on the same utterances (`fused`, `scicom`; GPU, after the whisperx models are freed).
5. `mfa align` on a corpus of the stimuli (16 kHz copies plus an utterance TextGrid each; one speaker per
   stimulus, so speaker adaptation is per file), with the G2P model for OOV words where there is one.
6. Fusion (`fusion.fuse`), then the stimulus TextGrid. MFA's words (without silences) are the base:
   - a word both aligners have (the same normalised token on the matching path) gets
     `w * (t_mfa - bias_mfa) + (1 - w) * (t_scicom - bias_scicom)`, for onsets and offsets separately;
   - a word only MFA has (e.g. `<unk>`, a word Scicom split differently) keeps MFA's corrected times;
   - a word only Scicom has that overlaps no MFA word (e.g. in an utterance MFA could not align) is added with
     Scicom's corrected times and no phones;
   - phones are MFA's, each moved by its word's onset correction; overlaps are clipped.

### Bias constants

`fusion_bias.json` holds per language the bias of each aligner (signed median error against hand-checked or
corpus references, s) and the weight `w` of MFA (inverse robust variance), with their provenance. They were
computed by `data_campaign/scripts/annotate_fusion_bias.py` from the annotation benchmark of 2026-11-27
(whisperx large-v3 transcripts, MFA, Scicom turbo):

| language | references | MFA bias onset / offset | Scicom bias onset / offset | w (onset) |
|---|---|---|---|---|
| en | mean of ds004408 (Broderick, Prosodylab, checked by eye; 11086 words) and MEG-MASC (gwilliams, gentle; 8209 words) | +0.5 / 0.0 ms | -0.6 / -2.1 ms | 0.52 |
| nl | CGN comp-o read stories (bentum2023 word times; 12658 words) | -11.0 / -8.0 ms | -3.8 / -5.5 ms | 0.45 |
| others | none: no correction, equal weights | 0 | 0 | 0.5 |

Word onset error against the references (median |error|, 95th percentile, share within 20 ms):

| corpus | MFA | Scicom | fused (default constants) | fused, the corpus's own constants |
|---|---|---|---|---|
| Broderick (en) | 12.0 ms, 50 ms, 74% | 12.7, 48, 70% | 12.3, 46, 74% | 7.7, 41, 82% |
| gwilliams (en) | 15.0, 41, 65% | 17.1, 43, 59% | 15.3, 39, 64% | 11.4, 41, 73% |
| CGN (nl) | 16.5, 56, 59% | 12.5, 48, 70% | 11.0, 48, 74% | 11.0, 48, 74% |

The English references disagree with each other: MFA is 10 ms late against Broderick and 9 ms early against
gwilliams, Scicom likewise. That is a difference of convention (where a word starts), not an aligner error, so
the pooled English bias is ~0. In English, fusion then mainly shortens the tails; the gains of the benchmark
(7.8 ms on Broderick, 11.5 ms on gwilliams) need a corpus's own constants and do not carry over to another
reference (21 ms). Use `--bias-reference broderick` to match the Prosodylab convention. In Dutch the gain is
real (MFA dutch_cv is 11 ms early and noisier); the CGN constants were stable over leave-one-file-out folds.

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
<modality>/textgrid/<name>.TextGrid     tiers words, phones (MFA, shifted), aligners (fused: QC per word)
<modality>/transcript/<name>.txt        whisper transcript, one segment per line
<modality>/asr/<name>.json              provenance + whisperx segments with word timings and scores; fused: "words",
                                        one record per word (below)
work/                                   per-step caches, MFA log and output (can be deleted when done)
```

QC of the fused alignment, per word:
- the `aligners` tier: an interval per word, labelled `mfa+scicom <d>` (both aligners; `d` = |onset
  disagreement| in ms after bias correction), `mfa` or `scicom` (one aligner only);
- `asr/<name>.json` `words`: `{"word", "start", "end", "aligners", "mfa": [onset, offset] | null, "scicom": [...] |
  null, "onset_disagreement_ms", "offset_disagreement_ms"}` (raw times of each aligner; disagreement = corrected
  Scicom minus corrected MFA);
- `annotations.tsv`: `aligner` (used) and `aligner_requested`, `scicom_model`, `scicom_licence`,
  `scicom_unaligned_words`, `fusion_bias` (which constants) and their values, `n_words_both`, `n_words_mfa_only`,
  `n_words_scicom_only`, `onset_disagreement_median_ms`, `onset_disagreement_gt50ms`.

A large disagreement marks a word where MFA is probably off, but misses most such words. In the benchmark
(MFA errors > 40 ms; 7% of the English, 12% of the Dutch words), a disagreement above 40 ms flagged 1.5-3.5% of
the words with a precision of 29-57% and a recall of 12-16% (`tables/qc_flag_*.tsv`).

`cnsp_datasets.reader.read_dataset(root)` shows them as the stimulus fields `textgrid_asr` and
`transcript_asr`, next to any shipped `textgrid`. The reader drops an annotation whose `source_sha1` differs
from the audio in `stimuli.tsv`, with a warning (for example, a dataset re-standardised with other audio).
`read_dataset(root, annotations=False)` hides them. `DefaultSource` (validator, preprocessing) never passes them
on.

## Limitations

- Transcripts are not checked by a human. Whisper can hallucinate in long silences or music, drop disfluencies
  and repetitions, and normalise wording. Word error rates against shipped transcripts are in
  `docs/CONVENTIONS.md` (Annotation).
- MFA timing resolution is 10 ms (frame shift); the Scicom aligner predicts on a 20 ms grid, interpolated. It
  takes windows of at most 30 s and 448 decoder tokens: words of a longer utterance are left to MFA
  (`scicom_unaligned_words`).
- The bias constants come from three reference corpora (two English, one Dutch) of read or synthesised speech.
  Their absolute level is a labelling convention; the English one is a compromise between two references. Words inside an utterance that whisper missed are not aligned.
  A whole utterance can fail to align (beam too narrow). It is then missing from the TextGrid; see
  `work/mfa/<language>/mfa.log`.
- One speaker per file is assumed (no diarisation). Podcasts with several talkers share one speaker
  adaptation.
- Competing-talker stimuli must be annotated per talker track, not from a mixture.
- The words tier holds MFA's normalised (lower-case, punctuation-free) words. The punctuated transcript is in
  `transcript/` and `asr/`.
