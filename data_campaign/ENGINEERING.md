# Engineering notes: conventions and deferred work

Structure decided with the user on 2026-11-25 (first-pass learnings). Conventions here are binding for new and
revised adaptors; the "Deferred" list is work agreed but not yet done.

## Conventions
- **Dataset metadata.** Every dataset folder has `dataset.json` (`cnsp_datasets/registry.py`: schema, loader).
  Its `downloads` replace the old `download/dataset_registry.json`; extra downloads of one dataset are extra keys
  (`<name>_audio`, ...). Folders with only shared code (`simon_base`, `maddox_base`, `jehn2025_base`) have none.
- **Non-public datasets** live in the private repository `cnsp_datasets_fau` (same folder layout), found through
  `CNSP_DATASET_PACKAGES=cnsp_datasets_fau.datasets`. No `internal` branch.
- **Secrets and local paths.** `cnsp_datasets.config.get_secret(NAME)` / `get_path(NAME)`: environment variable
  first, then `secrets.json` / `paths.json` (`$CNSP_SECRETS` / `$CNSP_PATHS`, `~/.config/cnsp_datasets/`, repo
  root). Key names are the environment-variable names (HF_TOKEN, DRYAD_CLIENT_ID, RADBOUD_USERNAME, ...). Corpora
  that cannot be downloaded (IFADV, CGN) are paths: `CNSP_IFADV_DIR`, `CNSP_CGN_DIR`. Never secrets on the command
  line.
- **Adaptors** subclass `standardise.adaptor.BaseAdaptor`; options are validated with `choice`/`require` (no
  `assert`); variants are subclasses, not `functools.partial`. Globs are sorted.
- **Shared I/O** in `standardise/iohelpers.py`: `read_wav`/`audio_loader` (float32, any PCM width; `channel=`,
  `collapse_identical=`), `array_loader`, `status_edges`, `mark_bads`, `bads_for`, `flat_channels`,
  `rename_channels`, `textgrid`.
- **Resampling** only through `standardise/clock.py` (`crop_on_audio_clock`, `resample_on_audio_clock`,
  `to_audio_clock`): quintic spline after an anti-alias FIR; a recording that ends before its trial is logged.
- **Bad channels** stay in the data and are listed in `info["bads"]`: never `pick(..., exclude="bads")` or
  `pick_types` without `exclude=[]` in an adaptor.
  Bads a release already marks are kept: a dataset's own list is merged with them (`iohelpers.mark_bads`), never
  replaces them (user, 2026-11-25, for simon_base.crop_meg and in general).
- **Standardised format.** One default format (`standardise/default_sink.py`, PLAN.md section 2), read with
  `cnsp_datasets.reader`. Adaptors set `TrialRecord.task` (or rely on dataset.json `task`) and `factors`.
- **Preprocessing** (`preprocess/pipeline.py`): one ordered, lazy `Pipeline` of steps on TrialRecords (from an
  adaptor or `reader.DefaultSource`); each step has `targets` (neural / stimulus / both) and `on` (datatype or
  montage, feature names). Shared steps (`Resample`, `Bandpass`) use one implementation for EEG/MEG and features,
  and without `on=` they apply to every array feature, the raw `audio` included (user, 2026-11-26: explicit and
  consistent; protect the audio with `on=`).
  Stimulus steps never depend on the trial (the sink stores each stimulus once); cut to the shorter length at
  the point of use (`match_length`). Steps are recorded in the trial provenance, the feature dicts and the output
  dataset_description.json (`preprocess_dataset` writes a new dataset in the default format).
- **Conditions and roles** (`standardise/factors.py`). Adaptors split condition labels into factors themselves,
  with the shared names (attend_side, attend_talker, n_talkers, `tmr_db` for competing talkers vs `snr_db` for
  background noise with `noise_type`, presentation, vocoder_channels, reverb, language, spatialisation); n/a
  (None) where a factor does not apply, e.g. attend_side in a switch trial. Stimulus roles: attended, ignored,
  attended_initially / ignored_initially (attention switches, with the switches as events), background (noise).
  The sink records factor types in scans.json; the reader returns typed condition columns.
- **Logging.** Library code logs through `logging.getLogger(__name__)`; `format_dataset` writes
  `<out>/standardise.log` (failed trials with tracebacks, truncated trials) and raises at the end if any trial
  failed. Adaptors never change MNE's log level; users set `MNE_LOGGING_LEVEL`.
- **Precomputed alignment.** Onsets, drifts and other alignment tables that need heavy or brain-based
  computation (DNN, TRF scans; anything needing torch) are precomputed and shipped in `<dataset>/alignment/`
  together with the scripts that make them (`python -m cnsp_datasets.datasets.<name>.alignment.<script>`). The
  adaptor only reads the tables; users can re-run or improve the scripts.
- **MNE is pinned** (pyproject.toml): li2025 and libribrain100 use `raw._raw_extras`; `tests/test_mne_private_api.py`
  must pass before the pin is raised.
- **Annotation** (`cnsp_datasets/annotate/`, branch `annotate`, 2026-11-27; README.md there): transcripts and
  word/phone TextGrids for stimuli that ship none, from whisperx (ASR + wav2vec2 word timing) and MFA 3.x
  (`mfa align` via subprocess, `CNSP_MFA_BIN` / `CNSP_MFA_ROOT` through `config.get_path`).
  - Model-derived, so never part of an adaptor or `format_dataset`: run on request with
    `python -m cnsp_datasets.annotate <standardised_dir> --language <code>`.
  - Output is a separate BIDS derivative `<root>/derivatives/cnsp_annotations/` (TextGrid, transcript, whisperx
    JSON per stimulus, `annotations.tsv` with models, versions, source sha1). It does not go into `cnsp_features`
    (the sink owns that folder and its `stimuli.tsv`, and a shipped `textgrid` must not be confused with an
    automatic one) or into `<dataset>/alignment/` in the repository (per-stimulus data, transcripts of
    copyrighted books, tied to one standardisation's audio).
  - The reader shows them as `textgrid_asr` / `transcript_asr` (`read_dataset(annotations=False)` hides them) and
    ignores an annotation whose source sha1 is not the audio's. `DefaultSource` never passes them on, so the
    validator and preprocessing are unchanged.
  - Long audio: whisperx segments become MFA utterances (split above 20 s at the largest pause, padded 150 ms, no
    overlaps) in an utterance TextGrid per file. Audio is not cut, so there are no offsets to add back. Each
    stimulus is its own MFA speaker.
  - Default models: whisper large-v3 (int8_float16 on the 4 GB T400, batch 2; batch 4 ran out of memory on
    3-min files); MFA english_us_arpa (ARPAbet, like most shipped English alignments), german_mfa, dutch_cv (no
    Dutch G2P is published: one was trained from dutch_cv.dict in 22 min, `mfa train_g2p`).
  - Extras: `[annotate]` = whisperx (pins torch~=2.8, so it gets its own environment); `[align]` = torch +
    matplotlib. MFA comes from conda-forge only.
  - Checks: `data_campaign/scripts/annotate_compare.py` (onset-locked envelope; WER and onset errors against
    shipped alignments). Pilot 2026-11-27 (`tmp/review/annotate_pilot/checks/`):
    - Against expert alignments, MFA word onsets are within 12-15 ms (median) and 40-48 ms (95th percentile);
      phone onsets within 10-12 ms (median) and 35-38 ms (95th percentile). The data: gwilliams2023 (TTS,
      gentle; 8252 matched words) and ds004408/Broderick (audiobook, Prosodylab checked by eye; 3 files, 1676
      words).
    - whisperx word timings are 50-60 ms late in English and about 80 ms early in German, so they are kept only
      in `asr/*.json`.
    - WER: 3.0% on Broderick; 7.0% on gwilliams against the produced texts, mostly names and homophones
      (allan/alan). The gentle words are no fair reference there: they miss whole stretches.
    - Envelope: MFA word onsets sit at an envelope minimum, with the steepest rise 38-50 ms later (schueller2024,
      accou2023, gwilliams2023).
    - Speed on the T400 (large-v3 int8_float16): ASR at 0.5x real time. On the CPU with int8 and 4 threads,
      large-v3 runs at 1.1x real time and large-v3-turbo at 0.53x. MFA at 0.02-0.09x real time with 4 jobs.

## Deferred (agreed, not done)
- Preprocessing (user, 2026-11-26: later): move the validator (`validate/load.py` bandpass/resample) and
  `align/` specs onto shared named `Pipeline`s, checked for identical results on synthetic records. Also from the
  format brainstorm: stream-named stimulus slots, shared tables in `finalize()` plus an index file, DatasetType
  "derivative" with complete sidecars (BIDS validation in tests), reader `flat=True`, per-trial commit in the
  sidecar, `verify_stimuli`.
- Per-trial tasks and factors (second pass): every dataset.json has a default `task`, but mixed paradigms need
  `TrialRecord.task` per trial (etard2019: quiet/noise/foreign/competing; accou2023, presacco2016,
  habersetzer2025, herrmann2025, karunathilake2023/2025, shan2024 speech/music, wang2025, gao2024 echo, li2025),
  and `TrialRecord.factors` (attend side, SNR, vocoder channels, ...) should replace parsing condition strings.
  Several adaptors put condition facts into the provenance JSON (thornton2025: `attended_talker`, `story`); they
  belong in `factors`, so the reader shows them under `condition` instead of `provenance`.
  Single-montage ear-EEG datasets (thornton2025) could name the montage in ns_type (e.g. `in-ear-eeg`).
- Validator: per-subject circular-shift p-values (50 shifts, 0.02 resolution) depend on which tiers run (shared
  random stream), so borderline subjects can flip (thornton2025 pilot 2026-11-26: same r, 7 vs 10/19 significant).
  Seed the low-tier null independently of the other tiers, or use more shifts.
- Option names across adaptors (`drift_correction`, `onset`, `sfreq`, `subjects`): harmonise during the second
  pass, dataset by dataset, together with each README.
- Validation files: a schema for `validation.json` (user-facing format not decided yet).
- DNN alignment code (`cnsp_datasets/align/`, torch): integrate properly in a later round; until then adaptors
  read precomputed tables only (zhang2023, bentum2023, kern2022, li2022, hassan2026, ...).
- Heavy loading: `lru_cache` on instance methods (das2019, fuglsang2018, libribrain100) and `lru_cache(maxsize=1)`
  readers that assume parse order; find a better way to share heavy loading/preprocessing between trials.
- maddox_base `load_trial` drops channel info (all channels typed "eeg", no montage); revisit with the family.
- Remaining duplicated loaders (CND `.mat` readers, Broderick trio) beyond what the restructure migrated.
- A shared "basename -> path index that raises on duplicates" helper (das2019 and fuglsang2018 have the same code).
- Second pass: overlapping word timings (upstream; Broderick trio, nguyen2025, guilleminot2021, ...) are clipped
  with a warning in standardise.log (iohelpers.textgrid default, user 2026-11-25); look at those warnings.
- Second pass (user, 2026-11-25):
  - Montage files: jehn2024/jehn2025 (and any other dataset) ship `info_*.fif` only for channel names and
    positions. Store these in a lighter, readable format instead (e.g. BrainVision `.bvef`, or a small tsv/json
    of names + coordinates), read into an `mne` montage by the adaptor.
  - fuglsang2018: the `expinfos/*.mat` tables were pre-extracted (with `get_expinfos.m`) because scipy could not
    read the shipped FieldTrip/MATLAB files when the adaptor was written. Read them from the original release
    instead (pymatreader / h5py / scipy now), and drop the pre-stored tables.
  - schueller2024: process all three Zenodo sets (~58 participants), not just Set1 (see its notes.md).
  - Overlap trimming is written twice (bentum2023 `trim_overlaps`, momenian2024 `_trim`) and the {stem: path}
    index that raises on duplicates four times (das2019, fuglsang2018, bentum2023 `wav_index`, wang2022
    `annotation_files`): move to iohelpers. `jehn2025_base/alignment/xcorr.py` (used by five datasets) could move
    to a shared torch-free module.
  - wang2025 `alignment/onsets.csv` has no generator script in the repo (see its notes.md).
- Montages (second pass, user 2026-11-26): assign electrode positions wherever possible (template montages for
  scalp caps, rough coordinates for ear-EEG: cEEGrid, in-ear, around-ear); decide unclear cases dataset by dataset
  with the user when the dataset comes up (geirnaert2025, nguyen2025, holtze2021 cEEGrid, thornton2025,
  zhang2025, ...). Positions are stored in the BrainVision header and electrodes.tsv.
- Keep for now: `datasets.tsv`, `urls.txt`, README to-do list.
