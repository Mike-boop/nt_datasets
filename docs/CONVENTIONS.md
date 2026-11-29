# Conventions

Structure decided with the user on 2026-11-25 (first-pass learnings). Conventions here are binding for new and
revised adaptors; the "Deferred" list is work agreed but not yet done.
The "Deferred" list is in `DEFERRED.md`.

## Conventions for adaptors (details in `docs/FORMAT.md`, `docs/ALIGNMENT.md` and `data_campaign/WORKFLOW.md`)
- **Neural data.**
  - SI units.
  - Original reference.
  - Original subject names.
  - Mastoids named M1/M2.
  - EOG as VEOG/HEOG when the direction is known, otherwise EOG.
  - Peripherals kept; unused ports dropped.
  - Each EEG system in its own file; simultaneous EEG and MEG may share one fif.
  - Each montage in its own file too, even on one amplifier: scalp, around-ear (cEEGrid-type) and in-ear EEG are
    stored separately, all aligned to the same stimulus timeline (user, 2026-11-24).
  - Sessions labelled as accurately as the data allow.
- **Bad channels.** Keep them in the data and list them in `info['bads']`. Analysis code must exclude them itself:
  `raw.pick("eeg")` keeps bads.
- **Rates.** Output at 1000 or 1024 Hz (whichever resamples with fewer artefacts). Keep native rates ≤ 1024 Hz;
  never upsample.
- **Stimuli.**
  - Continuous stimuli only (music counts; clicks don't). No visual stimuli for now.
  - Don't cut stimuli to the neural data: the longer signal is cut at the point of use.
  - Model-derived regressors are off by default.
- **Drift.** Hardware-derived drift correction is on by default, folded into the single resample.
- **Alignment quality.** Every dataset is graded (`docs/ALIGNMENT.md`, "Alignment grades"; how the grade is
  recorded: `data_campaign/CLAUDE.md`).

## Code conventions
- **Dataset metadata.** Every dataset folder has `dataset.json` (`cnsp_datasets/registry.py`: schema, loader).
  Its `downloads` replace the old `download/dataset_registry.json`; extra downloads of one dataset are extra keys
  (`<name>_audio`, ...). Folders with only shared code (`simon_base`, `maddox_base`, `jehn2025_base`, `nmed_base`) have none.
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
  `rename_channels`, `textgrid`, `trim_overlaps` (overlapping intervals of one tier: sort, clip, log),
  `unique_index` / `path_stem` ({name: path} of found files; a name found twice raises).
- **Resampling** only through `standardise/clock.py` (`crop_on_audio_clock`, `resample_on_audio_clock`,
  `to_audio_clock`): quintic spline after an anti-alias FIR (`interpolation="linear"` only to reproduce authors'
  code); a recording that ends before its trial is logged.
- **Bad channels** stay in the data and are listed in `info["bads"]`: never `pick(..., exclude="bads")` or
  `pick_types` without `exclude=[]` in an adaptor.
  Bads a release already marks are kept: a dataset's own list is merged with them (`iohelpers.mark_bads`), never
  replaces them (user, 2026-11-25, for simon_base.crop_meg and in general).
- **Standardised format.** One default format (`standardise/default_sink.py`, `FORMAT.md`), read with
  `cnsp_datasets.reader`. Adaptors set `TrialRecord.task` (or rely on dataset.json `task`) and `factors`.
- **Preprocessing** (`preprocess/pipeline.py`): one ordered, lazy `Pipeline` of steps on TrialRecords (from an
  adaptor or `reader.DefaultSource`); each step has `targets` (neural / stimulus / both) and `on` (datatype or
  montage, feature names). Shared steps (`Resample`, `Bandpass`) use one implementation for EEG/MEG and features,
  and without `on=` they apply to every array feature, the raw `audio` included (user, 2026-11-26: explicit and
  consistent; protect the audio with `on=`).
  Stimulus steps never depend on the trial (the sink stores each stimulus once); cut to the shorter length at
  the point of use (`match_length`). Steps are recorded in the trial provenance, the feature dicts and the output
  dataset_description.json (`preprocess_dataset` writes a new dataset in the default format).
  `GammatoneEnvelope` is causal (2026-11-27, user): output sample k depends only on input samples ≤ k, t = 0 is the
  input's t = 0 (default `mode="causal"`, `method="iir"`: exact impulse-invariant IIR gammatones, equal to the
  100 ms FIR to ~1e-5, ~3× faster than the FFT on one thread). The old default `mode="same"` centred each impulse
  response and moved the envelope ~50 ms early (every TRF latency read off it was ~50 ms too short); it is kept
  only as an explicit, non-causal opt-in. Nothing in the repository (adaptors, alignment tables, validator) used it.
- **Training data** (`preprocess/training.py`, `preprocess/README.md`; 2026-11-28): one entry point
  (`python -m cnsp_datasets.preprocess.training`) writes a default-format copy of a standardised dataset for model
  training: neural data resampled to one rate (default 512 Hz) by `Resample`, a gammatone `Cochleogram` per
  stimulus (default 64 ERB-spaced bands 80 Hz - 8 kHz, power 0.3, 100 frames/s; frame k at k / fs from the
  stimulus onset = t = 0 of the trial) and sensor positions with every file (`SensorPositions`: digitised /
  template / none, recorded in the provenance and coordsystem.json; templates only for scalp EEG whose names match,
  never for ear-EEG or iEEG). The configuration is `CnspTraining` in dataset_description.json.
- **Resampling filters** (`pipeline.resample_array`, 2026-11-28): every `Resample` uses a zero-phase Kaiser FIR,
  flat to 0.4 x the new rate and >= 80 dB down from the new Nyquist, exact rational factors, multistage for large
  ratios, never upsampling by default (`below="keep"`: native rate kept and recorded). scipy's default filter
  (cutoff at Nyquist, aliases) only with `anti_alias="scipy"`. Neural data and stimulus features use the same
  filter. (Adaptors still resample through `standardise/clock.py`.)
- **Validator coherence** (`validate/coherence.py`): outlier windows are rejected (neural power > 5×, stimulus
  power > 20× the trial median, identical for true and null; user, 2026-11-27, after the accou2023 jingle /
  EEG-transient artefact in `tmp/review/accou2023/anm/hf_edge_check`). Fractions in `validation.json`
  (`frac_rejected*`); `--coh-reject-neural 0 --coh-reject-stim 0` disables it. `VALIDATION.md`, `data_campaign/WORKFLOW.md` §5.
- **Conditions and roles** (`standardise/factors.py`). Adaptors split condition labels into factors themselves,
  with the shared names (attend_side, attend_talker, n_talkers, `tmr_db` for competing talkers vs `snr_db` for
  background noise with `noise_type`, presentation, vocoder_channels, reverb, language, spatialisation); n/a
  (None) where a factor does not apply, e.g. attend_side in a switch trial. Stimulus roles: attended, ignored,
  attended_initially / ignored_initially (attention switches, with the switches as events), background (noise),
  mixture (the streams summed as played, e.g. a music ensemble, stored alongside its parts).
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
- **Annotation** (`cnsp_datasets/annotate/`, 2026-11-27; README.md there): transcripts and
  word/phone TextGrids for stimuli that ship none, from whisperx (ASR + wav2vec2 word timing) and MFA 3.x
  (`mfa align` via subprocess, `CNSP_MFA_BIN` / `CNSP_MFA_ROOT` through `config.get_path`).
  - **Default aligner: fused** (2026-11-29, after the benchmark in `tmp/review/annotate_benchmark/`). MFA and the
    Scicom Whisper boundary aligner (`annotate/scicom.py`, ported from the model repository's align.py; weights
    CC BY-NC 4.0) align the same utterances. Per word, each one's onset/offset minus its bias, then the
    inverse-variance weighted mean (weights ~0.5); phones from MFA, shifted with their word's onset correction.
    Words only one aligner has keep that aligner's corrected times. `--aligner mfa|scicom|fused`; languages
    Scicom is not trained on (anything but en, nl) fall back to MFA.
  - Bias constants: `annotate/fusion_bias.json` (provenance inside), made by
    `data_campaign/scripts/annotate_fusion_bias.py` from the benchmark caches. English = mean of the
    Broderick (Prosodylab) and gwilliams (gentle) constants; Dutch = CGN comp-o; others: none. The two English
    references disagree in sign (MFA +10 ms vs Broderick, -9 ms vs gwilliams), so the English constants are
    ~0: with them, fused English onsets are as close as MFA's (median 12.3 vs 12.0 ms on Broderick, 15.3 vs
    15.0 ms on gwilliams) with smaller tails (p95 46 vs 50, 39 vs 41 ms). The benchmark's 7.8 ms (Broderick)
    and 11.5 ms (gwilliams) need each corpus's own bias, which does not transfer: constants from the other
    English corpus give 21 ms. `--bias-reference broderick` selects the Prosodylab convention. Dutch gains
    for real: 11.0 ms vs MFA 16.5 ms (CGN, constants stable over leave-one-file-out folds).
  - QC: the `aligners` tier and the `words` records of `asr/<name>.json` say per word which aligners
    contributed and how far apart their corrected onsets are (ms); `annotations.tsv` has the counts and the
    median disagreement per stimulus.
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
  - Default models: whisper large-v3-turbo since 2026-11-29 (same WER and onsets as large-v3 in the benchmark,
    half the time; int8_float16 on the 4 GB T400); Scicom turbo (bf16 on the T400, one window at a time); MFA english_us_arpa (ARPAbet, like most shipped English alignments), german_mfa, dutch_cv (no
    Dutch G2P is published: one was trained from dutch_cv.dict in 22 min, `mfa train_g2p`).
  - Extras: `[annotate]` = whisperx (pins torch~=2.8, so it gets its own environment; its transformers runs the
    Scicom aligner, whose weights are CC BY-NC 4.0: non-commercial use); `[align]` = torch +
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
