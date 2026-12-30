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
- **Dataset metadata.** Every dataset folder has `dataset.json` (`nt_datasets/registry.py`: schema, loader).
  Its `downloads` replace the old `download/dataset_registry.json`; extra downloads of one dataset are extra keys
  (`<name>_audio`, ...). A download entry may have `include`/`exclude` (glob patterns on the source's file names) and
  `subdir` (relative folder of the download directory the files are placed in), so that several keys fetched with
  `fetch_registry.sh <dir> <key> <key>` build the one layout the adaptor reads by default (holtze2021: scalp at the
  root, `ds004015/`, `stimuli_v1.1.1/`).
  Folders with only shared code (`simon_base`, `maddox_base`, `jehn2025_base`, `nmed_base`) have none.
- **Non-public datasets** live in the private repository `cnsp_datasets_fau` (same folder layout), found through
  `CNSP_DATASET_PACKAGES=cnsp_datasets_fau.datasets`. No `internal` branch.
- **Secrets and local paths.** `nt_datasets.config.get_secret(NAME)` / `get_path(NAME)`: environment variable
  first, then `secrets.json` / `paths.json` (`$CNSP_SECRETS` / `$CNSP_PATHS`, `~/.config/nt_datasets/`,
  legacy `~/.config/cnsp_datasets/`, repo root). Key names are the environment-variable names (HF_TOKEN, DRYAD_CLIENT_ID, RADBOUD_USERNAME, ...). Corpora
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
  `nt_datasets.reader`. Adaptors set `TrialRecord.task` (or rely on dataset.json `task`) and `factors`.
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
  (`python -m nt_datasets.preprocess.training`) writes a default-format copy of a standardised dataset for model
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
  together with the scripts that make them (`python -m nt_datasets.datasets.<name>.alignment.<script>`). The
  adaptor only reads the tables; users can re-run or improve the scripts.
- **MNE is pinned** (pyproject.toml): li2025 and libribrain100 use `raw._raw_extras`; `tests/test_mne_private_api.py`
  must pass before the pin is raised.
