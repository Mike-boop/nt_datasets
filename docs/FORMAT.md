# Standard format

## Files on disk (default format, 2026-11-26)
One standardised format, BIDS-shaped, written by `standardise/default_sink.py` (`DefaultSink`, the default of
`format_dataset`) and read by `cnsp_datasets/reader.py`. Layout and rules are in the module docstring; in short:
- one file per trial, the trial being the BIDS `run`:
  `sub-<sub>/ses-<ses>/<datatype>/sub-<sub>_ses-<ses>_task-<task>[_acq-<montage>]_run-<trial>_<datatype>.<ext>`;
  EEG/iEEG as BrainVision (float32, pybv; the electrode layout is also written into the `.vhdr` `[Coordinates]`
  section, so plain `mne.io.read_raw_brainvision` gets the positions), MEG as `.fif` (EEG recorded with MEG stays
  in the MEG file);
- `task` is the paradigm (`speech_in_quiet`, `speech_in_noise`, `foreign_speech`, `vocoded_speech`,
  `competing_speakers`, `aad_neurofeedback`, `attention_switch`, `audiovisual_speech`, `audiotactile_speech`,
  `music_listening`; camelCase in file names): `TrialRecord.task`, else the dataset.json default;
- `acq` is the montage (`ear-eeg` -> `acq-ear`, `around-ear-eeg` -> `acq-aroundEar`);
- per trial: `_<datatype>.json` (sampling rate, ..., `Provenance`), `_channels.tsv` (types, units, good/bad),
  `_events.tsv` (one row per stimulus at onset 0 with its `role` (`standardise/factors.py` ROLES), `stim_file`
  relative to `/stimuli`, `stim_feature_<feature>_file` relative to the root; plus the recording's annotations);
- per session: `scans.tsv` (condition, task and the condition factors `TrialRecord.factors` as columns); in the
  datatype folder `electrodes.tsv` + `coordsystem.json` for EEG positions (a common reference position as an extra
  row with `cnsp_role` reference; fiducials; `CnspPositionSource` from the adaptor's provenance `positions`, or
  digitised/template/none when `preprocess` classified them), and for MEG `sensors.tsv` (sensor positions and coil
  normals, device frame) + `coordsystem.json` (fiducials, HPI coils, head-shape count, `dev_head_t`); each MEG
  run's `dev_head_t` is `CnspDevHeadT` in its `_meg.json`;
- stimuli: audio as 32-bit float wav in `/stimuli/<modality>/`, other features (envelopes as npz with `data`/`fs`,
  TextGrids, text) in `/derivatives/cnsp_features/<modality>/<feature>/`; `stimuli.tsv` lists every file with fs,
  length, sha1; names are percent-encoded where needed, and two stimuli can never share a file;
- `dataset_description.json` carries the adaptor options, the git commit and the dataset.json metadata.
`cnsp_datasets.reader.read_dataset(root)` returns one row per trial file with MultiIndex columns grouped for
filtering: `trial` (subject, session, run, task, acq, datatype, neural_path, sfreq, bads, stimuli, ...),
`condition` (label + one column per factor, typed from scans.json; vocabulary in `standardise/factors.py`),
`provenance` (whatever the adaptor recorded), and one group per
stimulus slot (`attended`, `ignored`, `ignored_2`, ..., `stimulus` for unmarked ones), each with name, modality,
onset, duration and one path column per feature (audio, envelope, textgrid, ...; every slot has the same fields,
NaN where absent). Datasets differ in which columns exist. Helpers: `with_stimulus(df, name)` (any slot),
`stimulus_slots`, `stimuli_long` (one row per trial x stimulus), `read_events`, `read_datasets`, `load_neural`,
`load_feature`, and `DefaultSource` / `open_source` (TrialRecords for the validator). One sink per output
directory at a time. The old flat format is read-only (`standardise/legacy_flat.py`); the CND sink was removed.
Datasets with ~10k+ short trials can opt into the continuous layout (next section).

## Continuous layout (opt-in, for datasets with ~10k+ short trials)
Decided with the user on 2026-11-29. The per-trial layout stays the default; this one is an opt-in alternative.
`standardise/continuous_sink.py` (`ContinuousSink`) writes it and `cnsp_datasets.reader` reads it.

**Why.** polonenko2025 has 17,998 trials of 10 s, each 6 files. On the shared NFS one file open costs
100-200 ms. The validator opens ~20 files per trial, so a validation takes 5-10 h, ~98 % of it waiting on opens.
In scope: polonenko2024, polonenko2025, polonenko2026, shan2024 (10,560-46,604 trials of 10-12 s).

**Design: one file per recording as recorded; the trials are events.** It is the natural BIDS form. Users can
filter or re-reference the continuous data and then epoch, and the only joins are the recording's real pauses.
An earlier prototype concatenated the aligned trials instead. It was rejected: every join is a discontinuity,
and filter edge artefacts would dominate each trial.

**Files.**
- **Recording file:** `sub-<sub>/ses-<ses>/<datatype>/sub-<sub>_ses-<ses>_task-<task>[_acq-<montage>]_run-<run>_<datatype>.vhdr|.fif`,
  one per recording as the hardware wrote it. Inter-trial gaps and non-speech trials are included (polonenko2025:
  the click trials).
- **`_<datatype>.json`:**
  - `RecordingType: "continuous"`, `CnspLayout: "continuous"`, `CnspNTrials`, `CnspRecording` (the source
    file);
  - the recording's drift estimate `CnspDriftPpm` with `CnspDriftApplied: false`;
  - `Provenance`: the fields every trial shares.
- **`_events.tsv`, column `cnsp_kind`:**
  - `trial`: one row per trial:
    - `onset`: the exact onset in s, sub-sample (e.g. trigger + 0.81 ms tube delay; stored to 1 ns);
    - `sample`: the nearest sample;
    - `duration`, `cnsp_trial` (the run number of the per-trial layout), `condition`, one column per factor;
    - `cnsp_bads`: the trial's own bads (JSON);
    - `cnsp_provenance`: only the fields that differ from the sidecar.
  - `stimulus`: as in the default layout, at the trial's onset.
  - `annotation`: the recording's pauses and BAD spans only (`BAD boundary` + `EDGE boundary` at each pause).
- **Raw triggers are not carried over** (user, 2026-11-29), neither in events.tsv nor in the data file's markers.
  The trial rows replace them: polonenko2025 has ~40 trigger markers per trial (start, end and ID bits), which
  would bury the trials in tens of thousands of rows. The original release keeps them.
- The data file's markers are the same rows, plus `trial/<n>` spanning each trial.
- `_channels.tsv` marks a channel `bad` if it is bad in the recording or in any trial.
- Root `events.json` describes the columns and records each factor's `CnspType`. `scans.tsv` has one row per
  recording.

**Writing.**
- Each TrialRecord carries a `RecordingRef` (`standardise/trial_record.py`): the recording key and run, a loader
  of the whole recording at the output rate, the exact onset, the duration, the drift estimate, the bads and the
  provenance.
- The sink never loads or resamples a trial. It writes each recording once, through the loader.
  `maddox_base.load_recording` resamples 10 kHz -> 1 kHz with the same anti-alias FIR as the per-trial cut, in
  chunks, and applies no drift.
- Opt in with dataset.json `"layout": "continuous"` (or `--layout continuous`); adaptors without a `RecordingRef`
  are refused.
- A failed trial fails its recording, and resuming works per recording.
- Implemented for polonenko2024, polonenko2025, polonenko2026 and shan2024 (`maddox_base.recording_ref`,
  `recording_loader`, `trigger_provenance`). polonenko2025 and polonenko2026 opt in; polonenko2024 and shan2024 are
  piloted first with `--layout continuous`.

**Reading.** `read_dataset` returns the per-trial table, plus `("trial", "onset_s")`, `("trial", "start")` and
`("trial", "recording_run")`. `DefaultSource`, `load_trial(row)` and `load_neural(path, trial=n)` slice the trial at
read time, from a cached recording read whole once. `load_neural(path)` returns the whole recording. The trial is
sliced as `align` says (`reader.ALIGN`):
- `shift` (default for users): sub-sample shift to the exact onset (quintic spline, the package resampler).
- `round`: the stored samples from the nearest sample. Error up to ±0.5 sample (±0.5 ms at 1 kHz, SD 0.29 ms),
  different for every trial. A uniform ±0.5 ms jitter keeps sinc(f · 1 ms) of a response: 0.90 at 250 Hz,
  0.64 at 500 Hz. Fine for the 0.5-8 Hz tier, too coarse for brainstem responses.
- `drift`: shift, and the recording's drift applied over the trial. This is what the per-trial layout stores, so
  the validator CLI uses it (`--align`, default `drift`, recorded in `validation.json`): results stay comparable
  with per-trial validations.

Storing at the native rate would make rounding exact, but it costs 10× the size and the reading (table below).
Sub-sample onsets are therefore resolved at read time.

**Drift (not corrected in the file).** A constant drift d grows the timing error from 0 at the trial onset to
d·L at its end. The response is then smeared over [0, d·L]: its latency is biased by d·L/2 and its gain is
sinc(f·d·L). For the datasets in scope the error is within what the user accepts. Users correct it with
`align="drift"`.

| dataset | trials | L | drift (notes.md) | d·L | gain at 500 Hz |
|---|---|---|---|---|---|
| polonenko2024 | 10,800 | 10 s | 25.2 ppm | 0.25 ms | 0.97 |
| polonenko2025 | 17,998 | 10 s | 24.0-25.9 ppm | 0.26 ms | 0.97 |
| polonenko2026 | 46,604 | 10 s | 8.5-10.2 ppm | 0.10 ms | 1.00 |
| shan2024 | 10,560 | 12 s | 24.8-31.4 ppm | 0.38 ms | 0.94 |

Not in scope, for reference: polonenko2021 / stoll2025 (64-171 s trials) have 0.3-2 ms, and gao2024 (490 ppm,
11-34 s) has 5-17 ms. They would need `align="drift"` for anything above the 0.5-8 Hz tier.

**Sizes** (float32 EEG; native rate 10 kHz).

| dataset | channels | native | continuous at 1 kHz | per-trial copy (1 kHz) | neural files, per-trial layout |
|---|---|---|---|---|---|
| polonenko2024 | 2 | 10 GB | 1.0 GB | 0.86 GB | 64,800 |
| polonenko2025 | 2 | 16 GB | 1.6 GB | 1.44 GB | 107,988 |
| polonenko2026 | 3 | 57 GB | 5.7 GB | 5.6 GB | 279,624 |
| shan2024 | 34 | 229 GB | 23 GB | 17.2 GB | 63,360 |

The continuous copies are 2-35 % larger than the per-trial ones, because they keep the gaps and the click trials
(+13 % for the pilot subjects). They need a few dozen files per dataset.

**What plain MNE / BIDS users see.**
- A normal continuous recording per run with events: `RecordingType` continuous, trial and stimulus rows in
  events.tsv, pauses as `BAD boundary` / `EDGE boundary`.
- `mne.io.read_raw_brainvision` shows the markers as `Comment/trial/<n>`, `Comment/EDGE boundary`, ...;
  mne-bids reads events.tsv as annotations.
- Plain readers see `onset` as the exact time and `sample` as the nearest sample; any epoching tool works from
  either.
- Not run through the bids-validator (not installed). All fields used are BIDS 1.9 fields.

**Pilot (polonenko2025, sub-004/007/019, 2026-11-29; `tmp/review/polonenko2025/session_pilot/`).**
- Setup: re-downloaded raw data for 3 subjects (5 runs); the adaptor wrote the continuous layout (753 s).
  Every one of the 2,158 trials sliced back was compared with the run-2 per-trial copy. Script:
  `tmp/review/scripts/polonenko2025_continuous_pilot.py`; results in `continuous.json`.
- Result: 30 files instead of 12,948, 195 MB. Trial counts match (720 / 720 / 718), and so do conditions and
  stimuli. Provenance now `hw_trigger` with the per-run drift (24.0-25.4 ppm). Onset fractions of a 1 kHz sample:
  -0.49..+0.41 ms, SD 0.29 ms.
- Sliced trials against the per-trial copy, per trial (median / worst; correlation averaged over channels;
  RMS error relative to the per-trial trial's RMS):

| align | 0.5-8 Hz corr | 30-250 Hz corr | 30-250 Hz RMS error | 250-450 Hz corr | broadband corr |
|---|---|---|---|---|---|
| `drift` | 0.999999 / 0.9982 | 1.000000 / 0.99997 | 0.09 % / 0.8 % | 0.997 / 0.994 | 0.99993 / 0.998 |
| `shift` | 0.999993 / 0.9982 | 0.9947 / 0.983 | 10 % / 19 % | 0.954 / 0.867 | 0.9992 / 0.987 |
| `round` | 0.99994 / 0.916 | 0.982 / 0.863 | 19 % / 53 % | 0.854 / 0.228 | 0.9977 / 0.904 |

  - `drift` reproduces the per-trial layout. What remains is the second interpolation: slicing on the 1 kHz grid
    instead of the 10 kHz one. It shows only above 250 Hz (0.997) and in the 0.5-8 Hz trial edges of a few
    trials (worst 0.998).
  - `shift` leaves the 24-25 ppm drift (≤ 0.25 ms) uncorrected; `round` adds the ±0.5 ms rounding on top.
- Index + load: 13.7 ms per trial with `drift`, 13.2 ms with `shift` and 6.0 ms with `round`, against 769 ms in
  the per-trial layout (306 ms index + 463 ms load, measured earlier on the same subjects). That is 56× / 128×
  less. Most of the 13 ms is the spline (CPU), not I/O.
- Full dataset: about 4 min of index and loads (17,998 × 13.7 ms) against about 6 h. Stimulus files are untouched by
  the layout and stay the main I/O, at up to one open per unique stimulus.
- Validator (`align="drift"`) on the same 3 subjects, same code, against the per-trial copy (run 2's own validation
  was stopped unfinished, so there is no run-2 result to compare with). No trial failed in either run, and every
  tier passes in both.
  - 0.5-8 Hz: r 0.03857 vs 0.03854, the same p and peak (+31 ms).
  - mlr: SNR 2.028 vs 2.027.
  - brainstem: SNR 3.027 vs 3.028, both flagged `artefact` (the ER-2 artefact near 0 ms).
  - Per subject the values agree to ≤ 0.2 %, the brainstem offset to ≤ 0.004 ms.
  - Wall time: 370 s vs 3,622 s (9.8×). For all 25 subjects that is about 50 min instead of about 8.4 h.
  - Results: `session_pilot/validation_{continuous,trial}/validation.{json,png}`.

## Neural data
- **Sample rate:** native rates up to 1024 Hz are kept (never upsample). Higher rates are resampled to 1000 or
  1024 Hz, whichever gives fewer artefacts (1000 Hz for 10/25 kHz recordings). Fractional rates are resampled to the
  nearest "nice" rate (e.g. 1017.25 Hz → 1024 Hz). This is a real resample, not a relabel.
  When drift correction is applied, it happens in the *same* resample (one corrected ratio, one interpolation).
- **Units:** MNE stores SI internally (V, T), and so does `.fif`. "Standardised units" means each adaptor scales
  correctly into SI at load time, so that all EEG reads in µV and all MEG in fT when displayed. The validator
  checks this (`VALIDATION.md`).
- **Channel types:**
  - scalp EEG: `eeg`
  - mastoids and other external EEG electrodes: `misc` (MNE has no "external" type), also listed as external
    sensors in the metadata. Mastoids are kept and named `M1`/`M2`.
  - EOG: `eog`, named `VEOG`/`HEOG` when the direction of the setup is known, otherwise `EOG`; ECG: `ecg`. Keep
    all peripherals (EOG, ECG, others).
  - MEG reference sensors: `ref_meg`
  - stimtrack (audio copy or envelope recorded with the M/EEG): `stim`/`misc`, described in the metadata
- **Channels kept and dropped:** drop completely unused channels (e.g. disconnected peripheral ports). Channels that
  are flat or carry only electrical noise for a participant stay in the data and are listed in `info['bads']`.
- **Files:** EEG from several simultaneous EEG systems goes in separate files (avoids MNE re-referencing
  problems). Simultaneous EEG and MEG can share one `.fif` file. Different montages also go in separate files, even
  on one amplifier: scalp, around-ear (cEEGrid-type) and in-ear EEG each get their own file (own `ns_type`), all
  aligned to the same stimulus timeline (user, 2026-11-24).
- **Subjects and sessions:** keep the original subject names (no renumbering); label sessions as accurately as the
  data allow.
- **Reference:** keep the original reference; record it in the metadata. Do not re-reference during
  standardisation.
- **Memory:** load lazily (`data_fn` callables). Exception: datasets that ship all trials in one concatenated
  file (e.g. schueller2024 on Zenodo) cache the loaded file in the adaptor (shared loader / `lru_cache`) rather
  than reloading it per trial. Only do this when the file fits comfortably in RAM (rule of thumb: < 16 GB).

## Speech
- Visual stimuli are not standardised for now (future version); the M/EEG and the audio of multimodal trials are.
- Audio as shipped (sample rate untouched); envelopes only when audio is unavailable (`feature_name` says which).
- TextGrids: tiers named `words` and `phones`; times are relative to the start of the stimulus file.
- Transcripts as UTF-8 text.

## Provenance sidecar (per trial, JSON)
Users need this most when deciding whether a dataset supports high-frequency analysis.

| field | example |
|---|---|
| `alignment_method` | `hw_trigger`, `sw_trigger`, `stimtrack_xcorr`, `onset_only`, `dnn`, `brain_trf`, `none` |
| `trigger_type` | `hardware`, `software`, `unknown`, with the source (paper/README/inferred) |
| `drift_ppm` | estimated clock drift; `null` if not estimated |
| `jitter_ms` | estimated onset jitter; `null` if not estimated |
| `validation_tier` | highest tier passed: `none`, `low`, `mlr`, `brainstem` (`VALIDATION.md`) |
| `notes` | anything a user should know |

`alignment_method` values (checked by `standardise/provenance.py`):
- `hw_trigger` / `sw_trigger`: onsets (and drift, if estimated) from hardware / software triggers.
- `stimtrack_xcorr`: onsets and drift from cross-correlating a recorded audio copy (stimtrack, aux) with the stimulus.
- `onset_only`: one onset per trial (a start marker, or the authors' epochs cut at stimulus onset); no drift
  estimate.
- `dnn`: onsets or drift applied from a match-mismatch DNN (`align/`).
- `brain_trf`: onsets or drift applied from the neural response itself (TRFs, decoders, template matching), only
  under the rule in `ALIGNMENT.md` ("Brain-based corrections").
- `none`: not aligned.

Dataset-level metadata: licence, citation(s), DOI, units as shipped, original reference, channel list and
external sensors, stimulus availability.
