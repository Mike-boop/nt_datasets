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
Datasets with thousands of short trials can opt into the session layout (next section).

## Session layout (fallback for many short trials)
Opt-in alternative to "one file per trial" for datasets with thousands of short trials (user, 2026-11-29). The
per-trial layout stays the default. Why: polonenko2025 has 17,998 trials of 10 s, each 6 files. On the shared NFS
one file open costs 100-200 ms and the validator opens ~20 files per trial, so a validation takes 5-10 h, ~98 % of
it waiting on opens. Candidates: polonenko2021/2024/2025/2026 (`maddox_base`), shan2024, stoll2025,
cantisani2019, gao2024. Written by `standardise/session_sink.py` (`SessionSink`).

**Unit: the aligned trials, concatenated per session.** One neural file per (subject, session, task, montage)
holds the trials the adaptor yields, back to back, in their order. They are the same `TrialRecord`s as now: cut
at the trigger, drift-corrected and resampled once, per trial. The alternative, the continuous recording as
recorded with trials as events, was rejected for now:
- every adaptor would need a second interface (a session raw plus trial onsets) and its own checks;
- trigger onsets fall between output samples (marker + 0.81 ms tube delay, on a 10 kHz clock). Reading a trial
  would either round the onset (an error of up to ±0.5 ms at 1 kHz, SD 0.29 ms, varying from trial to trial: more
  than the drift it would save, see below) or interpolate at read time (a second resample);
- it would also keep inter-trial gaps and the trials the adaptor leaves out (clicks).

Concatenation copies samples: a trial read back from a session file is bit-identical to the same trial in the
per-trial layout (tests; polonenko2025 pilot below). Drift correction therefore stays exactly as it is.

**Drift without per-trial resampling**, if a continuous variant is ever added. A constant clock drift d makes
the error grow from 0 at the trigger to d·L at the end of a trial of length L. The TRF is then smeared uniformly
over [0, d·L], so its latency is biased by d·L/2 and the gain at frequency f is sinc(f·d·L). Rule: an uncorrected
trial is acceptable if |d|·L_max ≤ 0.5 ms for data used at ≥ 500 Hz (mlr / brainstem tiers: at most -10 % gain at
500 Hz, 0.25 ms latency bias), or ≤ 5 ms for low-tier-only data. Otherwise correct per session: one resample of
the whole session with the drift folded in, and onsets mapped onto the corrected clock.

| dataset | trials | L | drift (notes.md) | d·L | uncorrected OK? |
|---|---|---|---|---|---|
| polonenko2024 | 10,800 | 10 s | 25.2 ppm | 0.25 ms | yes |
| polonenko2025 | 17,998 | 10 s | 24.0-25.9 ppm | 0.26 ms | yes |
| polonenko2026 | 46,604 | 10 s | 8.5-10.2 ppm | 0.10 ms | yes |
| shan2024 | 10,560 | 12 s | 24.8-31.4 ppm | 0.38 ms | yes |
| polonenko2021 | 5,280 | 64 s | -7.5 / +30.5 ppm | 0.48 / 1.95 ms | Exp1/2 sub-01..11 yes; others no |
| stoll2025 exp1 | 3,360 | 64 s | 24.1-25.2 / 10.8-12.1 ppm | 1.61 / 0.77 ms | no |
| stoll2025 exp2 | 1,428 | 64 s | -5 ppm (from the EEG) | 0.32 ms | yes |
| stoll2025 exp3 | 32 | 171 s | 11.5 ppm | 1.97 ms | no |
| cantisani2019 | 2,396 | 6-7 s | < ~100 ppm (not corrected now) | < 0.7 ms | yes (low tier; onsets ±30 ms) |
| gao2024 | 3,888 | 11-34 s | 490 ppm | 5.4-16.7 ms | no (MEG at 100 Hz: 0.5-1.7 samples) |

For the 10-12 s Maddox-family trials the user's view holds: 0.1-0.4 ms at the end of a trial (sinc gain ≥ 0.97
at 500 Hz). The 64 s+ trials and gao2024 would need the per-session correction. The chosen layout keeps the
per-trial correction, so it needs no rule.

**Files** (per session file; stimuli, `stimuli.tsv`, `participants.tsv`, electrodes/coordsystem as in the default
layout):
- `sub-<sub>/ses-<ses>/<datatype>/sub-<sub>_ses-<ses>_task-<task>[_acq-<montage>]_<datatype>.vhdr|.fif`. There is
  no `run` entity. Trials of different tasks or montages go in separate files.
- `_<datatype>.json`:
  - `RecordingType` is `epoched` (all trials the same length, with `EpochLength` in s) or `discontinuous`;
  - `CnspLayout: "session"` and `CnspNTrials`;
  - `RecordingDuration` is the total;
  - `Provenance` holds the fields every trial shares.
- `_channels.tsv`: a channel is `bad` if it is bad in any trial, so BIDS tools are conservative. Each trial's own
  list is in events.tsv.
- `_events.tsv`, column `cnsp_kind`:
  - `trial`: one row per trial. Columns `onset`, `duration` and `sample` (exact first sample), `cnsp_trial` (the
    run number of the default layout), `condition`, one column per factor, `cnsp_bads` (JSON list) and
    `cnsp_provenance` (JSON, only the fields that differ from the sidecar, e.g. a per-run `drift_ppm`).
  - `stimulus`: as in the default layout, at the trial's onset.
  - `annotation`: the trial's own annotations.
  - `boundary`: `BAD boundary` + `EDGE boundary` at every join, as `mne.concatenate_raws` marks one.
  - The data file's markers carry the same rows, plus `trial/<n>` spanning each trial.
- Root `events.json` describes these columns and records each factor's `CnspType` (the role scans.json has in the
  default layout). `scans.tsv` has one row per session file (`cnsp_layout`, `cnsp_n_trials`).
- `dataset_description.json`: `CnspLayout: "session"`. One layout per dataset root.

**Writing.**
- Opt in with dataset.json `"layout": "session"`, or `format_dataset(..., layout="session")` /
  `--layout session` to override it. Adaptors are unchanged.
- All trials of a file must share channels, types, positions, rate, filters and (MEG) `dev_head_t`. Otherwise
  the session fails, and the dataset stays per-trial.
- Bads and provenance may differ between trials.
- A session is buffered in memory until the next (subject, session) begins, so adaptors must yield a session's
  trials together. Memory: channels × samples × 8 B, e.g. 2 ch × 2 h at 1 kHz = 115 MB; 64 ch × 2 h = 3.7 GB.
- A failed trial fails its whole session, which is not written. The unit of resuming is the session.

**Reading.** `read_dataset` returns the same table as for the per-trial layout, one row per trial, plus
`("trial", "start")`; `neural_path` is the session file, and `df.attrs["layout"]` says which layout it is.
`DefaultSource` yields the same TrialRecords: the trial is cut at read time from a cached session file (read whole
on first use up to 512 MB, thread-safe), with its own bads, annotations and provenance. The validator runs
unchanged. `load_trial(row)` works in both layouts. `load_neural(path)` on a session file gives the whole session,
with `trial/<n>` annotations and the boundaries.

**BIDS tools and plain MNE see** one continuous-looking file per session, `RecordingType` epoched/discontinuous,
and the trials as events. `mne.io.read_raw_brainvision` names the markers `Comment/trial/<n>`,
`Comment/EDGE boundary`, ..., and MNE only skips joins in filtering for descriptions that start with `edge`. Filter
per trial (`load_trial`), or pass `skip_by_annotation=("Comment/EDGE",)`. Not checked with the bids-validator (not
installed). `RecordingType`, `EpochLength`, `sample` and extra events columns described in events.json are all
BIDS 1.9 fields.

**Pilot (polonenko2025, 2026-11-29, `tmp/review/polonenko2025/session_pilot/`).**
- Setup: sub-004 (two runs), sub-007 (inverted polarity) and sub-019 (a skipped trial), 2,158 trials. The raw
  download had been pruned, so the session copy was written from the run-2 per-trial copy (DefaultSource ->
  SessionSink, the same records). Script: `tmp/review/scripts/polonenko2025_session_pilot.py`.
- Result: 3 files instead of 12,948, 174 MB. Every trial is identical: identity, condition, bads, annotations,
  provenance and the sha1 of the samples. All 34 table columns are equal, the trials are contiguous from sample 0,
  and the stimulus onsets are all 0.
- Index + load, per trial: 306 + 463 ms in the per-trial layout, against 1.2 + 2.8 ms (+0.4 ms for the validator's
  bads pass) in the session layout, about 175× less. The new-layout figures are warm: the files had just been
  written. A cold read of a 58 MB session file adds about 1 s per session.
- Full dataset, validator I/O before compute: about 6 h now (17,998 × (0.31 + 2 × 0.46) s) against about 2 min
  for 25 session files. Stimulus files are untouched by the layout and stay the main I/O, at up to one open per
  unique stimulus.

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
