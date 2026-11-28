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
