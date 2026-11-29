# lin2024: ASA auditory spatial attention (Zenodo 11541114), EEG only

20 Mandarin-speaking listeners x 20 trials (57-93 s): two HSK Chinese stories (male and female talker),
HRTF-filtered over headphones, attend one; the two talkers sit at -/+90, 60, 45, 30 or 5 deg (four trials per angle).
BrainAmp, 63 EEG + ECG at 500 Hz, 1 Hz high-passed and cut per trial by the authors. **No stimulus audio, envelope or
transcript is released.** Explored 2026-11-24 and dropped for that reason; **incorporated as an EEG-only dataset
(user, 2026-11-29)** after the inter-subject alignment check (section 7) showed 19 of 20 subjects mutually aligned
like hardware-timed data. Model: straetmans2021 (`stimulus=[]`, grade `none`).

## 1. Source
- Zenodo 11541114 ("ASA: An Auditory Spatial Attention Dataset with Multiple Speaking Locations", 2024-06),
  CC BY 4.0. Registry key `lin2024` (source `zenodo`). 28 files: `S001.zip`..`S020.zip`, the authors' code
  (`db.zip`, `eutils.zip`, `models.zip`, `preproc.zip`, `results.zip`, `main.py`, `visualization.ipynb`) and
  `readme.txt`. Copy used: woody, md5 of all 28 files matches `record.json` (`tmp/review/lin2024/isc/download/`).
- Paper: Lin Z, He T, Cai S, Li H (2024). ASA: An Auditory Spatial Attention Dataset with Multiple Speaking
  Locations. Interspeech 2024, 437-441, doi:10.21437/Interspeech.2024-753 (`data_campaign/papers/lin2024.pdf`).
- Same lab, same playback/marker code base as li2022 (ESAA).

## 2. Layout (what the adaptor reads)
- Each `S0NN.zip` unpacks to `S0NN/E1/S0NN_E1_Trial<k>_raw.fif` (k = 1..20) plus macOS metadata (`__MACOSX/`,
  `.DS_Store`, ignored). The adaptor reads that unzipped layout, `<download>/S0NN/E1/*.fif`: the repo downloader
  produces it (`extract_archives` unzips into the download folder), and so does unzipping the Zenodo files in one
  folder. It requires S001..S020 with trials 1..20 each.
- `eutils/crop.py` (read, not run): reads the BrainVision recording, high-passes it at 1 Hz (MNE FIR) and cuts each
  trial from the `STIM/trail<k>S` to the `STIM/trail<k>E` marker with `raw.crop(tmin, tmax)` (tmax included); trials
  1-20 are saved as session E1, 21-40 as E2. **E2 is not released**, nor are the BrainVision originals.
- `crop.py` comment: 25 recorded, 5 deleted for not attending the instructed side; the paper: 24 recorded, 3 did not
  follow the instructions, 1 failed the questions. 20 released either way.

## 3. Trials and conditions
- Trial k = presentation position k (trail<k> markers). All subjects heard the same 20 trials in the same order
  (paper Table 1; per-trial S->E durations agree across subjects to within +-40 ms, section 6).
- Angle: trials 1-4 +-90 deg, 5-8 +-60, 9-12 +-45, 13-16 +-30, 17-20 +-5 (paper 2.4).
- Attended side: Table 1 (L R R L | L R L R | L R R L | L R L R | L R R L). The authors' `main.py` uses exactly this
  list (`labels`, 0 = left) for **every** subject, whereas the paper's Table 1 is captioned "for a random subject"
  and says the attended side was "balanced over subjects". We follow the authors' code (sidecar
  `attend_side_source`); per-subject side assignments are not released and cannot be checked without the audio.
- Talker sex per side (Table 1) is not used: the table is for "a random subject".
- Condition `attend<signed azimuth>` (e.g. `attend-90`), factors `attend_side`, `attend_azimuth_deg` (signed, as in
  yan2024), `n_talkers` 2, `spatialisation` `hrtf`. Task `competing_speakers`.

## 4. Speech features available
- **None.** 40 stories from the HSK website (paper ref. 13), not in the release; none of the 20 trial durations
  matches any of li2022's 32 wavs (nearest differ by 0.1-1.9 s), so they are not li2022's stimuli.
- Trials have `stimulus=[]`; the reason is in the sidecar (`stimulus_unavailable`).

## 5. Neural data
- BrainAmp, Easycap 64 Ag/AgCl, 500 Hz (paper; `crop.py`); .fif in volts, µV-scale amplitudes (median 1-40 Hz
  channel SD 6-18 µV per trial). `info['highpass']` 1.0 (authors' filter), `lowpass` 100 (BrainAmp). Kept as shipped.
- 64 channels, all typed `eeg` in the files: 63 scalp 10-10 channels and `ECG` (index 31). The adaptor types ECG as
  `ecg`. ECG quality varies a lot across subjects (1-40 Hz SD median 8 µV in S002 up to ~400 µV in S006; MNE's
  ECG detector finds no clear heartbeat in some subjects): **not verified** as a usable ECG in every subject.
- Reference: FCz is in the authors' 64-channel list (`db/database.py`) but not in the data: it is probably the online
  reference (BrainAmp/Easycap default; inferred, not documented). Not average-referenced (channel sum ~34x a
  channel's SD). Kept.
- Positions: MNE `standard_1020` template by channel name (no digitisation).
- Bad channels (`tmp/review/scripts/lin2024/chan_check.py`, `tmp/review/lin2024/chan_check.json`: 1-40 Hz SD per
  channel and trial vs the trial's channel median; no NaN, no flat channel):
  - **S002 CPz**: 2.6-55x the median, > 3x in 19 of 20 trials. Marked bad.
  - **S002 TP9**: 6-34x in 6 of 20 trials (intermittent contact). Marked bad.
  - **S016 TP9**: 5-23x in 5 of 20 trials. Marked bad.
  - Not marked: frontal channels (Fp1/Fp2/Fpz/AF7/AF8, blinks) in S001, S007, S014, S017, S020; single-trial spikes
    (S005 TP9 2 trials, S008 TP10 1, S017 T7 1, S015 FT7 1, S003 F6 1).
  - Bads apply to the whole subject (one channel set per subject for the validator).
- Rate 500 Hz kept (native, never upsample).

## 6. Alignment
- Markers: "a Python-scripted automated playback and EEG-marking system" (paper 2.3): software markers
  (`trigger_type` software, paper). Marker times fall on 20 ms blocks (as in li2022): (E - S) durations differ from
  the per-trial cross-subject median by 0, +-20 or +-40 ms (median |res| 0.2 ms, SD 16 ms over 400 trials).
  `jitter_ms` = 16 / sqrt(2) ~ 11 ms per marker.
- Trial = the authors' cut as shipped: onset = `trail<k>S` sample (first sample of the file), end = the sample before
  `trail<k>E` (the inclusive E sample is dropped so a trial is [S, E)). The loader checks that the file's two
  annotations are `STIM/trail<k>S/E` at its first and last sample. Annotations are dropped (they are the bounds).
- `alignment_method` `sw_trigger`; no onset or drift correction (none can be estimated without audio). The sound
  latency after the S marker is unknown; li2022 (same code) has a brain-based +0.216 s, so a latency of that order
  **shared by all subjects** is likely and invisible to any stimulus-free test.
- Drift: not estimable (`drift_ppm` null).

## 7. Inter-subject alignment check (2026-11-29; `investigation/report.md`)
User question: can the subjects be aligned with each other without audio? Leave-one-out CorrCA cross-correlation per
trial (1-8 Hz), calibrated on etard2019. **19 of 20 subjects are mutually aligned as tightly as hardware-timed data**
(offset SD 6.6 ms vs etard2019 5.3 ms; range -6..+20 ms, S014 +19.9 ms the only outlier). **S002 has no shared
response** (random lags per trial): exclude it from cross-subject timing work. A latency shared by all subjects
cannot be seen. Per-subject offsets (with 95% CIs and z) are in `alignment/isc_offsets.csv`, built by
`python -m cnsp_datasets.datasets.lin2024.alignment.isc_offsets lin_1-8.json` from the investigation result
(`offset_rel_ms`; commands in the script's docstring; z < 3 = no shared response), and in each sidecar as `inter_subject_offset_ms` (S002: null, `shared_response` false); **not applied**. S002 is kept
by default (no rule drops subjects; it is flagged instead). S002 also has the bad CPz and TP9 (section 5) and the
weakest ECG. Figures: `investigation/isc_*.png`.

## 8. Data size
- 400 trials, 24.26 min per subject (all subjects equal to within a second), **8.09 h** in total (sum of marker
  durations).
- Output (default format, float32 BrainVision): one written trial 7.82 MB for 60.92 s -> ~3.7 GB estimated for all.

## 9. Adaptor (2026-11-29)
- `Lin2024Adaptor(download_dir)`, no options. One TrialRecord per subject x trial: subject int (sub-001 = S001),
  session 1, trial = k, `stimulus=[]`, condition/factors as in section 3. Loader: fif as shipped, last sample
  dropped, annotations dropped, ECG -> `ecg`, `standard_1020` positions (`iohelpers.template_montage`; all 63 EEG names are
  in the template), bads (section 5), sidecar. Files indexed with `iohelpers.unique_index`; the marker check
  requires exactly `STIM/trail<k>S` and `STIM/trail<k>E` (duplicates fail) within 1 sample of the first and last
  sample. The adaptor reads `alignment/isc_offsets.csv`.
- Sidecar: `sw_trigger`; trigger type software (paper); `drift_ppm` null; `jitter_ms` 11; `validation_tier` null
  (untestable); `participant`; `trial_file`; `inter_subject_offset_ms`; `shared_response`; `stimulus_unavailable`;
  `attend_side_source`; `reference`; `units_as_shipped`; `preprocessing_as_shipped`; `positions`.
- Tests: `tests/test_datasets/test_newds_lin2024.py` (synthetic release).

## 10. Validation
- No model tier can be tested: no stimulus (as straetmans2021; `validation_tier` none, untestable).
- Run 2 (2026-11-29, all 20 subjects, `tmp/review/lin2024/run2/standardised`, 3.73 GB, ~30 min on the shared
  server): counts check OK (400 records = 400 table rows = 400 files, 8.09 h). Sanity
  (`tmp/review/scripts/lin2024/sanity.py` -> `tmp/review/lin2024/run2/sanity.json`): 20 trials per subject, 500 Hz,
  63 eeg + 1 ecg, positions for all EEG channels, bads S002 CPz/TP9 and S016 TP9; no flat or NaN channel; median
  1-40 Hz channel SD 6.0-16.5 µV per trial (EEG unit range); trial length vs the trial's cross-subject median
  -40..+40 ms (median |d| 0.1 ms). No flags. The BrainVision files read back with `highpass` 0 (the reader does not
  restore it); the 1 Hz is in the sidecar `CnspInfoFilters` and `preprocessing_as_shipped`.
- The run-2 sidecars carry older wordings, changed in the adaptor after the run (review, 2026-11-29): `reference`
  ("... the one 10-10 site of the cap missing"), `positions` ("template (MNE standard_1020 by channel name)", now
  "template (MNE standard_1020)") and the `notes` text (now names `alignment/isc_offsets.csv`). Data, bads and
  positions identical (checked on 3 trials: max difference 4e-10 V, float32 rounding).

## Alignment grade
**none**: no stimulus shipped; software markers with an unknown (probably ~0.2 s, shared) sound latency; subjects
mutually aligned to ~7 ms SD except S002 (inter-subject check only).

## If the audio ever appears
Ask the corresponding author (S. Cai) for the 40 story wavs (and HRTF versions), the per-subject attended sides,
session E2 and the unfiltered BrainVision recordings. Alignment would then follow li2022 (check for a constant
playback latency, cf. li2022's 0.216 s).

## History
- 2026-11-24: explored, dropped (no stimulus). 2026-11-25 restructure: dataset.json only.
- 2026-11-29: inter-subject check; incorporated as EEG-only (user); adaptor, dataset.json download entry, README.
