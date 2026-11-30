# Deferred (agreed, not done)

Engineering work agreed with the user but not done yet (from `data_campaign/ENGINEERING.md`,
2026-11-25 onwards). Dataset-specific campaign items are in `data_campaign/PLAN.md` ("Future work", "Second pass").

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
  Seed the low-tier null independently of the other tiers, or use more shifts. Seeding fixed on branch
  `validate-fast` (one stream per check, spawned per subject); 50 shifts kept (resolution 0.02).
- Option names across adaptors (`drift_correction`, `onset`, `sfreq`, `subjects`): harmonise during the second
  pass, dataset by dataset, together with each README.
- Montages, scalp caps (second pass, user 2026-11-26): give template positions to scalp files that ship none;
  ear-EEG templates are done (`standardise/ear_templates.py`, 2026-11-29).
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
- Continuous layout (user 2026-11-29; opt-in `"layout": "continuous"`): only piloted on 3 polonenko2025 subjects.
  Adaptor support and provenance are in for polonenko2024, polonenko2025, polonenko2026 and shan2024 (synthetic
  tests only); polonenko2025 and polonenko2026 opt in. Still to do on data: re-download (OpenNeuro / NEMAR; shan2024
  ~229 GB at 10 kHz), standardise polonenko2025/2026 whole and pilot polonenko2024 (sub-01/02/08) and shan2024
  (sub-01/03/19) with `std_args=--layout continuous`, compare with the per-trial copies and validate with
  align="drift". The other maddox adaptors (polonenko2021, stoll2025) still write no provenance.
- Validator `--update-offset` on a per-trial dataset still lists every trial's sidecars first (`reader._trials`):
  slow on NFS for many-trial datasets (no data read). Fold into the per-dataset index/manifest idea (IO analysis
  2026-11-29). Also: `tests/test_run_tooling.py::test_valq_end_to_end_montages_and_failures` has a 120 s subprocess
  timeout that fails under heavy machine load.
- Downloader: `skip_existing` checks for the archive, but `extract_archives` deletes archives after extracting, so a
  repeated fetch downloads every archive again (chen2026 2026-11-29: ~47 GB re-download at 1.2 MB/s from scidb of
  data that were already extracted). Leave an `.extracted_<archive>` marker with size/hash and skip on it.
  Also: `download_dataset` runs `extract_archives(download_dir, recursive=True)` over the whole folder, so one
  partial archive (an interrupted download) aborts extraction of every other archive, and complete archives
  left from earlier fetches are extracted again (chen2026: two partial EEG zips stopped the audio.zip extraction).
  Extract only the files this fetch downloaded, and skip/log archives that fail.
- Run tooling `valq.py`: a dataset whose standardisation failed is dropped as "blocked" for good; after a fix and a
  re-standardisation it is never picked up (chen2026 2026-11-29 needed a second dispatcher). Re-check blocked jobs
  while other jobs are pending or running; drop them only when nothing else is left.
- Validator: a subject with very much data (libribrain100 sub-0: 162 sessions, 84 h MEG) is one unit, all trials in
  memory (~24 GB) and > 4 h; run 2 validated it per book with `--conditions` instead (user 2026-11-30). Add an option
  to split a subject into units (per condition/session block) and report consistency across units.
- Keep for now: `datasets.tsv`, `urls.txt`, README to-do list.
