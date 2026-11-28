# Run 2 issues (2026-11-27/28)

Minor issues met during run 2 (re-standardisation and re-validation with the run-2 validator), for the user and for
future runs. One row per issue: datasets, symptom, cause, and whether it is fixed (commit) or only logged.
Results and figures: `tmp/review/<dataset>/run2/`, table `tmp/review/run2_summary.tsv`, STATUS.md "Run 2".
Validations made before bad-channel interpolation became the default (validator 6dd0a82, run2-validation da2023e)
were not redone (user, 2026-11-28); `run2_summary.tsv` has an `interp_bads` column.

## Fixed in the framework
| issue | datasets | symptom | cause | fix |
|---|---|---|---|---|
| annotations past the end of the EEG | weissbart2019 (1/194 trials), etard2019 (49/672) | trials not written by the default sink | MNE keeps an annotation starting at sample n_times; pybv rejects it | sink clips annotations (dev 9e00558) |
| two trials, one file name | etard2019 (540/672 trials lost silently) | "already present" on a fresh directory | trial = BIDS run repeated across tasks | sink refuses clashes; etard2019 trial = 10 * task + run (dev 2979d40) |
| one channel set per subject | broderick2019_natural_openneuro (243/380 trials), geirnaert2025 (scalp + ear files), kulasingham2021 (48 trials) | validator "channels differ from this subject's earlier trials" | per-run bads; two montages per subject; KIT MEG bads without positions | bads interpolated by default (6dd0a82); non-interpolable bads fall back to the subject's merged bads, `--ns-type` / `--sessions` / `--conditions` selections, commit + interpolate_bads in the config (run2-validation 54ca238) |
| higher tiers below 500 Hz | zhang2023 (128 Hz "brainstem pass"), brodbeck2018, gao2024, harshaiyahav2025 (100 Hz), kulasingham2021 (200 Hz), calderondepalma2023 (64 Hz: every trial flagged "Wn[0] must be less than Wn[1]") | nominal mlr/brainstem passes or errors | 30-60 / 30-250 Hz bands at or above Nyquist | mlr/brainstem run only at >= 500 Hz (run2-validation 736ac63); run2_summary caps the tier of earlier runs |
| macOS archive metadata | brodbeck2018 (duplicate subject R2262), kulasingham2021 (two `stimuli/single_speaker_stimuli`) | standardisation failed | `__MACOSX/` folders extracted from the zips | not extracted; skipped by `sorted_glob` and simon_base `find_one` (dev b3e3de6); removed by hand in run 2 |
| OSF rate limit | diliberto2023 (10 of 638 files) | standardisation failed on a missing file | HTTP 429 without Retry-After, 5 quick retries; `download_dataset` returned success with failed files | 429 backs off 30 s doubling to 5 min, and `download_dataset` raises when files failed (dev b3e3de6) |

## Logged, not fixed
| issue | datasets | note |
|---|---|---|
| validator memory | gwilliams2023 (3 jobs OOM-killed; 2 worked), armeni2022 (sessions 1-3 only) | one subject's data are held in memory; use `--n-jobs` 2 or `--sessions` |
| one trial per subject | li2025 | the low tier needs >= 2 trials (cross-validation); first pass used segments; coherence (0.93 of subjects) confirms tracking |
| 0.5-8 Hz offsets unstable | most datasets | broad GFP curves: estimates move by tens of ms with the template and hit the ±100 ms edge (das2019, li2022, zhang2025); read the 30-250 Hz offset where the brainstem tier passes |
| artefact passes | jehn2025_ci | 30-250 Hz "brainstem" pass is the implant stimulus artefact (already in the notes) |
| listening hours in dataset.json / the sheet | harshaiyahav2025 (8.4 listed, 6.62 h of data; the notes say 6.62), nguyen2025 (11.3 listed per montage; scalp + ear files 24 h) | completeness check (`check_counts.py`) flags hours < 80 % of the listed value; record counts matched |
| archive with absolute macOS paths | kulasingham2020 | data extracted under `Volumes/JOSHUA/Drum/...`; the adaptor finds them (recursive glob) |
| raw pruning by rule | gao2024 | the generic subject rule in `tmp/review/scripts/run2/prune_run2.py` first picked `exp3_behave_result/` (tiny behavioural .mat files deleted; copies on woody); fixed in the script (largest subject folder wins) |
| woody ssh | Zenodo copies | "Connection refused" after many quick ssh calls; wait and retry, use one connection per fetch |
| run-script hygiene | (campaign scripts) | editing a running bash script, `ps | awk` kill patterns matching one's own shell, `Path.glob` returning dot-files: see LESSONS.md |
| sink-dependent earlier runs | all datasets standardised before dev 9e00558/2979d40 | other adaptors whose trials repeat a file name would have lost trials silently: run-2 standardisations of every dataset showed "0 already present" on fresh directories and matching record counts (`R/<d>/run2/counts.txt`), except etard2019 (redone) |
