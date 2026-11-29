# Investigation scripts

Analyses behind the investigation reports (`cnsp_datasets/datasets/<d>/investigation/report.md`, WORKFLOW step 6b).
Run from the repository root with `python -I` and `PYTHONPATH` set to the checkout. `paths.py` puts the repository on
`sys.path` and sets the scratch root `R` (env `CNSP_REVIEW`, default `/data_storage/gu08wuvu/datasets/tmp/review`);
caches and outputs go to `R/<dataset>/investigation/`.
Sign convention throughout: **d > 0 = the dataset's response comes later than the reference's**, i.e. the stated
onset is earlier than the sound (`docs/VALIDATION.md`, offset). DNN offsets (`../dnn_offsets.py`) have the opposite
sign.

## Current tools (2026-11-29)
| script | what |
|---|---|
| `trf_stats.py <standardised> <out>` | per-trial TRF statistics (autocorrelation, cross-correlation; no EEG copy) at 128 Hz, 1-15 Hz, from a standardised copy, loaded as the validator does; variants: shipped, onset moved (`--onset-delta`), trial halves (`--halves`) |
| `trf_offset.py <stats> <ref_stats> <out>` | multichannel TRF template match against a reference's grand TRF (channel names matched case-insensitively, 2026-11-29): per subject (trial bootstrap), pooled (subject bootstrap), per group, block of trial positions, condition token and trial half; reference leave-one-subject-out calibration; two figures |

## Scripts of the 2026-11-28/29 investigations
Moved from `tmp/review/scripts/investigation/` with machine paths removed; logic unchanged. They ran against the
`run2-validation` worktree (commit `3cf81a8`), whose `cnsp_datasets.validate` loading matches the run-2
validations; they work on pickled caches in `R/<d>/investigation/cache*/` (the EEG itself, 64 or 128 Hz).

| script | used for | what |
|---|---|---|
| `extract.py` | das2019, zhang2023, zhang2025, li2022, fuglsang2018 | per-subject cache of the low-tier arrays (64 Hz, 0.5-8 Hz); `INV_FS=128 INV_BAND=1,15 INV_CACHE=cache128` for the 1-15 Hz cache |
| `extract_multi.py` | peng2026, diliberto2023 | both caches in one pass, plus provenance and per-channel envelopes |
| `analyse.py`, `plot.py` | das2019, zhang2023, zhang2025 | 0.5-8 Hz wide TRF vs null, CV r vs global shift, fixed reference-model scans per trial, feature comparison, mapping test; figures |
| `hf_trf.py` | das2019, zhang2023, li2022 | 1-15 Hz multichannel TRF match against fuglsang2018 (6 subjects) |
| `trf_match.py` | das2019 | 0.5-8 Hz multichannel match against the validation grand TRFs (cycle-ambiguous) |
| `zhang2023_pairs.py` | zhang2023 | fixed-model per-trial offsets vs the DNN pair offsets |
| `inv_lib.py`, `shift_feats.py` | peng2026, diliberto2023 | shared helpers (position-based channel pairing for EGI) and per-feature shift / GFP / mapping checks |
| `peng2026_*.py` | peng2026 | per-group matches, regressor comparison, figures |
| `diliberto2023_inv.py`, `diliberto2023_plot.py` | diliberto2023 | per-age analysis (`stim`, `match`, `shift`) and figures |

`phase_offsets/`: the method study (2026-11-28/29) comparing envelope, phase-only and PSD-whitened regressors and
the multichannel vs GFP match for offset estimation, with hardware-aligned datasets (accou2023, fuglsang2018,
etard2019) as templates and truth (leave-one-subject-out and leave-one-dataset-out); das2019 and li2022 were the test
cases with known offsets. It ran on branch `phase-offsets` (`extract_pw.py` -> `compute_stats.py` -> `analyse.py`
-> `plot.py`; `val.py`, `mt.py` run the validator / `make_templates` from that checkout). Result: 1-15 Hz envelope
multichannel match is the most reliable (LOSO median |error| 7.5 ms, 5% cycle jumps).

## Scripts of the batch B reports (2026-11-29)
Moved from `tmp/review/scripts/` with machine paths replaced by `paths.R`; logic unchanged. Scripts written for the
pre-v2 flat format had `FlatSourceV1(std)` replaced by `cnsp_datasets.reader.open_source(std)` (same `iter_trials`).
Several read caches or downloads that are deleted; they document how the numbers in the reports were made.

| script | report | what |
|---|---|---|
| `chen2023_events.py`, `chen2023_mapping.py` | chen2023 | STI101 per run; code -> wav mapping evidence, events.tsv gaps |
| `chen2023_validate.py`, `chen2023_summary.py` | chen2023 | validator per condition, clean vs rebuilt vocoded stimuli; tables, figures |
| `chen2023_drift_scan.py`, `chen2023_drift_summary.py` | chen2023 | coarse drift scan (MEG resampled, all tiers at 0 / 485 ppm) |
| `chen2023_drift_fine.py`, `chen2023_drift_fine_summary.py` | chen2023 | fine drift scan (30-60 Hz TRF SNR, 350-650 ppm), pooled peak + bootstrap CI |
| `chen2023_latency.py` | chen2023 | 30-60 / 30-250 Hz TRF shift against habersetzer2025 at +485 ppm |
| `holtze2021_ceegrid_raw_check.py`, `holtze2021_ceegrid_raw_summary.py` | holtze2021 | cEEGrid at the shipped markers: beep ERP, decoder lag sweep, Jaeger story matrix (raw ds004015) |
| `holtze2021_ceegrid_validate.py`, `holtze2021_ceegrid_backward.py`, `holtze2021_ceegrid_validation_summary.py` | holtze2021 | validator, backward decoder / AAD and figures per montage (the scalp-vs-cEEGrid lags themselves: `holtze2021/alignment/`) |
| `piazza2025_survey.py`, `piazza2025_mapping.py` | piazza2025 | trial lengths and stim-file labels; mapping of each EEG trial by its length |
| `piazza2025_checks.py`, `piazza2025_wide.py`, `piazza2025_interp.py` | piazza2025 | LOO forward-model mapping test, envelope identity, wide-lag TRFs, interpolated channels |
| `piazza2025_l2l_order.py`, `piazza2025_l2l_qap.py`, `piazza2025_l2l_sorted.py` | piazza2025 | L2L channel-order neighbour test, QAP to L2L 1-5, explicit sorted orders |
| `piazza2025_plot.py` | piazza2025 | report figure from the saved check tables |
| `wang2022_events_table.py`, `wang2022_cache_runs.py` | wang2022 | Beg/End trigger table per run; MEG 1-20 Hz / 100 Hz cache per run |
| `wang2022_drift_scan.py`, `wang2022_scan_summary.py`, `wang2022_drift_fine.py` | wang2022 | envelope-MEG score vs assumed drift (and other stories: mapping), per-subject and pooled peaks |
| `wang2022_lag_by_time.py`, `wang2022_latency_check.py`, `wang2022_story_lag.py`, `wang2022_story_lag_summary.py` | wang2022 | latency vs story time with/without drift; per-story lag vs trigger residual |
| `wang2022_validate.py`, `wang2022_summary.py`, `wang2022_figures.py` | wang2022 | validator + backward model on magnetometers, summary, figures |
| `wang2022_plot.py` | wang2022 | report figure (drift scan, trigger fit) from the saved tables |
| `kulasingham2021_survey.py`, `kulasingham2021_buttons_vs_deviants.py` | kulasingham2021 | epochs, end pulses, buttons; button presses vs deviant trials per block order (R2522) |
| `kulasingham2021_decode_map.py`, `kulasingham2021_decode_figures.py`, `kulasingham2021_edges.py` | kulasingham2021 | backward decoder per block order (`SWAP=1` control), lag sweep, wav ranking; evoked onset/offset GFP |
| `rogachev2024_explore.py`, `rogachev2024_check_env.py`, `rogachev2024_check_chans.py` | rogachev2024 | trial/feature lengths and story mapping, shipped envelope vs wav lag, channel order |
| `rogachev2024_offsets.py` | rogachev2024 | per-trial lag-sweep offsets per story and child, figure |
| `libribrain100_annot_trf.py` | libribrain100 | annotation TRF test (onset impulses -> rebuilt envelope, 120 s windows) |
| `libribrain100_word_erf.py`, `libribrain100_moth_match.py` | libribrain100 | word-onset evoked field (sub-0); TheMoth word onsets vs ds003020 TextGrids |
| `libribrain100_validate_subset.py`, `libribrain100_validate_sss.py` | libribrain100 | validator on a subset of adaptor trials (with tSSS in the validation only) |
| `libribrain100_segmap_plot.py` | libribrain100 | per-segment lags from `alignment/segmap.csv` (the maps themselves: `libribrain100/alignment/`) |
| `momenian2024_match.py`, `momenian2024_gaps.py`, `momenian2024_steps_plot.py` | momenian2024 | sentence-trigger matching, inter-sentence gaps, per-subject trigger timelines |
| `momenian2024_warpcheck.py`, `momenian2024_warpcheck_plot.py`, `momenian2024_lagcheck.py`, `momenian2024_lagsummary.py` | momenian2024 | EEG check of the alignment models; adaptor stimulus vs concatenated wavs |
| `momenian2024_summary.py` | momenian2024 | validation summary, P1/N1 latencies vs herrmann2025 / weissbart2019 |
