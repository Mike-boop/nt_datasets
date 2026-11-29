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

`offset_check/` (report: `docs/investigations/offset_check/report.md`): the study behind the validator's EEG
`trf` offset. Method study (2026-11-28/29): envelope, phase-only and PSD-whitened regressors and the multichannel
vs GFP match, with hardware-aligned datasets (accou2023, fuglsang2018, etard2019) as templates and truth
(leave-one-subject-out and leave-one-dataset-out), das2019 and li2022 as test cases (`extract_pw.py` ->
`compute_stats.py` -> `analyse.py` -> `plot.py`; `phase_lib.py` shared). Utility study (2026-11-29): `--update-offset`
on copies of 15 run-2 validation.json files (`run_utility.sh` -> `utility_analyse.py`, `utility_waveforms.py`).
`val.py` / `mt.py` run the validator / `make_templates` with this repository's package. Outputs under
`paths.R / "phase_offsets"`.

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

## Scripts of the batch C reports (2026-11-29)
Moved from `tmp/review/scripts/` (and per-dataset scratch folders) with machine paths replaced by `paths.R` /
`paths.REPO` (downloads outside `R` as `paths.R.parents[1]/<d>/downloaded`); logic unchanged. `FlatSourceV1` became
`cnsp_datasets.reader.open_source`, or `legacy_flat.FlatSourceV1` where the scripts read pre-v2 copies. Most read
downloads or caches that are deleted; they document how the numbers in the reports were made. New plot scripts
(marked *new*) read only saved tables, logs or validation outputs.

| script | report | what |
|---|---|---|
| `armeni2022_audio_lag.py` | armeni2022 | UADC003 vs shipped `wav_onset` per part (envelope lag, 70-250 Hz Theil-Sen onset and drift; raw CTF) |
| `armeni2022_run3_check.py` (*new*) | armeni2022 | standardised copy: UADC003 vs wav per story trial of sub-003/sub-001 ses-008, run-3 cross-wav r, TextGrid word-envelope shift test; figure |
| `armeni2022_plots.py` (*new*) | armeni2022 | figures from `audio_lag.csv` and the run-2 `validation_trfs.npz` (30-60 / 30-250 Hz GFP, 0-ms artefact) |
| `rotaru2024_labels.py`, `rotaru2024_env_clusters.py`, `rotaru2024_names_by_cond.py` | rotaru2024 | `randomization` row order; clusters of the shipped envelopes; podcast name per cluster by `conditionID` |
| `rotaru2024_audio_env.py`, `rotaru2024_match_audio.py`, `rotaru2024_match_fig.py` | rotaru2024 | authors' envelope recipe on SparrKULee / rotaru2026 wavs; 10-s window match (offset, drift); figure |
| `rotaru2024_triggers.py`, `rotaru2024_grid.py`, `rotaru2024_stalls.py` | rotaru2024 | 1-s pulse train: events, grid drift/jitter, first-interval deviation |
| `rotaru2024_dec_cut.py`, `rotaru2024_dec_rec.py`, `rotaru2024_dec_whole.py`, `rotaru2024_dec_time.py`, `rotaru2024_dec_cut_groups.py`, `rotaru2024_dec_lag.py` | rotaru2024 | backward decoder (LOPO): reconstructions, whole-trial / 100-s window / grouped lags (source of `alignment/decoder_lags.csv`) |
| `rotaru2024_aad_backward.py`, `rotaru2024_attention.py` | rotaru2024 | attended vs ignored, backward and forward (label check) |
| `rotaru2026_survey.py`, `rotaru2026_interval_scan.py`, `rotaru2026_burst_jitter.py`, `rotaru2026_stalls.py` | rotaru2026 | sound-card bursts per BDF: counts and drift, intervals off 1 s, grid-fit residuals, stall jumps (`stalls` uses the pre-review `_runs`) |
| `rotaru2026_check_adaptor.py`, `rotaru2026_stimraw_env.py`, `rotaru2026_overlap_sparrkulee.py` | rotaru2026 | adaptor vs stored trial; `stim_raw` vs wav (feedback gain); SparrKULee overlap |
| `rotaru2026_dnn_wrap.py`, `rotaru2026_attention.py` | rotaru2026 | DNN offset on OL-CAL; attended vs ignored per cued span |
| `rotaru2026_bursts_plot.py` (*new*) | rotaru2026 | report figure from `survey.json` and the stall / interval / jitter logs |
| `fuglsang2020_bdf_check.py`, `fuglsang2020_timing_table.py`, `fuglsang2020_timing_plot.py` (*new*) | fuglsang2020 | Status vs events.tsv per BDF; trigger vs envelope lengths and masker `t[0]` per trial; figure |
| `fuglsang2020_canonical.py`, `fuglsang2020_masker_delay_fig.py` | fuglsang2020 | shared masker segments (`shared_segments.csv`); per-listener masker-delay figure |
| `fuglsang2020_validate_fug.py`, `fuglsang2020_summarise.py` | fuglsang2020 | validator per montage/condition/stream (incl. ignored-stream lag sweep); summary and figure |
| `fuglsang2020_match_audio.py`, `fuglsang2020_match_audio_lf.py`, `fuglsang2020_match_chunks.py` | fuglsang2020 | failed audio recovery from fuglsang2018 (window and pause-robust chunk matches) |
| `bentum2023_concat.py`, `bentum2023_triggers.py`, `bentum2023_join_delay.py` | bentum2023 | block construction from XML vs wavs; prepare->onset delay and end-marker residual; XML duration rounding vs extra time per join |
| `bentum2023_drift_sweep.py`, `bentum2023_validate.py` | bentum2023 | 30-60 / 30-250 Hz validation at marker drift + delta ppm (dialogues); validator per condition with and without drift correction |
| `bentum2023_grid_align.py`, `bentum2023_trf_compare.py` | bentum2023 | classifier onset x drift grid per block (GPU); forward TRFs marker vs grid drift vs grid drift + onset (both need the untracked `playground/`, env `CNSP_PLAYGROUND`) |
| `bentum2023_grid_plot.py` (*new*) | bentum2023 | report figure: marker drift, grid minus marker drift, grid onsets, DNN offsets per subject |
| `pkueeg2025_audio_info.py`, `pkueeg2025_markers.py`, `pkueeg2025_drift_fit.py` | pkueeg2025 | mp3 gapless / full-frame lengths; marker table; marker-interval drift fit per system |
| `pkueeg2025_session_xcorr.py`, `pkueeg2025_decoder_scan.py`, `pkueeg2025_session_quality.py`, `pkueeg2025_verify_backward.py` | pkueeg2025 | session offsets (envelope xcorr, subject-independent decoder +-60 s), sub-25 day 3 signal check, LOTO check after the correction |
| `pkueeg2025_session_offset_plot.py` (*new*) | pkueeg2025 | report figure: decoder r vs lag for sub-11, sub-01 and a control (day 3) |
| `pkueeg2025_validate.py`, `pkueeg2025_drift_{run,stimcache,estimate,analyse,validate_candidates,refcheck,refanalyse}.py` | pkueeg2025 | drift re-estimation: DNN (B) and decoder (C) lag vs time-in-story, pooled estimates, candidate validation, weissbart2019 bias check (driver `batch.sh` stays in `R/pkueeg2025/drift_reestimate/scripts/`) |
| `broderick2019_cocktail_ignored.py`, `broderick2019_cocktail_plot.py` | broderick2019_cocktail | validation on the ignored story; attended vs ignored TRF / encoding / coherence figure |
| `broderick2019_cocktail_latency.py` (*new*) | broderick2019_cocktail | TRF peak latency attended vs ignored vs natural from the saved validations; DNN offsets per subject; figure |
| `thornton2025_aad_check.py` | thornton2025 | backward decoders per participant: attended vs ignored r, 30-s accuracy, held-out stimulus lag sweep |
| `simon2024_filter_delay.py`, `simon2024_reproduce_processed.py`, `simon2024_verify_offset.py` | simon2024 | group delay of the authors' causal Butterworth; Processed EEG rebuilt from Preprocessed (time base); position of the Processed EEG in the trial |
| `simon2024_envelope_phase.py` (*new*) | simon2024 | envelope filter group delay / impulse response and run-2 TRF GFP, shipped vs zero-phase envelope; figure |
| `wang2025_onsets_recon.py` | wang2025 | rebuild `alignment/onsets.csv` from the `.vmrk` markers and the timeline rules |
| `wang2025_inv.py`, `wang2025_plot.py`, `wang2025_shift.py` | wang2025 | 1-15 Hz TRF match vs fuglsang2018 per position / section / 60-s segment; figures; low-tier r vs shift (`shift_feats`) |
| `wang2025_vs_dnn.py`, `wang2025_consistency.py`, `wang2025_apply_test.py` | wang2025 | per-section match vs DNN offsets; cross-position consistency; correction variants (constant, per position, per section) |
| `wang2025_pilot_check.py` | wang2025 | pilot with `onset="dnn"` vs the run-2 copy: applied shifts, grand TRF match, N1 / P2 |
| `wang2025_weak_sections.py` (*new*) | wang2025 | per-section DNN onset shifts by position and z, weak sections (z < 2) with the subject-median fallback values; figure |
