# Validation (objective)

Run on a pilot of ~20 subjects (or all subjects, if fewer) before committing to the full job.

**Bad channels are interpolated** before referencing (default since 2026-11-28, user: `validate/load.py`
`INTERPOLATE_BADS`; spherical splines for EEG, field mapping for MEG), so every trial of a subject keeps the same
channel set even when its bads differ (per-run bads, sessions with extra unstable sensors). Bads without sensor
positions (e.g. ear-EEG) or of other types stay left out, as before. The standardised data are not changed: bads
stay marked there.

1. **Sanity:** neural trial duration ≈ stimulus duration (after drift correction) for every trial; per-modality
   amplitude in a plausible range after a high-pass (catches unit/scaling errors); no all-flat or all-NaN channels.
2. **Low-frequency tier (`low`): forward model, 0.5–8 Hz** (envelope → every channel). Cross-validated
   (leave-one-trial-out within subject), reporting the per-channel correlation between prediction and recording,
   per subject and as a population distribution. Backward models (envelope reconstruction) are an optional extra,
   e.g. for attention contrasts. Objective pass criteria:
   - above a null distribution built from mismatched stimuli (other trials' envelopes) and circular shifts, per
     subject and at population level;
   - **lag sweep:** prediction score as a function of a global stimulus shift (e.g. ±1 s): the peak must sit
     at 0 lag within tolerance. A non-zero peak measures a constant offset error directly.
   - comparable with hand-aligned reference datasets (`data_campaign/PLAN.md`, "Order of work").
   - all of the above reported per condition as well as pooled (see `ALIGNMENT.md`, "Per condition").
3. **Middle-latency tier (`mlr`): forward TRF, 30–60 Hz, window 18–45 ms** (TODO: confirm window).
   The `mlr` and `brainstem` tiers run only on data at ≥ 500 Hz (`HF['min_fs']`, 2026-11-28); below it they are
   not run and the tier ladder stops at `low` (lower rates gave nominal passes, e.g. zhang2023 at 128 Hz).
   Rather than judging the shape by eye: SNR of the TRF in the latency window against the RMS at negative lags
   (noise floor), with a bootstrap or permutation test across subjects. Pass = significant.
4. **Brainstem tier (`brainstem`): forward TRF, 30–250 Hz** (half-wave-rectified feature, sufficient sample rate).
   Same SNR test, with a modality-specific window:
   - EEG: 4–9 ms (ABR wave V region).
   - MEG: no ABR expected; test the 30–250 Hz response at 28–45 ms instead. For MEG, this tier therefore shows
     high-frequency cortical alignment, not brainstem alignment.

5. **Coherence (`coherence`, alongside the tiers, not part of the ladder):** Welch complex coherency between the
   stimulus envelope and every channel at 128 Hz (5 s Hann windows, 80 % overlap), averaged over each subject's
   trials weighted by duration; null: 100 global circular shifts of the neural windows (at least 30 s, or a
   quarter of a short trial). Reported per subject (channel-mean |coherency| and its 0.5–8 Hz band mean against
   the null) and over subjects (mean of the per-subject spectra, and the complex mean on common channels), with
   per-frequency p-values. Coherence is insensitive to a constant delay, so it confirms tracking, not onsets.
   Outlier windows are rejected first (2026-11-27, user-approved): per trial, windows whose channel-mean neural
   power (0.5 Hz to Nyquist) exceeds 5× the median window, or whose stimulus power exceeds 20× the median, are left
   out of the true and the null coherency alike (a null pairs two windows only if both are kept, with auto-spectra
   over the same pairs, so no shift brings a rejected window back). Reason: on accou2023 a handful of windows with
   loud non-speech (music jingles, 3–5× the speech RMS) and large EEG transients dominated whole-run coherence with
   the rectified audio, far above the frame-shift null in a narrow band (150–250 Hz); rejecting them removed the
   artefact and kept the genuine responses (`tmp/review/accou2023/anm/hf_edge_check`). The rejected fractions are
   reported per subject (`frac_rejected`, `_neural`, `_stim`) and in the summary; `--coh-reject-neural 0` /
   `--coh-reject-stim 0` switch the criteria off.

6. **High-frequency coherence (`coherence_hf`, alongside the tiers; data at ≥ 500 Hz):** as item 5, with the
   half-wave-rectified waveform (or a shipped envelope at ≥ 500 Hz) at 500 Hz, 1 s Hann windows, 50 % overlap,
   100 global-shift nulls, summarised over 30–200 Hz (`COH_HF` in `validate/coherence.py`). Outlier windows are
   rejected as in item 5, with the neural power measured from 30 Hz (slow drifts would otherwise decide it);
   `--coh-reject-*` set both checks. Added 2026-11-28 (run 2).

7. **Offset relative to a reference dataset (summary `offset`; `validate/offset.py`).**
   - **`trf` (EEG; replaces the 0.5-8 Hz GFP offset, 2026-11-29).** Check `offset` (on by default): per subject, a
     1-15 Hz forward TRF of the envelope at 128 Hz (zero-phase Butterworth on EEG and envelope, z-scored, ridge
     alpha 1 relative, lags -0.5..0.9 s fitted, -0.4..0.75 s stored), its channels mapped onto the 64 BioSemi 10-20
     names (by name, else the nearest electrode within 15 deg after a sphere fit; >= 8 channels needed), stored per
     subject as `offset_trf` in validation.json. The offset is the shift d maximising the Pearson correlation between
     the multichannel template (channels x lags, -50..350 ms) and the subject's TRF at lags + d, over the channels
     both have (cubic spline onto a 2 ms grid, |d| <= 300 ms, parabolic peak; NaN at the search edge). Reported per
     subject (`subjects_ms`, `subjects_r`, `subjects_secondary` = height of the next match peak >= 60 ms away
     relative to the main one), on the subject-mean TRF (`pooled_ms`) with a 95 % bootstrap CI over subjects
     (`ci95_ms`) and the fraction of resamples > 50 ms from the pooled value (`frac_boot_jump`: cycle jumps), and as
     the median of the subject lags. d > 0: the response comes d later than the reference's (the stated onset is
     early: the sound starts later). Template **`eeg_hw`**: the unit-RMS subject-mean TRFs of three hardware-aligned
     datasets, averaged: accou2023 (20-subject pilot, Flemish stories), fuglsang2018 (18, Danish, two talkers,
     attended) and etard2019 (20, English/Dutch, noise levels) (`make_templates --trf eeg_hw`; sources and commits
     in templates.json).
     **Trust label** (`offset.TRUST`, `offset.trust`; rule from the utility study on 15 EEG datasets, where every
     estimate passing it was within 15 ms of its truth and none of 8 hardware-aligned controls was flagged):
     `label` = `trusted` if `pooled_r` >= 0.6, the 95 % CI is <= 30 ms wide and `frac_boot_jump` <= 0.05, else
     `inconclusive` (failed criteria in `label_reasons`; report, do not act on it alone); `flag_offset` = trusted and
     |`pooled_ms`| > 20 ms (resolution about +-15 ms: a trusted |offset| <= 20 ms means no evidence of an offset, not
     0); `warnings`: secondary/main match peak ratio (`secondary_ratio`) > 0.65 = cycle ambiguity;
     `subjects_untrusted`: subjects with match r < 0.5 (with r >= 0.5, 0 of 105 control/das2019 subjects were > 50
     ms off; below, 21-56 %). The figure title and the run summary (`offset_eeg_hw_trf_ms`) show value, CI and label.
     **Montage pre-check:** before any data are read, the channels that `--picks` selects are taken from the
     standardised dataset's sidecars (channels.tsv, electrodes.tsv; `load.sidecar_montage`) and mapped as above; with
     fewer than 8 mapped channels (around-ear / cEEGrid montages, e.g. zhang2025) the subject's `offset_trf` is
     `{"error": "not estimable: montage (...)"}` and the summary `trf` has `label: "not estimable"`; an offset-only
     run (`--update-offset`) then reads nothing. Sources without sidecars (adaptors) decide on the first trial.
     Why (study: [`docs/investigations/offset_check/report.md`](investigations/offset_check/report.md)): the 0.5-8
     Hz TRF rings at ~5 Hz, so a GFP-curve match is
     cycle-ambiguous (das2019: +97 ms at the old search edge). On the hardware-aligned datasets (truth 0), the
     multichannel 1-15 Hz match had a median |error| of 7.5 ms within a dataset (leave one subject out; 5 % of
     subjects > 50 ms off) and 10 ms across datasets (template from the other datasets; 12 %), per-subject bootstrap
     CIs of 14 ms and pooled dataset offsets within 7 ms; the 0.5-8 Hz GFP match had 30-52 ms, 40-52 % and ~200 ms.
     Phase-only (spectrally whitened) regressors were not more reliable (the template generalised worse to
     etard2019), so the envelope is kept (`offset.TRF['regressor']`; 'phase' / 'psd' implemented for comparison).
     Hardware-aligned datasets still differ by ~10 ms in latency (template pairs: 2-12 ms), the resolution of an
     absolute offset; real latency differences (noise, children, attention, other stimuli) shift it too.
     An existing result gets the `trf` offset without re-validation from the data: `python -m cnsp_datasets.validate
     <dataset> --standardised-dir DIR --picks eeg --reference average --json <validation.json> --update-offset`
     (computes only the offset TRFs of the result's subjects, merges them, recomputes `summary.offset`; the previous
     offsets stay under `summary.pre_offset_update`).
   - `low` (**MEG only**): the 0.5-8 Hz envelope TRF's GFP relative to the subject's median null GFP, matched
     against the schueller2024 MEG template (MEG magnetometers; hardware-verified onsets including the stated 6 ms
     tube delay), window -40..250 ms, |d| <= 100 ms, 1 ms grid. Coarse and cycle-ambiguous (tens of ms); kept until
     a MEG `trf` template exists (`offset.LOW_GFP_MODALITIES`).
   - `brainstem`: the 30-250 Hz TRF's Hilbert-envelope GFP (RMS over channels of the analytic-signal magnitude,
     stored per subject as `env` / `null_env_50`), smooth enough for sub-ms precision; estimated only for subjects
     whose high-frequency rate is >= 500 Hz; window -5..45 ms, |d| <= 20 ms, 0.1 ms grid (`OFFSET`), templates
     accou2023 (EEG, average reference; onsets and drift from hardware, grade `good`) and schueller2024 (MEG). A
     template of the other modality is marked `indicative` (MEG and EEG see different generators). Use the 30-250
     Hz estimate for timing where it exists, and compare within a modality.

   Curve offsets (`low`, `brainstem`): the lag d maximising the Pearson correlation between the template curve and
   the dataset's curve read at template lag + d (cubic spline; parabolic peak refinement; NaN at the search edge),
   per subject (`subjects_ms`, `subjects_r`), on the subject-mean curve (`pooled_ms`) with a 95 % bootstrap CI over
   subjects (1000 resamples, `ci95_ms`), and as the median of the subject lags, per modality and template. Templates
   are in `validate/templates.json` (`python -m cnsp_datasets.validate.make_templates name=validation.json ...`).
   `python -m cnsp_datasets.validate.offset validation.json [--write] [--fig-dir DIR]` recomputes all offsets (and
   the drift) from a result's stored per-subject statistics; results without `offset_trf` get a note to run
   `--update-offset`.

8. **Drift (summary `drift`).** Per subject, from the low tier's per-trial offsets:
   - `within`: the median over trials of the per-trial drift (second-half minus first-half offset over half the
     trial; `drift_ppm`), SE 1.2533·SD/√n; estimable with ≥ 3 finite values;
   - `trend`: the slope of the per-trial offsets over elapsed time within each session (session-demeaned least
     squares) with its SE; elapsed time is the cumulative trial duration in (session, trial) order, so gaps
     between trials are ignored and the trial order must be the presentation order. Estimable with ≥ 4 offsets
     spanning ≥ 300 s. A trend shows drift only where onsets are not re-synchronised every trial; with per-trial
     hardware onsets, `within` is the drift and a trend shows latency changes.

   Pooled: the median over estimable subjects with a bootstrap CI; "not estimable" otherwise. Per-trial offsets
   at 64 Hz are coarse, so the within-trial estimate is noisy (tens of ppm per trial) and only large drifts
   (≳ 50 ppm) stand out.

**Figure** (`validation.png`, four panels, user's layout 2026-11-28): top left, 0.5–8 Hz forward-model prediction
scores per subject against circular-shift nulls; top right, the grand-average 0.5–8 Hz TRF as a butterfly plot
(channels every subject has) with its GFP on the same axes; bottom left, the 30–60 Hz and 30–250 Hz TRF GFPs
(each relative to the median null GFP, with the null 50–95 % band and the latency window) on the same axes;
bottom right, two stacked panels with a shared log frequency axis: the 128 Hz envelope coherence and, where the
data rate allows, the 500 Hz high-frequency coherence, each with its null band. The title gives the tier, the
offsets (pooled, 95 % CI; `*` = other-modality template) and the drift.

**Tier rules (2026-11-28, after a review of the run-2 figures).** A NaN statistic never passes (p = 1). The
mlr/brainstem summaries leave out subjects below 500 Hz. The brainstem tier is flagged `artefact` (and does not count
in the ladder) when the subject-mean 30-250 Hz GFP (relative to its null median) peaks higher within ±2 ms of 0 than in
the latency window with a peak ≥ 2, or already reaches 2 before the stimulus (−10..−2 ms): stimulus pickup (armeni2022,
gwilliams2023 MEG) and the cochlear-implant artefact (jehn2025_ci). The mlr tier is not checked this way (the
zero-phase 30-60 Hz filter smears a strong early response to 0 ms). `summary.<tier>` reports `zero_ms_ratio`,
`zero_ms_peak`, `pre_stimulus_peak` and `artefact`. `python -m cnsp_datasets.validate.offset validation.json --retier
--write` applies these rules to an existing result from its per-subject statistics (the earlier labels are kept under
`summary.pre_retier`, the rules under `summary.retiered`).

**Single long trials.** A subject with one trial (li2025: one ~25 min recording) is cut into up to 5 contiguous
segments of ≥ 60 s for the low tier's cross-validation (`LOW['min_segment']`; `low.n_segments` in the result).

**Selections and bad channels (CLI, 2026-11-28).** `--ns-type` validates one neural-signal type (two montages of a
subject in separate files, e.g. geirnaert2025 / nguyen2025 / fuglsang2020 scalp `eeg` vs `ear-eeg`), `--sessions` and
`--conditions` restrict the trials (e.g. armeni2022 `--sessions 1,2,3 --conditions story`, memory-bound). Bad channels
are interpolated (`validate/load.py` `INTERPOLATE_BADS`); bads that cannot be interpolated (no positions, e.g. KIT MEG
shipped without geometry) are left out together with the subject's other bads (union over its trials), so every
trial of a subject keeps one channel set. `validation.json` records `config.commit`, `config.interpolate_bads` and the
selection.

Latency windows are parameters of the validation scripts, not hard-coded. TRFs are solved from circular
correlations, with held-out scores computed from the same statistics (no predictions); `--save-trfs` writes each
subject's TRFs (channels × lags) and coherency (both bands) to `validation_trfs.npz` next to `validation.json`.
`validation.json` keeps its earlier keys; run 2 adds `coherence_hf`, per-tier `env` / `null_env_50`,
`summary.low.grand_trf`, `summary.offset`, `summary.drift` and `config.COH_HF` / `config.OFFSET`; 2026-11-29
adds per-subject `offset_trf`, `summary.offset.<modality>.eeg_hw.trf` and `config.OFFSET_TRF`.

Per trial, the highest tier passed goes into `validation_tier`. The validator reports numbers, null
distributions and figures for the human; it does not decide alignment quality from TRF shapes.
