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

7. **Offset relative to a reference dataset (summary `offset`; `validate/offset.py`).** Each subject's TRF is
   collapsed over channels into a curve of lag, relative to that subject's median null:
   - `low`: the 0.5–8 Hz envelope TRF's GFP;
   - `brainstem`: the 30–250 Hz TRF's Hilbert-envelope GFP (RMS over channels of the analytic-signal magnitude,
     stored per subject as `env` / `null_env_50`), smooth enough for sub-ms precision; estimated only for
     subjects whose high-frequency rate is ≥ 500 Hz.

   The offset is the lag d maximising the Pearson correlation between a template curve (over its window) and the
   dataset's curve read at template lag + d (cubic spline; parabolic peak refinement; NaN at the search edge):
   `low` window −40..250 ms, |d| ≤ 100 ms, 1 ms grid; `brainstem` window −5..45 ms, |d| ≤ 20 ms, 0.1 ms grid
   (`OFFSET`). d > 0: the dataset's response comes d later than the reference's (the stimulus onset is early, or
   the response is slower). Reported per subject (`subjects_ms`, `subjects_r`), on the subject-mean curve
   (`pooled_ms`) with a 95 % bootstrap CI over subjects (1000 resamples, `ci95_ms`), and as the median of the
   subject lags, separately per modality and per template.

   Templates (`validate/templates.json`, built by `python -m cnsp_datasets.validate.make_templates
   name=validation.json ...` from run-2 validations): **accou2023** (EEG, average reference; onsets and drift from
   hardware, grade `good`; the user's alignment reference) and **schueller2024** (MEG magnetometers;
   hardware-verified onsets including the stated 6 ms tube delay). Every dataset is compared with both; a template
   of the other modality is marked `indicative` (MEG and EEG see different generators with different latencies,
   so the curve shapes differ). The offset measures response latency against the reference, not only timing
   error: speech in noise, children, music, attention and different stimulus features shift it too, and the
   0.5–8 Hz estimate is coarse (broad GFP curves; tens of ms). Use the 30–250 Hz estimate for timing where it
   exists, and compare within a modality. `python -m cnsp_datasets.validate.offset validation.json [--write]
   [--fig-dir DIR]` recomputes it (and the drift) for an existing result.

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
`summary.low.grand_trf`, `summary.offset`, `summary.drift` and `config.COH_HF` / `config.OFFSET`.

Per trial, the highest tier passed goes into `validation_tier`. The validator reports numbers, null
distributions and figures for the human; it does not decide alignment quality from TRF shapes.
