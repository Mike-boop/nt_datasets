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

Latency windows are parameters of the validation scripts, not hard-coded. TRFs are solved from circular
correlations, with held-out scores computed from the same statistics (no predictions); `--save-trfs` writes each
subject's TRFs (channels × lags) and coherency to `validation_trfs.npz` next to `validation.json`.

Per trial, the highest tier passed goes into `validation_tier`. The validator reports numbers, null
distributions and figures for the human; it does not decide alignment quality from TRF shapes.
