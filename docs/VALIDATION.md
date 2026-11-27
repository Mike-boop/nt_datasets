# Validation (objective)

Run on a pilot of ~20 subjects (or all subjects, if fewer) before committing to the full job.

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

Latency windows are parameters of the validation scripts, not hard-coded.

Per trial, the highest tier passed goes into `validation_tier`. The validator reports numbers, null
distributions and figures for the human; it does not decide alignment quality from TRF shapes.
