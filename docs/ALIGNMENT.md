# Alignment

- **Hardware-derived corrections are applied by default** (user): onsets and drift measured from an audio copy
  (stimtrack, aux), hardware triggers or other acquisition hardware are on by default unless validation casts doubt
  on them.
- **Brain-based corrections** (DNN, TRF, decoder offsets and drift) are documented in `notes.md`, not applied, with
  one exception (user, 2026-11-23): when a dataset is unusable without them (e.g. the shipped onset misses the sound
  by hundreds of ms), the brain-based alignment is applied by default, an adaptor option turns it off, and the
  dataset is graded `poor`. `alignment_method` is then `dnn` or `brain_trf`. Examples:
  - li2025: 0.80 s for sub-31..47 and 0.42 s for sub-48..60, from population TRFs; group B aligned to group A's
    TRF by multichannel template matching (`brain_trf`);
  - chen2026: per-chapter EEG latency;
  - chen2023: drift;
  - hassan2026: DNN onset.
- **Triggers:** use start/end triggers where available. Whether triggers are hardware or software is often
  undocumented; record what is known and how.
- **Drift vs jitter:** when several participants heard the same stimulus, compare trigger-derived durations with the
  stimulus duration across subjects and trials. Drift scales with trial length (ppm); jitter does not. Fit both
  (duration error = drift·length + noise) so drift is not counted as jitter. Software-trigger jitter limits
  high-frequency analyses, so the estimate goes in the provenance sidecar.
- **Stimtrack channels:** cross-correlate with the audio or the matching feature to get the onset, and use the
  start/end to check drift. Some stimtracks are not audio (brennan2018 looks like an envelope or half-wave-rectified
  audio); the explorer establishes what each one contains.
- **Per condition:** extract and align each condition separately (e.g. A, AV, tactile, mismatched, dialogue vs
  story), and report onset offsets, drift and the validation lag sweep per condition. Conditions can use different
  playback code, buffers or delays (guilleminot2021: tactile buffers shifted by the delay or rolled for mismatched
  trials), so a pooled estimate can hide a condition-specific error.
- Reuse `align/scan.py` (`lag_scores`, `joint_fit`, `pooled_drift`, `refine_onset`, `correct_drift`) where it fits.

## Alignment grades
Every dataset gets one grade, recorded in `data_campaign/STATUS.md` (`alignment` column), the spreadsheet
(`alignment_quality`) and the dataset's `notes.md`, with one line of evidence:
- `good`: onsets (and drift, if corrected) come from hardware and were verified, e.g. a stimtrack or audio copy, or
  hardware triggers checked against one;
- `medium`: the trigger source is unknown or software, the shipped timing is kept, and validation confirms it (at
  least the low tier, a plausible TRF latency, nothing at negative lags, no correction needed);
- `poor`: onsets or drift are estimated from the neural data (a brain-based correction, applied or only documented
  as an offset);
- `none`: not assessable (e.g. no stimulus).

The weakest part decides: hardware onsets with brain-based drift are `poor`.
