# chen2023: audio-MEG clock drift from the MEG, check of the 16 ms delay, clean wav for vocoded trials (2026-11-23, written up 2026-11-29)

**Sign convention.** Drift d (ppm) = MEG samples per audio sample - 1; d > 0: the sound slides later through the
trial in MEG time, so the adaptor stretches the crop (`crop_on_audio_clock`). Latency shift (`docs/VALIDATION.md`,
offset): > 0 = the chen2023 response comes later than the reference's, i.e. the onset is earlier than the sound.

**Summary.** chen2023 (TRIUX MEG, 24 subjects, 525 trials of 16-194 s) has STI101 triggers and the authors'
hardware-measured 16 ms trigger-to-sound delay, but no audio copy. Uncorrected, the 30-60 / 30-250 Hz responses are
absent and the 0.5-8 Hz r is 14% lower; the reason is an audio-MEG clock drift of about +500 ppm, estimated from the
MEG: fine scan of the 30-60 Hz TRF SNR, pooled peak **+510.5 ppm (95% CI 502-518)**, per subject 469-541 ppm, like the
audio-copy-measured +485 ppm of habersetzer2025 on another TRIUX. Applied by default (`drift_ppm=510`, user-approved
2026-11-23); 4 held-out subjects reach the brainstem tier with it (4/4 significant in every tier). With the drift
corrected, the 30-60 Hz TRF lags habersetzer2025 by +1 ms [0, 3], so the 16 ms delay is right. Vocoded trials carry
the clean source wav (the vocoded sounds are not shipped). Grade poor (brain-derived drift).

## 1. Question
1. The first pilot (no drift correction, 22 subjects) passed the low tier but showed no 30-60 or 30-250 Hz response
   at all, while habersetzer2025 (same MEG system, audio-copy onsets and drift) shows a clear one. There is no audio
   copy to measure the drift: is there one, how large, and can a single value be applied?
2. The onset is STI101 + 16 ms (the authors' Black Box Toolkit measurement, tubes included). Is it right?
3. The vocoded stimuli are not shipped and their noise cannot be reproduced: which regressor for vocoded trials?

## 2. Data
- First pilot standardisation (adaptor of 2026-11-23, `cnsp_datasets_dev`, pre-v2 flat format; defaults then: clean
  stimuli, 16 ms, no drift): 498 trials of 22 subjects, deleted 2026-11-23 with the user's approval after the scans.
- Drift scans: the 12 complete subjects (24 trials each) of that copy, magnetometers (102), no re-referencing (SSS
  applied by the authors).
- Held-out check: 4 complete subjects not in the scans (11, 19, 20, 21; 96 trials), standardised with
  `drift_ppm=510` (`tmp/review/chen2023/standardised_drift/`, since deleted).
- Reference: habersetzer2025 (TRIUX, German audiobook, onsets and drift from an audio copy, tSSS; 24 subjects;
  grade good), its validator cache.
- Run-2 copy with the current defaults (525 trials, 19.4 h, standardised 2026-11-29):
  `tmp/review/chen2023/run2/standardised`; its validation is queued and is not part of this report.

## 3. Method
Scripts moved from `tmp/review/scripts/` to `data_campaign/scripts/investigation/chen2023_*.py` (machine paths
replaced by `paths.R`, the old flat reader `FlatSourceV1` by `cnsp_datasets.reader.open_source`; logic unchanged).
They wrote to `tmp/review/chen2023/`; run them with `python -I data_campaign/scripts/investigation/<script>`.
1. Trial mapping and events: `chen2023_events.py` (STI101 per run), `chen2023_mapping.py` (response after the
   mapped wav's end, no wav heard twice, events.tsv completeness).
2. Validation per condition, clean vs rebuilt-vocoded stimuli: `chen2023_validate.py <standardised> <download>
   <R>/chen2023/validation_cond`, then `chen2023_summary.py` (tables, figures, latency without drift).
3. Coarse drift scan: each trial resampled for an assumed drift (-500, 0, 250, 485, 750, 1000 ppm) with
   `crop_on_audio_clock`, then the repository validator (`checks.validate_subject`; all tiers at 0 and 485 ppm):
   `chen2023_drift_scan.py <standardised> <R>/chen2023/drift_scan`, then `chen2023_drift_summary.py`.
4. Fine drift scan: 350-650 ppm in 25 ppm steps, drift applied to the stimulus (feature stretched by 1 + d; to first
   order the adaptor's MEG resampling, checked on S001: SNR 1.17 / 1.25 at 475 / 500 ppm vs 1.22 at 485 ppm from MEG
   resampling); scores: the validator's 30-60 Hz TRF SNR and low-tier r; pooled peak = parabola through the maximum
   of the subject-mean curve, bootstrap over subjects (2000): `chen2023_drift_fine.py <standardised>
   <R>/chen2023/drift_fine`, then `chen2023_drift_fine_summary.py`.
5. Onset check: 30-60 and 30-250 Hz TRF GFP (relative to the null median) at +485 ppm against habersetzer2025, shift
   maximising the cross-product over 0-75 ms, per subject and pooled (bootstrap 500): `chen2023_latency.py`.
6. Held-out check: the 4 subjects standardised with `drift_ppm=510`, the repository validator on magnetometers
   (`tmp/review/chen2023/validation_drift.json`).

## 4. Results
### 4.1 Drift: about +500 ppm, in every subject
- Coarse scan, low-tier r relative to 0 ppm (12 subjects): -500 ppm 0.84, +250 1.10, **+485 1.14**, +750 1.12,
  +1000 1.05; the curve peaks at a positive drift in every subject (352-631 ppm, median 525).
- High tiers, 0 vs +485 ppm: 30-60 Hz SNR 1.02 (p 0.07, 0/12 subjects) vs **1.61 (p 0.01, 10/12)**; 30-250 Hz
  1.02 (p 0.16, 2/12) vs **1.39 (p 0.01, 9/12)**.
- Fine scan, 30-60 Hz SNR: pooled peak **510.5 ppm, 95% CI 502.1-518.2**, per subject 469-541 ppm (median 507);
  mean SNR 0.99 at 350, 1.67 at 500, 1.07 at 650 ppm; 11/12 subjects significant at the grid maximum. The low-tier r
  is flat over this range (peak 535 ppm, CI 486-571, change < 1%).
- Other TRIUX setups measured with an audio copy: habersetzer2025 +485 ppm, yang2026 +538 ppm.

![Coarse drift scan, low tier](drift_scan_r.png)
*Low-tier r relative to no correction against the assumed drift, 12 subjects (grey) and mean (blue): look at every
subject peaking between ~250 and ~750 ppm, none at 0 or below.*

![Coarse drift scan, high tiers](drift_scan_hf.png)
*30-60 Hz and 30-250 Hz TRF GFP relative to the null median, mean of 12 subjects, at 0 and +485 ppm: look at the flat
curves without correction and the clear 20-50 ms response with it.*

![Fine drift scan](drift_scan_fine.png)
*Fine scan, 30-60 Hz TRF SNR (left) and low-tier r (right) per subject and mean, with the pooled peak and its
bootstrap CI: look at the SNR peak at ~510 ppm (CI 502-518), near the habersetzer2025 value, while the low-tier r
cannot tell drifts in this range apart.*

### 4.2 Held-out subjects with the default 510 ppm
| subjects | low r | 30-60 Hz SNR (p) | 30-250 Hz SNR (p) | tier |
|---|---|---|---|---|
| 19-21, no drift correction | 0.035 (3/3 sig.) | 0.92 (0.60; 0/3) | 0.96 (0.77; 0/3) | low |
| 11, 19-21, +510 ppm | 0.042 (4/4) | **1.87 (0.01; 4/4)** | **1.64 (0.01; 4/4)** | brainstem |

Per subject (+510 ppm): 30-60 Hz SNR 1.95 / 1.34 / 2.08 / 2.10, 30-250 Hz 1.34 / 1.21 / 1.62 / 2.38 (subjects 11,
19, 20, 21); TRF peaks at 20-50 ms, nothing at negative lags.

### 4.3 The 16 ms delay is right
- At +485 ppm, 30-60 Hz TRF shift against habersetzer2025: **+1 ms [0, 3]** (group, bootstrap 95% CI), per subject
  -9..+11 ms; GFP peaks 40 vs 38 ms.
- 30-250 Hz: +13 ms [10, 14], but the curves differ in shape (chen2023 peak 39 ms, habersetzer2025 20 ms, i.e. no
  early brainstem peak in chen2023), so this is not read as an onset error.
- Without the drift correction the TRFs are flat and the shift is uninformative (`latency_per_subject.png` in tmp).

![Onset check](latency_per_subject_drift485.png)
*Per-subject shift of the drift-corrected (+485 ppm) 30-60 Hz (left) and 30-250 Hz (right) TRF against the
habersetzer2025 mean: look at the 30-60 Hz shifts scattered around 0 (group +1 ms); the 30-250 Hz offset reflects a
different waveform shape.*

![No high-frequency response without drift correction](hf_trf_vs_habersetzer.png)
*30-60 and 30-250 Hz TRF GFP of the uncorrected first pilot (22 subjects) against habersetzer2025 (24): look at the
absent chen2023 response, the observation that started the drift scan.*

### 4.4 Vocoded trials: the clean wav is the better regressor
- Rebuilt vocoded envelopes (`vocoder.py`, Gaudrain toolbox port, fixed seeds) correlate 0.97-0.99 with the clean
  ones at 0.5-8 Hz.
- Low-tier r per level, clean / rebuilt: 7-ch 0.0390 / 0.0369, 5-ch 0.0319 / 0.0316, 3-ch 0.0310 / 0.0299, 2-ch
  0.0295 / 0.0281, 1-ch 0.0239 / 0.0218; all vocoded trials 0.0352 / 0.0337 (21/22 subjects significant either way).
- Mapping (STI101 code = condition base + wav number): the response always follows the mapped wav's end (minimum
  0.9 s, median 3.1 s, 411 trials; a random mapping would put 25% before it); no subject hears a wav twice.

![Encoding accuracy per condition](r_by_condition.png)
*Held-out 0.5-8 Hz r per subject and condition, clean source wav (blue) vs rebuilt vocoded sound (orange): look at the
clean wav never being worse on average than the rebuild, and tracking falling with fewer bands.*

## 5. Alternatives considered
- **No drift correction** (shipped clock): rejected; the dataset loses all high-frequency responses and 14% of the
  low-tier r.
- **Per-subject drift**: rejected; per-subject peaks (469-541 ppm) lie within the scan's noise and one sound card
  and amplifier were used throughout, so one dataset value is applied.
- **habersetzer2025's audio-copy value (+485 ppm)**: a different TRIUX installation; chen2023's own estimate
  (510.5, CI 502-518) narrowly excludes it, so the data value is used.
- **Low-tier r as the drift criterion**: too flat (CI 486-571); the 30-60 Hz SNR is sharper because a 40 ms response
  loses coherence after a few ms of slip.
- **`sound_delay_ms=0`**: rejected by the +1 ms match with the delay in place.
- **Rebuilt vocoded stimuli as the default**: rejected; the noise carrier cannot be reproduced and the rebuild is
  never better on average than the clean wav (option `vocoded="rebuild"`).

## 6. Decision
- Default `Chen2023Adaptor(vocoded="clean", sound_delay_ms=16.0, drift_ppm=510.0)`: onset = STI101 + 16 ms, drift
  +510 ppm folded into the crop (`crop_on_audio_clock`, one interpolation), provenance `drift_source`
  "data-derived ... approved by the user 2026-11-23". `drift_ppm=0` undoes the drift correction, `sound_delay_ms=0`
  the delay, `vocoded="rebuild"` / `None` change the vocoded trials.
- Drift approved by the user 2026-11-23; the 16 ms and the clean-wav default were recommended in `notes.md` §9.
- Grade **poor** (drift brain-derived), accepted by the user 2026-11-24. Validation tier brainstem with the drift
  (held-out pilot), low without.

## 7. Caveats
- Circular: the drift is estimated from the chen2023 MEG with the same 30-60 Hz SNR the validator scores. The 4
  held-out subjects reaching the brainstem tier show that the value generalises, not that it is independent.
- The onset check was made at +485 ppm (coarse grid), not at the adopted 510 ppm; at a 90 s mid-trial point the
  difference is ~2 ms. The 30-250 Hz shapes differ, so the onset is checked to a few ms at 30-60 Hz only.
- The drift is assumed constant across subjects and sessions; it is not verifiable without an audio copy.
- All numbers come from the 2026-11-23 pilots (pre-v2 format, since deleted). The run-2 copy with the current
  defaults (`tmp/review/chen2023/run2/standardised`) awaits its validation in the queue; nothing here was rerun on it.
- The validator's half-to-half drift (+508 ± 729 ppm SE) and jitter (MAD 28 ms) are uninformative with these short
  trials; they are consistent with, not evidence for, the 510 ppm.
- Vocoded trials: the clean wav approximates what was heard (envelope r 0.97-0.99); the high-frequency feature of a
  vocoded trial is unknown either way.
