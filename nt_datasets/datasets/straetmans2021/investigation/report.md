# straetmans2021: inter-subject alignment (2026-11-29)

Sign: an offset > 0 means the subject's EEG comes **later** than the group's on the same narrative.

## 1. Question
straetmans2021 ships EEG recorded on a smartphone over Bluetooth/LSL, with software markers (`start_sound<k>` =
the request time on the phone, not the sound onset). It ships no audio, so no stimulus-based check (TRF, decoder,
DNN) is possible and the grade is `none`. User question: are the EEG of different participants who heard the same
narrative precisely aligned with each other?

## 2. Data
- straetmans2021, standardised again with the unchanged adaptor (dev 9cf5c19): 20 subjects × 6 narratives
  (120 trials; sitting and walking blocks), 24 channels, 250 Hz. Raw download deleted after the count check.
- Calibration reference: etard2019 (stimtrack-verified onsets, grade good), run-2 copy `standardised_v2`,
  18 subjects × 12 shared parts (natural and competing), restricted to the same 24 channel names.

## 3. Method
- Per narrative, each subject's EEG is cross-correlated with the mean EEG of the other subjects (leave one out)
  after a correlated-component analysis (CorrCA) fitted without that subject. 1–8 Hz (also 1–15 Hz), average
  reference, 100 Hz, Fp1/Fp2 excluded, lags ±2 s. The peak lag is the subject's offset relative to the group; 95% CIs
  from a 20-s block bootstrap.
- Null: the same with mismatched narratives (p95 of peak r).
- Drift: offset of the second half minus the first half of each recording.
- Reproducibility: offsets from odd vs even narratives.
- Detectability: known delays (20/50/100 ms) injected into 25% of subjects.
- Scripts: `data_campaign/scripts/investigation/isc_cache.py` (cache of preprocessed trials),
  `isc_alignment.py` (analysis), `isc_figures.py` (figures). Commands, with `W` the working folder:
  ```
  python -I data_campaign/scripts/investigation/isc_cache.py <standardised> W/cache --key provenance:<field>
  python -I data_campaign/scripts/investigation/isc_alignment.py W/cache W/straet_1-8.json --exclude Fp1,Fp2 --curves W/straet_1-8_curves.npz
  python -I data_campaign/scripts/investigation/isc_alignment.py W/cache W/straet_1-15.json --exclude Fp1,Fp2 --band 1 15
  python -I data_campaign/scripts/investigation/isc_alignment.py W/cache W/straet_inj20.json --exclude Fp1,Fp2 --inject-ms 20 --nnull 10   # also 50, 100
  python -I data_campaign/scripts/investigation/isc_figures.py W figs --main straet --ref etard --halves odd even odd even
  ```

## 4. Results
| | straetmans2021 | etard2019 (calibration) |
|---|---|---|
| shared response: median peak r / null p95 | 0.059 / 0.020 | 0.078 / 0.016 |
| weakest subject (z vs null) | 7.6 | 17 |
| subject offsets: SD / MAD (ms) | 11.8 / 6.1 | 5.3 / 5.6 |
| range (ms) | −14 .. +36 | −9 .. +10 |
| median 95% CI width (ms) | 14 | 8.4 |
| single trials resolved (CI < 100 ms) | 44 / 120 | 93 / 215 |
| trial deviation from own offset: MAD; > 50 ms | 9.7 ms; none | 7.7 ms; none |
| drift (second − first half, median) | +1.6 ms (±50 ppm precision) | −0.8 ms |

- 1–15 Hz gives the same picture (SD 10.9 ms). Odd vs even narratives: r 0.59, SD of the difference 12 ms.
- **15 of 20 subjects are within the calibration range.** Outside it: sub-002 +36 ms (CI 20..57; noisy, rests mainly
  on one sitting trial at +61 ms), sub-003 +18 ms (11..25; reproduced in odd/even +20/+19 and sitting/walking
  +10/+14), sub-004 +17 ms (8..27), sub-001 −14 ms (−29..+1), sub-005 −14 ms (−28..−4).
- Walking trials alone are weak (peak r 0.032 vs null 0.023; 6 of 20 subjects unresolved); most information comes
  from the sitting blocks.
- Injected delays are recovered in both datasets and every shifted subject is flagged: 20 → 19 ± 1 ms
  (etard 17 ± 0.4), 50 → 50 ± 3 (46 ± 2), 100 → 94 ± 5 (92 ± 3).

Figures:
- `isc_curves.png`: cross-correlation with the group per subject (±2 s and ±0.3 s) and the null line; look for one
  sharp peak at 0.
- `isc_offsets.png`: per-subject offsets with 95% CIs, straetmans2021 (left) vs etard2019 (right, note the axis);
  the five outliers stand out on the left.
- `isc_trials.png`: single-trial offsets relative to each subject's own offset; resolved trials stay within ±50 ms.
- `isc_injection.png`: recovered vs injected delay; points on the diagonal mean a 20 ms shift is detectable.
- `isc_consistency.png`: odd vs even narrative offsets (reproducibility) and the half-to-half drift per subject.

## 5. Alternatives considered
- TRF, decoder or DNN alignment: impossible without audio.
- Onset ERP (explore phase, `notes.md`): inconclusive, no sharp onset response to time-lock.
- Keeping Fp1/Fp2: the first two CorrCA components were blink-dominated and the null rose to 0.048; excluding them
  lowered the null to 0.018 and left the offsets unchanged (SD 12.2 → 11.8 ms).
- Correcting the outlying subjects: not done. ±15–40 ms in one person can be an individual brain latency rather
  than a timing error, and the method cannot tell them apart.

## 6. Decision
No change: onsets stay the shipped software markers, no correction, grade `none` (no stimulus). Recommendation for
users: subjects are mutually aligned to about ±10–15 ms (15/20 within the hardware-timed spread); treat sub-002 (and
to a lesser degree sub-001/003/004/005) with care in analyses that need cross-subject timing.

## 7. Caveats
- Relative only: a latency or drift shared by all subjects (e.g. a constant Android output latency, the phone's audio
  clock against LSL) is invisible to this test.
- Drift precision is about ±50 ppm per subject, too coarse to see sub-001's +27 ppm LSL rate (4.5 ms between half
  centres).
- Only 44 of 120 single trials are resolved; misaligned single trials among the rest can be neither confirmed nor
  ruled out.
- The method is generic (`isc_alignment.run` on any list of trials sharing a stimulus) and is planned for lin2024.
