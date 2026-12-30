# lin2024: inter-subject alignment (2026-11-29)

Sign: an offset > 0 means the subject's EEG comes **later** than the group's on the same trial.

## 1. Question
lin2024 was dropped (2026-11-24) because the release ships no stimulus audio or envelopes. User question
(2026-11-29): can the subjects' EEG at least be aligned with each other? If so, the data are still useful for
stimulus-free analyses (inter-subject methods, self-supervised models).

## 2. Data
- Zenodo 11541114 (woody copy, md5-checked): 20 subjects × 20 trials (`S0NN/E1/S0NN_E1_Trial<k>_raw.fif`), 500 Hz,
  64 channels (63 scalp + ECG, dropped), 1 Hz high-passed by the authors and cut from the software markers
  `trail<k>S` to `trail<k>E`. Every subject heard trials 1–20 in the same order (paper Table 1), so trial k is one
  shared stimulus. 24.3 min per subject.
- Calibration: etard2019 (stimtrack-verified onsets), results of the straetmans2021 investigation (same pipeline).

## 3. Method
As in `straetmans2021/investigation/report.md`: per trial, each subject's EEG against the mean of the other subjects
after leave-one-out CorrCA (3 components), 1–8 Hz (also 1–15 Hz), average reference, 100 Hz, Fp1/Fp2 excluded,
lags ±2 s; 95% CIs by 20-s block bootstrap; mismatched-trial null; odd vs even trials; injected delays.
```
python -I data_campaign/scripts/investigation/lin2024_isc.py <fif root> W/cache
python -I data_campaign/scripts/investigation/isc_alignment.py W/cache W/lin_1-8.json --exclude Fp1,Fp2 --curves W/lin_1-8_curves.npz
python -I data_campaign/scripts/investigation/isc_alignment.py W/cache W/lin_1-15.json --exclude Fp1,Fp2 --band 1 15
python -I data_campaign/scripts/investigation/isc_alignment.py W/cache W/lin_odd.json --exclude Fp1,Fp2 --keys 'trial(01|03|05|07|09|11|13|15|17|19)'
python -I data_campaign/scripts/investigation/isc_alignment.py W/cache W/lin_even.json --exclude Fp1,Fp2 --keys 'trial(02|04|06|08|10|12|14|16|18|20)'
python -I data_campaign/scripts/investigation/isc_alignment.py W/cache W/lin_inj20.json --exclude Fp1,Fp2 --inject-ms 20 --nnull 10   # also 50, 100
python -I data_campaign/scripts/investigation/isc_figures.py W figs --main lin --ref etard --labels lin2024 etard2019 --halves odd even odd even
python -I data_campaign/scripts/investigation/lin2024_isc_plot.py W figs/isc_offsets_19.png
```

## 4. Results
| | lin2024 (19 subjects with a shared response) | etard2019 (calibration) |
|---|---|---|
| shared response: median peak r / null p95 | 0.065 / 0.021 | 0.078 / 0.016 |
| subject offsets: SD / MAD (ms) | 6.6 / 4.3 | 5.3 / 5.6 |
| range (ms) | −6.0 .. +19.9 | −9 .. +10 |
| median 95% CI width (ms) | 15 | 8.4 |
| 1–15 Hz SD (ms) | 6.5 | 5.2 |

- **19 of 20 subjects are aligned with each other as tightly as hardware-timed data**: their spread (SD 6.6 ms) is
  the spread that individual brain latencies alone give in etard2019. Only S014 (+19.9 ms, CI 8..31) sits outside
  the calibration range.
- **S002 shows no shared response** (z −1.0 against the mismatched-trial null; per-trial peaks at random lags from
  −1.5 to +2.1 s, none above the trial null except trial 6). Its trials do not follow the group, whether through
  noisy data, a different trial order or different stimuli; this test cannot say which. Exclude S002 from analyses
  that rely on shared timing.
- Odd vs even trials (18 subjects, without S002 and S017, whose odd-trial estimate failed): r 0.39, SD of the
  difference 8.3 ms. The subject offsets are small compared with the estimation noise, so a weak correlation is
  expected.
- Single trials: only 26 of 400 are resolved (CI < 100 ms; trials are ~73 s, shorter than in straetmans2021); their
  deviation from the subject offset has MAD 14.9 ms; one exceeds 50 ms (S012 trial 16, +1.5 s, a likely failed
  estimate rather than a 1.5-s error: S012's other trials agree).
- Drift: not measurable (half-to-half precision ~±260 ppm on 73-s trials).
- Injected delays into 5 subjects are recovered: 20 → 16 ± 1 ms, 50 → 46 ± 3 ms, 100 → 92 ± 2 ms (etard2019: 17, 46,
  92); all shifted subjects flagged except one at 100 ms.

Figures:
- `isc_offsets_19.png`: per-subject offsets with 95% CIs (S002 left out), lin2024 vs etard2019 on the same ±30 ms
  axis; the two spreads look alike, S014 is the one outlier.
- `isc_curves.png`: cross-correlation with the group per subject (±2 s and ±0.3 s) and the null line; one flat curve
  is S002.
- `isc_trials.png`: single-trial offsets relative to each subject's own offset (few trials are resolved).
- `isc_injection.png`: recovered vs injected delay, lin2024 and etard2019.
- `isc_consistency.png`: odd vs even trial offsets and half-to-half drift (S002/S017 dominate the axes there).

## 5. Alternatives considered
- Stimulus-based alignment (TRF, DNN): impossible without audio; li2022 (same lab, same marker scheme) has a
  +0.216 s playback latency, which would be shared by all subjects here and is invisible to this test.

## 6. Decision
The dataset stays not incorporated (no stimulus). Finding for the user: apart from S002, lin2024's trials are mutually
aligned to within the inter-individual latency spread, so the data are usable for stimulus-free cross-subject work.
Incorporating it as an EEG-only dataset (like straetmans2021) is the user's call.

## 7. Caveats
- Relative only: a latency common to all subjects (very likely, cf. li2022's +0.216 s with the same software) and any
  common drift are invisible.
- The trials are the authors' cuts (1 Hz high-pass, marker to marker); session E2 (trials 21–40) is not released.
- S002 is unexplained.
