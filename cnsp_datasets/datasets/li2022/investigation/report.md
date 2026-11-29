# li2022: the 0.216 s DNN onset after the S marker (2026-11-24, TRF check 2026-11-29)

**Sign convention** (`docs/VALIDATION.md`, offset): d > 0 = the li2022 response comes d later than the reference's,
i.e. the onset used is earlier than the sound. The DNN offset is written as the delay of the sound after the S marker
(d_DNN > 0 = sound after S), so with the marker onset the TRF offset should equal d_DNN.

**Summary.** The S markers are software markers on 20 ms blocks and the sound starts ~0.22 s after them. The accou2023
DNN gives **0.216 s (95% CI 0.210-0.219)**, constant over subjects, 8-trial blocks and within trials; the adaptor
applies it by default (`onset="dnn"`, `onset="marker"` restores S). An independent 1-15 Hz TRF template match against
fuglsang2018 (17 subjects) confirms it: with the correction the response sits **-5.6 ms (CI -12.4..+0.1)** from the
hardware-aligned reference, without it **+210.5 ms (CI 205-217)**; the same in both subject groups, both attended
sides, all session blocks (within ±13 ms) and both trial halves. The TRF evidence points, if anything, to a sound
~5-13 ms earlier than 0.216 s (within the reference spread). Grade poor.

## 1. Question
The release has per-trial `trail<k>D/S/E` markers. Every marker position is 1 mod 20 (20 ms BrainVision blocks:
software markers sent to Recorder), (E - S) - wav duration is -20..+60 ms (mean +17, SD 19 ms, no slope with trial
length), and nothing documents the playback-to-marker latency; there is no audio channel. With the S marker as onset
the 0.5-8 Hz TRF peaks late (+0.30..0.37 s fronto-central positivity). Is the brain-based +0.216 s right, constant
across subjects and trials, and what does the TRF look like with and without it?

## 2. Data
- li2022 (ESAA), 17 subjects × 32 trials (544, 10.9 h), BrainAmp 64 ch at 1000 Hz, shipped average reference; clean
  attended talker (mono) as regressor; groups S1-S8 (trials in wav order) and S9-S17 (authors' shuffled order,
  attended talker flipped).
- DNN analyses (2026-11-24): raw download (now pruned to S1/S9/S13), 128 Hz cache (`alignment/prep.py`).
- TRF check (2026-11-29): run-2 standardised copy with the default onset (`tmp/review/li2022/run2/standardised`,
  `run2-validation` worktree commit `3cf81a8`); the marker onset is reconstructed from it by moving the stimulus
  0.216 s earlier (`trf_stats.py --onset-delta -0.216`).
- Reference: fuglsang2018 (two talkers, HRTF, hardware triggers verified against a stimtrack, grade good), subjects 2,
  5, 8, 9, 13, 14 (as in the other 2026-11 investigations), run-2 standardised copy.

## 3. Method
1. Markers: `python -I cnsp_datasets/datasets/li2022/alignment/markers.py <extracted> <out>`.
2. DNN match-mismatch scan (accou2023 `fs128_1020-64_broadband`, 5 s windows, 1 s hop, d = -2..+2 s; attended,
   ignored and two mismatched wavs as null): `alignment/prep.py`, `alignment/dnn_scan.py`, `alignment/dnn_analyse.py`
   (subjects, trials, drift), `alignment/dnn_blocks.py` (8-trial blocks, files → `alignment/dnn_offsets.csv`); with
   the as-played HRTF stimuli `alignment/dnn_scan_hrtf.py`, `dnn_hrtf_analyse.py` (13 subjects). Commands in
   `alignment/README.md`.
3. **1-15 Hz TRF template match** (new, 2026-11-29; `data_campaign/scripts/investigation/`):
   ```
   python -I trf_stats.py <fuglsang2018 standardised> <ref_stats> --subjects 2,5,8,9,13,14
   python -I trf_stats.py <li2022 standardised> <stats> --onset-delta -0.216 --halves
   python -I trf_offset.py <stats> <ref_stats> <out> --name li2022 --ref-name fuglsang2018 \
       --groups "A=1-8;B=9-17" --condition-tokens fL,fR --delta-label "marker onset (S)"
   ```
   EEG and attended envelope loaded as the validator does (average reference, 128 Hz, 1-15 Hz, z-scored), ridge TRF
   (alpha 1, lags -0.7..1.1 s), Pearson r between the fuglsang2018 grand TRF (lags -0.05..0.3 s, 64 common channels)
   and each subject's TRF shifted by d (|d| ≤ 0.5 s), parabolic peak; CIs by bootstrapping trials (per subject) or
   subjects (pooled), 200 resamples. Logs and outputs in `tmp/review/li2022/investigation/`.
4. Method study (`docs/investigations/offset_check/report.md`, 2026-11-28/29): the same match against a hardware
   template from accou2023, fuglsang2018 and etard2019 (58 subjects), envelope / phase-only / PSD-whitened
   regressors.
5. Validation: run 2 (low, mlr, brainstem tiers) on the default onset; pilot (6 subjects) with both onsets.

## 4. Results
### 4.1 DNN: one constant, 0.216 s
- Population (17 subjects, 544 trials): **d = +0.216 s (95% CI 0.210-0.219, subject bootstrap)**; subject median
  0.217 s. The ignored talker, an independent stimulus, gives +0.213 s. Nulls flat.
- Per subject: 15/17 at 0.186-0.231 s with tight CIs; S4 (0.43 s) and S6 (0.37 s) are the DNN's secondary lobe
  (~0.15 s after the main peak): their forward TRFs align with the reference within ±23 ms.
- Per 8-trial block: 0.17-0.24 s except S4 block 1, S6 blocks 1/3/4, S8 block 2 and S2 block 1 (~0.36-0.43 s, side
  lobes, CIs reaching ~0.21 s).
- Single trials: 78/544 significant (p < 0.01; null rate 1%), median 0.210 s, robust SD 27 ms (estimation noise
  included); per-trial onsets are not resolvable. Weak correlation with the marker duration error (r 0.15).
- Drift: early (< 20 s) vs late (40-75 s) windows 0.2176 vs 0.2150 s, -54 ppm (2.5 ms over 47 s, within noise).
- What was played (HRTF mix): d = 0.202 s [0.197, 0.207] (13 subjects; clean attended 0.214 s on the same subjects),
  HRTF minus clean -12 ms [-15, -8].
- On the same classifier fuglsang2018 gives -1.4 ms and weissbart2019 +3.4 ms: a two-talker HRTF design does not by
  itself shift d.

![DNN scan per subject](dnn_scan_per_subject.png)
*DNN match score against d (EEG matched to the sound d s after the S marker) per subject, for the attended and
ignored talkers and two mismatched wavs: look at the sharp peak at ~0.21 s in every subject (S4, S6 on the side
lobe), the ignored talker peaking at the same d, and flat nulls.*

![DNN offset per block](dnn_offset_per_block.png)
*DNN offset per subject and 8-trial block (95% CI by trial bootstrap; faded: z ≤ 4): look at the blocks clustering at
0.17-0.24 s across the session; the outliers have wide CIs and sit on the secondary lobe.*

![Clean vs HRTF stimuli](dnn_clean_vs_hrtf.png)
*DNN scan with the clean attended talker vs the as-played HRTF mix and attended-side ear (13 subjects; the title's
"17 subj" is wrong): look at the peaks at 0.202-0.214 s, 12 ms apart.*

### 4.2 TRF with and without the correction (1-15 Hz, 17 subjects)
- **With the 0.216 s onset (default)**: pooled match **-5.6 ms (95% CI -12.4..+0.1)**, median subject -10.0 ms;
  reference leave-one-subject-out calibration -9.9..+13.7 ms. Fronto-central N1 at ~80 ms and P2 at ~150 ms coincide
  with fuglsang2018's (85 / 145 ms); r at d = 0 is 0.54-0.61 in the strong subjects.
- **With the S marker (`onset="marker"`)**: pooled **+210.5 ms (CI 205.0-217.0)**, median subject +207.8 ms: the
  whole N1-P2 sequence sits ~0.21 s late (P2 at ~365 ms), and r at d = 0 drops to -0.19..+0.31.
- Per subject (default onset): 10 subjects within ±25 ms with tight CIs (S1 -5, S7 -8, S10 -25, S11 -23, S14 +3,
  S15 0, S17 +9 ms; S6 +1, S4 -2, S9 -10 with wider CIs); S3 -182, S13 -173, S2 -440, S12 -410, S5 -119, S8 -45,
  S16 +209 ms are cycle jumps of the ~6 Hz TRF ripple at low match r (0.27-0.42), with CIs spanning them.
- Consistency (pooled over subjects, CI over subjects): group A (S1-S8) -6.2 [-17.1, -1.7], group B (S9-S17) -5.0
  [-15.5, +4.6] ms; attended left (fL) -4.1 [-11.1, +1.4], right (fR) -7.0 [-14.5, -0.1] ms; trial positions 1-8
  -1.9, 9-16 +6.8, 17-24 -13.1, 25-32 -11.7 ms (CIs ±8-14 ms); first vs second half of trials -6.6 vs -4.4 ms,
  late minus early +2.2 ms (CI -3.0..+7.8; nominally +62 ppm over the ~35 s between half centres, not significant).
- Method study (multi-dataset hardware template, 17 subjects): **-12.7 ms (CI -18.6..-5.3)**, median subject
  -10.7 ms (phase-only -15.0, PSD-whitened -13.5 ms). The hardware datasets' own leave-one-dataset-out offsets span
  -6..+7 ms (fuglsang2018 -6.4, etard2019 +6.9).
- 6-subject pilot (2026-11-28, `hf_trf.py`): mean-curve peak 0 ms, median subject -27 ms; superseded by the
  17-subject run.

![TRF with and without the correction](trf_with_without.png)
*1-15 Hz fronto-central TRF (left) and GFP (middle) of li2022 with the default onset (blue) and the S marker (orange)
against fuglsang2018 (dashed), and per-subject TRFs (right): look at the N1-P2 aligned with the reference only with
the correction, and the whole sequence ~210 ms late with the marker.*

![TRF match offsets](trf_match_offsets.png)
*Multichannel match curves per subject and mean for both onsets (left), per-subject offsets with trial-bootstrap CIs
(middle; grey: reference LOSO range) and pooled offsets per group, block of trial positions, attended side and trial
half (right): look at the mean peaks at -6 / +211 ms and every pooled split within the reference's own calibration
range.*

### 4.3 Validation
- Run 2 (default onset): low tier pass (mean r 0.031, 15/17 subjects; TRF peak 172 ms), mlr and brainstem fail (no
  response expected with ~10-20 ms marker jitter and 1-2 h per subject); tier low. The validator's 0.5-8 Hz GFP
  offset against accou2023 (+71 ms median subject, pooled at the search edge) is cycle-ambiguous at 0.5-8 Hz (see the
  das2019 report) and is superseded by 4.2.
- Pilot (6 subjects): with the DNN onset mean r 0.0224, TRF peaks ~0.15 / ~0.27 s; with the marker 0.0205, TRF peaks
  ~0.2 / ~0.36 s (cut by the 0.5 s window).

![Method comparison](method_comparison.png)
*Offsets of das2019 (left) and li2022 (right; default onset, truth ≈ 0) for each regressor, band and match type
against the multi-dataset hardware template: look at li2022's 1-15 Hz multichannel rows at -10..-15 ms with tight
CIs, and the 0.5-8 Hz and GFP rows scattering by cycles.*

## 5. Alternatives considered
- **S marker as onset** (`onset="marker"`, kept as the option): the response then lies ~0.21 s late (4.2); TRF
  windows of standard analyses miss part of it.
- **Per-subject, per-block or per-trial onsets**: rejected; the DNN and the TRF give one constant (S4/S6 and the TRF
  cycle jumps are estimation artefacts), and single trials are not resolvable.
- **0.202 s from the as-played HRTF mix**: the 12 ms difference is within the stated uncertainty; the clean attended
  talker (all 17 subjects) was kept. The TRF check (-5.6 / -12.7 ms) leans the same way but stays within the
  references' own spread.
- **Drift correction**: none measurable (DNN -54 ppm, TRF halves +2 ms, marker durations without slope).

## 6. Decision
- Default `onset="dnn"`: onset = S marker + 0.216 s (`ONSET_CORRECTION_S` in `adaptor.py`; `alignment_method` dnn);
  `onset="marker"` = S. No drift correction. HRTF filter delay (~0.7-1.6 ms) not corrected. User decision
  2026-11-24 (rule in `docs/ALIGNMENT.md`: brain-based correction applied by default when the dataset is unusable
  without it).
- Grade **poor** (onset estimated from the EEG; software markers with ~13 ms jitter).

## 7. Caveats
- Circular: the 0.216 s and the TRF checks come from the same EEG. The TRF check is independent of the DNN (different
  model and reference) but not of the data.
- Absolute level: the TRF puts the response 5.6 ms (fuglsang2018) to 12.7 ms (three-dataset template) earlier than the
  references, and the as-played HRTF stimulus gives 0.202 s. So the sound may start ~5-15 ms before the applied onset.
  This is within the references' spread (±7 ms) and the marker jitter (~13 ms), and does not contradict the default,
  but the true value is more likely 0.20-0.21 s than above 0.216 s.
- Block 9-16 (+6.8 ms) and blocks 17-32 (-12..-13 ms) differ by ~20 ms with barely overlapping CIs; with 4 blocks and
  ~13 ms marker jitter this is not taken as a change of latency, but it is not resolved.
- The default-onset fronto-central TRF has a broad positivity from about -100 to +30 ms where fuglsang2018 has its P1
  at +40 ms (also seen as the "shoulder at -0.02..0 s" in validation); N1 and P2 align. Marker jitter smoothing,
  the two-talker scene or anticipation could produce it; unexplained.
- Reference: 6 of 18 fuglsang2018 subjects (as in the das2019/zhang2023/peng2026 checks); the method-study template
  uses 58 subjects.
- The marker-onset variant is reconstructed from the standardised copy by moving the stimulus (linear interpolation
  at 128 Hz), not by re-standardising; it loses the first 0.216 s of stimulus per trial.
