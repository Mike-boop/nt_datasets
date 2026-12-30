# das2019: investigation of the ~80 ms response delay (2026-11-28/29)

**Sign convention** (`docs/VALIDATION.md`, offset): d > 0 = the das2019 response comes d later than the reference's,
i.e. the shipped onset is earlier than the sound (or the response is slower). DNN offsets (`timing.md`,
`data_campaign/scripts/dnn_offsets.py`) have the opposite sign (negative = EEG late).

**Summary.** The das2019 EEG responds ~80 ms later than hardware-aligned datasets, constantly across subjects,
conditions and the session: 1-15 Hz TRF match +79.9 ms (95% CI 75-85) against the hardware template, +86 ms against
fuglsang2018 alone (+89 ms, CI 85-94, in the 2026-11-29 rerun, every split +86..+94 ms); DNN +81.5 ms. Read as an alignment offset in the release. Documented, opt-in
`onset="brain_trf"` (+78 ms); default unchanged (shipped); grade poor.

## 1. Question
The run-2 validator placed das2019's 0.5-8 Hz TRF +97 ms (CI 80-99) after the accou2023 template, at the edge of its
±100 ms search, and the earlier DNN scan (2026-11-22) found the response ~81 ms late in all 16 subjects. The release
(KU Leuven AAD data, the authors' preprocessed 128 Hz EEG) has no triggers or stimtrack, so the shipped onset (the
authors' cut) cannot be checked against hardware. Is there a constant offset, how large, and is it timing or
latency?

## 2. Data
- das2019 run-2 standardised copy (`tmp/review/das2019/run2/standardised`, adaptor default `onset="shipped"`,
  `run2-validation` worktree commit `3cf81a8`): 16 subjects × 20 trials (8 of ~6.5 min, 12 repetition trials of
  ~2 min), 64-channel BioSemi at 128 Hz, average reference; attended envelope.
- Reference: fuglsang2018 (two talkers, HRTF, hardware triggers verified against a stimtrack, grade good), 6 of 18
  subjects (2, 5, 8, 9, 13, 14) for the 1-15 Hz match; the validator's 0.5-8 Hz grand TRFs of accou2023 and
  fuglsang2018. The method study (`docs/investigations/offset_check/report.md`) used a hardware template built
  from accou2023 (20 subjects), fuglsang2018 (18) and etard2019 (20).

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (README there); outputs were in `tmp/review/das2019/investigation/`.
1. Caches: `python -I extract.py das2019 2` (64 Hz, 0.5-8 Hz) and
   `INV_FS=128 INV_BAND=1,15 INV_CACHE=cache128 python -I extract.py das2019 2` (1-15 Hz); the same for
   fuglsang2018 with `INV_SUBJECTS=2,5,8,9,13,14`.
2. 0.5-8 Hz battery, `python -I analyse.py das2019 --max-shift 1.0` and `python -I plot.py das2019 --dnn das2019`:
   wide TRF vs circular-shift null, cross-validated r of a causal 0-0.4 s model against a global stimulus shift,
   fixed reference-model scans per trial and per trial half, attended / unattended / mixture envelope, and a mapping
   test (each held-out trial scored against the subject's 8 stories).
3. 0.5-8 Hz multichannel match against the validation grand TRFs: `python -I trf_match.py das2019`.
4. **1-15 Hz multichannel TRF match** against fuglsang2018 (ridge alpha 1, lags -0.7..1.1 s, reference window
   -0.05..0.3 s, |d| ≤ 0.5 s, trial bootstrap 200): `python -I hf_trf.py das2019 fuglsang2018`.
5. Method study against the multi-dataset hardware template (leave-one-dataset-out template, subject bootstrap):
   `data_campaign/scripts/investigation/offset_check/extract_pw.py`, `compute_stats.py`, `analyse.py 1-15`, `plot.py`.
6. DNN (2026-11-22): `data_campaign/scripts/dnn_offsets.py` (accou2023 classifier `fs128_1020-64_broadband`, ±500 ms).
7. Consistency splits of the 1-15 Hz match (positions, conditions, halves): `trf_stats.py` + `trf_offset.py`,
   see 4.6.

## 4. Results
### 4.1 The 0.5-8 Hz estimates are cycle-ambiguous
- The 0.5-8 Hz TRF rings at ~5 Hz (period ~200 ms), so GFP and multichannel matches jump between cycles: per subject
  the fixed-model offsets scatter between -300 and +140 ms (accou2023 and fuglsang2018 models). The validator's
  +97 ms is its search edge, not a measurement.
- Cross-validated r cannot test the offset: the 0-0.4 s model absorbs it (r 0.0208 at d = 0 vs 0.0215 at +94 ms; the
  mean curve has a flat top from about -100 to +150 ms, peak +141 ms; figure `r_vs_shift.png` in the tmp folder).

![Per-subject offsets at 0.5-8 Hz](offsets_per_subject.png)
*Per-subject 0.5-8 Hz offset estimates (fixed accou2023 / fuglsang2018 models, CV r peak, GFP peak latency) with
the DNN offsets (crosses, sign flipped): look at the scatter of the TRF-based estimates (cycle jumps of ±200-300 ms)
against the DNN's tight +67..+103 ms.*

### 4.2 The 1-15 Hz TRF match: +86 ms against fuglsang2018
- Mean match curve peak **+86 ms**, median subject +86 ms (6-subject reference; its leave-one-subject-out
  calibration -8..+16 ms, median -4 ms).
- 13/16 subjects at +70..+109 ms; 9 with tight bootstrap CIs (e.g. sub-3 +86 [78, 94], sub-6 +86 [78, 94],
  sub-11 +78 [70, 86], sub-14 +70 [62, 78], sub-15 +94 [86, 102], sub-16 +109 [102, 117]); sub-2 (-258), sub-9 (-86)
  and sub-13 (-70) jump a cycle, with CIs spanning it.
- The match at d = 0 is negative (mean curve r ≈ -0.38): at the shipped timing the das2019 TRF is close to an
  inverted copy of the reference. Polarity was checked (blinks positive at Fp1/Fpz/Fp2 in all 16 subjects), so this
  is a delay, not a sign flip.
- Morphology: fronto-central N ~165 ms, P ~250 ms, nothing before ~110 ms. Shifted by -86 ms it lines up with
  fuglsang2018's P40 / N85 / P145 / N265 sequence.

![1-15 Hz TRF match](hf_trf.png)
*1-15 Hz fronto-central TRF and GFP of das2019 (blue, 16 subjects) and fuglsang2018 (orange, 6 subjects), and the
multichannel match per subject (thin) and mean (thick): look at the das2019 components ~85 ms after the
reference's and the match peak at +86 ms with a negative value at 0.*

![0.5-8 Hz waveforms](trf_waveforms.png)
*0.5-8 Hz TRFs at fronto-central, temporal and parieto-occipital channels, das2019 vs the accou2023 and fuglsang2018
validation grand TRFs: look at the das2019 N1-P2 ~100 ms later than the references at every site.*

### 4.3 Against the multi-dataset hardware template (method study)
- 1-15 Hz envelope, multichannel, template from accou2023 + fuglsang2018 + etard2019: **+79.9 ms** (subject
  bootstrap 95% CI 75.3-85.0), median subject +79.2 ms, **all 16 subjects between +64 and +97 ms** (no cycle jumps).
  Single templates: accou2023 +79, etard2019 +72, fuglsang2018 +89 ms (the references differ among themselves by
  ~10 ms; the hardware datasets' own leave-one-dataset-out offsets: accou2023 0, fuglsang2018 -6, etard2019 +7 ms).
- Phase-only (whitened) regressors: +80.8 ms (76-87); PSD-whitened +81.4 ms (77-87). The 0.5-8 Hz multichannel
  estimate sits at the search edge again.

![Method comparison](method_comparison.png)
*Offsets of das2019 (left) and li2022 (right) for each regressor (envelope, phase-only, PSD-whitened), band and
match type; subjects (dots) and subject mean with 95% CI (black): look at the 1-15 Hz multichannel rows, which agree
with the DNN line (+81.5 ms) with all subjects tight; the 0.5-8 Hz rows jump cycles.*

### 4.4 DNN (2026-11-22, independent method)
- +81.5 ms in this report's sign (DNN -81.5 ms, 95% CI -84.9..-78.3); every subject between +67 and +103 ms.
  Stimtrack-aligned clean-speech datasets (weissbart2019, fuglsang2018, broderick2019 natural) sit within ±5 ms of
  accou2023 on the same classifier.

### 4.5 Mapping and features are fine
- Attended > unattended in 15/16 subjects (CV r 0.022 vs 0.009, Wilcoxon p 0.0002); the mixture is as good as the
  attended envelope (0.021).
- Mapping test: the trial's own story ranks first among 8 in 52% of held-out trials (chance 12.5%).

![Mapping and features](mapping_features.png)
*Rank of each trial's own story among the subject's 8 stories (left) and CV r per envelope feature (right): look at
the 52% rank-1 rate and attended > unattended; the stimulus-trial mapping is right.*

### 4.6 Constant across conditions and the session
Rerun 2026-11-29 with the repository tools (all 16 subjects, 1-15 Hz, the same 6 fuglsang2018 reference subjects,
200 bootstraps):
```
python -I data_campaign/scripts/investigation/trf_stats.py <das2019 standardised> <stats> --halves
python -I data_campaign/scripts/investigation/trf_offset.py <stats> <fuglsang2018 stats> <out> --name das2019 \
    --ref-name fuglsang2018 --block 5 --condition-tokens dry,hrtf,_rep,fL,fR
```
- All: **+89.1 ms (95% CI 84.5-93.6)**, median subject +87.4 ms; 13/16 subjects at +72..+108 ms, sub-2 (-261), sub-9
  (-89), sub-13 (-69) on neighbouring cycles with wide CIs (as in 4.2).
- Trial positions 1-5 / 6-10 / 11-15 / 16-20: +86.3, +89.8, +92.7, +93.9 ms (CIs ±5-8 ms).
- Conditions: dry +88.2, HRTF +89.8, repetition trials +93.2, attended left +89.8, right +88.3 ms.
- Trial halves: +89.7 vs +88.6 ms; late minus early -1.0 ms (CI -3.4..+1.6), i.e. no drift.
- The 2026-11-28 tmp report gave the same picture with an ad-hoc split (dry +78, HRTF +82, repetition +86; left +86 /
  right +78; trials 1-10 / 11-20 +86 ms each); its script was not kept, the rerun above replaces it.

![Consistency of the 1-15 Hz match](trf_match_consistency.png)
*Multichannel match curves (left), per-subject offsets with trial-bootstrap CIs (middle; grey: fuglsang2018 LOSO
range) and pooled offsets per block of trial positions, condition and trial half (right): look at every split at
+86..+94 ms, far outside the reference's own calibration range.*

## 5. Alternatives considered
- **Real latency difference** (slower response): rejected as the main reading. The delay is the same in every
  subject (+64..+97 ms) and condition, das2019 is clean speech in quiet like the references, and the morphology is the
  reference's shifted, with nothing before ~110 ms. An effect of attention or of the two-talker HRTF design is
  ruled out by fuglsang2018 (the same design) sitting at -6 ms.
- **Polarity flip** (inverted TRF rather than a delay): rejected by the blink polarity (positive frontally in all 16).
- **Wrong stimulus-trial mapping**: rejected by the mapping test and attended > unattended.
- **0.5-8 Hz validator estimate (+97 ms)**: rejected as a measurement (search edge, cycle-ambiguous).
- Likely cause (unverified): the authors' preprocessing (causal filtering before downsampling to 128 Hz) or an onset
  convention in their cut.

## 6. Decision
- Default `onset="shipped"`: the EEG as released (no correction). Option `onset="brain_trf"` starts the EEG
  `BRAIN_OFFSET_S` = 0.080 s after its first sample (10 samples at 128 Hz = 78.1 ms) and writes a provenance sidecar
  (`alignment_method` brain_trf). Added 2026-11-29, off by default; whether to apply it by default is the user's
  decision (pending). The data pass the low tier without it.
- Grade **poor** (no triggers or stimtrack; the only timing evidence is brain-based and says the shipped onset is
  ~80 ms early); accepted by the user 2026-11-24, unchanged 2026-11-29.

## 7. Caveats
- Circular: every estimate comes from the das2019 EEG itself, relative to other datasets' responses. A true latency
  difference of tens of ms cannot be excluded; the hardware references disagree among themselves by ~10 ms.
- The 1-15 Hz match against fuglsang2018 uses 6 reference subjects; the method-study template uses 58 subjects of
  three datasets and gives a 6 ms smaller offset (+80 vs +86 ms).
- The opt-in correction rounds to whole 128 Hz samples (78.1 ms), within the CI.
- Default vs evidence: the evidence says the shipped onset is ~80 ms early in every subject, and the default leaves
  it. That is consistent with `docs/ALIGNMENT.md` (brain-based corrections are applied by default only when a dataset
  is unusable without them; das2019 passes the low tier), but users doing latency work need `onset="brain_trf"`.
