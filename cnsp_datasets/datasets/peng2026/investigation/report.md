# peng2026: onset reconstruction for sub-01..08 and the BAD-FIT check (2026-11-24, 2026-11-28/29)

**Sign convention** (`docs/VALIDATION.md`, offset): d > 0 = the peng2026 response comes d later than the reference's,
i.e. the onset is earlier than the sound (or the response is slower). DNN offsets (`dnn_offsets.py`,
`peng2026_dnn.py`) have the opposite sign (negative = EEG late).

**Summary.** For sub-01..08 the shipped onsets come from the authors' log fit and drift by ~+65 ppm within each
run (+20..+37 ms early on the first trial, 54-90 ms late on the last); the adaptor rebuilds them from the
acquisition logs (default `onset="corrected"`). Brain-based checks agree: DNN and 1-15 Hz TRF match put the
corrected sub-01..08 onsets with sub-09..30 (+23 ms against fuglsang2018, the expected latency of a mixture in
noise), while the shipped ones ramp. No brain-based correction is applied. Grade medium.

## 1. Question
1. E-Prime sent every trial-begin (TBEG) marker of sub-01..08 (and some of sub-09) with timestamp 0, so the release's
   onsets for these subjects are the authors' reconstruction from the Net Station log. Is it right?
2. Run-2 validation flagged peng2026 BAD-FIT (low r, "no P1/N1" in the 0.5-8 Hz TRF, per-subject offsets
   scattered). Is that a timing problem?

## 2. Data
- peng2026 run-2 standardised copy (`tmp/review/peng2026/run2/standardised`, default `onset="corrected"`,
  `run2-validation` worktree commit `3cf81a8`): 30 subjects × 25 trials × 126 s, EGI 128 channels at 250 Hz, average
  reference; regressor: the binaural mixture envelope (mean of the two ear channels; no per-talker streams shipped),
  plus the left, right, cued-ear and other-ear envelopes and the mixture with the authors' onsets.
- Raw logs (Net Station `log`, `epochs.xml`, E-Prime OnsetTime) for the clock analysis (2026-11-24).
- Reference: fuglsang2018 (hardware triggers, grade good), 6 subjects, 1-15 Hz at 128 Hz; EGI channels paired with
  the 10-20 positions by nearest neighbour (≤ 15°; 64 pairs, e.g. Fz-E5, Cz-VREF, Pz-E62, Oz-E75).

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (README there) and the adaptor's `onsets.py`.
1. Clocks (2026-11-24): `python -I peng2026_clocks.py <raw> clocks.csv`: per run, the Mac log span vs the sample count,
   and TBEG arrival vs ECI marker (sub-10..30).
2. Reconstruction: `python -I peng2026_recon.py <raw> <out>` and `python -m cnsp_datasets.datasets.peng2026.onsets <raw>`:
   onset = OnsetTime + c per run, c from valid markers (sub-09..30) or from the log arrivals with the per-run clock
   model calibrated on sub-10..30; leave-one-subject-out test on sub-10..30, ground truth from sub-09's valid markers.
3. DNN (2026-11-24): `python -I peng2026_dnn.py <standardised> <out>` and `peng2026_dnn_plot.py <out>` (accou2023
   classifier, mixture envelope, ±500 ms, 750 trials; shipped onsets evaluated by shifting each trial's curve).
4. Caches: `python -I extract_multi.py peng2026 2` (64 Hz 0.5-8 Hz and 128 Hz 1-15 Hz).
5. 1-15 Hz multichannel TRF match against fuglsang2018 per regressor, per subject, per group, per scene and per run
   position (trials 1-5 / 6-10), default and authors' onsets: `python -I peng2026_inv.py`; figures `peng2026_plot.py`,
   `peng2026_subj_trfs.py`.
6. 0.5-8 Hz regressor comparison (CV r vs shift, r at shift 0, wide GFP, mapping test among 25 scenes):
   `python -I peng2026_shift.py` (uses `shift_feats.py`).

## 4. Results
### 4.1 The shipped sub-01..08 onsets ramp within runs; the log reconstruction does not
- The Mac log clock runs +79 ppm (46-96 per run) against the amplifier samples and +65 ppm (runs 1-2; +32 run 3)
  against E-Prime; the authors' sub-01..09 onsets inherit it: shipped onset vs OnsetTime slope +78 ppm (SD 9) in all
  27 runs vs 0 ppm in sub-10..30.
- Ground truth (sub-09, valid markers): authors' onset - marker goes -8 → +76 ms over run-01, -48 → +24 ms over run-02;
  the reconstruction - marker is +11, -31, +1 ms per run, constant within a run (±2 ms).
- Leave-one-subject-out on sub-10..30: run-offset error mean -4.4 ms, SD 17.6 ms, max 87 ms (sub-24 run-03).
- Effect on sub-01..08: reconstructed - shipped = +20..+37 ms on the first trial of a run to -54..-90 ms on the last.

![Onset reconstruction](onset_reconstruction.png)
*Left: reconstructed minus shipped onset for sub-01..09 against trial time in the run (the ~65 ppm ramp); middle:
the same method tested leave-one-subject-out on sub-10..30 against their markers; right: sub-09 trials with valid
markers, authors' onsets (blue, ramping) vs reconstruction (orange, constant per run): look at the ramp that only
the shipped onsets have.*

### 4.2 DNN: the corrected sub-01..08 behave like the marker subjects
- All trials, corrected onsets: -26 ms in DNN sign (95% CI -33..-24), i.e. response +26 ms later than accou2023
  (expected for speech in noise plus perhaps ~10 ms audio output latency). Per scene: restaurant -38, TV -23,
  meeting -29 ms.
- sub-09..30 (markers): -25 ms (-28..-22); early trials of a run (onset < 500 s) -32, late (> 900 s) -23 ms.
- sub-01..08, corrected: -32 ms (-37..-29); early -42, late -31 ms (same pattern as the marker group).
- sub-01..08, **shipped**: early -60 ms, late **+24 ms**: an 84 ms ramp within the runs, as the clock analysis
  predicts.

![DNN offsets](dnn_offsets.png)
*DNN lag scans pooled per onset group (left), early vs late trials in a run per group and onset variant (middle),
and per scene (right): look at sub-01..08 with the authors' onsets (middle, second pair), the only group whose
offset changes between early and late trials.*

### 4.3 1-15 Hz TRF match: onsets right, +23 ms against fuglsang2018
- Grand TRF match **+23 ms** (r 0.58) for the mixture; +23..+31 ms for every regressor (left, right, cued, other ear;
  attended and mixture templates). Reference leave-one-subject-out calibration -8..+16 ms.
- Per group: sub-10..30 (markers) +23 ms [23, 31]; sub-09 +39 [23, 47]; sub-01..08 (default onsets) +23 ms.
- Run position, sub-01..08, trials 6-10 of a run: default +23 ms [16, 39] vs `onset="authors"` -23 ms [-31, -4]: the
  shipped onsets are ~46 ms late late in a run. Match r over all trials 0.47 (default) vs 0.39 (authors); low-tier r
  higher with the default in 7/8 subjects (0.0090 vs 0.0077).
- Morphology at 1-15 Hz: fronto-central P1 ~55 ms, N1 ~115, P2 ~180, N2 ~290 ms, fuglsang2018's sequence ~25 ms later.
  The validator's "no P1/N1" is the 0.5-8 Hz smoothing merging these components, with the late N2 dominating.
- Per subject the match is unreliable: strong subjects (match r ≥ 0.4: sub-05, 08, 09, 13, 16, 19, 21) sit at
  +8..+47 ms; "negative" ones (sub-01 -125, sub-26 -164 ms) look like the grand TRF and jump one ~125 ms cycle of the
  ~8 Hz P1-N1-P2 ripple.

![1-15 Hz TRFs and match](trf_waveforms.png)
*1-15 Hz fronto-central TRFs per regressor vs fuglsang2018 (left), GFP (middle), and per-subject match curves with
their mean (right): look at the P1-N1-P2 sequence ~25 ms after fuglsang2018's and the mean match peak at +23 ms.*

![Offsets per subject and group](offsets_per_subject.png)
*Per-subject 1-15 Hz match offsets (left; shaded: sub-01..09) and offsets pooled per group, scene and run position
(right): look at "trials 6-10 of run", where sub-01..08 with the authors' onsets (orange) leave the other groups.*

### 4.4 Regressor and mapping (0.5-8 Hz)
- CV r at shift 0 (lags -200..600 ms): mixture 0.0083, left 0.0081, right 0.0078, cued ear 0.0093, other ear 0.0083
  (cued > other, Wilcoxon p 0.035; cued vs mixture p 0.11). r-vs-shift peaks: mixture +43, cued +93, other ear +267 ms
  (the other ear carries the late component).
- Mapping: the trial's own scene ranks first among 25 in 9.1% of 750 trials (chance 4%); tracking is real but weak.
- Low r comes from the regressor (2-talker mixture + 15 dB background noise), EGI at 250 Hz and the design; the
  authors' own backward r_attend was ~0.026.

![Low-tier regressors](low_tier_features.png)
*0.5-8 Hz CV r vs global shift per regressor (left), r at shift 0 per subject (middle), and the mapping-test rank
histogram (right): look at the shallow peaks near 0 and the excess at rank 1; weak tracking, not misalignment.*

## 5. Alternatives considered
- **Keep the shipped onsets** (`onset="authors"`): rejected; they drift ~65 ppm within runs (clock analysis), sub-09's
  valid markers show the ramp, and both brain checks see it (DNN 84 ms ramp; TRF -23 vs +23 ms late in runs).
- **Brain-based per-subject or per-trial corrections**: rejected; per-subject matches are cycle-ambiguous, and the
  pooled offset (+23 ms) is the expected latency for speech in noise.
- **A different regressor as the default**: not possible without per-talker streams; the cued ear is a weak proxy.

## 6. Decision
- Default `onset="corrected"` (log/marker reconstruction, `onsets.py`; acquisition-log derived, not brain-based):
  identical to the shipped onsets for sub-10..30 (|d| ≤ 3 ms), rebuilt for sub-01..09. `onset="authors"` restores
  the shipped onsets. User decisions 2026-11-24 (keep on) and 2026-11-29 (closed: keep the default).
- Grade **medium** (software triggers: E-Prime's logged sound onset via ECI; sub-01..08 rebuilt from the Net Station
  log; validation consistent), user 2026-11-29.

## 7. Caveats
- The absolute audio output latency (E-Prime/Windows) is unknown; no stimtrack.
- sub-01..08 run offsets carry ~18 ms SD (max ~90 ms) reconstruction error (LOSO).
- The brain checks are circular in the sense that they compare the same EEG under two onset variants; they confirm
  the clock analysis but are not used to set onsets.
- The +23 ms TRF offset includes the latency of a mixture in noise; it cannot separate a small output latency.
- Users should do latency work at 1-15 Hz (or with the cued ear); the BAD-FIT verdict is not a timing problem.
