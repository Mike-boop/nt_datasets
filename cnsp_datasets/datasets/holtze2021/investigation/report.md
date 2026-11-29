# holtze2021: cEEGrid onsets from the concurrent scalp recording (2026-11-24, written up 2026-11-29)

**Sign convention.** Lag L = where the scalp sample at its StartTrigger appears in the cEEGrid file, relative to the
ds004015 StartTrigger: L < 0 = the cEEGrid content comes earlier than the shipped cEEGrid marker says, so the
corrected cEEGrid onset is StartTrigger + L. Drift > 0 = the cEEGrid clock runs fast against the scalp. Lag sweeps:
+ = stimulus delayed (`docs/VALIDATION.md`).

**Summary.** The cEEGrid (around-ear) recordings of ds004015 were made concurrently with the ds003516 scalp EEG (Holtze
half, 21 sessions) or alone (Jaeger half, 15 sessions). Their shipped markers carry an N1-matched shift (70 / 54 ms)
that does not put them on the scalp's validated timeline. Cross-correlating shared artefacts between the two
concurrent files gives the cEEGrid lag directly: **-37.0 ms** (median of 105 blocks, IQR -39.0..-34.9, between-subject
SD 5.5 ms, per-block precision ~0.8 ms), drift +4 ppm (not corrected). Default (user-approved 2026-11-24): Holtze
cEEGrid onset = StartTrigger + the block's own lag (`alignment/ceegrid_onsets.csv`); Jaeger = StartTrigger -35.0 ms
(median Holtze lag + the papers' constants). `ceegrid_onset="shipped"` undoes it. Low tier in both halves; the
validation cannot check the absolute cEEGrid onset (decoders absorb it). Grade medium (scalp: software LSL markers,
validated; cEEGrid: carried over from the scalp by a recording-to-recording measurement, not a brain response).

## 1. Question
ds004015's cEEGrid (SMARTING amplifier, Bluetooth) and ds003516's scalp cap (BrainAmp) were recorded into one XDF file
for the Holtze participants. The 2022 paper aligned the cEEGrid by shifting it until its beep N1 matched the cap's
(70 ms Holtze, 54 ms Jaeger), and that shift is in the shipped events. An around-ear N1 need not peak when a scalp N1
does, so is the shipped cEEGrid timing on the scalp's stimulus timeline, and if not, by how much is it off? The
Jaeger sessions have no scalp file: how should they be aligned?

## 2. Data
- ds003516 v1.1.1 (scalp, 25 subjects, 125 blocks of 600-623 s; software LSL `StartTrigger`, authors' 102 ms marker
  delay already applied; validated low tier, DNN offset vs accou2023 -7.9 ms) and ds004015 v1.0.2 (cEEGrid, 36
  sessions: 21 Holtze = ds003516 subjects, 15 Jaeger et al. 2020). Downloads deleted; the run-2 re-download is queued.
- Evidence from `tmp/review/holtze2021_v2/` (`scalp_vs_ceegrid/`, `ceegrid_raw/`, `validation/`, `figures/`,
  `agent_log.md`) and the v1 results in `tmp/review/holtze2021/`. Nothing was regenerated for this report.
- Standardised v2 copy (2026-11-24, deleted with the raw data): 125 scalp + 175 cEEGrid files.

## 3. Method
1. Scalp vs cEEGrid (hardware-style, no brain model): per block, the scalp block is cross-correlated with the
   cEEGrid at the predicted position (sum over all 49 x 18 channel pairs of the squared normalised cross-correlation,
   1-40 Hz, +-3 s), then in 60-s windows within +-60 ms of the block peak; block lag = median window lag; drift =
   Theil-Sen of the window lags and, independently, the 50 Hz line-noise phase difference:
   `python -m cnsp_datasets.datasets.holtze2021.alignment.scalp_vs_ceegrid <ds003516> <ds004015> <work> <bjh> ...`,
   then `python -m cnsp_datasets.datasets.holtze2021.alignment.scalp_vs_ceegrid_summary` (writes
   `alignment/ceegrid_onsets.csv`, figures).
2. cEEGrid-only checks at the shipped markers (beep ERP GFP; leave-one-block-out backward decoder lag sweep; story
   identity matrix for the Jaeger block mapping): `python -I
   data_campaign/scripts/investigation/holtze2021_ceegrid_raw_check.py <ds004015 sub> ...`, then
   `holtze2021_ceegrid_raw_summary.py`.
3. Validation of the default cEEGrid onsets: repository validator per stream and condition
   (`holtze2021_ceegrid_validate.py <standardised> <out> around-ear-eeg att_all,ign_all,att_omni,att_beam,att_freefield`),
   backward decoder and AAD (`holtze2021_ceegrid_backward.py <standardised> <out> around-ear-eeg`), summary and
   figures (`holtze2021_ceegrid_validation_summary.py <validation dir> <json>`).
4. Jaeger half: no scalp file; onset derived from the Holtze lag and the papers' stated constants (section 4.3).

## 4. Results
### 4.1 The cEEGrid is 37 ms early relative to the scalp
- Peaks are sharp (shared blinks, muscle, movement): peak z 5-880, median ~150.
- Lag over 105 Holtze blocks: median **-37.0 ms**, IQR -39.0..-34.9, range -29.7..-69.5; between subjects SD
  5.5 ms, within subject between blocks SD 2.5 ms; per-block precision ~0.8 ms (SD of the 60-s window lags).
- bjh_s06: -39 ms in block 1, then -58.5, -62.4, -66.1, -69.5 ms (a step at the XDF merge between blocks 1 and 2,
  then ~3.5 ms per block): per-block onsets follow it. bjh_s08 block 4: the whole-block peak failed (-1799 ms, z 5.5,
  artefact-dominated) but every 60-s window gives -36..-40 ms (z 34-203); the window median (-37.7 ms) is used.
- Drift cEEGrid vs scalp: **+4.0 ppm** (window lags, IQR 2.9-4.8) and **+3.8 ppm** (50 Hz phase, IQR 3.4-4.1); LSL
  effective rates 500.0093 vs 500.0067 Hz (+5.3 ppm, bjh_s01). ~2.5 ms over a block; with the onset at the block's
  median lag the error is <= 1.3 ms at the block edges.
- Reading: cap delay 102 ms and the authors' 70 ms in the markers imply the SMARTING stamps the same instant ~69 ms
  earlier than the BrainAmp (70 - 37 - 102), and the around-ear N1 (reference R04b) peaks ~37 ms later than the cap
  N1, so matching N1 peaks misaligned the montages.

![Scalp vs cEEGrid lags](scalp_vs_ceegrid_summary.png)
*Per-block cEEGrid-vs-scalp lag for each Holtze session (left), the two independent drift estimates per block
(middle) and the cross-correlation peak strength (right): look at the tight cluster around -37 ms (bjh_s06's later
blocks the exception), drift 3-5 ppm by both methods, and peaks far above noise.*

![Window lags, typical session](scalp_vs_ceegrid_bjh01.png)
*bjh_s01: 60-s window lags through each block (left) and block peak z (right): look at the lags staying within
~-32..-37 ms over the whole block, i.e. a stable offset with a few ppm of drift.*

![Window lags, session with a step](scalp_vs_ceegrid_bjh06.png)
*bjh_s06: block 1 at -39 ms, blocks 2-5 at -58..-70 ms: look at the step after block 1 (XDF merge), which a single
dataset-wide shift would miss and the per-block onsets capture.*

### 4.2 cEEGrid-only checks at the shipped markers
- Beep-ERP GFP peaks at **108 ms in both halves** with the shipped `beep` markers, i.e. both halves carry the same
  marker treatment (the authors' N1 matching).
- Leave-one-block-out decoder lag sweep: -0.2 ms [-3.5, 3.0] (Holtze, attended), +1.3 ms [-1.0, 4.6] (Jaeger). This
  only shows that the blocks agree with each other; a constant offset is absorbed by the decoder.
- Jaeger block mapping: a cEEGrid decoder reconstructs block k's attended story best among the 5 stories in
  **68/70 Jaeger blocks** (diagonal r 0.052-0.065, off-diagonal <= 0.008), so Jaeger blocks 1-5 used holtze2021's
  stories in the same order.

![cEEGrid checks at the shipped markers](ceegrid_raw_timing.png)
*Top: decoder lag sweeps of both halves (attended, ignored) and the beep-ERP GFP; bottom: attended vs ignored decoder
r per subject and the Jaeger reconstruction-story matrix: look at the lag-sweep peaks at 0 (relative consistency
only), the same ~108 ms beep peak in both halves, and the clean diagonal of the story matrix.*

### 4.3 Jaeger half: -35.0 ms
Onset = StartTrigger + L_Holtze + (88 - 54) - (102 - 70) = StartTrigger + median Holtze lag + 2 ms = **-35.0 ms**:
same SMARTING + BrainAmp setup and recorder; markers = raw + 54 ms (paper); cap delay 88 ms (jaeger2025 code,
"BrainAmp delay between marker and sound onset"). Uncertainty per session ~+-5.5 ms (between-subject SD of the
Holtze lags) plus possible XDF-merge steps like bjh_s06's that cannot be seen without a scalp file; `jitter_ms` 9
(Holtze half 7).

### 4.4 Validation with the default onsets
- Low tier (0.5-8 Hz forward), attended: Holtze 21/21 subjects significant, median r 0.025; Jaeger 14/15, r 0.029.
  Ignored: 7/21 and 8/15; both pass the group test.
- Backward decoder: attended r 0.047 / 0.051 (Holtze / Jaeger), every subject above both nulls; attended > ignored
  20/21 and 15/15 (Wilcoxon p < 1e-4); AAD 30 s median 0.73 / 0.68.
- Lag sweeps +0.1 ms pooled (Holtze -0.7 [-2.6, 1.0], Jaeger +1.6 [-0.1, 3.9]); the cEEGrid forward TRF GFP has no
  clear peak, so the validation **cannot check the absolute cEEGrid onset**; that rests on 4.1.
- Scalp (unchanged, byte-identical to v1): low tier, backward attended r 0.153, attended > ignored 25/25, DNN
  -7.9 ms vs accou2023.

![cEEGrid validation](r-attended-vs-r-ignored_around-ear-eeg.png)
*cEEGrid with the default onsets: pooled lag sweep (left), attended vs ignored decoder r per subject (middle; blue
Holtze, orange Jaeger) and the forward TRF GFP per condition (right): look at attended > ignored in 35/36 subjects
and the flat GFP, which is why the absolute onset cannot be validated from the cEEGrid alone.*

## 5. Alternatives considered
- **Shipped cEEGrid markers** (the authors' N1 matching): kept as `ceegrid_onset="shipped"`; not the default because
  the concurrent scalp file shows they are 37 ms off the scalp timeline, and the around-ear N1 latency is not a
  timing reference.
- **One dataset-wide shift (-37 ms) for the Holtze half**: rejected in favour of per-block lags, which capture
  bjh_s06's step and cost nothing (each block is measured to ~1 ms).
- **Correcting the +4 ppm cEEGrid-vs-scalp drift**: rejected; <= 1.3 ms at the block edges, below the ~7 ms marker
  jitter, and the scalp's own drift against the audio is not corrected either.
- **A brain-based cEEGrid onset** (DNN or TRF): not possible; the DNN needs the 64-channel 10-20 montage and the
  cEEGrid TRF has no clear peak.

## 6. Decision
- Default `ceegrid_onset` = scalp-derived: Holtze cEEGrid onset = ds004015 StartTrigger + the block's lag from
  `alignment/ceegrid_onsets.csv` (median -37 ms); Jaeger = StartTrigger - 35.0 ms. Option `ceegrid_onset="shipped"`
  uses ds004015's markers unchanged. Drift +4 ppm documented, not corrected. Scalp: StartTrigger as shipped.
- User decision 2026-11-24 (notes section 13); treated as hardware-derived (recording-to-recording), so on by default.
- Grade **medium** for both montages (accepted 2026-11-24); validation tier low for both.

## 7. Caveats
- Not circular in the brain-response sense: the lag comes from artefacts shared by two concurrent recordings, not
  from a speech response. But the cEEGrid inherits the scalp's accuracy: software LSL markers with the authors'
  102 ms delay, ~7 ms block-onset jitter (estimated from the EEG), DNN -7.9 ms vs accou2023.
- The Jaeger half rests on the Holtze median and two constants from the papers and code (88 and 54 ms); it cannot be
  checked: an XDF-merge step like bjh_s06's (20 ms) would go unseen. `jitter_ms` 9 reflects this.
- The cEEGrid validation is relative only (decoder lag sweeps absorb constant offsets; flat forward GFP).
- Raw data and the v2 standardised copy are deleted; this report synthesises the 2026-11-24 results and figures in
  `tmp/review/holtze2021_v2/` and the notes. The run-2 re-download and re-standardisation are queued and have not
  re-checked these numbers.
- The scripts in `data_campaign/scripts/investigation/holtze2021_ceegrid_*.py` ran against the pre-v2 flat format
  (`FlatSourceV1`, replaced by `open_source` when moved) and the raw ds004015 files.
