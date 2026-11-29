# zhang2023: per-pair timing errors and the DNN-confident subset (2026-11-24, 2026-11-28/29)

**Sign convention** (`docs/VALIDATION.md`, offset): d > 0 = the EEG response comes d later than expected (or than
the reference's), i.e. the shipped onset is earlier than the sound. The DNN pair offsets (`alignment/`) have the
opposite sign (negative = EEG later than the shipped pairing); figures say which they use.

**Summary.** The shipped trials do not track the speech envelope in 17 of 21 subjects at any constant lag; a
per-trial DNN scan finds offsets of ~1-3 s (once 9 s) shared by the two presentations of a stimulus pair, but
confidently only for 16 of 313 pairs (0.84 h, 1 of 626 null pairs). An independent TRF scan agrees for those
pairs. The adaptor ships the shipped trials by default (`pairs="all"`) and the 16 pairs re-timed by the DNN offsets
as `pairs="confident"`. Grade poor.

## 1. Question
The NJU AAD release (Emotiv EPOC Flex, 128 Hz, trials cut, cleaned and spliced by the authors; no triggers, raw
recordings or stimtrack) failed validation: 17/21 subjects show no envelope tracking within ±10 s. Is the timing
wrong (constant, per trial, per pair) and can any of it be recovered?

## 2. Data
- Run-2 standardised copy, default `pairs="all"` (`tmp/review/zhang2023/run2/standardised`, `run2-validation`
  worktree commit `3cf81a8`): 21 subjects × ~32 trials (10 s to ~2 min each, spliced), 666 trials, 13.8 h; average
  reference; attended / ignored stream wavs.
- The 33 unspliced 115 s sources rebuilt from the shipped wavs (`alignment/splices.py`, `pieces.csv`).
- References: accou2023 (DNN classifier training data; 0.5-8 Hz grand TRF), fuglsang2018 (6 subjects, 1-15 Hz).

## 3. Method
1. Splice maps: `python -m cnsp_datasets.datasets.zhang2023.alignment.make_maps <download>`.
2. DNN scan per trial (accou2023 classifier `fs128_1020-32_broadband`, 5 s windows inside splice pieces, lags
   ±12 s, attended / ignored / 2 mismatched sources): `ZHANG2023_DNN=<classifier.pt> python -m
   cnsp_datasets.datasets.zhang2023.alignment.dnn_scan <download> <out>/scan`; pairs pooled and tested against null
   pairs: `python -m cnsp_datasets.datasets.zhang2023.alignment.pair_offsets <out>/scan [fig.png]`.
3. Before/after forward TRF on the confident pairs, each presentation shifted by the offset of the other
   (cross-fitted; 2026-11-24, scratch script `dnn_trf_check.py`, see Caveats).
4. 0.5-8 Hz battery on the run-2 copy (wide TRF, CV r vs global shift ±3 s, fixed accou2023-model scan per trial and
   per half, features, mapping test among each subject's stimuli): `python -I
   data_campaign/scripts/investigation/extract.py zhang2023 2`, `analyse.py zhang2023 --max-shift 3`,
   `plot.py zhang2023`.
5. 1-15 Hz multichannel match against fuglsang2018 (S06, S16, S18-S21): `INV_FS=128 INV_BAND=1,15
   INV_CACHE=cache128 INV_SUBJECTS=6,16,18,19,20,21 python -I extract.py zhang2023`, `hf_trf.py zhang2023
   fuglsang2018`.
6. DNN pairs vs the fixed-model per-trial offsets: `python -I zhang2023_pairs.py`.

## 4. Results
### 4.1 No constant offset; the shipped pairing behaves like chance in S01-S17
- CV r vs global shift (±3 s): flat; subject mean ≈ 0.003 everywhere (peak +94 ms is noise).
- Mapping test: the own stimulus scores above the subject's other stimuli in 6/17 subjects (S01-S17); rank 1 in
  2.4% of trials vs 3.1% chance; fixed-model per-trial offsets within ±0.25 s in 6% of trials vs 8% for uniform.
- Attended 0.004, ignored 0.003, mixture 0.005 (CV r, shift 0).

![CV r vs shift](r_vs_shift.png)
*CV r of a 0-0.4 s model against a global stimulus shift of ±3 s, per subject (thin) and mean (thick), with
fuglsang2018 (scaled): look at the flat mean; there is no constant offset to find.*

![Mapping and features](mapping_features.png)
*Rank of each trial's own stimulus among the subject's 32 (left; 4% rank 1, chance 3%) and CV r per envelope (right):
look at the flat rank histogram; the shipped timing does not pair EEG with its stimulus.*

### 4.2 S18-S21 track, ~100 ms late
- Fixed accou2023 model: +87 (S19), +99 (S20), +101 ms (S18); S21 unclear (+2.9 s, edge). Own stimulus above the
  others in 4/4.
- 1-15 Hz match against fuglsang2018: S18 +109, S19 +70, S20 +125 ms (CIs wide: -160..+208, -133..+129,
  -358..+148); S06, S16, S21 no stable peak. The fronto-central 1-15 Hz TRF of these six has its main components at
  ~260 and ~420 ms. This explains the late (~420 ms) 0.5-8 Hz TRF peak; documented only, not corrected.

![1-15 Hz TRF match](hf_trf.png)
*1-15 Hz fronto-central TRF and GFP of zhang2023 (S06, S16, S18-S21) vs fuglsang2018, and the multichannel match
(mean peak +109 ms): look at the late components and the low, broad match curves; a ~100 ms delay at best.*

### 4.3 DNN pair offsets: large, per pair, confident for a minority
- Per trial: 10 of 644 trials confident (1.6%, 0.26 h) vs 4 of 1288 null curves (0.3%).
- The two presentations of a pair (separate recordings) often agree to 10-30 ms (e.g. S06 11/12 at -0.95/-0.95 s):
  the offset is shared by the pair.
- Repo run (`pair_offsets.csv`): **16 of 313 pairs confident (0.84 h) vs 1 of 626 null pairs**: S06 6 pairs
  (0.33 h), S16 5 (0.25 h), S10 2, S05 1, S09 1, S20 1; lags -1.53..+1.68 s (and S16 +9.07 s), random across
  stimulus files. The scratch run (salted hash for the nulls) had 14 pairs with identical lags, 0 null pairs.
- Cross-fitted forward TRF on the confident pairs (scratch run, 28 trials, 42 min): attended r -0.010 → 0.032,
  ignored -0.001 → 0.017; S06 -0.005 → 0.044, S16 -0.007 → 0.047 (TRF peak ~280 ms after the shift); S09 and S20
  (2-3 min each) do not improve.

![DNN pair offsets](dnn_pair_offsets.png)
*DNN offset per presentation pair and subject (dot: pooled; line: the two presentations; green: confident), DNN
sign: look at the green pairs (S05, S06, S09, S10, S16, S20) at ±1-2 s with agreeing presentations, and the grey
scatter everywhere else.*

![TRF before and after the pair offsets](trf_before_after_pairs.png)
*Attended-envelope TRF GFP on the confident trials per subject, shipped (grey) vs shifted by the other
presentation's offset (black), with cross-fitted r: look at S06 and S16, where r rises from ≈0 to 0.044-0.047
(this is the 14-pair scratch run; the repo run adds S10 11+12 and S16 9+10).*

### 4.4 Independent check of the pair offsets (TRF, 2026-11-28)
- Linear per-trial scan against the accou2023 grand TRF (±3 s), compared with the DNN pair offsets (sign flipped):
  within 0.25 s on 14/32 trials of the 16 confident pairs (~8% by chance), several within ~40 ms (S05 +1.53 / +1.46
  vs DNN +1.49 s; S16 -1.65 / -1.71 vs -1.66 s).
- Outside the confident pairs there is no power: the two presentations of a pair agree within 0.25 s in 10% of 300
  pairs vs 10% of 281 neighbouring trials of different pairs.
- The validator's -961 ppm "drift" is half-trial offsets at noise level on spliced trials, not a drift measurement.

![TRF scan vs DNN](pairs_vs_dnn.png)
*Left: fixed-model (accou2023 TRF) per-trial offset of each presentation against the DNN pair offset (+ = EEG later);
right: |offset difference| between the two presentations of a pair vs neighbouring trials of other pairs: look at the
points on the diagonal (left) and the identical histograms (right): agreement only where the DNN was confident.*

## 5. Alternatives considered
(User, 2026-11-24.)
- **Discard the dataset**: rejected; the confident pairs are usable and the shipped trials keep their value for
  direction-of-attention decoding (spatial / alpha features, which do not need envelope timing).
- **S18-S21 only**: rejected as the timing subset; they track but ~100 ms late, unexplained.
- **Shift the shipped wavs by the pair offsets**: rejected; 1-3 s crosses splices (median piece 7.8 s) and would pull
  in audio that was cut out. The confident trials are rebuilt from the unspliced sources at the trial's splice map
  plus the offset (`splices.realigned`).
- **A session-level model** (offset plus drift across consecutive pairs, as S16 suggests): might add a few pairs in
  S05, S06, S10, S16, nothing in the 15 subjects without a confident pair; not done.

## 6. Decision
- Default `pairs="all"`: every shipped trial as shipped (666 trials; `alignment_method` "onset_only"); fails
  validation in 17/21 subjects, stated in the README.
- `pairs="confident"`: the 16 DNN-confident pairs (32 trials, 0.84 h) re-timed from `alignment/pair_offsets.csv`,
  stimuli rebuilt (`..._dnn`; `alignment_method` "dnn", `dnn_offset_s` in the sidecar).
- User decision 2026-11-24 (both options, all 16 pairs); confirmed 2026-11-29 after the investigation. Grade
  **poor**.

## 7. Caveats
- Circular: the pair offsets come from the same EEG they correct. Cross-fitting between presentations removes the
  direct circularity, not the selection (the confident pairs are those where tracking is visible).
- 93-95% of the data cannot be timed at this SNR (consumer saline headset, ICA-cleaned, spliced); its timing is
  unknown, not just noisy.
- The cause is not known (software markers, the authors' epoching or a pairing error); S16 suggests slow drift.
- The before/after TRF figure and numbers come from the 2026-11-24 scratch scripts (`tmp/review/scripts/zhang2023/`,
  `dnn_trf_check.py`), not moved here; the repo versions of the scan are in `alignment/`.
- The wide-TRF null is NaN for 10-s trials at ±3 s lags (r-vs-shift, fixed-model and mapping are unaffected).
