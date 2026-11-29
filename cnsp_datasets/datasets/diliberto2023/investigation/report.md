# diliberto2023: can the authors' epochs be confirmed? (2026-11-29)

**Sign convention** (`docs/VALIDATION.md`, offset): d > 0 = the EEG response comes d later than expected (or than
the reference's), i.e. the onset is earlier than the sound.

**Summary.** The release ships the authors' repetition-averaged 50 Hz epochs with no trigger information; the
timing is kept as shipped. A check per age group found that the infant data (4, 7, 11 months) can neither confirm
nor refute the onsets (weak, not stimulus-specific tracking; TRF inside the null band; matches spanning ±300 ms),
while the adults' envelope-derivative TRF matches fuglsang2018 within -40 ms [-40, -20] (1-2 samples). No
correction; grade medium on the adults' evidence (user, 2026-11-29). A timing decision on ambiguous evidence, hence
this report.

## 1. Question
Run-2 validation flagged BAD-FIT: weak r, TRF rising before 0 ms, validator drift trend -192 ppm. The trials are the
authors' epochs (cut at stimulus onset, averaged over 2-3 presentations; trigger route undocumented; audio-visual
videos). Is there an onset error, or drift, and what grade does the evidence support?

## 2. Data
- Run-2 standardised copy (`tmp/review/diliberto2023/run2/standardised`, `run2-validation` worktree commit
  `3cf81a8`): 0.1-8 Hz, 50 Hz, EGI 128 channels (linked-mastoid reference as shipped; average reference here), one
  repetition-averaged trial per rhyme (18 rhymes): 4mo 45 infants, 7mo 47, 11mo 47, adults 17.
- Regressors: the shipped envelope (sum of the Sgram bands, the validator's input), the authors' half-wave-rectified
  envelope derivative, and the videos' visual motion (`dataStim.mat`; not standardised).
- Reference: fuglsang2018 (hardware triggers, grade good) 0.5-8 Hz TRF, interpolated onto the 50 Hz lag grid; EGI
  channels paired with its 10-20 channels by nearest position (≤ 15°).

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (README there); outputs were in
`tmp/review/diliberto2023/investigation/`.
1. Cache: `python -I extract_multi.py diliberto2023 2`.
2. `python -I diliberto2023_inv.py stim`: envelope autocorrelation and visual-motion / envelope cross-correlation per
   rhyme.
3. `python -I diliberto2023_inv.py shift` (uses `shift_feats.py`): per age group, CV r of a causal 0-0.4 s model vs a
   global stimulus shift (±1 s), CV r at shift 0 per regressor, wide-TRF GFP vs 30 circular-shift nulls, mapping
   test (each held-out trial against the group's other rhymes).
4. `python -I diliberto2023_inv.py match`: multichannel 0.5-8 Hz TRF match against fuglsang2018 per age group and
   regressor, pooled over subjects, bootstrap CI.
5. Figures: `python -I diliberto2023_plot.py`. Low-tier validation per age group:
   `data_campaign/scripts/diliberto2023_validate_ages.py`.

## 4. Results
### 4.1 Infants: weak, not stimulus-specific
- CV r 0.007-0.008 (64-74% of infants > 0).
- Mapping test: the own rhyme ranks first in 5.9 / 6.3 / 4.7% of trials (4 / 7 / 11 mo; chance 6.5 / 6.0 / 5.7%);
  mean relative rank 0.46-0.47 (chance 0.5).
- Wide-TRF GFP: a broad hump from about -200 to +300 ms that reaches the null 95th percentile only at 4mo
  (~+50 ms); at 7 and 11 mo it stays inside the null band.
- r vs shift: a plateau of about ±300 ms, peaks -37 (4mo), -101 (7mo), +5 ms (11mo), flat within the SE.
- TRF match with fuglsang2018 (pooled): 4mo -180, 7mo -300 (edge), 11mo +180 ms, CIs spanning ±300 ms.

![Shift and GFP per age](ages_shift_gfp.png)
*Top: CV r vs global stimulus shift per age group for the envelope, the envelope derivative and visual motion (SE
bands); bottom: wide-TRF GFP / null median with the null 95th percentile and the mapping rank-1 rate: look at the
broad infant plateaus and GFP inside the null band (7, 11 mo) against the adults' clearer curves.*

### 4.2 Adults: close to normal, weak
- CV r 0.015 (envelope), **0.021 (envelope derivative)**; 13/17 adults > 0. Mapping: rank 1 in 7.5% of trials
  (chance 5.6%), mean relative rank 0.44.
- Fronto-central TRF: positivity at about -150..-100 ms, small positivity ~+80 ms, large negativity ~+200 ms.
- Match with fuglsang2018: envelope derivative **-40 ms** [-40, -20] (r 0.64; r at 0 = 0.60); envelope -80 ms
  [-270, -60] (r 0.59). At most a few tens of ms earlier than a hardware-aligned dataset: 1-2 samples at 50 Hz, not
  a clear onset error. The authors' own lag window (-100..500 ms) shows the same.

![TRFs and matches per age](match_trf.png)
*0.5-8 Hz fronto-central TRF per age group vs fuglsang2018 (left) and the pooled match offsets per regressor with
95% CIs (right; dot size = match r): look at the adults' derivative match at -40 ms with a tight CI, and the infant
CIs spanning ±300 ms.*

### 4.3 Why the TRF rises before 0 ms (stimulus side)
- The rhymes are strongly rhythmic: the envelope autocorrelation has its first side peak at 0.5-1.0 s (median
  0.69 s), so responses to the previous beat leak into negative lags; at 0.5-8 Hz with ridge alpha 1 this cannot be
  deconvolved.
- The stimuli are audio-visual: visual motion correlates with the envelope (peak |r| 0.16-0.36 per rhyme, lags
  within ±1 s), and adults track visual motion (r 0.006, peak +100 ms). Seeing the singer can produce responses that
  precede the sound.
- Repetition averaging does not shift latency (jittered presentations would only smear the response).
- So the pre-zero activity is consistent with the stimulus structure; a late-onset error of ~40-80 ms cannot be
  excluded either, and the data cannot separate the two.

### 4.4 Drift is not measurable
- The validator's -192 ppm trend fits per-trial offsets against trial order, but trials are rhymes 1-18 in index
  order (presentation order is not shipped), each cut and averaged by the authors: there is no continuous timeline.
  SE ~400 ppm per subject; per-trial offsets SD 260 ms (393/2616 at the ±0.5 s search edge).

## 5. Alternatives considered
- **An onset correction** (e.g. -40 ms from the adults): rejected; 1-2 samples at 50 Hz, within what the rhythmic
  audio-visual stimuli can produce, and not transferable to infants.
- **Grade `none`** (not assessable: repetition-averaged 50 Hz data, rhythmic AV stimuli, no trigger information):
  proposed by the investigation; the user chose medium on the adults' evidence.
- **Adults-only subset**: offered as the timing-validated subset; not made the default.
- **Excluding the dataset**: rejected; its value is the infant data as published.

## 6. Decision
- The authors' epochs as shipped (`alignment_method` "onset_only", shift 0), no onset or drift correction;
  repetition averaging flagged in the README and sidecar (user 2026-11-24).
- Grade **medium (adults)** (user, 2026-11-29): trigger source unknown, onsets the authors' epochs; only the adults
  support the timing (envelope-derivative TRF within -40 ms of fuglsang2018).

## 7. Caveats
- The infant timing is unverified, not confirmed: mapping at chance, TRF unresolved, activity before 0 ms.
  `docs/ALIGNMENT.md` defines `medium` as "validation confirms it"; for the infants it does not, so the grade rests on
  17 adults (the user's decision; the investigation suggested `none`).
- The reference TRF is interpolated from 64 to 50 Hz and EGI channels are paired by position, so the match has a
  resolution of ~20 ms at best.
- Users should model with the envelope derivative and/or the phonetic features (the authors' regressors) rather
  than the Sgram-sum envelope.
