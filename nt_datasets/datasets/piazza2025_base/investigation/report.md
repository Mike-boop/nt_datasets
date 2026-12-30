# piazza2025 (l1l, l2l): stimulus files remapped by trial length (L1L 13-15), L2L channel order (2026-11-23, written up 2026-11-29)

**Sign convention.** TRF lags > 0: the EEG follows the envelope (`docs/VALIDATION.md`). The timing itself is
shipped and unchanged: EEG sample 0 = audio sample 0 (the authors' epochs at the PsychoPy start trigger).

**Summary.** The release (OSF ba3p4, CND, 1-8 Hz / 100 Hz EEG, no triggers or raw data) departs from what it ships in
two places, neither of them an onset change. (1) The stimulus files of **L1L 13, 14 and 15 belong to other
subjects**: the EEG trial lengths fit exactly one of the nine register x story orders for all 50 subjects, and for
these three it is the order of `dataStim14/15/16` (shifted by one). A leave-one-trial-out forward model agrees: r
0.035 vs 0.004 (L1L 13), 0.049 vs -0.005 (L1L 14), 0.013 vs 0.011 (L1L 15) for the length-derived vs the shipped
mapping. The adaptor uses the length-derived mapping by default (flag `stim_file_mismatch`). (2) The **channel order
of L2L 6-25 is unknown**: the shipped `chanlocs64Brain.mat` order fits L2L 1-5 (neighbour test 0.97-1.00) but not
6-25 (0.08-0.22, random 0.03-0.10); a data-derived order scores 0.69-0.83, close but not exact, so it is not
adopted and L2L 6-25 get neutral names E01-E64 without positions. Timing as shipped; low tier in both groups; grade
medium for both.

## 1. Question
1. Each subject's `dataStim<N>.mat` labels the register and story of its 15 trials. For L1L 13-15 the labelled
   envelope lengths are thousands of samples off the EEG trials: which stimuli did these subjects hear?
2. The L2L EEG files carry no channel labels (some carry a generic FieldTrip layout or another file's labels); the
   order is given once, in `L2L/chanlocs64Brain.mat`. Does it hold for every L2L subject?
3. Is the shipped onset (EEG sample 0 = audio start) usable without triggers?

## 2. Data
- OSF ba3p4 `data_CND/{L1L,L2L}/pre_dataSub<N>.mat` (64 ch, 1-8 Hz, 100 Hz; L1L BioSemi, L2L BrainVision) and
  `dataStim<N>.mat` (authors' 100 Hz features), 30 NDS / Slow-NDS wavs (no L2A audio). 50 subjects, 742 trials.
  Downloaded 2026-11-23 (since deleted from tmp).
- Evidence: `tmp/review/piazza2025/checks/` (JSON tables and figures) and the validations
  `tmp/review/piazza2025/validation_{l1l,l2l}[_<register>]/` of the 2026-11-23 standardised copies (deleted).
- No run-2 copy exists yet.

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (moved from `tmp/review/scripts/`, paths replaced by `paths.R`);
they read the deleted download.
1. Survey of trial lengths and stim-file labels: `python -I piazza2025_survey.py` (writes `survey.json`).
2. Mapping by length: `python -I piazza2025_mapping.py`: per subject, the EEG trial lengths minus 92-100 samples
   (epochs end ~1 s after the audio) against the nine register x story orders used (36 tested).
3. EEG checks (`python -I piazza2025_checks.py`): leave-one-trial-out forward model (0-500 ms) under the
   length-derived and the shipped mapping for L1L 12-16 (`l1l_13_15_mapping_test.json`); each trial predicted with
   each of the 45 envelopes (identity); wide-lag TRF (-1 to +2.5 s) per subject; wav vs authors' envelope; rank of
   the EEG (interpolated channels).
4. L2L channel order: `python -I piazza2025_l2l_order.py`: per subject, the fraction of channels whose
   most-correlated channel (average reference) is among its 4 nearest standard_1005 neighbours, under the
   `chanlocs64Brain.mat` order, the FieldTrip layout and random orders; `piazza2025_l2l_qap.py` (quadratic
   assignment of each subject's correlation matrix to L2L 1-5) and `piazza2025_l2l_sorted.py` (explicit sorted
   orders). `piazza2025_interp.py`: interpolated channels from near-zero singular values.
5. Validation (repository validator, low tier, average reference; per register).
6. Figure: `python -I piazza2025_plot.py <R>/piazza2025/checks <out.png>` (from the saved tables).

## 4. Results
### 4.1 L1L 13-15 heard other subjects' stimulus orders
- Per subject the EEG trial lengths fit exactly one of the nine register x story orders, for all 50 subjects. The
  45 (story, register, part) envelopes are byte-identical in every stim file that contains them, so the stim files
  are relabellings and the length fit is unambiguous (Slow-NDS and L2A differ by 29-661 samples in 4 parts, which
  separates them).
- L1L 13, 14, 15: the length-derived designs are those of `dataStim14`, `dataStim15`, `dataStim16`.
- Forward model (LOO, 0-500 ms, mean r over channels), length-derived vs shipped: L1L 13 **0.035 vs 0.004**, L1L 14
  **0.049 vs -0.005**, L1L 15 0.013 vs 0.011 (weak subject); controls L1L 12 (0.024) and L1L 16 (0.000) are the same
  under both. In the validation the relabelled L1L 13 and 14 score 0.027 and 0.053 (L1L 14 the best L1L subject).
- Trial identity over all subjects: the assigned envelope wins among all 45 in 33% of trials (chance 2.2%; L1L 30%,
  L2L 36%).

![Mapping and channel order](mapping_and_channel_order.png)
*Left: L2L neighbour test per subject for the shipped `chanlocs64Brain.mat` order (blue), a data-derived row-sorted
order (orange) and random orders (grey): look at the shipped order fitting only subjects 1-5 and the data-derived
order being close but clearly below 1 for 6-25. Right: LOO forward-model r of L1L 12-16 under the length-derived
and the shipped stimulus mapping: look at L1L 13 and 14 tracking only under the length-derived mapping, the
controls 12 and 16 identical.*

![Per-subject TRF peak and trial identity](per_subject_peak_and_identity.png)
*Top: lag of the envelope TRF GFP peak per subject (lags -1..2.5 s); bottom: fraction of trials whose assigned
envelope predicts the EEG best among all 45: look at the peaks at 0-270 ms in 48 of 50 subjects (L1L 16 and L2L 19
have no clear peak) and the identity rates far above chance (dashed), including L1L 13-15 after remapping.*

### 4.2 L2L channel order unknown for subjects 6-25
- Neighbour score: `chanlocs64Brain.mat` order 0.97-1.00 for L2L 1-5, **0.08-0.22 for 6-25** (also for L2L 6, 19,
  23-25, whose files embed these labels); FieldTrip layout, L1L BioSemi and standard actiCAP 64 orders 0.00-0.20;
  random 0.03-0.10. Correct labellings score 0.92-0.98 (L1L with BioSemi labels).
- QAP against L2L 1-5 suggests a row-wise name-sorted order for 6-25; the best explicit version (`consensus_like`:
  rows sorted, Fpz after Fz, FCz before FC1, TP9/TP10 last) scores **0.69-0.83**, close but not exact and partly
  fitted to the same data.

### 4.3 The shipped onset is usable
- The authors epoch at the trigger and cut EEG and stimulus from sample 0 (`forwardTRF.m`, `cndCutSameLength`).
- Wide-lag TRF per subject: GFP peaks at 0-270 ms in 48/50 subjects, flat at negative lags; pooled cross-correlation
  peaks +120 ms (L1L 1), +140 ms (L2L 1). The NDS / Slow-NDS wav envelopes match the authors' envelopes at lag 0
  (r 0.92-0.96, all 30 parts).
- Validation, low tier: L1L mean r 0.025, 23/25 subjects above both nulls, TRF GFP peak 62 ms; L2L 0.032, 21/25,
  peaks ~60, 155, 240 ms; population p 0.020 / 0.048 (the minimum) in every set. Per register in the notes §12.

![Wide-lag TRFs](wide_trf_gfp_per_subject.png)
*Envelope TRF GFP per subject (normalised), lags -1 to +2.5 s, L1L (left) and L2L (right): look at the peaks
just after 0 and the absence of structure at negative lags, i.e. sample 0 is the audio start to within the
100 Hz resolution.*

![L2L validation](validation_l2l.png)
*Validator, L2L: per-subject r against the circular-shift null and the 0.5-8 Hz TRF GFP (high tiers not applicable
at 100 Hz): look at 21/25 subjects above the null and the TRF starting after 0 (L1L looks alike, peak 62 ms).*

## 5. Alternatives considered
- **Shipped `dataStim<N>` for L1L 13-15** (as the authors' `forwardTRF.m` does): rejected; lengths off by thousands of
  samples and no tracking in L1L 13 and 14. Their published results for these subjects probably used the wrong
  envelopes.
- **`chanlocs64Brain.mat` labels for all L2L subjects**: rejected; wrong for 6-25 by the neighbour test.
- **The data-derived order for L2L 6-25**: not adopted (0.69-0.83, not exact, partly circular); neutral names until
  the authors answer (notes §10, question 0).
- **Dropping L2L 6-25**: unnecessary; envelope models do not need labels, and topographic analyses can skip
  `channel_order_known: false` subjects.

## 6. Decision
- Default: trial mapping from the EEG trial lengths for every subject (`_design`); where it differs from the stim
  file (L1L 13-15) the trial is flagged `stim_file_mismatch` in the provenance. No option restores the shipped
  mapping (it is demonstrably wrong).
- L2L 1-5: labels from `chanlocs64Brain.mat` with standard_1005 template positions; L2L 6-25: E01-E64 (file order),
  no positions, `channel_order_known: false`. L1L: `BioSchanlocs64.mat` labels.
- Timing as shipped (`sw_trigger`, onset = EEG sample 0), no drift correction (not estimable).
- Defaults from notes §10 (recommended there, coordinator); grade **medium** for both `piazza2025_l1l` and
  `piazza2025_l2l`, accepted by the user 2026-11-24.

## 7. Caveats
- The remapping uses the EEG only through trial lengths (set by the authors' epoching), not through a brain
  response; the forward-model check is confirmatory. L1L 15 tracks weakly under both mappings, so its remap rests
  on the lengths alone.
- The L2L 6-25 order is open (upstream question). Spatial analyses and template-based tools (DNN, topographies)
  cannot use these 20 subjects; the montage-free validation is unaffected.
- The onset is software-triggered (PsychoPy) and checkable only at 100 Hz / 1-8 Hz; drift and jitter are not
  estimable (epoch lengths set by the authors). L1L 1-8 epochs are 30-80 ms shorter than the shipped stimuli
  (deterministic per stimulus), with normal TRF latencies.
- Numbers come from the 2026-11-23 run (download and standardised copies deleted); no run-2 copy or validation
  exists yet. The scripts read the deleted download.
