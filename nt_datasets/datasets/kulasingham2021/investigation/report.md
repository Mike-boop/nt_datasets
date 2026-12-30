# kulasingham2021: R2522 block order from the data (readme wrong), and t = 0 of the shipped epochs (2026-11-23, written up 2026-11-29)

**Sign convention.** Decoder stimulus-shift sweeps: negative shift = envelope earlier (as in the figure axes); TRF
lags > 0: the MEG follows the envelope (`docs/VALIDATION.md`). The timing is shipped and unchanged (t = 0 of each
epoch = sound onset); what departs from the release is the stimulus mapping of one subject.

**Summary.** The release (DRUM, the authors' preprocessed KIT MEG epochs, 200 Hz, 22 subjects) counterbalances block
order (male voice first or female voice first) by a readme list. For **R2522 the readme says male-first, but the
data say female-first**: its "yes" presses hit 3 of the 4 deviant trials under the female-first order and none under
male-first (Fisher one-sided p 0.008 vs 1.0), and a backward decoder trained on the female-first assignment beats the
readme's by +0.023 (single speaker) and +0.022 (cocktail party), while the same swap lowers r in 22/22 (single) and
21/22 (cocktail) subjects whose readme order is right. With R2567 missing, female-first also balances the groups at
11/11. The adaptor uses female-first for R2522 (sidecar `block_order_source`). Timing: the epochs start at t = 0 with
the end pulse at 17.996-17.998 s; the evoked GFP rises ~30 ms after t = 0 and the offset response follows 18 s, so
t = 0 is the onset; isochronous stimuli make lag sweeps ambiguous by one word period (~370 ms). Low tier (run 2:
22/22, r 0.051). Grade medium.

## 1. Question
The trial -> wav mapping depends on each subject's block order, given only by the readme's two counterbalancing
lists. Are the lists right for every subject? And with no onset trigger in the epochs, is t = 0 the sound onset?

## 2. Data
- DRUM item (kulasingham2021): per subject a single-speaker file (40 epochs) and a cocktail-party file (48 epochs),
  20 s epochs at 200 Hz (authors' TSPCA, SNS, ICA, 0.3-40 Hz), MISC button lines 024/025 and end pulse on MISC 014;
  184 wavs. 22 subjects (R2522, R2566, R2568-R2589; R2567 listed but not shipped). Raw download backed up to the
  NHR vault (`tmp/review/kulasingham2021/backup.log`), no longer in tmp.
- Standardised copies: 2026-11-23 (all 22 subjects, 1936 trials) and the run-2 copy
  `tmp/review/kulasingham2021/run2/standardised` (1936 trials, 10.8 h) with its validation
  (`run2/validation`, `run2/validation_mergedbads`).

## 3. Method
Scripts in `data_campaign/scripts/investigation/kulasingham2021_*.py` (moved from `tmp/review/scripts/kulasingham2021/`;
they take the download folder as an argument).
1. Survey of epochs, events, end pulses and buttons: `python -I kulasingham2021_survey.py <download> <survey.json>`.
2. Button presses vs deviant trials under the readme order and with the counterbalancing groups swapped, per subject;
   Fisher test for R2522: `python -I kulasingham2021_buttons_vs_deviants.py <download> <survey.json> <png>`.
3. Backward decoder (157 gradiometers, 1-8 Hz, 100 Hz, 40 PCs, lags 0-250 ms, ridge, leave-one-epoch-out) under the
   assignment used and with the groups swapped (`SWAP=1`); per-trial wav ranking and stimulus-shift sweep:
   `python -I kulasingham2021_decode_map.py <download> <out.json> [R2522]`, figures
   `python -I kulasingham2021_decode_figures.py <R>/kulasingham2021`.
4. Onset: grand-average evoked GFP at the epoch start and at 18 s: `python -I kulasingham2021_edges.py <download>
   <png>`.
5. Validation: repository validator, low tier on gradiometers, attended stream; run 2 on the current adaptor.

## 4. Results
### 4.1 R2522 is female-first
- All subjects: under the readme order "yes" (MISC 025) follows 63% of deviant trials and 15% of the others; with
  the groups swapped 16% vs 20%. Deviant > non-deviant "yes" rate in 21/22 subjects.
- R2522: its 6 single-speaker "yes" presses hit 3 of the 4 deviant epochs of the female-first order (epochs 1, 27,
  38) and none of the male-first ones: **Fisher one-sided p 0.008 (female-first) vs 1.0 (male-first)**; cocktail
  p 0.10 vs 0.41.
- Decoder: female-first vs male-first for R2522, r 0.282 vs 0.259 (single), 0.146 vs 0.123 (cocktail); the
  held-out reconstruction ranks the assigned wav first in 9/40 vs 0/40 single trials. Swapping the order lowers r in
  **22/22 subjects (single, +0.004 to +0.046) and 21/22 (cocktail; R2576 -0.014)**, R2522 included under
  female-first.

![Buttons vs deviants](buttons_vs_deviants_per_subject.png)
*Fraction of trials with a "yes" press, deviant (blue) and non-deviant (orange) under the readme order, and deviant
with the counterbalancing swapped (crosses): look at R2522, the only subject where the readme order gives no
deviant contrast (0.25 vs 0.25) while the swapped order gives 0.75.*

![Block-order decoder check](block_order_decoder_check.png)
*Decoder r with the block order used minus r with the groups swapped, per subject and condition: look at every bar
positive except R2576 cocktail, with R2522 (female-first, against the readme) as clearly positive as the others.*

### 4.2 t = 0 is the onset
- End pulse (MISC 014) at 17.996-17.998 s in 1882 + 13 trials, 18.001-18.002 s in R2585's 40 single-speaker trials,
  missing in R2570 cocktail epoch 36: the authors cut each epoch 18.0 s before the pulse that ends the 18 s stimulus.
- Evoked GFP (22 subjects): rises from ~30 ms, peaks at 75 ms (cocktail) / 120 ms (single) after t = 0; an offset
  response follows at 18 s.
- Decoder stimulus-shift sweep: central peak at 0 ms (single) / +10 ms (cocktail), per-trial median 0 / +10 ms,
  but side lobes one word period away (+-370 ms) are as high (single: slightly higher at +370 ms), so the sweep cannot
  fix the onset on its own; the evoked onset response does.
- Validation (run 2, current adaptor): low tier, mean r 0.051, **22/22 subjects** above the nulls, TRF peak 31 ms;
  the same in `validation_mergedbads`. 2026-11-23 per condition: r 0.043-0.067, 20-22/22 subjects, TRF peaks
  31-47 ms. Validator per-trial offsets and drift are aliasing of the 360/375 ms periodicity.

![Evoked onset and offset](evoked_edges.png)
*Grand-average evoked GFP at the epoch start (left) and around 18 s (right), single speaker (top) and cocktail party
(bottom): look at the onset response starting ~30 ms after t = 0 and the offset response after 18 s, i.e. the
epochs span the stimulus exactly.*

![Decoder lag sweep](decoder_lag_sweep.png)
*Decoder r against envelope shift, per subject and mean: look at the central peak at 0 and the near-equal side lobes
at +-370 ms (one word period), which is why the onset is taken from the evoked response, not the sweep.*

## 5. Alternatives considered
- **Readme order for R2522**: rejected by the buttons (p 0.008 vs 1.0) and the decoder (r higher under female-first
  in both files); keeping it would give R2522 the wrong wav for every trial outside the voice-symmetric positions.
- **Dropping R2522**: unnecessary; two independent tests agree.
- **An onset correction from the lag sweep or the validator offsets**: rejected; both are aliased by the stimulus
  periodicity.

## 6. Decision
- Default: block order from the readme for 21 subjects; **R2522 female-first** (`FEMALE_FIRST` includes it,
  `ORDER_FROM_DATA = {"R2522"}`; sidecar `block_order` and `block_order_source` "button presses and MEG decoding
  (readme: male_first)"). No option restores the readme order for R2522.
- Timing: shipped epochs as is (t = 0 = onset, 20 s = 18 s stimulus + 2 s), no offset or drift correction.
- Recommended in notes open question 2, accepted with the grade by the user 2026-11-24. Grade **medium** (onset from
  the authors' epoching, unknown trigger type, confirmed by the evoked response; low tier).

## 7. Caveats
- The decoder evidence is partly circular (MEG used to choose the mapping it is then scored on); the button test is
  independent of the MEG and decides it (p 0.008).
- R2522's single-speaker file has only 6 "yes" presses and the cocktail test alone is not significant (p 0.10).
- The trigger type and insert-tube delay are unknown; t = 0 is confirmed to the ~10-30 ms resolution of the evoked
  response at 200 Hz, not better. Drift is not measurable (one pulse per epoch; < 1 ms over 18 s at typical rates).
- Upstream: readme list for R2522 to be reported; R2567 listed but not shipped.
