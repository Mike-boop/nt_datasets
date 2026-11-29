# simon2024: the shipped envelope's causal-filter delay, and the zero-phase default (2026-11-28/29, written up 2026-11-29)

**Sign convention.** TRF lags: positive = the EEG follows the stimulus. Group delay: how much later the filtered
envelope is than the sound (> 0 = envelope late, so TRF peaks read off it are too early). Template offsets as in
`docs/VALIDATION.md` (d > 0 = the response comes later than the reference's).

**Summary.** The release has no audio and no triggers: the authors cut 70-s EEG epochs and ship a 60-s, 128 Hz
envelope made with a **causal** 10th-order 0.5-8 Hz Butterworth, the same filter they applied to their own 128 Hz
"Processed" EEG, so the two matched in their analysis. The adaptor uses the less processed "Preprocessed" EEG
(zero-phase EEGLAB filters), against which the shipped envelope lags the sound by the filter's group delay:
**367 / 137 / 101 / 92 / 103 / 115 ms at 1 / 2 / 3 / 4 / 6 / 8 Hz** (impulse response peak 70 ms). The time base
itself is verified: the Processed EEG equals the Preprocessed EEG causally filtered, decimated and cut from sample
2560 (5.0 s; r 0.991-0.993), and the envelope was cut at the same 5 s, so the trial starts there. The adaptor's
default since 2026-11-29 (user) is `envelope_phase="zero_phase"`: the authors' filter is run once more, backwards,
on the shipped envelope, making the net filter zero-phase without any estimate from the EEG. Run 2: with the
shipped envelope the TRF has lobes at about **-50 and +110 ms** (MC, SD, SF peak at negative lags); zero-phase gives
peaks at **~90 and ~260 ms**, r 0.0201 -> **0.0228**, 15/18 -> **17/18** subjects; per-subject GFP peaks move by
**+102 ms** (median). Grade medium.

## 1. Question
1. Where does each trial start relative to the shipped envelope (no triggers, epochs cut by the authors)?
2. The shipped envelope is causally filtered: does that delay it against the EEG the adaptor stores, and should the
   adaptor undo it?

## 2. Data
- Zenodo 7500806 (18 participants, 430 trials; Preprocessed 64-ch EEG at 512 Hz, 70-s epochs, average reference;
  Processed 128 Hz EEG and envelopes, 60 s; the authors' `envelopeextraction_filtering_ordering.m`, read not run).
  Kept: Preprocessed S1-S3 and all Processed files in `tmp/review/simon2024/download/extracted/`.
- Run-2 standardisations (2026-11-28): shipped envelope (`run2/standardised`, deleted 2026-11-29; its validation
  `run2/validation` and per condition `run2/validation/cond_<c>`) and zero-phase (`run2/standardised_zero_phase`;
  validation `run2/validation_zero_phase`, `/music`, `/speech`). Average reference, all 18 subjects.

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (`simon2024_filter_delay.py`, `simon2024_reproduce_processed.py`,
`simon2024_verify_offset.py` moved from `tmp/review/scripts/newds/simon2024/`, paths via `paths.py`).
1. Time base: rebuild the Processed EEG from the Preprocessed EEG with the authors' filter (causal Butterworth order
   10, decimate by 4, samples 641-7680): `simon2024_reproduce_processed.py`; position of the Processed EEG in the
   Preprocessed trial by zero-phase 2-8 Hz cross-correlation: `simon2024_verify_offset.py <sub>`.
2. Filter delay: group delay and impulse response of `butter(5, [0.5, 8])` at 128 Hz (MATLAB `designfilt`
   bandpassiir order 10): `simon2024_filter_delay.py`.
3. Validation, low tier, shipped vs zero-phase envelope (`cnsp_datasets.validate`, run-2 settings).
4. New figure and numbers (filter, grand and per-condition GFP of the run-2 TRFs, per-subject GFP peak latency from
   -150 ms): `python -I data_campaign/scripts/investigation/simon2024_envelope_phase.py <out.png>`.

## 4. Results
### 4.1 Time base
- Processed = Preprocessed filtered causally (0.5-8 Hz, designed at 512 Hz), decimated by 4 and cut from sample 2560:
  r 0.991-0.993 per trial, SD ratio 1.00. A zero-phase comparison puts it 62.5 ms earlier (the causal filter's
  delay). The authors' script designs the EEG filter for 128 Hz but applies it at 512 Hz; that design gives
  r -0.4, so the shipped data were not made that way.
- The envelope was cut at the same 5 s (script): trial start = Preprocessed sample 2560 = envelope sample 0. No
  information on the trigger source; one loudspeaker at 1.5 m adds ~4.4 ms (not corrected).

### 4.2 Filter delay and its effect on the TRF
- Group delay of the envelope filter: 367 / 137 / 101 / 92 / 103 / 115 ms at 1 / 2 / 3 / 4 / 6 / 8 Hz; the causal
  impulse response peaks at 70 ms, the causal + backward (zero-phase) one at 0 ms.
- Run 2, shipped envelope: low tier passes (mean r 0.0201, 15/18 above the circular-shift null, coherence 17/18),
  grand GFP peak 109 ms with a second lobe at about -50 ms; per condition the TRF peak sits at negative lags for MC
  (-141 ms), SD (-125 ms) and SF (-109 ms) (MD/MF +94 ms).
- Run 2, zero-phase: mean r 0.0228, 17/18, coherence 17/18; GFP peaks at ~90 and ~260 ms; music peak 266 ms,
  speech 172 ms.
- Per-subject GFP peak (from -150 ms): shipped median 94 ms, zero-phase 141 ms; difference median **+102 ms** (IQR
  -12..+156), the size of the filter's group delay in the 2-8 Hz band.
- Template offsets vs accou2023 (0.5-8 Hz): shipped -68.7 ms [-82.8, +12.9], zero-phase -72.7 ms [-83.2, -7.7]:
  insensitive to the 0.1-s change, so not used (coarse and template-sensitive at 0.5-8 Hz).

![Envelope filter and TRFs](envelope_phase.png)
*A: group delay of the shipped envelope filter (~90-140 ms over 2-8 Hz); B: its impulse response, causal (red, peak
70 ms) and with the backward pass (blue, centred on 0); C: grand 0.5-8 Hz TRF GFP of run 2 with the shipped (red) and
zero-phase (blue) envelope; D: per condition. Look at the shipped curves' lobe before 0 ms and the zero-phase peaks
moved ~0.1 s later, with most of the energy after 0.*

![Run-2 validation, shipped envelope](validation_shipped.png)
*Run-2 validation with the shipped envelope: per-subject r vs null, grand TRF and GFP, coherence: look at the TRF
lobe at about -50 ms and the main peak at ~110 ms.*

![Run-2 validation, zero-phase envelope](validation_zero_phase.png)
*The same with the zero-phase envelope (the default): look at higher r (17/18 above the null) and the TRF peaks at
~90 and ~260 ms; a smaller lobe remains at about -60 ms.*

## 5. Alternatives considered
- **Shipped envelope as published**: kept as `envelope_phase="shipped"`; as the default it puts TRF peaks at negative
  lags against the zero-phase-filtered Preprocessed EEG.
- **Using the authors' Processed EEG** (causally filtered like the envelope, so matched): rejected; it is more
  processed (0.5-8 Hz, 128 Hz), and the adaptor stores the least processed EEG.
- **Shifting the envelope by a constant ~0.1 s**: rejected; the group delay depends on frequency (92-367 ms), so a
  constant shift would not undo it; the backward pass does, exactly.
- **Brain-based onset estimate**: not needed; the delay is a documented processing step.

## 6. Decision
- Default `envelope_phase="zero_phase"` (the authors' Butterworth applied backwards at 128 Hz to the shipped
  envelope; net |H|^2, zero-phase); `envelope_phase="shipped"` gives the envelope as published. Trial start =
  Preprocessed sample 2560; the adaptor stores 65 s of EEG (5-70 s) and the 60-s envelope; no drift (not measurable).
- Decided by the user 2026-11-29 (notes §8, §10); grade **medium** (authors' epochs, trigger source unknown, a
  documented processing delay removed without any brain-based estimate).

## 7. Caveats
- The zero-phase filter is acausal: it spreads each response over roughly +-0.1 s, so some TRF energy appears before
  0 ms (the lobe at about -60 ms in the zero-phase TRF). notes §9 says "nothing large at negative lags"; the lobe is
  about half the main peak in the GFP, consistent with the acausal filter, not with an onset error.
- The backward pass leaves a filter transient in the last ~1 s of each 60-s envelope.
- The trigger-to-sound timing of the authors' epochs is unknown and cannot be checked (no audio, no triggers); the
  0.5-8 Hz template offsets do not resolve 0.1 s here.
- The shipped-envelope standardised copy is deleted; its numbers come from its saved validation. The time-base
  scripts were not rerun for this report (their inputs S1-S3 and Processed are still in `tmp/review/simon2024/`).
- No licence is stated on the Zenodo record (notes §1).
