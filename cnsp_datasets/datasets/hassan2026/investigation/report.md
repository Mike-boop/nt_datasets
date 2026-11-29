# hassan2026: the 0.718 s DNN onset (2026-11-23, run-2 check 2026-11-28)

**Sign convention** (`docs/VALIDATION.md`, offset): d > 0 = the EEG response comes d later than expected (or than
the reference's), i.e. the stated onset is earlier than the sound. DNN offsets (`dnn_offsets.py`) have the opposite
sign: negative = EEG late. The DNN's -718 ms is d = +718 ms here.

**Summary.** The release times each trial only by software unix timestamps (LSL first EEG sample, per-device
playback start). Taken at face value the EEG response peaks ~0.8 s late in every subject. The accou2023 DNN puts the
sound 0.718 s (95% CI ±1 ms) after the earliest playback timestamp, the same in all 16 subjects and for both talker
devices; the backward-model lag sweep agrees (~0.8 s, broad). The dataset is barely usable without it, so the
adaptor applies it by default (`onset="dnn"`; `onset="none"` = timestamps). Grade poor.

## 1. Question
1. MAESTRO ships per-trial EEG (500 Hz, ANT eego 32 ch) and six loudspeaker FLACs per trial, with unix timestamps:
   the EEG starts 1.7-5.7 s before the audio anchor (the authors' loader 0.1.2 ignores this and aligns sample 0 with
   sample 0, ~4.4 s off), and the three playback devices are stamped at 0 / +80 / +160 ms. Which timestamps
   describe the sound?
2. With the anchor onset, the validation is weak (5/16 subjects) and the TRF rises to the edge of the window: is
   there a latency between the playback request and the sound?

## 2. Data
- Download (Hugging Face `aspire-osu/maestro-eeg-dataset`), 16 subjects × 105 trials (100 evaluation + 5 training)
  of ~30 s; `explore/timing.csv` (all 1,680 trials); the Tobii scene-video microphone (subset).
- Standardised with both onsets (2026-11-23; dev adaptor) and the run-2 copy with the default
  (`tmp/review/hassan2026/run2/standardised`, `run2-validation` worktree commit `3cf81a8`); attended talker,
  average reference.
- Reference: accou2023 (the classifier's training data); validation templates accou2023 / fuglsang2018.

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (moved from `tmp/review/scripts/`, paths cleaned).
1. Timestamps: `python -I hassan2026_timing_table.py` (EEG first sample vs anchor, playback start per raw device id,
   amplifier vs host clock).
2. Scene-video microphone: `python -I hassan2026_mic_lags.py <out.csv> <subject>:<trials>` (envelope xcorr, then
   GCC-PHAT ±20 ms per stream).
3. Backward-model lag sweep (0.5-8 Hz, 64 Hz, decoder 0-250 ms, 5-fold CV, global shift -1..+2 s):
   `python -I hassan2026_lag_sweep.py <out> <subjects>`; figures `hassan2026_figs.py`.
4. DNN (accou2023 `fs128_1020-64_broadband`, ±1.5 s, all 1,600 evaluation trials):
   `python -I hassan2026_dnn.py <out> <standardised>` (uses `data_campaign/scripts/dnn_offsets.py`) and
   `hassan2026_dnn_analysis.py <out>`; once on the anchor onset and once on the corrected data.
5. Validation of both onsets: `data_campaign/scripts/standardise_validate.sh hassan2026 --first-attended`; run 2 on
   the default.

## 4. Results
### 4.1 Timestamps: the per-device stamps are not acoustic
- Playback stamps by raw device id: 6 at 0 ms, 5 at +81 ms (SD 24), 3 at +162 ms (SD 19), in all 16 subjects.
- Scene microphone: devices 1 and 2 sound together (dev2 - dev1 = -20..+26 ms over 12 trials, precision ~±15 ms),
  although their stamps always differ by ≥ 80 ms.
- Amplifier vs host clock: +6.8..+9.8 ppm (median 8.9; 0.27 ms over a trial), residual SD 1.6-1.8 ms: the LSL
  first-sample stamps are consistent to ~2 ms. Not corrected.

### 4.2 Lag sweep: the response comes ~0.8 s late
- Grand average peak **+797 ms** (r 0.042; r at 0 ms 0.006); per subject 562-1031 ms (median 797, IQR 750-859).
  Trials attended on device 1 and device 2 peak at the same shift (+797 ms each; r 0.041 / 0.036).

![Timing evidence](alignment_evidence.png)
*Left: backward-decoder r vs global stimulus shift (grand average, per attended device; ticks: subject peaks); middle:
playback timestamps per raw device; right: acoustic device-2 minus device-1 lag in the scene microphone (dashed: the
80 / 160 ms stamp gaps): look at the ~0.8 s peak for both devices and the acoustic lags near 0, not 80 ms.*

### 4.3 DNN: one constant, +0.718 s
- Pooled **-718.2 ms in DNN sign (95% CI over subjects -719.2..-717.1)**; attended on device 1 -718.4
  [-720.1, -716.8], device 2 -717.9 [-719.6, -716.5]: the devices differ by 0.5 ms, not 80.
- Per subject (trial bootstrap): S01 -717, S02 -715, S03 -705, S04 -703, S05 -719, S06 -720, S07 -718, S08 -717,
  S09 -720, S10 -717, S11 -721, S12 -723, S13 -720, S14 -719, S15 -721, S16 -718 ms; CIs ~±5-15 ms, S03/S04 upper
  CIs widened by a secondary peak. No subject differs reliably.
- Check on the corrected data: **+0.2 ms (95% CI -1.0..+1.4)**; device 1 +0.1, device 2 +0.3 ms.

![DNN at the anchor onset](dnn_offsets_shipped.png)
*DNN lag scans at the anchor onset: pooled per attended device (left), per subject (middle; orange: lag-sweep peaks)
and per-subject offsets with CIs (right): look at the sharp common peak at -718 ms in every subject.*

![DNN after the correction](dnn_offsets_corrected.png)
*The same after applying 0.718 s (the orange sweep markers are the uncorrected sweep's): look at the peak at 0 in
every subject.*

### 4.4 Validation with and without the correction
| onset | low: mean r | subjects sig. | p circ / mismatch | TRF peak | mlr / brainstem |
|---|---|---|---|---|---|
| anchor (`onset="none"`) | 0.0097 | 5/16 | 0.020 / 0.048 | 469 ms, rising to the window edge | fail / fail |
| DNN (`onset="dnn"`, default) | 0.0193 | 11/16 | 0.020 / 0.048 | 62.5 ms (P1 ~60, second peak ~230 ms) | fail / fail |
- Run 2 (default): mean r 0.0192, 12/16 significant, tier low; validator offset vs accou2023 (0.5-8 Hz GFP):
  -30 ms (95% CI -82..+41; median subject -20 ms), i.e. consistent with 0 after the correction; drift trend
  +3 ppm (CI -30..+20).

![Validation, anchor onset](validation_shipped_onset.png)
*Validation at the anchor onset: per-subject r against the circular-shift nulls and the 0.5-8 Hz TRF GFP: look at the
GFP rising only after ~200 ms and still climbing at 500 ms; the response lies outside the model window.*

![Validation, DNN onset](validation_dnn_onset.png)
*Validation with the 0.718 s onset: look at the TRF GFP peaks at ~60 and ~230 ms well above the null band and r above
the null in most subjects; mlr/brainstem stay at the null (software timing).*

## 5. Alternatives considered
- **The authors' per-device shift** (0 / 80 / 160 ms from the stamps): rejected; the microphone and the EEG (lag
  sweep, DNN per device) put devices 1 and 2 together.
- **Anchor onset without correction** (`onset="none"`): kept as the option; the response then lies ~0.7-0.8 s late,
  outside standard TRF windows (5/16 subjects significant).
- **The lag-sweep value (~0.8 s)**: rejected for the DNN's 0.718 s; the sweep's peaks are broad (15.6 ms steps,
  biased by the 0-250 ms decoder window), the DNN peak is sharp.
- **Per-subject or per-trial onsets**: no subject differs reliably; per-trial latency is not resolvable at 0.5-8 Hz in
  30-s trials.

## 6. Decision
- Default `onset="dnn"`: onset = anchor - EEG first sample + 0.718 s (`alignment_method` dnn, `onset_correction_s`);
  `onset="none"` uses the timestamps alone (`sw_trigger`). The amplifier-host drift (9 ppm) is logged, not corrected.
- User decisions 2026-11-23 (shared onset; brain-based correction applied by default when a dataset is unusable
  without it, rule now in `docs/ALIGNMENT.md`) and 2026-11-24 (grade accepted).
- Grade **poor** (onset estimated from the EEG; software unix-clock anchors).

## 7. Caveats
- Circular: 0.718 s is estimated from this EEG and checked on it (+0.2 ms after correction is consistent, not
  independent). Relative to accou2023's clean speech the DNN offset can include ~15 ms of speech-in-noise latency
  (MAESTRO: 4 talkers + 2 noise sources), so the sound may start up to ~15 ms before the applied onset.
- Whether the 0.718 s is audio output latency or a late LSL first-sample stamp cannot be told apart; only the sum
  matters for the alignment.
- Trial-to-trial jitter of the playback start is unknown (mlr/brainstem fail; validator per-trial offsets SD ~250 ms
  at 0.5-8 Hz are noise).
- With the corrected onset the last ~0.4 s of each 30-s stimulus has no EEG.
- No independent 1-15 Hz TRF match was run for this dataset (the run-2 0.5-8 Hz validator offset, -30 ms with a
  ±60 ms CI, is the only TRF-side check).
