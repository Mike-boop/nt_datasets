# fuglsang2020: per-listener masker delays from the triggers, and the target-trigger timing (2026-11-24, written up 2026-11-29)

**Sign convention.** Offsets as in `docs/VALIDATION.md`: per-subject best stimulus shift d > 0 = the response comes
later than the stated onset implies (the onset is early). End-trigger error: trial-end trigger minus the end of the
target envelope (< 0: the trigger comes before the envelope ends). Masker delay: masker onset minus target onset.

**Summary.** The release ships no audio, only 512 Hz envelopes, and no documentation of how the triggers were
generated. Onsets are the target-onset triggers as shipped. Two timing facts were reconstructed from the triggers:
(1) the trial-end trigger comes a constant **-11.7 ms (SD 1.2)** before the target envelope ends, with **0 ppm**
slope over 2112 trials, so there is no drift between trigger clock and EEG; (2) in the 1408 two-talker trials the
masker starts **3.0-5.0 s** after the target (drawn per listener and trial), and the masker trigger interval equals the
shipped masker `t[0]` to the sample in every trial. The same masker content is heard by different listeners at
different delays, so each masker is stored per listener with its delay built in (zero-padded from trial onset;
`masker_delay_s`). The EEG confirms both: target lag sweep +0.7 ms (subject median), ignored-stream lag sweep
**-1.7 ms** (IQR -16..+17), attended > ignored in 39/44. Ear-EEG passes the low tier only. Grade medium.

## 1. Question
1. The masker envelopes start at `t[0]` = 3-5 s: is that delay real, per listener, and how should a shared masker
   be stored?
2. With undocumented trigger generation and no audio copy, are the target triggers consistent (drift, latency)?

## 2. Data
- Zenodo 3618205 (`ds-eeg-snhl`, 44 participants, 48 trials each, BioSemi 64 + EXG at 512 Hz; envelopes in
  `derivatives/stimuli`); download deleted. Explorer outputs in `tmp/review/fuglsang2020/` (`timing_table.csv`,
  `canonical.csv`, `bdf_check/`, `figures/`, `validation_full/`).
- Run-2 copy (3024 trials: 2112 scalp + 912 ear-EEG; pruned) and its validations `run2/validation` (scalp) and
  `run2/validation_ear` (validator commit `226563b`, retiered at `3cf81a8`).

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (`fuglsang2020_*.py`, moved from
`tmp/review/scripts/fuglsang2020/`, paths via `paths.R`, `FlatSourceV1` -> `open_source`; they read the deleted
download or standardised copy).
1. Status channel vs events.tsv for all 45 BDFs: `fuglsang2020_bdf_check.py`.
2. Per trial: trigger samples (target, masker, end) vs envelope lengths and masker `t[0]`:
   `fuglsang2020_timing_table.py`; figure:
   `python -I data_campaign/scripts/investigation/fuglsang2020_timing_plot.py` (Theil-Sen of the end error vs
   trial length).
3. Masker content groups (normalised cross-correlation of the no-CamEQ envelopes, first 20 s, +-6 s, r > 0.95) and
   the shared-segment table: `fuglsang2020_canonical.py`; delay figure: `fuglsang2020_masker_delay_fig.py`.
4. Validation per montage, condition and stream (attended target, ignored masker with its per-listener delay), lag
   sweep +-0.5 s: `fuglsang2020_validate_fug.py`, `fuglsang2020_summarise.py`; run 2: `cnsp_datasets.validate`.
5. Audio recovery attempt from fuglsang2018 (failed): `fuglsang2020_match_audio.py`, `..._match_audio_lf.py`,
   `..._match_chunks.py`.

## 4. Results
### 4.1 Triggers
- Every events.tsv `STATUS` row equals a Status transition at `sample - 1` in all 45 files.
- End trigger - envelope end: **-11.7 ms** median (6 samples in 65% of trials, 7 in 27%, 5 in 7%; range 5-13),
  SD 1.2 ms; Theil-Sen slope vs trial length (50-57 s) **0.0 ppm**, per participant also 0. Either a 12-ms
  onset-trigger latency or an early end trigger; fuglsang2018 shows the same pattern (3-4 samples). Not corrected.
- Masker trigger - target trigger = shipped masker `t[0]` exactly (max deviation 0 ms) in all 1408 trials.

![Trigger timing](timing.png)
*A: end-trigger error vs trial length for 2112 trials with the Theil-Sen line: look at the flat -11.7 ms band (no
drift). B: masker trigger interval minus the shipped masker `t[0]`: look at exactly zero across the whole 3-5 s
range, i.e. `t[0]` was derived from the triggers.*

### 4.2 Masker delays are per listener
- Delays uniform 3.0-5.0 s, drawn per listener and trial; one masker segment heard by all 44 listeners sits at 44
  different delays, and aligned on its own first sample the envelopes agree to +-1 sample (589 content groups, 79
  heard by more than one listener; `shared_segments.csv`).

![Masker delays](masker_delay_per_subject.png)
*Top: masker delay per participant and trial; middle: one masker segment for all 44 listeners on the trial axis
(delay built in); bottom: the same envelopes aligned on their first sample: look at the staircase in the middle
panel vanishing in the bottom one, so the delay is per listener and the content is identical.*

### 4.3 The EEG agrees
- Scalp, target (44 participants): low mean r 0.058, 44/44; TRF peak 172 ms; subject-median offset **+0.7 ms**
  (IQR -2..+3). Single-talker +0.5 ms, two-talker -0.1 ms.
- Ignored masker (per-listener delay built in): r 0.023, 30/44; TRF peak 141 ms; subject-median offset **-1.7 ms**
  (IQR -16..+17), nothing at negative lags. A delay wrong by the 3-5 s jitter would leave no peak within +-0.5 s.
- Attended > ignored in **39/44** (Wilcoxon p 1.4e-10; hi 19/22, nh 20/22).
- mlr 30-60 Hz: SNR 1.89, p 0.0099, 34/44, peaks ~27 / 40 ms. Ear-EEG (19): low pass, mlr fail.
- Run 2 (scalp): low r 0.058 (44/44), mlr SNR 1.89 (34/44), 30-250 Hz SNR 1.16 (9/44), coherence pass; offset vs
  accou2023 30-250 Hz **+4.8 ms (CI 3.6-5.6)**, 0.5-8 Hz +28.7 ms (CI 21-36). Ear-EEG run 2: low r 0.041, 18/19,
  TRF peak 94 ms; mlr fail.

![Attended vs ignored](attended_vs_ignored_lag.png)
*Left: attended vs ignored stream r per participant (two-talker trials); right: per-subject best shift of the
attended target and of the ignored masker: look at both clusters centred on 0 ms.*

![Run-2 validation](validation_run2.png)
*Run-2 scalp validation: scores, 0.5-8 Hz TRF (peak ~180 ms), 30-60 / 30-250 Hz GFP and coherence: look at the
30-60 Hz peaks at ~27/40 ms and the 30-250 Hz curve rising only at ~15 ms into the same peaks (no wave V).*

## 5. Alternatives considered
- **One masker file per content group, delay applied at use**: ~0.06 GB instead of ~0.56 GB, but the CamEQ versions
  are per listener anyway and users would have to apply the delay; rejected (user, 2026-11-24).
- **Masker from its own trigger without padding** (stream starting at the masker onset): rejected; sample 0 of
  every stream = target onset keeps trials self-contained.
- **Correcting the 11.7-ms end-trigger offset at the onset**: not done; it is unknown whether the onset or the end
  trigger is off, and the EEG lag sweep puts the target at +0.7 ms.
- **Audio from fuglsang2018**: the 2020 audiobooks are not in that release (pause-robust chunk match: none of 982
  chunks > 0.95; positive control 0.993); shipped envelopes are the stimulus.

## 6. Decision
- Default: onset = target trigger (`sample - 1`), trial length = target envelope length; target envelope as
  presented (CamEQ for hi listeners, plus `envelope-no-cameq`); masker per listener and trial (`subXXX-masker-mNNN`)
  zero-padded from trial onset to its trigger-derived `t[0]`, not cut at the trial end; `masker_delay_s`,
  `target_segment` / `masker_segment` in the sidecar; `alignment_method` `sw_trigger`, `trigger_type` `unknown`,
  `drift_ppm` 0, `jitter_ms` 1.2. No option removes the padding.
- Masker storage decided by the user 2026-11-24 (notes §6b, §7); grade **medium** (trigger generation unknown, no
  audio copy; EEG confirms).

## 7. Caveats
- Trigger generation is undocumented; the constant 11.7 ms cannot be attributed to the onset or the end; insert-phone
  tube delay unknown.
- The lag sweeps are brain-based and confirmatory only. The ignored-stream sweep ran on the November standardised
  copy, not on run 2.
- Run 2 retiers the scalp data as `brainstem`, but notes §9 record `mlr`: the 30-250 Hz pass is MLR leakage into
  the window, and the feature is a 512 Hz envelope, not the rectified waveform. Tier not changed here.
- Run-2 ear-EEG is much stronger than in November (r 0.041, 18/19 vs 0.015, 7/19); the settings differ (bad-channel
  interpolation, validator commit), and the cause is not investigated.
- Masker tails beyond the trial-end trigger: whether they were played is not documented.
