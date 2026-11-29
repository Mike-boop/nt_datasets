# rotaru2026: sound-card pulse bursts for onset and drift, and 12 playback stalls split into runs (2026-11-24, written up 2026-11-29)

**Sign convention.** Drift: > 0 = the BioSemi clock runs fast relative to the sound card (the burst interval is
longer than 1024 EEG samples). Stall: burst interval minus 1 s (> 0: the audio paused). Offsets against reference
datasets as in `docs/VALIDATION.md` (> 0 = the response comes later than the reference's); DNN offsets have the
opposite sign (negative = EEG late).

**Summary.** No onset marker or audio copy is shipped beyond the BioSemi Status channel, where the playback software
wrote a ~0.5-s pulse burst at the start of **every 1-s audio buffer** on a spare channel of the stimulus sound card.
The adaptor derives onset and drift from these bursts (hardware): a common slope per trial, **+6.0 ppm** median
(4.4-6.9 per trial), residual **0.25-0.30 ms** SD (the 1/1024 s quantisation floor). In **12 of 118 trials** one burst
interval is long: **9 stalls of ~12.5 ms** (audio s 236-412) and **3 of ~2 ms**; the adaptor splits these trials into
playback runs (one onset per run, the common slope), drops the EEG during the stall and keeps the stimulus
continuous. The run-2 validation, on the current adaptor, passes the low tier (9/11) and the 30-60 Hz tier (Pa
~30 ms); the 30-250 Hz offset against accou2023 is **+4.8 ms (CI 2.9-6.2)**, the DNN offset -9.7 ms (two talkers,
loudspeakers 1.4 m away). Grade good. The stimulus heard in CLA/psCLA differs from the stored wavs by unknown
feedback gains (fidelity, not timing).

## 1. Question
1. How should the trial onset and clock drift be obtained when the only markers are per-second bursts from the
   sound card?
2. Some burst intervals are not 1 s: are these playback stalls, and how should a trial with a stall be aligned?

## 2. Data
- Zenodo 20442638 (11 shared participants, 12 sessions, 122 BDFs, 118 standardised; 1024 Hz BioSemi, Status bit 0 =
  bursts); the archive copy was used, then deleted. Explorer logs in `tmp/review/rotaru2026/` (`survey.json`,
  `burst_jitter.log` (19 trials), `interval_scan.log` (118 trials), `stalls.log`).
- Run-2 copy (118 trials, 14.4 h; pruned after validation) and its validation `run2/validation` (current adaptor:
  common slope, 1-sample stall threshold; run2-validation worktree, retiered at `3cf81a8`).
- DNN offsets on the November copy, OL-CAL trials (7 subjects, 27 trials): `dnn_offsets/offsets.json`.

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (`rotaru2026_*.py`, moved from `tmp/review/scripts/rotaru2026/`
and `tmp/review/scripts/rotaru2026_*.py`, paths via `paths.R`; they read the deleted download).
1. Bursts per BDF (count, spacing, first-to-last drift): `rotaru2026_survey.py`.
2. Intervals more than 1 sample off 1 s: `rotaru2026_interval_scan.py`; stall jump against the first run's grid:
   `rotaru2026_stalls.py` (written against the pre-review `_runs`, one line per run); grid-fit residual and per-run
   drift: `rotaru2026_burst_jitter.py`; adaptor output vs the stored trial: `rotaru2026_check_adaptor.py`.
3. Figure from the saved logs: `python -I data_campaign/scripts/investigation/rotaru2026_bursts_plot.py`.
4. Envelope check of the authors' `stim_raw` vs the wavs (feedback gains): `rotaru2026_stimraw_env.py`; SparrKULee
   overlap: `rotaru2026_overlap_sparrkulee.py`.
5. Validation (`cnsp_datasets.validate`, average reference; run 2), attention (`rotaru2026_attention.py`), DNN offset
   (`rotaru2026_dnn_wrap.py` -> `data_campaign/scripts/dnn_offsets.py`, accou2023 classifier).

## 4. Results
### 4.1 Bursts: onset, drift, jitter
- Every trial has bursts covering its full 480 s (300 s OL-CAL) with no repeated second; burst k marks audio second
  k, the first burst wav sample 0 (consistent with the authors' `stim_raw`, which matches the wav at lag 0).
- Drift sound card vs BioSemi: **+6.0 ppm** median, 4.4-6.9 ppm per trial in every participant (~3 ms over a
  trial); the first-to-last estimate of the survey is quantised to ~2 ppm.
- Grid-fit residual SD **0.25-0.30 ms**, max 0.6 ms (19 trials): the 1/1024 s quantisation (0.28 ms); stored per
  trial as `jitter_ms`.

### 4.2 Playback stalls
- 9 trials with a **+11.9..+13.1 ms** jump at audio s 236-412 (sub-06 t2, t5; sub-09 ses-01 t4; sub-09 ses-02 t8,
  t9, t11; sub-12 t9; sub-17 t9; sub-19 t13), 3 with one 2-sample (~2 ms) interval (sub-09 ses-01 t5 at s 431 and
  t8 at s 321; sub-17 t8 at s 447). No burst arrives early.
- Fitted per run, short tail runs gave noisy drifts (0.0, 0.45, 2.49 ppm, <= ~0.4 ms), and a > 2-sample threshold
  absorbed the 2-ms stalls as 7.4 / 11.5 / 8.1 ppm (<= ~1 ms): hence the adaptor's common slope and 1-sample
  threshold. Single-run trials are unchanged by that review (sub-13 t13 identical within 1e-9 V).
- The adaptor cuts each run with one spline resample onto the audio clock and concatenates the runs (MNE `BAD
  boundary` / `EDGE boundary` annotations at the joins; `n_playback_runs`, `run_start_s` in the sidecar).

![Bursts](bursts.png)
*A: first-to-last burst drift per BDF by participant (red: trials with a stall, whose value includes the jump;
sub-16 trial 8 is off scale from a burst blip the adaptor ignores): look at the common ~6 ppm. B: every interval
more than 1 sample off 1 s: look at the 9 jumps of ~12-14 ms and 3 of ~2 ms, all mid-trial. C: grid-fit residual SD
of 19 trials at the 1/1024 s quantisation line.*

### 4.3 Validation of the current adaptor (run 2)
- low: mean r 0.021 (median 0.019), 9/11 subjects above the null, p_circ 0.02; TRF peaks ~30 and ~190 ms.
- mlr (30-60 Hz): SNR 1.13, p 0.0099, 4/11; brainstem (30-250 Hz): SNR 1.04, p 0.18, fail. Coherence and
  high-frequency coherence pass. Tier **mlr**.
- Offset vs accou2023: 30-250 Hz **+4.8 ms (CI 2.9-6.2)** (the ~4 ms acoustic path from loudspeakers at 1.4 m
  fits); 0.5-8 Hz -0.2 ms (CI -57..+84; uninformative).
- Attention (November copy, 3 s after each switch skipped): attended r 0.023 vs ignored 0.013, 11/12 sessions,
  Wilcoxon p 0.0015; lag sweep peak 0 ms.
- DNN (OL-CAL): **-9.7 ms (CI -12.8..-7.3)**, subjects -17..-5 ms; typical for two competing talkers
  (geirnaert2025 -10.2 ms).

![Run-2 validation](validation_run2.png)
*Run-2 validation: per-subject scores vs the circular-shift null, the 0.5-8 Hz TRF, the 30-60 / 30-250 Hz GFP and
coherence: look at the 30-60 Hz peak at ~20-40 ms above the null and nothing before 0 ms.*

![DNN offset](dnn_offsets.png)
*DNN match-mismatch lag scan pooled over 7 subjects (left) and the offset with its CI (right): look at the single
sharp peak just below 0 (-9.7 ms), a two-talker value, not a timing error.*

## 5. Alternatives considered
- **One onset per trial, ignoring stalls**: rejected; everything after a 12.5-ms stall would be late by 12.5 ms.
- **One line per run** (separate drift per run): rejected in review (noisy drift on short tail runs).
- **Absorbing small stalls into the drift** (> 2-sample threshold): rejected (7-12 ppm fake drift).
- **Applying the DNN offset**: not done (brain-based; consistent with two talkers and the acoustic path).

## 6. Decision
- Default: bursts -> one common drift per trial and one onset per playback run, EEG resampled onto the audio clock
  per run and concatenated, stall EEG dropped, stimulus continuous; `drift_ppm`, `jitter_ms`, `n_playback_runs`,
  `run_start_s` in the sidecar. No option undoes it (the bursts are the only timing). Acoustic path ~4 ms and DNN
  offset documented, not applied.
- Hardware correction on by default (user rule, hardware corrections default on); the single-run vs per-run
  refinements from the review (2026-11-24, notes §6); grade **good** accepted by the user 2026-11-24.

## 7. Caveats
- No audio copy in the EEG: that the bursts follow the audio rests on the paper (sound-card channel) and the
  authors' `stim_raw` matching at lag 0; the validation (30-60 Hz pass, offset +4.8 ms) is consistent.
- The stall evidence is the explorer logs (the download is deleted, the run-2 copy pruned, its standardise log
  empty); the per-trial drift and run starts of run 2 were not re-read. `rotaru2026_stalls.py` uses the old `_runs`
  signature and does not run against the current adaptor.
- CLA / psCLA: the stored wavs lack the per-second feedback gains (+-6 dB); stimulus fidelity, not timing.
- Possible stimulus and participant overlap with rotaru2024 (same lab; 10 SparrKULee podcasts in both).
