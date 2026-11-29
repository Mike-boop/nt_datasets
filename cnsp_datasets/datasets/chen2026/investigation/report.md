# chen2026: trigger fit and EEG-estimated sound latency, option B (2026-11-22/23)

**Sign convention.** Latency = how long after the playback request t0 the sound starts in the EEG (> 0: later); the
onset is t0 + latency. Drift > 0 = the sound slides later through the chapter (audio stretched in EEG time). DNN
offsets (`dnn_offsets.py`) are negative when the EEG is late; in `docs/VALIDATION.md` terms (d > 0 = response later
than the reference) they flip sign.

**Summary.** Passive Listening (8 listeners, 281 chapters) has software triggers only. A fit of the replayed
ROWS/ROWE triggers to the reader's json timeline gives the playback-request time t0 per chapter (residual SD
1.9-4.4 ms), but the sound starts ~0.5 s later, by an amount that varies by listener (504-583 ms) and occasionally by
chapter (8 chapters 0.1-1.0 s later). The latency was estimated from the EEG (listener-specific decoder, DNN as a
second estimator). Default `latency="option_b"`: the listener median, except 39 chapters whose estimate deviates by
> max(40 ms, 3 SE) (`alignment/onsets_optionB.csv`). The EEG drift estimate (+16 ppm) is logged, not applied. Grade
poor.

## 1. Question
`experiment_listen.py` sends `CHxx`, starts `sd.play()` in a thread, stamps `global_start_time`, then replays the
reader's ROWS/ROWE timeline on the presentation-PC clock. The triggers therefore mark the playback *request*, and the
audio output latency is invisible to them. Is t0 usable, how late is the sound, is that constant, and is there drift
between the sound card and the EGI amplifier?

## 2. Data
- Download (Science Data Bank, PL; 8 listeners × 27 Little Prince + 8-9 Garnett Dream chapters, EGI 128 ch,
  1000 Hz) and the audio (Hugging Face `moriartyJM/ChineseEEG-2_audio`, 12 kHz; listeners 01-04 reader f1, 05-08 m1).
- Analysis caches (`alignment/prep_cache.py`): decoder input 129 ch, average reference, 1-8 Hz, 50 Hz; DNN input via
  the accou2023 classifier's steps at 128 Hz. Raw data deleted by the user (on the NHR vault); results and figures
  kept in `tmp/review/chen2026/`.
- Pilot standardisation and validation: sub-01, 02, 05 (105 trials, 9.2 h), per-chapter vs trigger-only timing.

## 3. Method
All scripts in `alignment/` (README there: run order, environment variables, outputs); `python -I <script> --help`.
1. t0: `t0_table.py` (robust matcher: mode of EEG-json ROWS differences, inliers within 30 ms, fit
   t0 + (1 + d)·a); checked by `trigger_fit.py` (all 281 t0 within 0.005 ms of `timing.csv`).
2. Decoder latency: `decoder_scan.py <sub>`: ridge backward decoder (EEG lags 0-240 ms) trained leave-one-chapter-out,
   held-out r vs latency 0-4 s (20 ms grid, parabolic peak), z against 10 mismatched envelopes, jackknife SE,
   odd/even 30-s halves.
3. DNN latency: `dnn_scan.py <sub>` (accou2023 `fs128_1020-64_broadband`, -0.5..4 s, 5 mismatched nulls);
   `analyse_timing.py`, `timing_overview.py`; z >= 2 reclassification and extended search (-1..+8 s):
   `reclassify_z2.py`, `ext_scan.py`, `timing_v2.py`; table: `make_timing_csv.py`; logs: `make_logs.py`
   (`onsets_optionB.csv`, `drift.csv`).
4. Drift: Theil-Sen over 30-s window peaks per listener, pooled; method checked by `inject_drift.py` (known drift
   injected into held-out EEG) and `joint_fit_synth*.py` (synthetic test of `align/scan.py:joint_fit`).
5. Timing rules compared on held-out halves (latency from odd 30-s blocks, decoder r on even ones and vice versa):
   `timing_compare.py <WORK> <out>`.
6. Figure of the adopted onsets from the repo table: `python -I
   data_campaign/scripts/investigation/chen2026_optionb_plot.py <png>`.

## 4. Results
### 4.1 t0 from the triggers
- Every heard chapter matched its json chapter (except sub-05 LP 14 and LP 27, whose EEG is not in the release);
  residual SD 1.9-4.4 ms (~3.3 ms jitter per event, threaded zmq/TCP). `CHxx` precedes t0 by 22-191 ms (wav loading)
  and is sometimes missing or mis-numbered, so it is not used.
- Trigger slope |d| ≤ 6 ppm for chapters > 2 min: expected by construction (scheduling and stamps share one clock),
  so the triggers cannot measure sound-card drift.

### 4.2 The sound starts ~0.5 s after t0, per listener, sometimes per chapter
- Listener medians (z ≥ 2 passes): 506, 583, 546, 547, 511, 503, 508, 507 ms (sub-01..08); robust SD within a listener
  14-61 ms. The same wav gives different latencies in different listeners, so it is the playback side
  (`sd.play()` per call).
- 8 chapters start 0.1-1.0 s later with a single clean decoder peak (e.g. sub-01 GD 9 1194 ms, sub-03 LP 9 1565 ms,
  sub-07 GD 1 917 ms); a constant 0.5 s would misplace them by up to 1 s.
- Rule counts (281 chapters): 157 decoder z ≥ 5, 47 decoder z ≥ 2, 3 decoder rescans, 9 DNN, 65 listener median.
- Absolute level: DNN - decoder = -7 ms (sub-05, 19 chapters, MAD 5 ms), +6 ms (sub-07); pilot DNN offset vs
  accou2023 +13.6 ms (per-chapter) / +7.9 ms (trigger-only), CIs over 3 subjects ±100-150 ms: the absolute onset
  matches the accou2023 convention to ~10 ms where measurable.

![Decoder curves sub-01](decoder_curves_sub-01.png)
*Held-out decoder r against latency after t0 for every chapter of sub-01 (red: estimate; grey: weak): look at the
sharp single peaks near 0.5 s and GD 9 at 1.19 s, a clean late chapter, not noise.*

![Option B onsets](optionb_onsets.png)
*Per listener and chapter: the EEG estimate (± SE), the listener median (dashed) and the chapters that keep their own
value under option B (orange): look at the 39 own-value chapters, mostly the large outliers, while the rest sit within
tens of ms of the median.*

### 4.3 Which rule: held-out halves
- Mean held-out r over chapters: option B 0.113, per-chapter z ≥ 2 rule 0.110, listener median 0.107, constant 0.5 s
  0.094, trigger only (t0) -0.008. Option B ahead in 6/8 listeners (the per-chapter rule in sub-01 and sub-05); per
  chapter the z ≥ 2 rule beats the median in 107 chapters and loses in 109.
- Forward TRFs (from `timing_compare.py`, figure `trf.png`, not kept): trigger-only timing puts the response at
  +0.6-0.7 s; every latency-corrected timing gives peaks at ~+100 and ~+220 ms.

![Latency, drift and held-out r](latency_drift_heldout.png)
*Left: v1 per-chapter latencies per listener (log scale; bar = median); middle: pooled drift per listener (joint_fit
and Theil-Sen, 95% CI); right: held-out r with the per-chapter, listener-median and constant-500 ms timings (v1): look
at the CIs of the drift including 0 for most listeners, and the large gain of any latency over a constant.*

### 4.4 Drift: small, not reliable
- Per listener Theil-Sen -4..+22 ppm (sub-02 uninformative, +144); every 95% CI includes 0; sub-05 +1 [-8, +12] and
  sub-08 -3 [-15, +15] sit at 0, which a single playback-device drift would not do. Median +16 ppm; joint_fit pool
  +16.5 ± 3.2 ppm (without sub-05; joint_fit is biased towards 0 on synthetic data). Effect ≤ ~20 ms at the end of the
  longest (20 min) chapter, ~4 ms in a median 4.3-min chapter. Injected drifts of ±50 ppm are recovered within 0-6 ppm.

### 4.5 Validation (pilot, sub-01, 02, 05)
| timing | low: mean r | subjects sig. | TRF peaks | validator offset MAD |
|---|---|---|---|---|
| per-chapter (`latency="chapter"`) | 0.0156 | 3/3 | ~120, 234 ms | 44 ms |
| trigger-only (`listener_median`) | 0.0116 | 2/3 | ~140, 250 ms | 88 ms |
- The mlr "pass" is a ~10 ms ripple at all lags (stimulus-locked hum), not a response; tier low.

![DNN offset of the pilot](dnn_offsets.png)
*DNN lag scans pooled over the three pilot listeners with per-chapter and trigger-only (listener median) onsets, and
the offsets with CIs over subjects: look at both curves peaking near 0 ms (absolute level consistent with accou2023)
and the wide subject CIs.*

## 5. Alternatives considered
(User, 2026-11-23.)
- **(A) per-chapter latency for every strong chapter** (`latency="chapter"`): differs from B by < 75 ms (mostly
  < 40 ms); helps on held-out halves only in sub-01, 04, 06; adds per-chapter noise elsewhere.
- **(C) one latency per listener** (`latency="listener_median"`): misplaces the late chapters by up to 1 s.
- **A dataset constant of 0.5 s** or **t0 alone**: held-out r 0.094 / -0.008.
- **Fallback to the dataset median** (~510 ms) for weak chapters: rejected for the listener median (listener-specific
  latency).
- **Drift correction of +16 ppm**: not applied (CIs include 0; listeners at 0).
- **Excluding sub-02** (weak, 21 chapters on the fallback) or sub-01 GD 6 (no tracking): kept with fallback timing.

## 6. Decision
- Default `latency="option_b"`: onset = t0 + listener median, or the chapter's own estimate where it deviates by
  > max(40 ms, 3 SE) (39/281 chapters: 01 10, 02 4, 03 6, 04 4, 05 1, 06 7, 07 6, 08 1); every onset logged in
  `alignment/onsets_optionB.csv`. `alignment_method` `dnn` for own-value chapters, `sw_trigger` (t0 + EEG-derived
  listener median) otherwise. `latency="chapter"` and `"listener_median"` remain options. User 2026-11-23.
- Drift: `drift_ppm=0` by default; the +16 ppm estimate is in the provenance (`drift_ppm`) and in `alignment/drift.csv`;
  passing `drift_ppm=16` applies it in one quintic-spline crop.
- Grade **poor** (software triggers; the latency of every chapter is EEG-derived).

## 7. Caveats
- Circular: latencies come from the same EEG the validation models; per-chapter timing raises the pilot r by ~35%, part
  of it circular. The held-out halves test is the non-circular check, and is conservative for per-chapter values
  (half-data estimates are noisier).
- The absolute level assumes the response sits inside the decoder's 0-240 ms lag window: good to ~±50 ms per
  listener; weak listeners (sub-02) are anchored by their training shift.
- Every chapter, even those on the listener median, carries an EEG-derived latency; nothing hardware-based measures the
  sound onset.
- Missing in this repository (deleted with the scratch folder or never kept): the `timing_compare` outputs (held-out
  table per listener, `trf.png`); the numbers above are from `notes.md` section 6e. The full-run validation (all 8
  listeners) has not been done; `tmp/review/chen2026/run2` holds no validation.
- Figure `latency_drift_heldout.png` shows the v1 rule (z ≥ 5); the adopted latencies are the v2 (z ≥ 2) / option B
  values of `optionb_onsets.png`.
