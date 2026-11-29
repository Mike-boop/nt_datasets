# rotaru2024: stimulus mapping by conditionID, SparrKULee audio for 10 podcasts, and the stalled epochs (2026-11-24, written up 2026-11-29)

**Sign convention.** Decoder lag (backward model, envelope delayed against the reconstruction): > 0 = the EEG
response comes later than expected from the shipped epoch start, i.e. the sound started after the epoch onset (the
onset is early). Pulse-interval deviation: interval between the first two 1-s pulses minus 1 s (> 0: a late second
pulse). Audio offsets: position in the SparrKULee wav of the trial's sample 0.

**Summary.** The release ships 600-s EEG epochs and 128 Hz envelopes, no audio, and a `randomization` table whose rows
are **not in trial order** in 9 of 13 participants: read by row, 30 of 99 trials get the wrong podcast and attention
side. The adaptor maps each trial by `conditionID`; every podcast name then maps to exactly one of the 30 distinct
shipped envelopes (r > 0.999 within, < 0.03 between), and a backward decoder trained on the attended envelope
prefers it in **97/99 trials**. For **10 of the 30 podcasts** the audio was recovered from SparrKULee (accou2023):
one constant offset per podcast (18.000 or 17.964 s), **0 ppm**, residual <= 0.4 ms over 19-20 of 20 windows. The
timing is the authors' epochs (cut, presumably, on a 1-s sound-card pulse train), kept as shipped; the decoder
puts the 69 trials without a pulse anomaly at +3.8 ms (95% CI 0.8-7.0) but shows **12 trials misaligned**
(11 first-buffer stalls, +20-130 ms decaying through the trial; sub04 MovingTargetNoise2 about -1 s). These are
flagged (`timing_flag`), not corrected. Grade **poor** (weakest part); possible stimulus and listener overlap with
rotaru2026.

## 1. Question
1. Which podcast and which attended side belong to each EEG trial, given that `randomization` is not in trial order?
2. Can the dry audio be recovered (the release has only envelopes), and with what timing?
3. Are the shipped 600-s epochs aligned with the sound, given the 1-s pulse train in `RawData.Triggers` and its
   first-interval deviations?

## 2. Data
- Zenodo 11058711 v1 (13 participants, 99 trials of 600 s, 64-ch BioSemi preprocessed to 128 Hz, 1-40 Hz;
  `RawData.Triggers` at 8192 Hz); downloads deleted. Explorer results in `tmp/review/rotaru2024/` (`labels.log`,
  `env_clusters.*`, `names_by_cond.*`, `match_audio.*`, `stalls.*`, `grid.*`, `dec_*`, `aad_backward.json`,
  `attention.json`).
- SparrKULee (accou2023) `stimuli/eeg/podcast_N.npz` (48 kHz) for the audio match.
- Run-2 copy `tmp/review/rotaru2024/run2/standardised` (99 trials, 16.5 h; **envelopes only**, run without
  `sparrkulee_dir`) and its validation `run2/validation` (run2-validation worktree, retiered at commit `3cf81a8`).

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (`rotaru2024_*.py`, moved from `tmp/review/scripts/rotaru2024/`,
paths replaced by `paths.R`, the pre-v2 `FlatSourceV1` by `cnsp_datasets.reader.open_source`; most read the
deleted download).
1. Mapping: `rotaru2024_labels.py` (row order of `randomization` vs `conditionID` / `metadata`),
   `rotaru2024_env_clusters.py` (clusters of the 198 shipped envelopes), `rotaru2024_names_by_cond.py` (podcast
   name per cluster when mapped by `conditionID`).
2. Audio recovery: `rotaru2024_audio_env.py` (the authors' envelope recipe on SparrKULee and rotaru2026 wavs),
   `rotaru2024_match_audio.py` (10-s probes, then 10-s windows at 1/1024 s, Theil-Sen offset and drift),
   `rotaru2024_match_fig.py`.
3. Pulses: `rotaru2024_triggers.py`, `rotaru2024_grid.py` (pulse grid fit, drift, jitter), `rotaru2024_stalls.py`
   (first-interval deviation).
4. Backward decoder (64 ch average reference, 1-9 Hz, EEG lags 0-250 ms, ridge, leave-one-participant-out, trained
   on trials without deviation): `rotaru2024_dec_cut.py`, `rotaru2024_dec_rec.py` (reconstructions),
   `rotaru2024_dec_whole.py` (whole-trial lag scan +-1.2 s), `rotaru2024_dec_time.py` (100-s windows),
   `rotaru2024_dec_cut_groups.py` (pooled by deviation group), `rotaru2024_dec_lag.py`; per-trial table
   `cnsp_datasets/datasets/rotaru2024/alignment/decoder_lags.csv` (documentation only).
5. Labels: `rotaru2024_aad_backward.py` (attended vs ignored, backward, leave-one-trial-out),
   `rotaru2024_attention.py` (forward models).
6. Validation of the run-2 copy: `python -I -m cnsp_datasets.validate <run2 standardised> --reference average`.

## 4. Results
### 4.1 Mapping by conditionID
- `randomization` rows are in another order than `data` / `conditionID` / `metadata` / `stimulus` in sub07, 09-16;
  by row index 30 of 99 trials get the wrong podcast and side.
- Mapped by `conditionID`: each of the 30 podcast names maps to exactly one of 30 envelope clusters (198
  envelopes; r > 0.999 within, < 0.03 between), and `initAttention` = `first_attended_side` in every trial.
- Backward decoder: r attended 0.055 vs ignored 0.009; attended > ignored in **97/99 trials**, all 13
  participants; 60-s window accuracy 0.77 (per participant 0.66-0.88). Forward models: attended > ignored in 9/13
  (0.020 vs 0.017, p 0.13), clearer under babble (MovingTargetNoise 10/11).

### 4.2 SparrKULee audio for 10 podcasts
- 10 of 30 podcasts match SparrKULee with **one constant offset**: podcast_24 / 25 / 20 / 28 / 23 / 19 from
  18.000 s, podcast_35 / 32 / 1 / 15 from 17.964 s; **0 ppm**; residual <= 0.4 ms (within one 1/1024 s step) in
  19-20 of 20 windows; window r 0.84-0.91 (the gap is our approximation of the authors' envelope).
- rotaru2026's wavs of the same titles are silence-trimmed: the offset steps at every trimmed pause (5-45 s over a
  trial). Not the played audio.

![Audio match](audio_match.png)
*A: shipped envelope vs the SparrKULee podcast_24 envelope from 18.0 s; B: per-window offset minus the constant for
the 10 matches: look at the flat lines within one 1/1024 s step (no drift); C: the rotaru2026 wavs drift away
stepwise (trimmed silences), so they cannot replace the audio.*

### 4.3 Pulse train and stalled epochs
- `RawData.Triggers`: 600-601 pulses per trial, jitter 0.035 ms (= 1/8192 s), grid drift -6.0 to -6.7 ppm (median
  -6.2) against the EEG; up to 45 spurious extra events per trial.
- First pulse interval off 1 s in 25 trials: +46.4/69.6/92.8/116 ms (multiples of one 1024-sample block at
  44.1 kHz; 11 trials, all sub04 and sub07) or -0.5..-23 ms (14 trials). Mid-trial net stalls only in sub04
  MovingVideo2 (+46 and +70 ms at 490/494 s).
- Decoder lag, pooled by group: no deviation (n 69) **+3.8 ms (95% CI 0.8-7.0)**; negative deviation (n 13)
  +0.7 ms (-4.8..7.1), i.e. fine as shipped; +46.4 ms (n 6) +34 ms (28-46); +69.6 ms (n 3) +43 ms; +92.8/+116 ms
  (n 2) +41 ms.
- Per 100-s window the stall trials start at or above the stall (sub07 FixedVideo1 / NoVisuals1 ~120-160 ms) and
  decay to ~10-30 ms by the end: the audio catches up while the pulse grid stays rigid, so a pulse-derived
  correction would be wrong.
- **sub04 MovingTargetNoise2** (normal pulse train): whole-trial lag **-994 ms** (z 6.4; halves -1002 / -987 ms):
  the epoch starts ~1 s into the audio.
- Most other single trials have z < 4; their whole-trial peaks scatter at +-0.5-1.5 s by chance.

![Decoder lag by group](dec_cut_groups.png)
*Pooled reconstruction-envelope correlation vs envelope delay, per first-interval deviation group: look at the
no-deviation and negative groups peaking at 0-4 ms and the positive-stall groups at +34..+43 ms (dotted: the
stall sizes).*

![Decoder lag over time](dec_time.png)
*Lag in 100-s windows for the deviation trials and four clean sub01 trials (red: what the pulse grid would
predict): look at the stall trials starting high and drifting back towards 0, unlike the rigid pulse prediction.*

![Whole-trial scan](dec_whole.png)
*Whole-trial decoder peak lag vs its z-score (blue: no deviation, red: positive, orange: negative): look at the
cluster near 0 and the isolated sub04 MovingTargetNoise2 (label sub04:5) at -1 s with z 6.4.*

### 4.4 Run-2 validation (envelopes)
- low: mean r 0.020 (median 0.018), 13/13 participants above the nulls, TRF peak 172 ms, jitter SD 108 ms / MAD
  24 ms, 1 offset at the search edge; coherence pass (13/13). mlr / brainstem not testable (40 Hz low-pass, 128 Hz).
  Tier low.

## 5. Alternatives considered
- **`randomization` by row index**: rejected (30 wrong trials; the envelope clusters and the decoder contradict it).
- **Correcting the stall trials from the pulses** (shift by the first-interval deviation, or a pulse-grid drift):
  rejected; the decoder shows the audio does not follow the pulses after a stall (decaying lag), and the -6 ppm
  grid drift (3.6 ms over 600 s) is recorded in the provenance (`pulse_grid_drift_ppm`) but not applied.
- **Brain-based shifts** for the 12 flagged trials (decoder lags, -1 s for sub04 MovingTargetNoise2): not applied
  (brain-based, single-trial SNR low; would need a per-trial stimulus cut). Users filter on `timing_flag`.
- **rotaru2026 wavs** as audio for the other 20 podcasts: rejected (silence-trimmed); a rebuild re-inserting the
  pauses at envelope-estimated splice points was not done.

## 6. Decision
- Default: the authors' 600-s epochs as shipped (`alignment_method` `onset_only`, no drift); trials numbered by BDF
  start time; stimulus and attended side mapped by `conditionID`; feature `envelope` (shipped) for all 30 podcasts,
  plus `audio` (the 600.02-s SparrKULee excerpt from the constant offset) for 10 podcasts when the adaptor gets
  `sparrkulee_dir`; `timing_flag` on the 11 positive-stall trials and sub04 MovingTargetNoise2;
  `pulse_grid_drift_ppm` recorded. No option corrects the flagged trials.
- Defaults accepted by the user 2026-11-24 (notes "Decisions"); grade **poor** (12 of 99 epochs misaligned,
  documented; the 87 unflagged trials alone would rate medium).

## 7. Caveats
- The epoch cut sample is not shipped; that the authors cut at the first pulse is an inference.
- The decoder lags are brain-based and estimated from the same data; per-trial values below z ~4 are not
  interpretable. The +3.8 ms of the clean trials includes the unknown insert-phone path.
- The run-2 copy was standardised **without** `sparrkulee_dir`, so it holds envelopes only; the SparrKULee-audio
  path (and its 30-60 Hz check: mlr SNR 1.08, fail, in the November validation) is not re-validated on run 2.
- Possible overlap with rotaru2026 (same lab, 10 shared SparrKULee podcasts, anonymised IDs): unresolved.
- `decoder_lags.csv` was assembled from the decoder outputs (`dec_whole.json`, `dec_cut.json`, `stalls.json`); the
  assembling snippet was not kept. The moved scripts read the deleted download.
