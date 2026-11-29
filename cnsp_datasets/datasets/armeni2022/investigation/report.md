# armeni2022: the restarted run 3 of sub-003 ses-008, its TextGrids, and the 0-ms stimulus artefact (2026-11-21/27, written up 2026-11-29)

**Sign convention.** Audio onset: sound (UADC003) minus the trial onset (shipped `wav_onset` or the measured one);
> 0 = the sound starts after the stated onset. Drift: > 0 = the MEG clock runs fast relative to the audio. TextGrid
shift: the word tier moved later by s; the best s says how far the words lead (< 0) or lag (> 0) the recorded sound.

**Summary.** The release's `wav_onset` events already include the authors' per-part audio delay (trigger +
`audiodelay.mat`, 50-114 ms) and agree with the recorded sound (UADC003) to **-0.3 +- 0.8 ms** (Theil-Sen onset,
196 story parts), with a constant **+5.73 +- 0.14 ppm** drift that the adaptor corrects. One recording departs:
in sub-003 ses-008 the script crashed in run 3 and was restarted; the restart has **no `wav_onset`** and the released
word annotations of that session are **shifted by one part** after the crash. The adaptor adds the restart with the
onset measured on UADC003 (2022.901 s) and takes the TextGrids of that session from sub-001 (same wavs, same
timings). New check 2026-11-29 on the standardised copy: the restarted trial's UADC003 matches 08_3.wav at
**+1 ms (r 0.98; every other session-8 wav r <= 0.08)**, as the other parts do (-2..+2 ms), and its TextGrid fits the
recorded sound like every other part (word-envelope peak at +20 ms; +10..+30 ms in all 14 trials of both
participants). The 30-250 Hz TRF has a narrow spike at ~0 ms (stimulus pick-up), outside the tier windows. Grade
good.

## 1. Question
1. sub-003 ses-008 run 3 has no onset event: can the restarted playback be placed from the audio channel, and is it
   the right wav?
2. The released word/phoneme annotations of that session start at the wrong parts after the crash: are TextGrids taken
   from another participant aligned with this participant's sound?
3. Is the sharp 30-250 Hz TRF peak at ~0 ms a response or an artefact?

## 2. Data
- Donders DSC_3011085.05_995_v1 (3 participants x 10 sessions, CTF-275, 1200 Hz, UADC003 = recorded audio);
  download deleted. UADC003 vs `wav_onset` table: `tmp/review/armeni2022/audio_lag.csv` (2026-11-21).
- Standardised copy `tmp/review/armeni2022/standardised` (2026-11-26, 593 trials, adaptor defaults: 1000 Hz, drift
  corrected, UADC003 kept as `misc`); the new check reads sub-003 and sub-001 ses-008 (7 story trials each).
- Run-2 validation `tmp/review/armeni2022/run2/validation` (sessions 1-3, story parts, 59 trials; run2-validation
  worktree, retiered at `3cf81a8`).

## 3. Method
Scripts in `data_campaign/scripts/investigation/`.
1. UADC003 vs shipped onsets, all sessions (raw CTF): 2-40 Hz envelope cross-correlation within +-1 s, then a
   Theil-Sen line through 10-s windows of the 70-250 Hz waveform (onset, drift): `armeni2022_audio_lag.py` (moved
   from `tmp/review/scripts/meg/armeni_audio_lag.py`, paths via `paths.R`; reads the deleted download).
2. Run 3 and TextGrids on the standardised copy (UADC003 already drift-corrected at 1000 Hz; 1-ms resolution):
   ```
   python -I data_campaign/scripts/investigation/armeni2022_run3_check.py <R>/armeni2022/standardised \
       <R>/armeni2022/investigation
   ```
   per story trial of sub-003 and sub-001 ses-008: envelope lag and r against the trial's wav, Theil-Sen onset and
   residual drift; the restart's UADC003 envelope against every session-8 wav (first 120 s, best lag within +-2 s);
   ratio of the UADC003 envelope inside vs outside the TextGrid's words for the word tier shifted -3..+3 s.
3. Figures from saved outputs (audio-lag histograms; 30-60 / 30-250 Hz TRF GFP of the run-2 validation):
   `armeni2022_plots.py`.
4. Validation: `cnsp_datasets.validate` (run 2), magnetometers (axial gradiometers), no re-referencing.

## 4. Results
### 4.1 Shipped onsets vs the recorded sound
- 196 story parts (all sessions; sub-003 ses-001 part 1 skipped, the recording starts ~4 s into it): onset
  **-0.3 +- 0.8 ms** (range -2.3..+2.1; the largest are session 8 part 7 in all three participants, the same wav:
  probably the authors' delay estimate for that wav). Envelope lag median -0.1 ms. Noise-ceiling repeats -1.6 ms.
- Drift **+5.73 +- 0.14 ppm** (participant medians 5.70-5.76; ~2.7 ms over an 8-min part): corrected by default.

![Audio lag](audio_lag.png)
*UADC003 onset and drift per story part relative to the shipped `wav_onset` (left, middle) and per session and
participant (right): look at the +-1 ms spread around 0 with no session or participant trend, and the tight +5.7 ppm
drift.*

### 4.2 The restarted run 3
- The recording holds the aborted playback (08_3 from 1211.8 s) and the complete restart (from 2022.9 s, ending at the
  run-3 offset marker 2549.05 s); the authors' `trl.mat` also lacks run 3. Onset from UADC003: 2022.901 s
  (08_3.wav r 0.98, other parts <= 0.13; explorer, 2026-11-21).
- Standardised copy (sub-003 ses-008, trial 7 = 08_3): UADC003 vs 08_3.wav envelope lag **0 ms**, Theil-Sen onset
  **+1 ms**, r **0.98**, residual drift 0 ppm over 103 windows; the same check on the other six parts gives -2..+2 ms
  (r 0.97-0.99), and on sub-001's seven parts (shipped onsets) -2..+2 ms. The restart's UADC003 against the other
  session-8 wavs: r -0.06..+0.08.
- TextGrids: the word-envelope ratio peaks at **+20 ms** for the restart (ratio 1.76 at 0 s), at +10..+20 ms for
  sub-003's other parts and +10..+30 ms for sub-001's; a one-part shift would leave no peak within +-3 s. The words
  sit ~10-30 ms ahead of the 2-40 Hz envelope rise in every trial (an annotation/envelope property, the same in both
  participants), so the borrowed TextGrids fit this participant's sound.

![Run 3 check](run3_check.png)
*Left: UADC003 envelope inside vs outside the TextGrid words as the word tier is shifted, for every session-8 story
trial (red: the restart): look at all curves peaking just after 0 s, the restart included. Right: the restart's
UADC003 against each session-8 wav: only 08_3 matches.*

### 4.3 Validation and the 0-ms artefact
- Run 2 (sessions 1-3, 59 trials): low mean r 0.061 (3/3), TRF peak 78 ms; 30-60 Hz peaks ~27/40/50 ms;
  30-250 Hz passes (brainstem tier). Earlier validation: mlr SNR 2.57, brainstem SNR 3.03, 3/3 significant.
- The 30-250 Hz TRF has a narrow spike at **-2.5 and +0.5 ms, ~10-17x** the noise-window GFP in all three
  participants: the sound picked up electromagnetically by the sensors (no physiological response at 0 ms). It
  confirms the audio-MEG alignment to ~1-2 ms; it lies outside the tier windows (noise -75..-20 ms, brainstem
  28-45 ms for MEG).

![High-frequency TRFs](hf_trf.png)
*30-60 Hz (left) and 30-250 Hz (right) TRF GFP per participant, normalised by the noise window (grey): look at the
30-60 Hz peaks at ~27-50 ms and the 30-250 Hz spike at 0 ms, an artefact, ahead of the 28-45 ms responses.*

## 5. Alternatives considered
- **Dropping run 3 of sub-003 ses-008**: rejected; the restart is complete and unambiguous on UADC003.
- **Using the aborted playback (from 1211.8 s)**: not a full part; not stored.
- **sub-003's own released annotations for session 8**: rejected (shifted by one part after the crash; part 7 has
  none).
- **Re-estimating every onset from UADC003**: not needed; the shipped onsets agree to ~1 ms.

## 6. Decision
- Default: shipped `wav_onset` (trigger + authors' delay), drift +5.7 ppm corrected (`drift_correction=True`),
  1000 Hz; `EXTRA_ONSETS = {(3, 8): [(30, 2022.901)]}` adds the restart; a part's TextGrid comes from the first
  participant whose annotations start at its own `wav_onset` within 0.1 s (sub-001 for session 8). No option removes
  the restart (`subjects`/conditions filters only).
- Decided by the explorer and standardiser (commit `d786854`, 2026-11-21); grade **good** accepted by the user
  2026-11-24.

## 7. Caveats
- The restart onset is measured on the same audio channel the check uses (UADC003); it is hardware evidence (the
  recorded sound), not brain-based, but not independent of the onset estimate.
- The new check ran on the 2026-11-26 standardised copy (pre run 2); the run-2 validation covered sessions 1-3 only,
  so ses-008 is not in it. Resolution of the new check is 1 ms (no sub-sample interpolation).
- The TextGrid test is coarse (envelope energy in words vs pauses); it rules out part-level and >~50 ms shifts, not a
  few-ms offset. Annotation timing within a wav is assumed identical across participants (true for the shipped
  annotations of the unaffected sessions).
- Tube delay of the insert earpieces is not reported and not corrected.
- `notes.md` section 7 quotes -0.1 +- 0.8 ms and +3.1/+3.3 ms maxima: those are the envelope-lag column of
  `audio_lag.csv`; the Theil-Sen onsets are -0.3 +- 0.8 ms, maximum +2.1 ms. Same conclusion.
- `armeni2022_audio_lag.py` reads the deleted download; the step that collected its per-session json into
  `audio_lag.csv` was not kept.
