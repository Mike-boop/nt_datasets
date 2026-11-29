# dauer2021: NMED-M (Naturalistic Music EEG Dataset - Minimalism), Stanford Digital Repository

Explored 2026-11-28 from the listing and README, downloaded and standardised 2026-11-28/29 (EEG without the
commercial stimuli, user decision 2026-11-28, straetmans2021 precedent; the one published stimulus, Tremolo, is
attached). Shared code with the other NMED datasets: `nmed_base/`; kaneshiro2020/notes.md describes the common
points in more detail.

## 1. Source
- Stanford Digital Repository, druid `kt396gb0630` (https://purl.stanford.edu/kt396gb0630), CC BY (README v1.0.0).
  Download entry `dauer2021` (source `sdr`, md5-checked), excluding the aggregated cleaned EEG (`CleanEEG*`).
- Dauer T, Nguyen DT, Gang N, Dmochowski JP, Berger J, Kaneshiro B (2021). Inter-subject correlation while
  listening to minimalist music: a study of electrophysiological and behavioral responses to Steve Reich's Piano
  Phase. Front Neurosci 15:702067 (`data_campaign/papers/dauer2021.pdf`).
- No code in the release.

## 2. Layout
- `RawEEG_S01..S30.mat` (MATLAB v5: `X` 129 x T, `fs` 1000, `DIN_1`), one continuous recording per participant.
- `TremoloStimulus.wav` (44.1 kHz, mono, int16, exactly 305.000 s): stimulus 25.
- `RawCB_All.zip`, `CleanCB_All.mat`, `CleanRatings_All.csv`: continuous engagement ratings (second listen, no EEG)
  and ratings; not used.

## 3. Stimulus <-> trial mapping
- 30 participants, 5 stimuli each, once, in varying order: 21 Original (first 5:05 of Reich's Piano Phase, Tilles &
  Neimann 1987, "Early Works", Double Edge), 22 Abrupt Change, 23 Segment Shuffle (both derived from 21), 24 Remix
  (Matt Winn's Piano Phase, D*Note's Phased & Konfused Mix), 25 Tremolo (synthesised from the pitch content of 21).
  150 trials (every recording has all five; click_timing.tsv).
- Length: README "All stimuli were 5:05 in length" (the authors' EEG epochs are 5 min because the Remix ends about
  then); the Tremolo wav is exactly 305.000 s. Trial = 305 s from the audio onset.
- S08: the authors excluded its stimulus 25 (> 30 bad electrodes after cleaning); kept here (bads marked).
- Other codes: 10 enter, 11 space bar (next trial), 1-9 ratings.

## 4. Stimulus features
- **Tremolo (25):** the published `TremoloStimulus.wav` is attached as the audio of its 30 trials (stimulus name
  `piano_phase_tremolo`; adaptor option `tremolo_audio=False` leaves it out). Mono, so it holds no click channel.
- **21-24: none** (commercial, or derived by the authors from the commercial recording; 21 and 24 can be bought,
  22/23 need the authors' files: contact Tysen Dauer). Hook: adaptor option `audio_dir` (must stay None; not
  implemented).

## 5. Neural data
- EGI GES 300, 128-channel HydroCel GSN at 1 kHz, raw (unfiltered, DC offsets), vertex reference; row 129 all zero
  (kept as `VREF`). Units uV (1-40 Hz SD median ~7 uV), read into V. GSN-HydroCel-129 template positions. No
  peripherals.
- **S11 is not raw:** the README says its recording "has been manually corrected due to unused (failed) trials at
  the beginning". Its data are high-passed (no DC; channel medians ~0), have strong 60 Hz, and row 129 is not zero
  but a Cz-like signal (r 0.77-0.93 with E7, E31, E55, E80, E106): re-referenced to an undocumented reference. Kept
  as shipped (`REREFERENCED` in the adaptor; the sidecar's `reference` says so). Recommendation: exclude S11 from
  analyses that need the vertex reference or DC (user decision; included by default).
- Bad channels per recording: 1-40 Hz SD (median over 10 s windows) > 5x or < 1/5 of the median, in
  `info['bads']`.

## 6. Alignment
- Click trigger 128 (second audio channel to the EGI DIN, 1 s into the audio and every 60 s): onset = first click
  - 1 s; 6 clicks per stimulus (1..301 s).
- Drift (`R/dauer2021/click_timing.{png,tsv}`): per recording median -36.7 ppm (IQR -37.4..-35.8, range
  -38.9..-34.1); per-trial SD 2.7 ppm; click residual SD median 0.45 ms (max 1.0). **Applied by default**
  (hardware; one slope per recording); ~11 ms per stimulus.
- Software trigger lead: median 78 ms (47-96, and 265 ms in S11's first trial, see below).
- Exceptions (all handled in `nmed_base/clicks.py`, logged, in the sidecar):
  - **S02, stimulus 25 (its first trial): playback stall** of 1227 ms between the clicks at 121 and 181 s. Default
    `playback_gaps="cut"`: the trial ends at 121 s (`"keep"`: whole trial, lagging by 1.23 s after the stall).
    The same happened in losorelli2017 (S02's first song, 241 ms): first trials of a session seem prone to it.
  - **S11, stimulus 22 (first trial after the authors' correction):** no 1 s click; the first click comes 61.27 s
    after the trial trigger and is taken as the 61 s click (the alternative, 1 s, would put the following rating
    before the end of the stimulus). Onset = that click - 61 s (on the audio clock); trigger lead 265 ms, unlike
    the usual ~80 ms, presumably from the hand correction.
  - **S13, stimulus 24:** the first click is 4 ms off the line through the other five (interval 60002 vs ~59998
    ms): dropped as a glitch; the onset comes from the 61 s click. If it was instead a 4 ms playback stall between
    1 and 61 s, the first minute is 4 ms off.
- Loudspeakers (Genelec 1030A) 120 cm from the listener: ~3.5 ms acoustic delay, not corrected.
- Onset ERP (`R/dauer2021/onset_erp.{png,json}`): a negative/positive deflection at
  ~320 / ~400 ms (-2 / +4 uV), late for an N1/P2: the stimuli probably start softly or after a short lead-in (5
  different openings only); uninformative at the ms level. At the software trigger it is ~80 ms later, as expected.

## 7. Cross-subject duration check
- No end trigger; 305 s from the README, matching the Tremolo wav.

## 8. Open questions (user)
1. Attach the published Tremolo wav to stimulus 25 trials? [Done by default (`tremolo_audio=True`): the user's
   no-stimulus decision assumed no audio was published; this one is.]
2. S11 (hand-corrected, re-referenced, high-passed): include or exclude? [Included and flagged.]
3. Buy 21/24, ask the authors for 22/23? [Not now; hook `audio_dir`.]

## Standardisation (2026-11-29)
- `R/dauer2021/run2/standardised` (22 GB): 150 trials, 30 subjects, check_counts OK (records 150, table 150,
  files 150), 12.7 h (0.42 h per subject; S02 0.37 h with the cut trial). The first run failed on S11's five
  trials (row 129 not zero); after adding `REREFERENCED` the same directory was resumed (5 written, 145 present).
- Stimulus-free sanity (`R/dauer2021/sanity.{json,tsv}`): 1 kHz, 129 channels; median channel SD after a 1 Hz
  high-pass 9.4 uV (trials 3.3-32.8 uV, none outside 1-200 uV); no flat (VREF excluded) or NaN channels; bad
  channels per participant median 2.5 (0-11).
- **Validation of the Tremolo trials** (run-2 validator, `--conditions tremolo --reference average`, 30 subjects,
  one 305 s trial each, cut into segments for cross-validation; `R/dauer2021/run2/validation_tremolo/
  {validation.png,validation.json}`): tier **mlr**, but weak: 0.5-8 Hz r mean 0.009 (p_circ 0.02, 5/30 subjects
  significant; broad TRF GFP 0-200 ms); 30-60 Hz TRF GFP peaks at ~32 and ~41 ms (SNR 1.6, p 0.01, 2/30 subjects),
  nothing at negative lags; 30-250 Hz fails (p 0.11); envelope coherence fails, rectified-waveform coherence passes
  (p 0.01, 20/30 subjects). Offset vs accou2023 (30-250 Hz): +16.5 ms [+3.6, +19.3] — not interpretable here
  (brainstem tier failed; the strongly periodic tremolo makes lag estimates ambiguous). The other 120 trials have
  no stimulus: `validation_tier` none.

## Defaults accepted (user, 2026-11-29)
The Tremolo wav attached to its 30 trials (`tremolo_audio=True`) and the S02 stall cut at 121 s
(`playback_gaps="cut"`) stay the defaults.

## Alignment grade
- `none` for the dataset (4 of 5 stimuli without audio; weakest part decides). Onsets and drift are hardware
  (clicks; 0.45 ms residuals). For the Tremolo trials alone: hardware timing and a weak positive validation
  (30-60 Hz response at 30-40 ms, nothing before 0): would be `good` if the user accepts the click as an audio copy
  (it is the playback file's second channel); recorded here, not applied.
