# dauer2021: NMED-M, EEG to Steve Reich's Piano Phase and four variants (one stimulus included)

128-channel EEG of 30 adults listening once each to five 5:05 stimuli around Steve Reich's *Piano Phase*: an
excerpt of a commercial recording, two manipulations of it, a remix, and a synthesised tremolo version.

- **Source:** Stanford Digital Repository, NMED-M v1.0.0 (https://purl.stanford.edu/kt396gb0630). **Licence: CC BY.**
- **Paper:** Dauer T, Nguyen DT, Gang N, Dmochowski JP, Berger J, Kaneshiro B (2021). Inter-subject correlation
  while listening to minimalist music: a study of electrophysiological and behavioral responses to Steve Reich's
  Piano Phase. *Front Neurosci* 15:702067. doi:10.3389/fnins.2021.702067.

## Size
30 participants (S01..S30), 5 trials each (305 s), 150 trials, **12.7 h**, 0.42 h per participant.

## What is provided
- **Stimulus only for the Tremolo trials:** the release publishes `TremoloStimulus.wav` (stimulus 25, synthesised
  by the authors from the pitch content of the original), attached as the audio of its 30 trials (option
  `tremolo_audio=False` leaves it out). **The other four stimuli are not included**: 21 Original (first 5:05 of
  Reich's Piano Phase, Nurit Tilles & Edmund Niemann, 1987, album "Early Works", Double Edge) and 24 Remix (Matt
  Winn, D*Note's Phased & Konfused Mix) are commercial recordings that can be bought; 22 Abrupt Change and 23
  Segment Shuffle are the authors' manipulations of 21 (contact Tysen Dauer). Condition columns: `stimulus_id`
  (21-25), `version`. The adaptor has an option `audio_dir` reserved for a local copy (not implemented yet).
- EEG: EGI GES 300, 128-channel HydroCel net at **1 kHz, raw** (unfiltered, DC offsets), E1..E128 plus `VREF` (the
  vertex reference, all zeros), original vertex reference, GSN-HydroCel-129 template positions. Bad channels per
  participant (1-40 Hz SD > 5x or < 1/5 of the median) are listed in `info['bads']` and kept in the data.
- **S11 is not raw:** the authors corrected its recording by hand; it is high-passed and re-referenced to an
  undocumented reference (its `VREF` channel is not zero). Kept and flagged in the sidecar (`reference`); exclude
  it where the vertex reference or DC matter.
- The authors excluded S08's Tremolo trial (> 30 bad electrodes); it is kept here.

## Alignment
- **Hardware time stamps:** a click on the second (unplayed) audio channel went to the EEG amplifier 1 s into each
  stimulus and every 60 s after. Onset = first click - 1 s; the clicks give the sound-card vs EEG drift (-36.7 ppm
  median, ~11 ms per trial), **corrected by default** (option `drift="none"` turns it off). Click residuals
  0.45 ms. The software triggers led the sound by ~78 ms and are not used.
- S02's first trial (Tremolo) has a 1.2 s playback stall between 121 and 181 s and is cut at 121 s by default
  (`playback_gaps="keep"` keeps the whole trial); S11's first trial lacks the 1 s click (onset from the 61 s
  click); one glitched click in S13 is ignored.
- Alignment grade `none` for the dataset (most trials have no stimulus); the timing is hardware-derived.

## Validation
Tremolo trials only (30 subjects, one trial each): highest tier **mlr**, weak (0.5-8 Hz r ~0.01, 30-60 Hz
response at ~30-40 ms, 30-250 Hz not significant). The other trials cannot be validated. Details: `notes.md`.
