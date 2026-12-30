# kaneshiro2020: NMED-H, EEG to intact and scrambled Hindi pop songs (no stimulus included)

128-channel EEG of 48 adults listening to full-length Hindi pop songs in four versions (intact, time-reversed,
phase-scrambled, measure-shuffled). Each participant heard 4 of the 16 stimuli, twice (listens a and b).

- **Source:** Stanford Digital Repository, NMED-H v2.3.0 (https://purl.stanford.edu/sd922db3535). **Licence: CC BY.**
- **Paper:** Kaneshiro B, Nguyen DT, Norcia AM, Dmochowski JP, Berger J (2020). Natural music evokes correlated EEG
  responses reflecting temporal structure and beat. *NeuroImage* 214:116559. doi:10.1016/j.neuroimage.2020.116559.
  Dataset: Kaneshiro et al. (2016), NMED-H, Stanford Digital Repository.

## Size
48 participants (original labels S1..S58 with gaps), 8 trials each (4 stimuli x 2 listens, 263-272 s each):
384 trials, **28.4 h**, 0.59 h per participant.

## What is provided
- **EEG only. No stimulus is included:** the songs are commercial recordings and the release has no audio or
  envelopes. Trials carry no stimulus; `stimulus_id` (trigger 21-36), `song` (1-4), `song_title`, `version` and
  `listen` (a/b) are condition columns, and the sidecar names the stimulus (`stimulus_name`). Stimulus-response
  models are therefore not possible with this copy alone.
- **How the audio could be obtained:** the four songs (Ainvayi Ainvayi; Daaru Desi; Haule Haule; Malang) can be
  bought (the README gives the iTunes album ids and the exact trim points at 44.1 kHz; the stimulus is the mean of
  the two channels between the inclusive trim points). The reversed version is the trimmed song played backwards;
  the measure-shuffled and phase-scrambled versions need the authors' files (contact Blair Kaneshiro). The adaptor
  has an option `audio_dir` reserved for a local copy (not implemented yet).
- EEG: EGI GES 300, 128-channel HydroCel net, E1..E128 plus `VREF` (the vertex reference, all zeros), original
  vertex reference, GSN-HydroCel-129 template positions. **Shipped preprocessed** by the authors: filtered
  0.3-50 Hz and downsampled to **125 Hz** (kept as shipped; no 1 kHz version exists). Large DC offsets remain:
  high-pass before use. Bad channels per recording (1-40 Hz SD > 5x or < 1/5 of the median) are listed in
  `info['bads']` and kept in the data.
- Trial = one stimulus presentation, from the audio onset for the stimulus' length. Participant S15's second listen
  was recorded in two files; its incomplete copy of one trial is left out.

## Alignment
- **Hardware time stamps:** a click on the second (unplayed) audio channel went to the EEG amplifier 1 s into
  each stimulus and every 60 s after. Onset = first click - 1 s; the clicks also give the sound-card vs EEG clock
  drift (-37 ppm on average, ~10 ms over a trial), **corrected by default** (adaptor option `drift="none"` turns it
  off). Click residuals 0.5 ms (1 ms trigger resolution). The software trial triggers led the sound by ~67 ms and
  are not used. An auditory onset response (N1 ~136 ms) is visible at the click-derived onsets.
- Alignment grade `none` (not assessable without a stimulus); the timing itself is hardware-derived.

## Validation
**None possible** (`validation_tier` none): no stimulus. A stimulus-free sanity check (units, durations, flat
channels) passes.

Details: `notes.md`.
