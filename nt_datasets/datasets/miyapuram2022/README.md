# miyapuram2022 (MUSIN-G)

EEG from 20 Indian listeners (non-musicians) who heard 12 songs of different genres, once each with eyes closed,
and rated their familiarity with and enjoyment of each song. The genres range from Indian classical to goth rock;
three songs have lyrics (English, Hindi, Gujarati). Each participant contributes 0.40 h (7.96 h in total).

Miyapuram KP, Ahmad N, Pandey P, et al. (2022). Music Listening-Genre EEG dataset (MUSIN-G). *Data in Brief*
45:108663. doi:10.1016/j.dib.2022.108663. Data: OpenNeuro ds003774 v1.0.2 (CC0).

## Contents
- **Neural data:** EGI HydroCel GSN 128 (E1-E128) plus Cz, the recording reference. The reference is all zeros
  and is marked bad. Trials are read from the raw continuous NetStation recordings (`sourcedata/`) at their
  native rate: **1000 Hz** for sub-006..010 and sub-012..017, and **250 Hz** for the other 9. The per-song BIDS
  runs are not used, because they are downsampled to 250 Hz. The data are unfiltered, in volts, with the original
  Cz reference. Positions come from the `GSN-HydroCel-129` template. Dead, noise-only and flat channels are listed
  in `info["bads"]` per subject (`notes.md` section 5).
- **Stimuli:** `audio/songNN`, the played wav (8 kHz, stereo).
- **Trials:** one per song, numbered in presentation order. The condition is `songNN` and the task is
  `music_listening`. Each trial runs from the song-start marker to the song-end marker. The factors are `song`,
  `genre` and `language` (language of the lyrics; n/a for instrumental songs). The provenance also holds the
  title, the marker times and the subject's enjoyment and familiarity ratings (1-5, where 1 = most enjoyable or most
  familiar).

## Alignment and validation
Onsets come from E-Prime software markers (`stm+`). There is no hardware trigger or audio channel, and the speakers
(Harman Kardon SoundSticks, which the paper calls Bluetooth) add an unknown latency. The marker jitter is about one
display frame (about 17 ms peak to peak). Drift is not estimated.

**Alignment grade: medium (user exception to the grade rule, 2026-11-29: the low tier fails per subject and the population test passes only against the circular-shift null, but the TRF latencies of 95/220 ms are plausible).** Tracking of the songs is weak. At 0.5-8 Hz only 6 of 20 subjects score
above the circular-shift null, although the population is significant (p 0.02) and 13/20 subjects show significant
envelope coherence. The grand TRF peaks at a plausible ~95 ms, so there is no sign of a large speaker latency, but
the onsets are not confirmed by validation. No high-frequency response. Details: `notes.md` section 9.
