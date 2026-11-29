# losorelli2017: NMED-T, EEG to ten full-length electronic songs (no stimulus included)

128-channel EEG of 20 adults listening attentively to ten full-length songs with electronically produced beats
(tempi 56-150 BPM), each once, in random order.

- **Source:** Stanford Digital Repository, NMED-T (https://purl.stanford.edu/jn859kj8079). **Licence: CC BY.**
- **Paper:** Losorelli S, Nguyen DT, Dmochowski JP, Kaneshiro B (2017). NMED-T: A tempo-focused dataset of cortical
  and behavioral responses to naturalistic music. *Proc. 18th ISMIR*, Suzhou. doi:10.5281/zenodo.1417917.

## Size
20 participants (S02..S23 without S18, S22), 10 songs each (271-298 s), 200 trials, **15.8 h**, 0.79 h per
participant.

## What is provided
- **EEG only. No stimulus is included:** the songs are commercial and not published. Songs (trigger 21-30):
  First Fires (Bonobo), Oino (LA Priest), Tiptoes (Daedelus), Careless Love (Croquet Club), Lebanese Blonde
  (Thievery Corporation), Canopée (Polo & Pan), Doing Yoga (Kazy Lambist), Until the Sun Needs to Rise (Rüfüs du
  Sol), Silent Shout (The Knife), The Last Thing You Should Do (David Bowie); Amazon ASINs and tempi are in the
  paper's Table 1. The played stimuli were the full songs mixed to mono; purchased copies would have to be
  checked against the trial lengths (or ask the authors). Condition columns: `stimulus_id`, `song`, `song_title`,
  `artist`. The adaptor has an option `audio_dir` reserved for a local copy (not implemented yet).
- EEG: EGI GES 300, 128-channel HydroCel net at **1 kHz, raw** (unfiltered, DC offsets), E1..E128 plus `VREF` (the
  vertex reference, all zeros), original vertex reference, GSN-HydroCel-129 template positions. Bad channels per
  recording (1-40 Hz SD > 5x or < 1/5 of the median) are listed in `info['bads']` and kept in the data.
- Trial = one song, from the audio onset for the length of the authors' cleaned epoch (±4 ms; the exact audio
  length is not published).

## Alignment
- **Hardware time stamps:** a click on the second (unplayed) audio channel went to the EEG amplifier 1 s into each
  song and every 60 s after. Onset = first click - 1 s; the clicks give the sound-card vs EEG drift (-37 ppm
  median, ~11 ms per song), **corrected by default** (option `drift="none"` turns it off). Click residuals 0.5 ms.
  The software triggers led the sound by ~77 ms and are not used.
- One trial (S02, song 30) shows a 241 ms playback stall between 121 and 181 s; by default it is cut at 121 s
  (`playback_gaps="keep"` keeps the whole song).
- Alignment grade `none` (not assessable without a stimulus); the timing itself is hardware-derived.

## Validation
**None possible** (`validation_tier` none): no stimulus. A stimulus-free sanity check (units, durations, flat
channels) is in `notes.md`.

Details: `notes.md`.
