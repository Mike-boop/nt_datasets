# kaneshiro2024: NMED-E, EEG to Elgar's Cello Concerto and a scrambled control (no stimulus included)

128-channel EEG (plus ECG and respiration) of 24 adults listening once to the first movement of Elgar's Cello
Concerto in E minor, Op. 85 (Jacqueline du Pré, London Symphony Orchestra, Barbirolli, 1965; 8-min excerpt) and to
a phase-scrambled control with the same amplitude envelope, each preceded by 60 s of low-level pink noise.

- **Source:** Stanford Digital Repository, NMED-E v3 (https://purl.stanford.edu/pp371jh5722). **Licence: CC BY.**
- **Paper:** Kaneshiro B, Nguyen DT, Norcia AM, Dmochowski JP, Berger J (2024). Inter-subject correlation of
  electroencephalographic and behavioural responses reflects time-varying engagement with natural music. *Eur J
  Neurosci* 59(12):3162-3183. doi:10.1111/ejn.16324.

## Size
24 participants (S01..S24), 4 trials each: intact (480 s), phase-scrambled (480 s) and their two pink-noise
baselines (60 s); 96 trials, **7.2 h** (6.4 h of music), 0.3 h per participant. The authors excluded S14 (gross
artefacts); it is kept here.

## What is provided
- **EEG only. No stimulus is included:** the recording is commercial and the release has no audio (the README asks
  users to contact Blair Kaneshiro about the stimulus files). The du Pré recording can be bought; the excerpt is the
  first 480 s of the movement as played (exact trimming not documented); the control needs the authors' file.
  Condition columns: `stimulus_id` (22 intact, 23 phase-scrambled, 122 / 123 the baselines before them), `version`,
  `baseline`. The adaptor has an option `audio_dir` reserved for a local copy (not implemented yet).
- EEG: EGI GES 300, 128-channel HydroCel net at **1 kHz, raw** (unfiltered, DC offsets), E1..E128 plus `VREF` (the
  vertex reference, all zeros), original vertex reference, GSN-HydroCel-129 template positions. Peripherals from
  the release's (still undocumented) RawPhysio files: `ECG`, `RESP_abdomen`, `RESP_chest` (read as µV, stored in V).
  Bad channels per participant (EEG: 1-40 Hz SD > 5x or < 1/5 of the median; flat peripherals) are listed in
  `info['bads']` and kept in the data.
- Trial = one presentation, from the audio onset for its documented length.

## Alignment
- **Hardware time stamps:** a click on the second (unplayed) audio channel went to the EEG amplifier 1 s into each
  stimulus and every 60 s after. Onset = first click - 1 s; the 8 clicks per stimulus give the sound-card vs EEG
  drift (-36.7 ppm median, ~18 ms over 480 s), **corrected by default** (option `drift="none"` turns it off).
  Click residuals 0.4 ms. The software triggers led the sound by ~76 ms and are not used. An auditory onset
  response (N1 ~134 ms) is visible at the click-derived onsets.
- Alignment grade `none` (not assessable without a stimulus); the timing itself is hardware-derived.

## Validation
**None possible** (`validation_tier` none): no stimulus. A stimulus-free sanity check (units, durations, flat
channels) is in `notes.md`.

Details: `notes.md`.
