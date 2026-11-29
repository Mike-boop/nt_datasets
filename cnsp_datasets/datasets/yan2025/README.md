# yan2025: four-talker spatial auditory attention, non-block design, scalp EEG + around-ear EEG

The yan2024 paradigm (four simultaneous Mandarin talkers from loudspeakers at +30, -30, +90 and -90 deg, attend
the cued one) recorded again with a non-block design: the 40 trials, 10 per attended loudspeaker, are presented
in a random order, so neighbouring trials usually have different attended directions. The study shows that
block designs inflate the accuracy of direction classifiers (ASAD) while stimulus reconstruction is unaffected.
Scalp EEG and around-ear EEG (two cEEGrids) were recorded at the same time.

- **Source:** Zenodo 14887886, doi:10.5281/zenodo.14887886. **Licence: CC BY 4.0.**
- **Paper:** Yan Y, Xu X, Zhu H, Li S, Wang B, Wu X, Chen J (2025). Overestimated performance of auditory attention
  decoding caused by experimental design in EEG recordings. Interspeech 2025, 1053-1057. Cite the record and the
  paper.
- Same stimuli, envelopes, room, amplifiers and file formats as **yan2024** (read its README); a different group
  of 16 listeners recorded three months later (two participant IDs coincide with yan2024 ones; possibly the same
  people).

## Size
16 participants (`sub-001`..`sub-016`), 40 trials of 60 s: **10.7 h of listening, 40 min per participant**, in each
montage.

## What is provided
As yan2024:
- **Scalp EEG** (`eeg`): Neuracle 64 at 1000 Hz, volts, recording reference (re-reference before use); 59 EEG with
  template positions, `ECG` (probably the nose electrode, misc), `HEOG_right`, `HEOG_left`, `VEOG_upper`,
  `VEOG_lower`.
- **Around-ear EEG** (`around-ear-eeg`, `acq-aroundEar`): TMSi SAGA at 500 Hz, `UNI 01`..`UNI 20` (two cEEGrids),
  volts, stored as their common average, no positions.
- **Bad channels** in `info['bads']`: sub-001 T8, sub-010 CP1 Pz, sub-011 Fp1 AF7.
- **Stimuli:** the authors' 64 Hz envelopes of the four talkers (attended first), `talker<1-4>_seg<01-20>`; no audio.
- **Conditions:** `attend+30`, `attend-30`, `attend+90`, `attend-90` with the same factors as yan2024. The run
  number is the trial code; the presentation order matches the authors' play-order table in all participants.

## Alignment
- Start trigger + 60 s per trial, each montage at its own trigger (software triggers; no audio copy). End trigger
  60.005-60.024 s after the start, as in yan2024; not corrected. The amplifiers agree to < 1 ms after their clock
  offset (ear clock 16-19 ppm slow).
- **Alignment grade: medium.** Software triggers, shipped timing kept; validation confirms it.

## Validation (16 participants, average reference)
| montage | low tier (0.5-8 Hz) | attention decoding (60 s, 4 talkers, chance 25%) |
|---|---|---|
| scalp | pass: mean r 0.034, 12/16 subjects significant, TRF peak 156 ms; coherence 16/16 | 78%, attended > ignored in 16/16 |
| around-ear | pass: mean r 0.020, 9/16 significant; coherence 12/16 | 44%, attended > ignored in 15/16 |

- The 30-60 Hz and 30-250 Hz tiers are not testable (64 Hz envelopes, no audio).

## Known issues
- **sub-013 scalp:** in 30 of 40 trials, 27-42 of the 59 EEG channels carry one identical signal (no electrode of
  their own); they are marked bad per trial (`copied_channels.json`). Those trials are of little use for
  topographic or multichannel analyses; consider excluding them.
- Corrupted ear trigger codes in five participants (fixed by hand in the authors' code): the adaptor matches the
  two systems by time.
- sub-007 and sub-009 have stray start triggers with no presentation (skipped).

Details: `notes.md` (and `../yan2024/notes.md`).
