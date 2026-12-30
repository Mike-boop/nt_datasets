# etard2022

17 listeners heard Bach's Two-Part Inventions 2-7, synthesised with the right hand on guitar and the left hand on
piano. Each invention was played in three ways:
- the first half of the guitar line alone;
- the first half of the piano line alone;
- both lines together, twice: once attending to the guitar and once to the piano. Listeners pressed a key when they
  heard a vibrato in the attended line.

The EEG is two bipolar channels recorded at 5 kHz, with a StimTrak copy of the sound. There are 24 trials per
listener, 0.49 h each, 8.35 h in total.

Etard O, Ben Messaoud R, Gaugain G, Reichenbach T (2022). No Evidence of Attentional Modulation of the Neural
Response to the Temporal Fine Structure of Continuous Musical Pieces. *J Cogn Neurosci* 34(3):411-424.
doi:10.1162/jocn_a_01811. Data: Zenodo 4470135 (CC BY 4.0).

## Contents
- **Neural data:** `EP1` and `EP2`, the two bipolar channels from two EP-PreAmps into an actiCHamp. They are
  vertex minus left mastoid and vertex minus right mastoid, but the release does not say which is which. The data
  are in volts, keep their original bipolar reference and are resampled from 5 kHz to **1000 Hz**. The StimTrak
  channel is kept as `Sound` (type misc) so that users can check the alignment.
  - The release's raw folder is empty, so the data come from the authors' unfiltered "noProc" EEGLAB files.
- **Stimuli** (44.1 kHz, the authors' tracks, with the 10 vibrato notes per line and invention set to zero; the
  played versions with vibratos are not in the release):
  - Single-instrument trials: `invention<k>_<guitar|piano>_zv_first_half`, role attended.
  - Competing trials, three stimuli:
    - `invention<k>_mixture_zv`, role `mixture`: guitar + piano as played, with the piano at 1.25 times the guitar
      RMS;
    - the attended instrument's track, role attended;
    - the other instrument's track, role ignored.
- **Trials:** one per file. Conditions are `single_guitar`, `single_piano`, `competing_attend_guitar` and
  `competing_attend_piano`, with factors `attend_instrument`, `ensemble` (solo/duo) and `piece`. The trial number is
  10/20/30/40 + the invention, because the release does not include the presentation order. Task:
  `music_listening`.
- **Option:**
  - `acoustic_onset=True` starts every trial 1 ms later. This gives the authors' onsets, which include the delay of
    the ER-3C earphone tubes.
  - By default onsets are at the earphone input, as for the other datasets in this collection.

## Alignment and validation
Onsets and clock drift are measured per file from the StimTrak channel (`alignment/stimtrack.csv`, made by
`alignment/stimtrack.py`).
- **Files with a stimtrack (377 of 408):** in every one, the sound starts 1.02 ± 0.06 ms before the authors'
  `stimBegin`. Drift is 0.75 ± 0.68 ppm (at most 0.3 ms over a trial) and is corrected in the resample.
- **Files without a stimtrack (31):** the StimTrak channel carries no stimulus in any file of EBIP12 or in 7 files
  of EBIP02. These trials start at the hardware trigger `S 1` + 0.094 ms. That offset is the median lead of the
  trigger over the sound, 0.09 ± 0.14 ms, measured on the 377 files that do have a stimtrack.

**Alignment grade: good.** Onsets and drift come from hardware: a stimtrack on 377 of 408 files, and a hardware
trigger checked against it on the other 31. Validation with the original bipolar reference, all 17 subjects:
- **0.5-8 Hz (low):** r = 0.071, significant in 17/17 subjects.
- **Higher tiers:** 30-60 Hz SNR 1.54 (p = 0.01). 30-250 Hz SNR 2.28 (p = 0.01, 12/17 subjects), with a peak at
  5-7 ms and nothing at negative lags.
- **Highest tier passed:** brainstem. Single-instrument trials alone also reach brainstem (r = 0.122).
- **Competing trials:** the attended track predicts the EEG better than the ignored one at 0.5-8 Hz in 12/17
  listeners (r 0.064 vs 0.050, Wilcoxon p = 0.035).
- **Offset against the accou2023 speech template:** about -16 ms at 30-250 Hz. This reflects the different
  brainstem response to these low-pitched instruments, not a timing error, because the onsets come from the
  stimtrack.

Details and open questions: `notes.md`.
