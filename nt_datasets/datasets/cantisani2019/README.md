# cantisani2019 (MAD-EEG)

Eight listeners attended to one instrument in short music excerpts played over two loudspeakers:
- **Excerpts:** 14 solos, 40 duets and 24 trios, in classical (cello, flute, oboe, French horn, bassoon) and pop
  (bass, drums, guitar, voice) arrangements, rendered in mono or stereo.
- **Repetitions:** each 6-7 s excerpt was played 4 times in a row.
- **Size:** 78 excerpts per listener (53 for 0007), 2396 trials in total, 3.85 h (0.48 h per listener, range
  0.36-0.50).

Cantisani G, Trégoat G, Essid S, Richard G (2019). MAD-EEG: an EEG dataset for decoding auditory attention to a
target instrument in polyphonic music. Speech, Music and Mind workshop (Interspeech satellite).
doi:10.21437/SMM.2019-11. Data: Zenodo 4537751 (CC BY-SA 4.0).

## Contents
- **Neural data:** wireless B-Alert X24 headset, 20 EEG channels at **256 Hz**.
  - The raw recordings are used, in volts, with their original reference (left mastoid, not recorded) and template
    positions.
  - Also kept: ECG (`ecg`), and AUX1-3 and the accelerometer Tilt X/Y/Z (`misc`). The release does not document the
    AUX wiring.
  - Bad channels: 0001 O1 and 0003 C4.
  - The authors' preprocessed (ICA-cleaned) files are not used.
- **Trials:** one per repetition, numbered in presentation order. Conditions are
  `<solo|duo|trio>_<mono|stereo>`. Factors: `attend_instrument`, `ensemble`, `rendering`, `genre`, `piece`,
  `theme`, `presentation` and `spatialisation` (free_field). Task: `music_listening`.
- **Stimuli** (44.1 kHz mono wavs; a trial starts at the stimulus onset):
  - **Solo trials:** the played solo wav, role attended.
  - **Duets and trios:** the played wav, with role `mixture`. Each instrument's track is stored with it: the target
    is attended, the others are ignored.
    - **How the tracks were found:** the release does not ship the mixing, so each track is the shipped solo
      recording, shifted by the lag at which it was found in the mixture (`alignment/stems.py` and `stems.csv`). The
      median residual is 1.8 % of the mixture. Lags are 0 or up to 2.9 ms (128 samples), which is less than one EEG
      sample.
    - **Missing tracks:** 6 pop stereo mixtures that the solos do not explain have no tracks.
  - "stereo" wavs hold only **one loudspeaker channel**. The release does not include the other channel.

## Alignment and validation
Onsets are the shipped EEG sample of each repetition. According to the paper, a script detected the start of
playback on the sound-card output and sent a serial marker to the headset's sync unit, accurate to within 10 ms.
There is no audio channel in the recording, so the onsets cannot be checked against the sound. Drift is irrelevant
for 6-7 s trials.

**Alignment grade: medium (weak evidence).** The trigger is software and the shipped timing is kept. Validation
with the original (left-mastoid) reference, 8 subjects, 0.5-8 Hz forward model on the attended stream:
- **Pooled:** passes against both nulls (r = 0.016, p = 0.02 circular shift, p = 0.048 mismatched stimuli).
- **Per subject:** significant in only 2 of 8 subjects (0003, 0004).
- **TRF:** a negative N1-like deflection at about 125 ms. There is also some activity at negative lags, which is
  plausible for 6-s trials that repeat the same excerpt.
- **Onset-locked ERPs** (`tmp/review/cantisani2019/onset_erp.png`): an N1 at 120-150 ms in about half of the
  subjects, and no clear response in the others.
- **Played mixture as the stimulus (all trials):** r = 0.023, significant in 4 of 8 subjects. The TRF is periodic
  (dips near -50, 125, 260 and 400 ms), which follows the rhythm of the repeated excerpts.
- **Attention:** in duets and trios the attended track does not predict the EEG better than an ignored one (2 of 8
  subjects, Wilcoxon p = 0.38).
- **Not possible:** the higher tiers (the data are at 256 Hz) and coherence (the trials are shorter than the null's
  30-s shift).

Details and open questions: `notes.md`.
