# marion2021

EEG from 21 professional musicians listening to four monophonic Bach chorale melodies (BWV 349, 291, 354 and 271,
played on a synthesised Fender Rhodes at 100 bpm). Each melody was heard 11 times, giving 44 listening trials of
28.2 s per participant (7.2 h in total). The study also had 44 musical-imagery trials per participant, which are
not included because no sound was played during them.

Marion G, Di Liberto GM, Shamma SA (2021). The Music of Silence. Part I: Responses to Musical Imagery Encode Melodic
Expectations and Acoustics. *J Neurosci* 41(35):7435-7448. doi:10.1523/JNEUROSCI.0183-21.2021.
Data: Dryad doi:10.5061/dryad.dbrv15f0j (CC0 1.0).

## Contents
- **Neural data:** 64-channel BioSemi EEG, preprocessed by the authors. The release has no raw data: it was
  filtered at 0.1-30 Hz (zero-phase Butterworth), downsampled from 2048 to **64 Hz** and re-referenced to the average,
  and noisy channels were interpolated. The data are stored as shipped (64 Hz, average reference) and scaled to
  volts (the release holds BioSemi ADC counts). Positions come from the standard `biosemi64` template. There are no
  EOG, mastoid, trigger or audio channels, and no channels are marked bad because the authors interpolated them.
- **Stimuli** (every trial starts at the melody's first downbeat, 4.8 s into the played file):
  - `audio/chor-NNN`: the music channel of the played wav (44.1 kHz). In chor-038, chor-096 and chor-101 the
    notes sound 38-40 ms after each metronome pulse, a delay the authors added to compensate for auditory-tactile
    latency. In chor-019 the delay is only about 5 ms: that file is dated a month later, and whether it is exactly
    the file that was played is unknown (`notes.md` section 4).
  - `tactile/chor-NNN_metronome`: the metronome channel, which drove a vibrotactile clip on the ankle with one
    pulse per 2.4-s bar.
  - With `expectation=True`, `expectation`: the authors' IDyOM melodic-expectation vector at 64 Hz (impulses at
    note onsets). It is model-derived, so it is off by default.
- **Trials:** condition `listening`, task `music_listening`. The trial number is the shipped index, because the
  presentation order was not shipped. Melody, repetition and shipped index are in the provenance.

## Alignment and validation
The trigger source is unknown. Trial onsets are the authors' cuts, and the shipped expectation vectors confirm that
trial sample 0 is MIDI time 0. Drift is not measurable.

**Alignment grade: medium.** At 0.5-8 Hz, all 21 subjects score above the circular-shift null (mean r 0.065), and
the TRF peaks at about 125 and 250 ms with nothing at negative lags. The validator's mismatched-stimulus null cannot
be used here, because the trials repeat only 4 melodies. The higher tiers are not possible at 64 Hz.
Details: `notes.md`.
