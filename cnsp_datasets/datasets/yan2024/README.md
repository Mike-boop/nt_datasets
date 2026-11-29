# yan2024: four-talker spatial auditory attention (Mandarin), scalp EEG + around-ear EEG

Sixteen Mandarin-speaking listeners sat in an anechoic room among four loudspeakers at +30, -30, +90 and -90 deg
(LS1-LS4; + is the listener's right) and attended to the talker from one cued loudspeaker while three others
spoke at the same time (55 dB(A) each). The speech is the Chinese translation of *Twenty Thousand Leagues under
the Sea*: two narrators (one female, one male) and F0-shifted copies of both, so four talkers per trial. Block
design: 10 consecutive trials per attended loudspeaker. Scalp EEG and around-ear EEG (two cEEGrids) were
recorded at the same time.

- **Source:** scalp: Zenodo 10803229, doi:10.5281/zenodo.10803229; around-ear: Zenodo 10803261,
  doi:10.5281/zenodo.10803261. **Licence: CC BY 4.0** (both).
- **Papers:** Yan Y, Xu X, Zhu H, Tian P, Ge Z, Wu X, Chen J (2024). Auditory Attention Decoding in Four-Talker
  Environment with EEG. Interspeech 2024, 432-436. Around-ear: Zhu H, Yan Y, Xu X, Ge Z, Tian P, Wu X, Chen J
  (2025). Using Ear-EEG to Decode Auditory Attention in Multiple-speaker Environment. ICASSP 2025. Cite the
  records and the papers.
- The two releases are the same sessions: their trigger sequences are identical in every participant. They are
  standardised here as one dataset with two montages (the ear-EEG release has no dataset of its own).

## Size
16 participants (`sub-001`..`sub-016` = the release's sub1..sub16), 40 trials of 60 s each (sub-014 heard trial
12 twice; both kept, the earlier one as run 112). **10.7 h of listening, 40 min per participant**, in each montage.

## What is provided
- **Scalp EEG** (`ns_type` `eeg`): Neuracle NeuSen W 64 at **1000 Hz**, in volts, original recording reference
  (not a channel; probably near CPz; re-reference before use). 59 EEG channels with `standard_1005` template
  positions, `ECG` (type misc; it shows no heartbeat and is probably the nose-tip electrode), and four unipolar EOG
  electrodes `HEOG_right`, `HEOG_left`, `VEOG_upper`, `VEOG_lower`.
- **Around-ear EEG** (`ns_type` `around-ear-eeg`, files `acq-aroundEar`): TMSi SAGA at **500 Hz**, `UNI 01`..`UNI 20`
  (two cEEGrids, 10 electrodes each), in volts, stored as their common average; the channel-to-electrode (and
  ear) mapping is not documented, so there are no positions.
- **Bad channels** are kept in the data and listed in `info['bads']` (10 participants have scalp bads; ear:
  sub-008 UNI 10, sub-015 UNI 01/02). In sub-015 the two broken ear channels leak into every ear channel through
  the stored average: re-reference the ear data without the bads.
- **Stimuli:** no audio is released (on request from the authors). Each trial lists four talkers, the attended
  one first (`attended`) and three `ignored`, as the authors' **64 Hz envelopes** (feature `envelope`: 8
  ERB-spaced bands 150-8000 Hz, Hilbert envelope, ^0.3, 8 Hz low-pass, averaged; 60 s from the speech onset).
  Names `talker<1-4>_seg<01-20>`: talker3 is talker1 F0-shifted and talker4 talker2 F0-shifted (same
  recordings); which narrator is female is not given in the release (probably talker1).
- **Conditions:** `attend+30`, `attend-30`, `attend+90`, `attend-90` (attended loudspeaker azimuth); factors
  `attend_side` (left/right), `attend_azimuth_deg`, `attend_talker`, `n_talkers` 4, `spatialisation` free_field.
  The ignored talkers' azimuths are inferred (sidecar `ignored_azimuth_deg_inferred`). The run number is the
  trial code, not the recording order (the recording onset is in the sidecar).

## Alignment
- Each trial starts at its start trigger (software, sent by the presentation PC through the Neuracle trigger box)
  and lasts 60 s, the envelope length; each montage is cut at its own copy of the trigger. No audio copy was
  recorded. The end trigger comes 60.004-60.022 s after the start (mean +13 ms, SD 4 ms): software jitter of a few
  ms and either a constant end delay or a slow sound-card clock (~210 ppm); not corrected.
- The two amplifiers are in sync to < 1 ms (residual SD) after their clock offset; the ear clock runs ~19 ppm slow
  (1 ms per trial, not corrected).
- **Alignment grade: medium.** Software triggers, shipped timing kept; validation confirms it (TRF peak at
  156-170 ms, nothing at negative lags, attention decoding at the published accuracy).

## Validation (16 participants, average reference)
| montage | low tier (0.5-8 Hz) | attention decoding (60 s, 4 talkers, chance 25%) |
|---|---|---|
| scalp | pass: mean r 0.035, 13/16 subjects significant, TRF peak 156 ms; coherence 16/16 | 76% (paper 77.5%), attended > ignored in 16/16 |
| around-ear | pass: mean r 0.014, 6/16 significant; coherence 12/16 | 39% (paper 41.3%), attended > ignored in 15/16 |

- The 30-60 Hz and 30-250 Hz tiers are not testable: the stimuli are 64 Hz envelopes (no audio).
- Suitable for cortical envelope tracking and attention decoding; not for middle-latency or brainstem responses.

## Known issues
- The authors' code fixes one corrupted ear trigger code by hand (sub5); the adaptor matches the two systems by
  time, not code.
- sub11 trial 7 and sub13 trial 22 have an aborted start before the complete presentation (skipped).

Details: `notes.md`.
