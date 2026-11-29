# lin2024: ASA auditory spatial attention EEG (Mandarin, two talkers at five angles), EEG only

64-channel EEG while listeners attended one of two Mandarin stories (a male and a female talker) played over
headphones, HRTF-filtered to opposite sides at ±90°, ±60°, ±45°, ±30° or ±5° (four trials per angle pair).

- **Source:** Zenodo 11541114 (https://zenodo.org/records/11541114), doi:10.5281/zenodo.11541114.
  **Licence: CC BY 4.0.**
- **Paper:** Lin Z, He T, Cai S, Li H (2024). ASA: An Auditory Spatial Attention Dataset with Multiple Speaking
  Locations. *Interspeech 2024*, 437-441. doi:10.21437/Interspeech.2024-753.
- **Code (authors):** in the release (CA-CNN spatial-attention decoder, preprocessing, the trial-cutting script).

## Size
20 participants (S001..S020), 20 trials each (57-93 s; 400 trials), **24.3 min per participant, 8.1 h in total**.
All participants heard the same 20 trials in the same order.

## What is provided
- **EEG only. No stimulus:** the release contains no audio, envelope or transcript (40 stories from the Chinese
  Proficiency Test (HSK) website). Speech-tracking analyses (TRFs, stimulus reconstruction, match-mismatch) are not
  possible with this release.
- 63 scalp channels (BrainAmp, Easycap, 10-10 names) and an ECG channel, 500 Hz, volts. **Not raw:** the authors
  high-passed each recording at 1 Hz before cutting the trials (`info['highpass']` = 1 Hz); low-pass 100 Hz
  (amplifier). Original common reference, not in the data (probably FCz). Template electrode positions.
- ECG quality varies strongly across participants and is not a clean ECG in all of them.
- Bad channels in `info['bads']`: S002 CPz and TP9, S016 TP9.
- Conditions per trial: attended side and the talkers' azimuth (`condition` e.g. `attend-90`; factors
  `attend_side`, `attend_azimuth_deg`). The attended side follows the paper's Table 1 and the authors' code, which
  use the same sequence for every participant; the paper also says sides were balanced over participants, so the
  per-participant side is not fully certain.
- Trial = the authors' cut from the trial start to the trial end marker. Session E2 (trials 21-40) and the
  unfiltered recordings are not released.

## What it is useful for
- **Stimulus-free and cross-subject work:** inter-subject correlation, CorrCA, self-supervised or contrastive models
  that match participants on the same trial, spatial auditory attention decoding (left/right, angle) from EEG
  alone, as in the paper.
- Not for: anything that needs the stimulus (TRFs, decoders, onset latencies), absolute timing (the sound's delay
  after the trial marker is unknown, probably ~0.2 s as in li2022 from the same lab, and the same for everyone), or
  low-frequency (< 1 Hz) analyses.

## Alignment
- Software markers from the authors' Python playback script (`alignment_method` `sw_trigger`), on 20 ms blocks:
  trial durations of the same trial agree across participants to 0 or ±20-40 ms (jitter ~11 ms). No onset or drift
  correction.
- **Participants are aligned with each other:** cross-correlating each participant's EEG with the others' on the
  same trial gives offsets with an SD of 6.6 ms (a hardware-timed reference dataset: 5.3 ms); S014 is +20 ms later
  than the group. **S002 shows no shared response** with the group and should be left out of cross-subject timing
  work (sidecar `shared_response` false). The per-participant offsets are in the sidecar
  (`inter_subject_offset_ms`, not applied). A latency common to all participants cannot be measured.
- Alignment grade **none** (no stimulus).

## Validation
**None possible** (sidecar `validation_tier` null: untestable): without a stimulus no forward model can be fitted.

Details: `notes.md`, `investigation/report.md`.
