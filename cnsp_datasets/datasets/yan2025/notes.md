# yan2025: four-talker spatial auditory attention, non-block design, scalp EEG + simultaneous around-ear EEG

Explored and standardised 2026-11-28 (new-datasets batch). Scratch: `tmp/review/yan2025/` (R below). The
paradigm, stimuli, room, amplifiers, trigger path and file formats are those of yan2024: read
`../yan2024/notes.md` first; this file lists what differs and what was checked again. The adaptor is
`Yan2024Adaptor` with yan2025's file globs, bads and notes.

## 1. Source
- Yan Y, Xu X, Zhu H, Li S, Wang B, Wu X, Chen J (2025). Overestimated performance of auditory attention
  decoding caused by experimental design in EEG recordings. Interspeech 2025, 1053-1057,
  doi 10.21437/Interspeech.2025-85 (`papers/yan2025.pdf`).
- Zenodo 14887886 "Four-speaker EEG dataset (Non-Block Design with scalp-EEG and ear-EEG)", 2025-02-18,
  CC BY 4.0: `scalpeeg.zip` (9.14 GB), `eareeg.zip` (2.59 GB); fetched from the woody copy, md5 ok.
- Code: github.com/shirleyyan0120/BDandNBDcode-IS25 (commit 7d12d94): `cuteeg.m` for both montages, envelope and
  decoder code, `real_tail.mat` (play order), ITPC. Read, not run.
- No audio (on request from the authors). Stimuli: the authors' envelopes, byte-identical to yan2024's
  (`space_envall.mat`, `space_num.mat`, `sb_dir/1.mat` equal in all three repositories).

## 2. Layout
- `scalpeeg/sub001..sub016/{data.bdf, evt.bdf, recordInformation.json}` (Neuracle, 1000 Hz, 67-94 min each).
- `eareeg/sub001..sub016/{subNNN.DATA.Poly5, Record.xses}` (TMSi SAGA, 500 Hz, UNI 01-20 = two cEEGrids).
- Simultaneous (R/yan2025/ear_sync.json): every scalp trigger (80-82 per participant) found in the SAGA trigger
  channel; ear clock 15.7-19.1 ppm slow, residual SD 0.70-0.90 ms (max 2.8 ms). Corrupted ear codes in sub002,
  sub008, sub009, sub013, sub015, one each: exactly the events the authors fix by hand in their ear `cuteeg.m`
  (e.g. sub002 event 43 -> 28); the adaptor matches by time, not code.
- Cohort: recorded 2024-04-27 to 2024-06-10 (yan2024: 2024-02-22 to 02-28); paper: 16 listeners, 12 male (yan2024:
  10 male). The recordInformation.json participant IDs (initials) of two yan2025 participants equal those of two
  yan2024 participants (sub006 ~ yan2024 sub5, sub016 ~ yan2024 sub16): possibly the same people, not confirmed.

## 3. Stimulus <-> trial mapping (verified)
- As yan2024: trigger code = trial 1-40, start and end trigger per trial, `space_num` row = (attended, 3 ignored)
  envelopes, attended loudspeaker by code (1-10 LS1 +30 deg, 11-20 LS2 -30, 21-30 LS3 +90, 31-40 LS4 -90).
- Non-block design (paper 2.2): the 40 trials in a random order per participant. Independent check: the order of
  the complete presentations in every evt.bdf equals the authors' play-order table `real_tail.mat` (row per
  participant through `mak.py`'s `sblist`) at all 40 positions in all 16 participants; consecutive groups of 10
  span 3-4 attended directions.
- Extra triggers: sub007 code 40 at 775.9 s and code 3 at 4588.6 s, sub009 code 7 at 3877.7 s have no partner
  60 s later (aborted starts or stray triggers; the complete presentations are elsewhere): skipped, listed in
  `aborted_presentations`.

## 4. Speech features available
The yan2024 envelopes (64 Hz, 60 s, `talker<g>_seg<nn>`); no audio, transcripts or word timing.

## 5. Neural data
- As yan2024 (scalp µV labelled "?V", scaled to V; 59 EEG + `ECG` (nose, inferred) + 4 unipolar EOG renamed
  HEOG_right/HEOG_left/VEOG_upper/VEOG_lower; ear UNI 01-20 stored as their common average, µV -> V).
- Bad channels (`BADS`; R/yan2025/bads.json, bads.png, `scripts/newds/yan2024/bads_adaptor.py`, every 4th trial,
  same thresholds as yan2024): sub001 T8, sub010 CP1 Pz, sub011 Fp1 AF7; no ear bads.
- **sub013 scalp**: for much of the session 30-40 of the 59 EEG channels carry one identical signal (SD after
  subtracting the channel median < 0.5 µV; they record no electrode of their own); the set changes over time and
  by ~4000 s all channels are distinct again: 30 of the 40 trials have 27-42 such channels. The median-based bad
  screen cannot catch it (most channels are affected). These channels are marked bad per trial
  (`copied_channels.json`, from `scripts/newds/yan2024/copies.py`; no other participant of yan2024 or yan2025
  has any). Data kept.

## 6. Alignment
As yan2024: software triggers through the Neuracle trigger box, shipped timing kept (`sw_trigger`), trial = start
trigger + 60 s for each montage at its own trigger. Start-end intervals 60.005-60.024 s (the same ~13 ms excess
as yan2024; not corrected). No stimtrack.

## 7. Cross-subject duration check
As yan2024 (all trials 60 s; only the start-end interval is evidence).

## 8. Data size
As yan2024: ~0.7 GB per participant standardised, ~11 GB; 10.7 h of listening per montage.

## 9. Open questions (defaults taken)
- sub013 scalp copied channels (section 5): default mark them bad per trial and keep all data; with 27-42 bads
  those 30 trials are of little use. The user decides whether to exclude sub013's scalp trials. **Default kept
  (user, 2026-11-29): the copied channels stay marked bad per trial; the ~13 ms start-end trigger excess
  (section 6) is not corrected.**
- The yan2024 open questions (talker labels, nose channel, sound-card drift vs end delay, cEEGrid electrode map).
- Possible participant overlap with yan2024 (section 2).

## 10. Validation (2026-11-28, run-2 validator 3cf81a8, average reference, bads interpolated)
Figures and full json: R/yan2025/run2/validation/validation.png (scalp), R/yan2025/run2/validation_ear/
validation.png (around-ear); trimmed copies `validation.json`, `validation_around-ear-eeg.json` here. Only the low
tier and 0.5-8 Hz coherence are testable (64 Hz envelopes).
- Scalp: **low tier pass**, mean r 0.034, 12/16 subjects significant (sub7, sub8, sub15, sub16 not), group p 0.02 /
  0.048; grand TRF peak 156-170 ms (second at ~270 ms), nothing structured at negative lags; coherence 16/16.
  Offset vs accou2023: median subject +13 ms (CI -20..+99 ms, 10 of 16 estimable).
- Around-ear: **low tier pass**, mean r 0.020, 9/16 significant; coherence 12/16.
- Attended vs ignored (`aad_backward.json`, the yan2024 method): scalp 4-way 60-s accuracy **78.3%** (55-100%),
  attended > mean ignored in 16/16; around-ear **43.6%** (22.5-87.5%), 15/16. sub013 scalp (44 channels bad in
  the union over trials) still decodes at 57.5%.
- Hours: 10.7 h per montage, 40 min per participant.

## Alignment grade
**medium**: software start triggers, shipped timing kept with no correction, confirmed by validation (low tier
passes, TRF peak 156-170 ms, nothing at negative lags, attention decoding well above chance).
