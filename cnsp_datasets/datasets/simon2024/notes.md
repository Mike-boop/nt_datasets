# simon2024: notes

**Investigation report** (WORKFLOW 6b, 2026-11-29): [`investigation/report.md`](investigation/report.md), with
figures. The shipped envelope was filtered causally (0.5-8 Hz Butterworth, order 10; group delay 137 / 92 ms at
2 / 4 Hz) to match the authors' causally filtered 128 Hz EEG; against the zero-phase-filtered Preprocessed EEG that
the adaptor uses it lags the sound by ~0.1 s. Default since 2026-11-29 (user): `envelope_phase="zero_phase"` runs the
authors' filter backwards on the shipped envelope (net zero-phase, no brain-based estimate); `"shipped"` undoes it.
Run 2: the shipped envelope gives TRF lobes at about -50 and +110 ms (MC, SD, SF peaks at negative lags), the
zero-phase one peaks at ~90 and ~260 ms (r 0.0201 -> 0.0228, 15/18 -> 17/18); per-subject GFP peaks move by
+102 ms (median). The trial start itself (Preprocessed sample 2560 = envelope sample 0) is verified by reproducing
the authors' Processed EEG (r 0.99). Grade medium.

Scripts of this exploration: `tmp/review/scripts/newds/simon2024/` (R = `/data_storage/gu08wuvu/datasets/tmp/review`).

## 1. Source
- Simon, Bech, Loquet & Østergaard (2024). Cortical linear encoding and decoding of sounds: similarities and
  differences between naturalistic speech and music listening. Eur J Neurosci 59(8):2059-2074,
  doi:10.1111/ejn.16265 (`data_campaign/papers/simon2024.pdf`).
- Data: Simon, Bech, Loquet & Østergaard (2022), "EEG data of continuous listening of music and speech", Zenodo
  7500806 (doi:10.5281/zenodo.7500806), published 2022-12-15, open access. **No licence is stated on the record**
  (`license: null` in its metadata); the paper is CC BY-NC-ND. The record asks users to cite the paper and the record.
- Shared code: `envelopeextraction_filtering_ordering.m` (read, not run): builds the 128 Hz "Processed" files from
  the "Preprocessed" ones. Aalborg University, InHear project.
- Copy used here: the woody slowpull copy (md5 ok), `R/simon2024/download/zenodo_7500806/`; the zips are extracted
  into `R/simon2024/download/extracted/` (the adaptor globs `**/Preprocessed/` and `**/Processed/`).

## 2. Layout
- `Preprocessed.zip` -> `Preprocessed/S<n>_preprocessed.mat` (MATLAB 5, one per participant, n = 1-13, 15, 16, 17,
  19, 22: the original numbering, 18 participants). `Data.info` (subject, gender, age, nbChannel 64, EEG_fs 512,
  sound_fs 48000); `Data.data` = struct array, one element per kept trial: `TargetType` (e.g. `5_MD.` = item 5 of
  category MD), `EEG` (64 x 35840 float32 = 70 s at 512 Hz), `Engagement`, `Familiarity` (ratings 0-100), `Trial`
  (always 1: useless). No audio.
- `Processed.zip` -> `Processed/Data_{Music_Cello,Music_Danish,Music_Finnish,Speech_Danish,Speech_Finnish}.mat`:
  one struct array per category over all participants: `Participant`, `Trial` (presentation number 1-30),
  `Audio_Name`, `Engagement`, `Familiarity`, `EEG_processed` (64 x 7680 = 60 s at 128 Hz), `Audio_Envelope` (7680).
- `channel_list.mat`: the 64 channel labels in row order (10-10 names in mixed case: `Af7`, `Fc5`, `Ft7`, `Tp7`,
  `Cp5`, `Po7`; the adaptor writes the standard capitalisation `AF7` ...).

## 3. Stimulus <-> trial mapping
- 5 categories x 5 excerpts of 70 s, one loudspeaker 150 cm in front, 60 dBA, LUFS-matched, order randomised:
  MC = Disney songs, melody line replaced by a synthetic cello (no lyrics); MD = the Danish version with lyrics
  (understood); MF = the Finnish version (not understood); SD = Danish audiobook (female reader); SF = Finnish
  audiobook. The paper says the three music conditions are versions of the same songs; the envelope correlation
  of MC item k with MD/MF item k is highest on the diagonal for items 1, 4 and 5 (0.22-0.43 vs ~0.1 off-diagonal;
  items 2, 3 unclear; `song_match.py`), so item k is probably the same song across versions, but this is not
  documented: the adaptor records `item` only.
- 430 trials kept by the authors (MC 87, MD 88, MF 85, SD 84, SF 86 over 18 participants = the paper's counts);
  20-25 per participant. Trials with large artefacts were removed upstream; 4 of 22 participants were excluded
  upstream (not shipped).
- Preprocessed and Processed list exactly the same trials per participant, in the same order
  (`inventory.py`): the Preprocessed order is the presentation order, and the Processed `Trial` gives the
  presentation number (1-30; 30 trials per session, so ~5 per participant were not of this experiment or were
  dropped; unknown). The adaptor uses that number as the trial (run) number.
- Envelopes: identical for one item across participants up to ~3e-10 absolute (float noise; `envelope_identity.py`),
  so one stimulus per item, `MD_5` etc.
- **Time base**, verified with an independent signal: the Processed EEG equals the Preprocessed EEG filtered with a
  causal 10th-order 0.5-8 Hz Butterworth (designed at 512 Hz), decimated by 4 and cut from Preprocessed sample
  2560 (5.0 s) for 60 s: r = 0.991-0.993 per trial, SD ratio 1.00 (`reproduce_processed.py`; a zero-phase
  comparison puts it 62.5 ms earlier, the causal filter's delay, `verify_offset.py`). The envelope was cut at the same
  5 s (script). So the envelope starts at Preprocessed sample 2560, and the adaptor's trial starts there. (The shared
  script designs the EEG filter with `SampleRate` 128 while applying it at 512 Hz; the shipped data were not made
  that way: that design gives r = -0.4.)

## 4. Speech features available
- No audio published (copyrighted Disney songs and audiobooks). Only the authors' envelope: 32 gammatone bands
  50 Hz-20 kHz (MATLAB `gammatoneFilterBank`), |Hilbert|, causal 10th-order Butterworth 0.5-8 Hz at 48 kHz
  (`designfilt` + `filter`), resampled to 128 Hz (`resample`), averaged over bands, samples 641-7680 (5-65 s). Values
  ~1e-4, zero-mean (band-passed).
- No transcripts, lyrics or annotations.

## 5. Neural data
- g.tec g.HIamp-Research, 64 scalp electrodes (10-10), recorded at 2400 Hz; impedances <= 5 kOhm. No EOG, mastoids
  or peripherals shipped; no digitisation (template `standard_1005` positions).
- Preprocessed (record + paper): EEGLAB 2021.1; 0.5-45 Hz FIR band-pass; re-referenced to the average of all scalp
  electrodes; noisy channels interpolated (which ones is not shipped); SOBI ICA with ICLabel, eye and noise
  components removed; downsampled to 512 Hz; trials with large artefacts discarded. **The original reference is not
  recoverable**: the data stay average-referenced. No channel is flat.
- Units: µV (median trial SD 5.0-8.6 per participant after the authors' 0.5-45 Hz filter: plausible µV), scaled
  to V. Rate 512 Hz kept.
- Least processed EEG available = Preprocessed; the adaptor uses it (the Processed EEG is additionally causally
  filtered at 0.5-8 Hz and at 128 Hz).

## 6. Alignment
- No triggers, events or onset information shipped; the trials (70 s epochs) were cut by the authors. Trigger
  source unknown. One loudspeaker at 150 cm adds ~4.4 ms acoustic delay (not corrected).
- Onset: the shipped timing is kept (trial = Preprocessed sample 2560 = envelope sample 0).
- **Causal-filter delay of the shipped envelope.** The envelope was filtered causally (0.5-8 Hz Butterworth, order
  10), and the authors' 128 Hz EEG with the same filter, so the two matched in their analysis. The Preprocessed EEG
  is not causally filtered (EEGLAB FIR filters are zero-phase), so against it the shipped envelope lags the sound by
  the filter's group delay: 367/137/101/92/103/115 ms at 1/2/3/4/6/8 Hz (impulse response peaks at 70 ms;
  `filter_delay.py`). TRF latencies read off the shipped envelope are therefore ~0.1 s too short. Option
  `envelope_phase="zero_phase"` applies the same Butterworth backwards at 128 Hz, which makes the net envelope
  filter zero-phase (|H|^2, as filtfilt) without any estimate from the brain; it leaves a backward-filter transient
  in the last ~1 s of the 60 s envelope. Default: `zero_phase` since 2026-11-29 (user decision, see 8 and 10);
  `envelope_phase="shipped"` keeps the envelope as published.
- Drift: not measurable (no triggers, one epoch per trial, no audio).

## 7. Cross-subject duration check
- Every trial is 70 s of EEG (35840 samples at 512 Hz), every envelope 60 s; the adaptor writes 65 s of EEG per
  trial (5-70 s) and the 60 s envelope (the longer signal is cut at the point of use).
- Data size: 430 trials x 60 s of stimulus = 7.17 h over 18 participants, 0.40 h per participant (mean; range
  0.33-0.42, 20-25 trials); EEG written: 7.76 h. Per task: music 260 trials (4.33 h), speech_in_quiet (SD) 84 (1.40 h),
  foreign_speech (SF) 86 (1.43 h).

## 8. Open questions (with recommended defaults)
1. Envelope phase: keep the shipped causal envelope (default, as published) or make it zero-phase
   (`envelope_phase="zero_phase"`)? Recommended: switch the default to `zero_phase` if the validation below confirms a
   ~0.1 s TRF latency shift; it removes a documented processing delay, not a brain-based estimate.
   **Decided by the user (2026-11-29): `zero_phase` is the default**; `shipped` stays available (section 10).
2. Licence: none stated on Zenodo. Recommended: list as "no licence stated; cite paper + record" and ask the
   authors (the user sends upstream issues).
3. Audio: not published (copyright). Recommended: envelope-only, low tier.
4. Bad channels: interpolated upstream, not listed. Recommended: none marked.

## 9. Validation and grade
Run-2 validator (average reference, all 18 subjects, bads interpolated), 2026-11-28; results in
`tmp/review/simon2024/run2/validation{,/cond_<c>}` (shipped envelope) and `validation_zero_phase{,/music,/speech}`.
- **Shipped envelope (default until 2026-11-29, now `envelope_phase="shipped"`):** low tier passes (mean r
  0.0201, 15/18 subjects above the circular-shift null, coherence 17/18), grand-TRF GFP peak 109 ms, **but with
  a second lobe at about -50 ms**, and per condition the TRF peak sits at negative lags for MC (-141 ms), SD
  (-125 ms) and SF (-109 ms) (MD/MF +94 ms). Offset vs the accou2023 template at 0.5-8 Hz: -68.7 ms [-82.8,
  +12.9]. This is what the causal 0.5-8 Hz filter on the envelope (section 6: ~0.1 s group delay) predicts.
- **`envelope_phase="zero_phase"` (default since 2026-11-29):** mean r 0.0228, 17/18 subjects, coherence 17/18;
  grand TRF with peaks at ~90 and ~260 ms and nothing large at negative lags; music peak 266 ms, speech 172 ms
  (both 17/18 and 16/18 subjects). Offset vs accou2023 -72.7 ms [-83.2, -7.7] (the 0.5-8 Hz offset is coarse and
  template-sensitive, LESSONS; read the TRF shapes rather than this number).
- No mlr/brainstem tiers (512 Hz EEG but envelope-only, 128 Hz).
- **Grade: `medium`** with `zero_phase`, the default (authors' epochs, trigger source unknown, a documented
  processing delay of the shipped envelope removed by running the authors' own filter backwards; no brain-based
  estimate). The zero-phase copy is in `run2/standardised_zero_phase` (the shipped-envelope copy
  `run2/standardised` was deleted on 2026-11-29; its validation stays in `run2/validation`).
- Figures: `tmp/review/simon2024/run2/validation/validation.png`,
  `tmp/review/simon2024/run2/validation_zero_phase/validation.png` (+ per-condition folders).

## 10. Default changed to `zero_phase` (user decision 2026-11-29)
- `envelope_phase="zero_phase"` is the default; `envelope_phase="shipped"` gives the envelope as published. Reason:
  the shipped envelope is causally filtered (~0.1 s group delay at 2-4 Hz, section 6), which puts TRF peaks at
  negative lags (section 9); the zero-phase version removes that delay with the authors' own filter, without any
  estimate from the EEG. Grade `medium` (section 9).
- Check (2026-11-29): one trial (S1, presentation 2, `MD_5`) standardised with the new default is byte-identical to
  `tmp/review/simon2024/run2/standardised_zero_phase` (made with `envelope_phase="zero_phase"`) in its EEG, envelope,
  events and channels; the sidecar differs only by the `reference`, `montage` and `bad_channels` fields added to
  the adaptor after that copy was made (and `EEGReference`, filled from `reference`).
