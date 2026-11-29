# marion2021: notes

Marion, Di Liberto & Shamma (2021), "The Music of Silence. Part I: Responses to Musical Imagery Encode Melodic
Expectations and Acoustics", J Neurosci 41(35):7435-7448. 21 professional musicians, BioSemi 64 channels, one
session of 88 trials of ~28 s: 4 monophonic Bach chorale melodies x 11 repetitions x 2 conditions (listening,
imagery), shuffled. **Only the 44 listening trials are standardised**; the imagery trials (no sound) are not
included. The release ships the authors' **preprocessed EEG at 64 Hz** (0.1-30 Hz, average reference, interpolated
channels), not raw data. Scripts: `tmp/review/scripts/newds/marion2021/` (explore*.py, align*.py, midi.py,
chans.py, plotwav.py).

## 1. Source
- Dryad doi:10.5061/dryad.dbrv15f0j, 3 files: `ImageryData.mat` (1,503,601,999 B), `original_stim.zip`
  (14,043,961 B), `README.txt`. Downloaded 2026-11-28 (`download_log.tsv`). Dryad needs a token
  (`DRYAD_CLIENT_ID`/`DRYAD_CLIENT_SECRET` or `DRYAD_TOKEN` in secrets.json).
- **Licence: CC0 1.0** (Dryad).
- Paper: `data_campaign/papers/marion2021.pdf`. Companion paper (Di Liberto et al. 2021, Part II, decoding) uses
  the same data. No analysis code shared.

## 2. Layout
- `ImageryData.mat` (MATLAB v5): `downFs` = 64; `eeg{1,21}{1,2}{1,44}` = (1803 x 64) float64 per trial,
  conditions (listening, imagery); `stim` with the same nesting = (1803 x 1) IDyOM expectation vector (impulses at
  note onsets, height = information content), notes within 500 ms of a metronome pulse removed (README, paper).
- `original_stim.zip` -> `original_stim/audio/chor-{019,038,096,101}.wav` (44.1 kHz, 16-bit, stereo; 36.0 s for
  019/038, 33.64 s for 096/101), `original_stim/midi/chor-*.mid` + `Score.pdf`. macOS metadata (`__MACOSX/`,
  `.DS_Store`) is skipped by the downloader's extraction. README: "left channel is the metronome".

## 3. Stimulus <-> trial mapping
- No trial table is shipped. Every trial is 1803 samples (28.17 s). The expectation vectors take exactly 4 forms
  (462 trials each = 21 subjects x 11 listening + 11 imagery), with 27, 28, 29 and 38 note onsets.
- **Verified against the MIDI** (`align.py`): each form's onsets (sample / 64) coincide with one MIDI file's note
  onsets at offset 0 (100 % of onsets within 20 ms): 27 -> chor-019, 28 -> chor-038, 29 -> chor-096,
  38 -> chor-101. The onset sample is round/floor(MIDI time x 64) with no added delay. So **trial sample 0 = MIDI
  time 0** (the first downbeat; notes at 0, 2.4, 4.8 s ... are the removed metronome-pulse notes). The adaptor
  identifies the melody by the onset count and checks that every trial of a melody has the identical vector.
- Trial number = shipped index + 1 within the listening condition (presentation order and the interleaving with
  imagery are not shipped); melody, repetition (count in shipped order) and shipped index in the provenance.
- Same 4 stimuli for every subject; nothing missing (21 x 44 listening trials).

## 4. Stimuli
- Played wav (`audio_wav_channels`, figure `tmp/review/marion2021/wav_channels.png`, zoom `wav_zoom.png`):
  - left channel: **metronome** = 150 ms rectangular pulses (drove the Peterson Body Beat vibrotactile clip on the
    left ankle): two cue pulses at 0 and 0.3 s, a 4-beat count-in at 2.4/3.0/3.6/4.2 s, then one pulse per 2.4-s
    bar from 4.8 s (pulse onsets at k x 0.6 s + 0.9 ms);
  - right channel: **music** (Fender Rhodes synth, monophonic): a cue note at 0.6 s (the key/first pitch,
    decaying until ~2.9 s), then the melody. **The note attacks follow MIDI time + 4.8 s by a per-melody lag**
    (`lag_per_melody.py`, median over notes of the largest 2-ms RMS rise): **chor-038 38.1 ms, chor-096 37.6 ms,
    chor-101 40.2 ms** (the paper's "constant lag of 35 ms ... to compensate for perceptual auditory-tactile
    delays"), but **chor-019 only 5.4 ms** (IQR 1-10 ms). chor-019.wav is dated 2019-10-14, the others 2019-09-18
    (zip timestamps), so chor-019 may have been re-rendered without the compensation, either before or after the
    recordings; whether the shipped chor-019.wav is the file played is unknown. The music still starts on the
    metronome grid in all four (the cross-correlation in `align2.py` gives 4.802 s for chor-019 and 4.838-4.839 s
    for the others). Pointed out by the simon2024 worker on 2026-11-28 and confirmed here.
- **Trial start in the wav = 4.8 s** (the first melody downbeat on the metronome grid = MIDI time 0). Stimuli
  written: `audio/chor-NNN` = right channel from 4.8 s to the end (31.2 / 28.84 s; longer than the 28.17-s trial,
  not cut), `tactile/chor-NNN_metronome` = left channel, same crop (both `is_attended`, as guilleminot2021's
  tactile stream). The cue note and count-in (before the trial) are not part of the EEG trial.
- `expectation=True` adds the shipped IDyOM expectation vector (64 Hz, feature `expectation`; model-derived, off by
  default).
- Whether the loudspeaker (one Genelec 8010) received only the right channel is not stated; the metronome was
  intended as tactile only (paper).

## 5. Neural data
- BioSemi ActiveTwo, recorded at 2048 Hz; shipped **preprocessed at 64 Hz** (paper, README): zero-phase
  Butterworth (order 3) 0.1-30 Hz, downsampled to 64 Hz, re-referenced to the average of the 64 channels, channels
  with variance > 3x their neighbours spline-interpolated. Output stays at 64 Hz (native release rate);
  info highpass/lowpass set to 0.1/30 Hz. The 3 EMG channels (tongue, masseter, forearm) are not shipped.
- **Units: BioSemi ADC counts, scaled by 31.25 nV to V** (as diliberto2020, same lab and pipeline). Evidence
  (`chans.py`): 1-8 Hz channel SD (shipped average reference) = 69-230 per subject, i.e. 2.2-7.2 uV as counts
  (plausible; as uV it would be 70-230 uV, implausible for filtered scalp EEG); 0.1-30 Hz SD 210-480.
- **Channel order = BioSemi 64 (A1-B32 = Fp1 ... O2)**: no labels are shipped; the `biosemi64` order gives a
  nearest-neighbour (4 nearest) 1-8 Hz correlation of 0.74-0.85 per subject vs 0.06-0.19 for the best of 50 random
  permutations. Template positions (`biosemi64`).
- Reference: average (channel mean is 0.03-0.26 SD, not 0: re-referenced before the interpolation). No bads
  marked: the authors interpolated noisy channels. Frontal channels > 3x the median 1-8 Hz SD in several subjects
  (blinks; no ICA was applied). No EOG, trigger or audio channel.

## 6. Alignment
- Triggers: not shipped; the presentation was Python code (paper); hardware/software unknown. Trials were cut by
  the authors at a fixed point; the expectation vectors put note onsets at MIDI times from trial sample 0.
- Assumption (only reading consistent with the shipped vectors): EEG trial sample 0 = wav 4.8 s (MIDI time 0, a
  metronome pulse). The audio as shipped then sounds 38-40 ms (chor-038/096/101) or ~5 ms (chor-019) later
  than the authors' onset vectors; it is stored unchanged, with no per-melody shift. If chor-019 was played with
  the same ~38 ms lag as the others (the shipped file being a later render), its stored audio is ~33 ms early
  against the EEG. If the authors cut at the first sound rather than at the pulse, every stored audio is late by
  its lag. Both effects are below what the validation resolves at 64 Hz (0.1-30 Hz) and are not corrected.
  Recorded in the provenance notes.
- Drift: not measurable (28-s trials, no triggers); negligible at 64 Hz.
- `alignment_method` `onset_only`, `trigger_type` unknown.

## 7. Size
- 21 subjects x 44 listening trials x 28.17 s = 0.344 h per subject (all equal), 7.23 h in total.
- Standardised (default sink): ~20 MB EEG per subject + 8 stimulus wavs; 0.5 GB in total.

## 8. Open questions (recommended defaults in brackets)
1. Units counts x 31.25 nV. [Accept: section 5.]
2. Trial start = wav 4.8 s (MIDI time 0); the audio is kept as shipped, with its lag after the metronome (38-40 ms,
   but ~5 ms in chor-019; section 4). [Accept; no per-melody correction without evidence of which chor-019 was
   played; a per-melody TRF lag cannot resolve 33 ms at 64 Hz.]
3. Imagery trials not included (no sound; not a listening task). [Accept; an option could add them later.]
4. Metronome stored as a `tactile` stimulus. [Accept.]

## 9. Validation and grade
- Run 2 (2026-11-28): full standardisation (924 trials, 21 subjects, `check_counts` OK, 0.5 GB,
  `tmp/review/marion2021/run2/standardised`); validator run2-validation 3cf81a8, all 21 subjects, average reference,
  `tmp/review/marion2021/run2/validation/{validation.json,validation.png}`.
- Low tier (0.5-8 Hz forward model): mean r 0.065 (median 0.059); **21/21 subjects above the circular-shift null**
  (population p_circ 0.02). The grand TRF is clean: nothing at negative lags, peaks at ~125 ms and ~250 ms (P1/P2
  of note onsets). The validator flags the tier `pass: false` only because the **mismatched-stimulus null is
  uninformative** here (p_mismatch 1.0): the "other trials" are the same 4 melodies (10 of the 43 other listening
  trials are the same melody) on the same 100-bpm grid, so a mismatched envelope predicts about as well. Not a
  timing problem. 101 of the per-trial lag-sweep peaks hit the search edge (short 28-s trials at 64 Hz).
- Coherence (128 Hz validator setting, data at 64 Hz): 21/21 subjects significant, peaks at the beat rate
  (1.67 Hz) and harmonics.
- Offset vs accou2023 template (0.5-8 Hz, broad and unreliable per LESSONS): +70 ms [-25, +78]; not interpreted.
  No mlr/brainstem tiers (64 Hz, low-passed at 30 Hz).
- **Grade: medium** - trigger source unknown, the authors' trial cuts kept (trial start = MIDI time 0, verified
  against the shipped expectation vectors); validation confirms tracking (21/21 subjects vs circular null, plausible
  TRF latencies, nothing at negative lags); no correction needed.
- Validation tier: `low` (circular-shift null; the mismatch null cannot be used with 4 repeated melodies). Recorded
  as `low` on the circular-shift null alone (user, 2026-11-29); chor-019 (~5 ms vs 38-40 ms lag in the other three)
  is kept as shipped.
