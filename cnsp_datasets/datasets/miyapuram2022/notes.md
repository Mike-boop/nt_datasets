# miyapuram2022 (MUSIN-G): notes

Miyapuram, Ahmad, Pandey et al. (2022), "Music Listening-Genre EEG dataset (MUSIN-G)", Data in Brief 45:108663.
20 Indian listeners (non-musicians), EGI HydroCel GSN 128 + Cz reference (NetStation 5.4, NetAmps 400), 12 songs of
different genres (~100-133 s each), each heard once with eyes closed, in a randomised order, followed by
familiarity and enjoyment ratings. The trials are read from the **raw continuous recordings in `sourcedata/`** (1000 Hz
for 11 subjects, 250 Hz for 9), not from the per-song BIDS runs (downsampled to 250 Hz). Scripts:
`tmp/review/scripts/newds/miyapuram2022/` (explore.py, screen.py; results in `tmp/review/miyapuram2022/screen.json`).

## 1. Source
- OpenNeuro ds003774 v1.0.2 (doi:10.18112/openneuro.ds003774.v1.0.2), downloaded 2026-11-28 (1843 files, 18 GB;
  `download_log.tsv`). **Licence: CC0** (`dataset_description.json`).
- Paper: `data_campaign/papers/miyapuram2022.pdf`. Earlier uses: Pandey et al. 2021 (BIBM), Sonawane et al. 2021
  and Pandey et al. 2022 (ICASSP). The authors' preprocessing code is on GitHub (BrainLab-IITGN/Music-Project; not used).

## 2. Layout
- `sourcedata/sub-XXX/eeg/sub-XXX_task-ListeningandResponse_eeg.set`: the whole session, continuous (EEGLAB),
  with events. Sizes: 260 MB at 250 Hz, ~1 GB at 1000 Hz. `_eeg.json` `SamplingFrequency`: 1000 Hz for
  sub-006..010 and sub-012..017 (11 subjects); 250 Hz for the rest.
- `sub-XXX/ses-NN/eeg/..._task-MusicListening_run-1_eeg.set`: one file per song, 250 Hz. Their events.tsv files
  are copies of the whole session's events ("the events timeline in segmented data must be ignored", README/CHANGES).
- `Code/ESongs/N.esh.wav`: the 12 songs played (**8 kHz, 16-bit, stereo**; the channels differ, r 0.51-1.0;
  song 7 is near-mono with inverted channels, r -0.08). `Code/` also has the eye-close and eye-open beeps and
  `Experiment_NSMusic.es2`, an E-Prime 2 file whose content is an encoded binary blob, so it cannot be read as text.
- `stimuli/Song_Description` (title, artist, genre, duration, tempo) and `stimuli/Behavioural_data` (Subject,
  Song_ID, Enjoyment, Familiarity: 1 = most enjoyable / most familiar).

## 3. Stimulus <-> trial mapping
- Events in the continuous file (E-Prime NetStation extension): `SESS`, `CELL` (x13), `bgin`, `clyp`, `stim`
  (2-min eyes-closed baseline), `opyp`, then per song `bgin`, `fxcl` (eye-close beep + 10 s silence), `stm+`
  (song start), `fxnd` (song end), `resp` x2 and `TRSP` x3 (ratings). There are no DIN (hardware) events. Two
  `boundary` events (recording pauses) per subject, both before the first song; none falls inside a song in any
  subject.
- The song of each `stm+` is not in the events, because the `CELL` and `TRSP` values were lost in the conversion.
  **It is identified by the `stm+` -> `fxnd` interval**, which matches exactly one wav duration in every subject
  (residual 31-62 ms against the wav, never closer to another song; durations differ by at least 0.47 s).
- **Verified independently** (`explore.py`, sub-001): each per-song run file `ses-NN` is a sample-exact copy of the
  continuous data from `fxcl` to `fxnd`, and the run labelled `ses-NN` (= song NN, README) contains the `stm+`
  whose interval matches wav NN, for all 12 songs. All 20 subjects heard all 12 songs once (240 trials); the
  presentation order is randomised per subject (`screen.log`).
- Trial = presentation position (1-12); stimulus `songNN`; condition `songNN`. Song, title, genre, lyrics language
  (songs 2 English, 8 Hindi, 9 Gujarati; the others are instrumental), marker times, and the subject's enjoyment and
  familiarity ratings are in the provenance.

## 4. Stimuli
- Raw audio: the played 8-kHz stereo wavs (both channels kept, since they differ). They include their leading
  silence (0-1.07 s), so trial t = 0 is the start of the wav. Tempo and genre are in `Song_Description`. The beeps
  are not stored: they are not continuous stimuli and fall outside the trials.

## 5. Neural data
- EGI NetAmps 400, HydroCel GSN 128 (E1-E128) + E129 = **Cz, the recording reference** (all zeros). `_eeg.json`
  says no filters. MNE reads the EEGLAB data as uV -> V. The 1-8 Hz channel SD during songs (median over
  channels, original Cz reference) is 4-19 uV in 17 subjects. It is 38 uV in sub-015, 53 uV in sub-018 and
  111 uV in sub-020; these have nearest-neighbour r of 0.87-1.0, i.e. common-mode noise of the reference, which
  an average reference removes.
- Output at the native rate (1000 or 250 Hz, never resampled). E129 renamed `Cz` (type eeg); template positions
  `GSN-HydroCel-129` (the shipped electrodes.tsv are template coordinates in cm). No EOG/ECG/audio channels.
- **Bad channels** (`screen.py`, song segments only, original reference): Cz (flat reference) in every subject, plus
  channels with 1-8 Hz SD > 5x the subject median and a mean correlation with the 4 nearest neighbours (r_nb) < 0.5,
  or r_nb < 0.1 with SD > 2x, or 30+ Hz SD > 50x the median (dead, bridged-away or EMG/electrical-noise-only):
  sub-001 E114 E119; sub-003 E49 E55; sub-005 E44; sub-007 E56 E120; sub-008 E56 E99 E107; sub-011 E114;
  sub-012 E13; sub-013 E78; sub-014 E66; sub-016 E48 E57 E119; sub-017 E44 E52 E56; sub-018 E48; sub-019 E42 E47
  E48; sub-020 E45 E46 E113 E114 E125. Channels with high but neighbour-correlated variance (face/eye
  electrodes, e.g. sub-014 E8 E38 E128) and moderate 30+ Hz muscle noise (neck/temporal, e.g. sub-019) are not
  marked.

## 6. Alignment
- Onset = the E-Prime `stm+` marker, sent through the NetStation extension (TCP, software) when the sound object
  started; there is no DIN/photodiode/audio channel, so the acoustic latency is unknown. Speakers: Harman Kardon
  SoundSticks (the paper calls them "Bluetooth"; whether they were driven over Bluetooth, which typically adds
  100-250 ms, or a cable is not stated). Trial onset is the nearest EEG sample to the marker (<= 2 ms at 250 Hz).
- Trial length = `stm+` -> `fxnd` (the song plus 31-62 ms). The stimulus is not cut.
- Marker timing (`screen.json`, 240 trials): `fxnd - stm+ - wav duration` = 44.4 +- 6.8 ms. The residual is
  song-specific (a per-song base of 31-43 ms) plus steps of 0 / 1-4 / 14-20 ms, i.e. one frame of a ~60 Hz
  display: E-Prime marker jitter of about a frame (~17 ms peak to peak). A linear fit against song length gives
  170 ppm, but it is confounded by the per-song base (12 songs). This is E-Prime timing, not a sound-card or
  amplifier clock, so **no drift is estimated or corrected**.
- `alignment_method` `sw_trigger`, `trigger_type` software. Expected grade: `medium` if validation shows a
  plausible TRF latency and nothing at negative lags; `poor` (brain-based onset applied) if the TRF is shifted by
  hundreds of ms (Bluetooth latency).

## 7. Size
- 240 trials; song durations 100.0-132.7 s; per subject the sum of the 12 songs = 1432.6 s = **0.398 h** (same for
  all subjects); 7.96 h in total.
- Standardised: ~180 MB per 250-Hz subject, ~710 MB per 1000-Hz subject (pilot), ~9.5 GB in total.

## 8. Open questions (recommended defaults in brackets)
1. Source: the continuous `sourcedata` recordings at the native rate (1000 Hz in 11 subjects), not the 250-Hz
   per-song runs. [Accept.]
2. Onset = `stm+` marker, no latency correction (unknown speaker latency). [Accept unless validation shows a large
   shift: see section 9.]
3. Bad channels by the screen in section 5; Cz (reference) marked bad because it is flat. [Accept.]
4. Trial = presentation position; the song is the stimulus name / condition. [Accept.]

## 9. Validation and grade
- Run 2 (2026-11-28): full standardisation (240 trials, 20 subjects, `check_counts` OK, 8.0 h, 9.3 GB,
  `tmp/review/miyapuram2022/run2/standardised`); validator run2-validation, all 20 subjects, average reference,
  bads interpolated: `tmp/review/miyapuram2022/run2/validation/{validation.json,validation.png}`.
- **Low tier (0.5-8 Hz): fails per subject.** Mean r 0.005 (median 0.007); 6/20 subjects above the
  circular-shift null (1, 14, 16, 17, 19, 20). At the population level p_circ is 0.02 and p_mismatch is 0.10.
  Grand-average TRF: a fronto-central peak at ~95 ms and a second one at ~220 ms, which are plausible auditory
  latencies. The baseline at negative lags is noisy (subject-mean GFP at negative lags is up to 0.97 of the
  peak), and the per-subject lag-sweep peaks are scattered from -94 to +469 ms. Responses to 2-min songs heard once
  with eyes closed are weak, so this cannot confirm the onsets. It does not suggest a large (Bluetooth-size)
  latency: such a latency would put the first peak at >= 250 ms.
- Coherence 0.5-8 Hz: passes (p 0.01, 13/20 subjects). 30-60 / 30-250 Hz (11 subjects at 1000 Hz): not
  significant, with a regular ~10-ms ripple at all lags (an artefact, as in guilleminot2021/chen2026). The
  high-frequency coherence rises above 100 Hz in the complex mean: likely electrical or acoustic pickup of the
  speakers, not interpreted.
- Offset vs accou2023 (0.5-8 Hz, unreliable): +59 ms [-41, +69]; the per-subject values range from -98 to +78 ms.
- **Grade: `medium` (user decision, 2026-11-29; an exception to the grade rule, since the low tier fails: 6/20 subjects, and the population test passes only against the circular-shift null, p_mismatch 0.10). Justification: plausible TRF latencies of 95 and 220 ms.** Earlier proposal: `medium` (provisional). The onsets are software markers, the
  shipped timing is kept, and the TRF latency is plausible, but the low tier is not passed (6/20 subjects). The strict
  reading of docs/ALIGNMENT.md would leave it unconfirmed. No brain-based correction is warranted: there is no
  evidence of a large offset.
- Validation tier: `none` (population-level tracking only: p_circ 0.02, coherence 13/20).
