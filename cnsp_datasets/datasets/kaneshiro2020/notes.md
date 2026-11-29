# kaneshiro2020: NMED-H (Naturalistic Music EEG Dataset - Hindi), Stanford Digital Repository

Explored 2026-11-28 from the listing and README, downloaded and standardised 2026-11-28 (EEG **without stimuli**,
user decision 2026-11-28, straetmans2021 precedent). Shared code with the other NMED datasets (losorelli2017 NMED-T,
dauer2021 NMED-M, kaneshiro2024 NMED-E): `cnsp_datasets/datasets/nmed_base/`.

## 1. Source
- Stanford Digital Repository, druid `sd922db3535` (https://purl.stanford.edu/sd922db3535), CC BY (README
  v2.3.0). Download entry `kaneshiro2020` (source `sdr`, md5-checked), excluding the aggregated cleaned EEG
  (`CleanEEG*`), the RCA outputs (`RCA*`, `rcaOut*`) and the separately listed example files (`*_Imputed.mat`,
  `S1_1_raw.mat`, which is also in zip 1).
- Kaneshiro B, Nguyen DT, Norcia AM, Dmochowski JP, Berger J (2020). Natural music evokes correlated EEG responses
  reflecting temporal structure and beat. NeuroImage 214:116559 (`data_campaign/papers/kaneshiro2020.pdf`).
- No code in this release (the README refers to `parseDIN.m`, which only splits the DIN cell array; the logic is
  ported in `nmed_base/clicks.py`).

## 2. Layout
- `RawEEG_individualRecordings_{1..4}.zip` (2.1 GB each; with macOS metadata `__MACOSX/`, `.DS_Store`): 97 files
  `S<n>_<1|2|2a|2b>_raw.mat` (MATLAB v5: `X` 129 x T double, `fs` = 125, `DIN_1` 4 x n cell). The downloader does not
  extract (`extract_archives=False`); each zip was extracted into its own empty folder (`download/unzip_<i>/`,
  without `__MACOSX` and `.DS_Store`). The adaptor finds the files recursively under the download folder.
- `stimAssignment.mat` (16 stimuli x 12 participants), `behaveStruct_{a,b}.mat` (ratings per listen).

## 3. Stimulus <-> trial mapping
- 48 participants (S1..S58 with gaps: participants excluded by the authors are absent), 16 stimuli = 4 Hindi pop
  songs x 4 versions; each participant heard 4 assigned stimuli (`stimAssignment.mat`) in two listens: recording 1 =
  listen a, recording 2 = listen b, 4 trials each, order varying. 384 trials.
- Trigger codes: 21-24 intact song 1-4, 25-28 reversed, 29-32 phase-scrambled, 33-36 measure-shuffled (README
  table). Other codes: 126 (start of each file, no click), 10 space bar, 11 start of ratings, 1-9 ratings.
- Verified independently: (a) every recording's trial codes are among the participant's assigned stimuli
  (`stimAssignment.mat`, checked by the adaptor); (b) listen a = recording 1: the four ratings after code 11 in
  recording 1 equal `behaveStruct_a` (stimulus 21: S1 [9 9 9 8], S4 [7 8 7 5], S6 [9 9 7 7]).
- S15: recordings 1, 2a and 2b (README). 2a holds a complete first trial (22) and a cut second trial (25, 4 clicks,
  the recording ends ~3 min in); 2b repeats 25 complete. The cut 25 of 2a is skipped (`KNOWN_INCOMPLETE`); any
  other trial that does not fit in its recording makes the adaptor raise.
- Trial length: the README gives the iTunes trim points of the intact songs (44.1 kHz samples, inclusive):
  11737729, 11710898, 11599183, 11988658 samples = 266.161, 265.553, 263.020, 271.852 s. The derived versions are
  "derived from the original (trimmed) versions" and taken to have the same length: the interval from the audio
  onset to the next event (code 11, start of ratings) is the same per song across versions and participants
  (song 1: 267.97 s for 21/25/29/33, SD 4-6 ms; song 2 266.96; song 3 264.96; song 4 272.97 s), i.e. the
  presentation software waited a fixed time per song whatever the version.

## 4. Stimulus features
- **None included.** The audio is commercial (iTunes) and not published. The intact and reversed versions could be
  rebuilt exactly from purchased files with the README's trim points (mono = mean of the two channels; reversed =
  time-reversed); measure-shuffled and phase-scrambled need the authors' measure boundaries / random phases (ask
  Blair Kaneshiro). Hook: adaptor option `audio_dir` (must stay None for now; not implemented).

## 5. Neural data
- EGI GES 300, 128-channel HydroCel GSN, vertex (Cz) reference; `X` row 129 = the all-zero reference (checked on
  every file by the adaptor; kept as channel `VREF`). **Not raw**: filtered 0.3-50 Hz (Net Station, zero-phase) and
  downsampled to 125 Hz by the authors (README); kept at 125 Hz as shipped. Large DC offsets remain (README):
  high-pass before use.
- Units: uV (1-40 Hz SD per channel, median ~7-10 uV), read into V. Channels E1..E128 + VREF, positions
  GSN-HydroCel-129 template (MNE; Cz renamed VREF). No peripherals in this release.
- Bad channels per recording: 1-40 Hz SD (median over 10 s windows of the whole recording) > 5x or < 1/5 of the
  median over E1..E128, listed in `info['bads']`, kept in the data.

## 6. Alignment
- Trigger 128 = a click on the second audio channel (not played; paper: precise time-stamping by sending clicks
  from the second audio channel to the amplifier), 1 s into the audio and every 60 s after: a hardware time stamp
  of the sound card's output. Onset = first 128 after the trial trigger - 1 s (README), on the audio clock (the 1 s
  is scaled by the measured drift). DIN onsets are in ms of the 1 kHz acquisition; EEG sample k at 125 Hz is taken
  to be at 8k ms (README: `round(onset / 8)`); a possible 0/1-based index offset of the DIN is <= 1 ms.
- Clicks are collected up to the next trial trigger (key presses can occur in between: S35_1 has a space bar press
  during trial 29). A click > 3 ms off the line through the others is dropped as a DIN glitch (S51_2 trial 26:
  last click 12 ms late; listed in `dropped_clicks_ms`).
- Drift (`R/kaneshiro2020/click_timing.{png,tsv}`, `tmp/review/scripts/newds/nmed/click_timing.py`): 5 clicks per
  trial (4 in two trials), click residual SD median 0.48 ms (max 0.73; 1 ms DIN resolution). Per recording (common
  slope of all its clicks): median -37.1 ppm (IQR -37.5..-36.3, range -39.2..-34.6); per subject mean -36.9 ppm
  (SD 0.7, range -39.2..-35.8). Per-trial fits: median -36.7, SD 1.75 ppm (quantisation). **Applied by default**
  (hardware; `drift="clicks"`): each recording's slope, in the single resample (`clock.crop_on_audio_clock`, native
  125 Hz, spline); ~10 ms over a 270 s trial. `drift="none"` turns it off.
- Software trigger lead (audio onset - trial trigger): median 67 ms (56-80 ms); the trial triggers are not used for
  timing.
- Loudspeakers (Genelec 1030A) 120 cm from the listener: ~3.5 ms acoustic delay, not corrected.
- Neural-only check (`R/kaneshiro2020/onset_erp.{png,json}`, `scripts/newds/nmed/onset_erp.py`): the ERP at the
  click-derived audio onset (average reference over good channels, 1-20 Hz, frontocentral cluster, 48 subjects)
  shows an auditory onset response, N1 136 ms (-2.2 uV), P2 200 ms (+3.6 uV); at the software trigger the same
  response is ~67 ms later, as expected from the lead.

## 7. Cross-subject duration check
- No end trigger; trial length from the README trim points (section 3). The fixed onset-to-ratings interval per
  song (SD 4-6 ms over 24 trials) is consistent with equal lengths of the four versions.

## 8. Open questions (user)
1. Stimulus audio: buy the four songs and rebuild intact/reversed (exact), ask the authors for the scrambled
   versions? [Not now; hook `audio_dir` left for it.]
2. Only the authors' 0.3-50 Hz / 125 Hz version exists (no 1 kHz raw in the release). [Kept as shipped.]

## Standardisation (2026-11-28)
- `R/kaneshiro2020/run2/standardised` (6.2 GB): 384 trials, 48 subjects, check_counts OK (records 384, table 384,
  files 384), 28.4 h (0.59 h per subject, 8 trials).
- Validation: **none possible** (no stimulus; the validator needs one): `validation_tier` none.
- Stimulus-free sanity (`scripts/newds/nmed/sanity.py`, `R/kaneshiro2020/sanity.{json,tsv}`): all 384 trials at 125 Hz, 129
  channels; median channel SD after a 1 Hz high-pass 6.8 uV (trials 3.6-17.9 uV, none outside 1-200 uV); no flat
  (VREF excluded) or NaN channels; bad channels per recording median 2 (0-11).
- The first standardisation (bads from the whole-recording SD; `run2/standardised_wholerecbads`, superseded) was
  redone after the bads rule changed (kaneshiro2024 S07); the raw zips were downloaded again for it.

## Alignment grade
- `none`: no stimulus, so the alignment cannot be checked with a model. Onsets and drift are hardware (click from
  the audio output to the EEG DIN, 0.5 ms residuals) and an onset ERP is present; with the audio the grade would be
  `good` once checked.
