# losorelli2017: NMED-T (Naturalistic Music EEG Dataset - Tempo), Stanford Digital Repository

Explored 2026-11-28 from the listing and README, downloaded and standardised 2026-11-28 (EEG **without stimuli**,
user decision 2026-11-28, straetmans2021 precedent). Shared code with the other NMED datasets: `nmed_base/`
(click timing, reader, bads); kaneshiro2020/notes.md describes the common points in more detail.

## 1. Source
- Stanford Digital Repository, druid `jn859kj8079` (https://purl.stanford.edu/jn859kj8079), CC BY (README).
  Download entry `losorelli2017` (source `sdr`, md5-checked), excluding the aggregated cleaned EEG
  (`*_Imputed.mat`).
- Losorelli S, Nguyen DT, Dmochowski JP, Kaneshiro B (2017). NMED-T: A tempo-focused dataset of cortical and
  behavioral responses to naturalistic music. Proc. 18th ISMIR, Suzhou (`data_campaign/papers/losorelli2017.pdf`).
- `Code.zip`: MATLAB analysis scripts for the paper's figures (on the cleaned files) and an EGI `.sfp`; no
  epoching or DIN code (`parseDIN.m` is not in it despite the README). Not run.

## 2. Layout
- 40 raw files `PP_R_raw.mat` (PP = 02..23 without 18, 22; R = recording 1 or 2), **MATLAB v7.3 (HDF5)**: `X`
  (stored T x 129, read transposed), `fs` 1000, `DIN_1` (n x 4 object references). `nmed_base/clicks.py` reads both
  v5 and v7.3.
- `participantInfo.mat` (id S02.., age, years of training, weekly listening), `behavioralRatings.mat`, `TapIt.zip`
  (tapping in a separate listen; not used), `Code.zip`, README.

## 3. Stimulus <-> trial mapping
- 20 participants (participantInfo labels S02..S23; the raw files drop the S), 10 songs heard once each in random
  order, 5 per recording. Trigger 21-30 = song 1-10 (README table; titles, artists, Amazon ASINs in the paper's
  Table 1). Other codes: 10 enter (start/end), 11 space bar (next trial), 1-9 ratings. 200 trials; every recording
  has 5 songs and every participant all 10 (click_timing.tsv).
- Trial length: the README gives m:ss only. The authors' cleaned epochs (`song<trigger>_Imputed.mat`, 125 Hz,
  excluded from the download) have 34795, 33891, 34469, 36797, 36114, 34478, 36454, 36513, 36712, 37221 samples
  (header read with HTTP range requests on 2026-11-28, ~200 kB per file) = 278.360 ... 297.768 s, matching the
  README m:ss (4:38 ... 4:58). Used as the trial lengths (+-4 ms; the exact audio length is unknown). The next
  event after each song (a rating) comes 0.6-33 s after the end, so the cut never reaches into the ratings.

## 4. Stimulus features
- **None included.** Commercial songs (README: "Stimulus audio is not published, but metadata links are
  provided"); the stimuli were the full songs converted to mono (paper, Audacity), with the click on the second
  channel. The songs can be bought (Amazon ASINs in the paper); whether a purchased file matches the played one to
  the sample is unknown (ask the authors). Hook: adaptor option `audio_dir` (must stay None; not implemented).

## 5. Neural data
- EGI GES 300, 128-channel HydroCel GSN at 1 kHz, raw (unfiltered, DC offsets), vertex reference; row 129 all zero
  (kept as `VREF`). Units uV (1-40 Hz SD median ~7 uV), read into V. GSN-HydroCel-129 template positions. No
  peripherals.
- Bad channels per recording: 1-40 Hz SD > 5x or < 1/5 of the median (whole recording), in `info['bads']`.

## 6. Alignment
- Click trigger 128 (second audio channel to the EGI DIN, 1 s into the audio and every 60 s): onset = first click
  - 1 s; 5 clicks per song (1..241 s).
- Drift (`R/losorelli2017/click_timing.{png,tsv}`): per recording median -37.0 ppm (IQR -37.7..-36.1, range
  -39.0..-34.0), per subject -36.9 (-38.1..-35.3); per-trial SD 2.8 ppm; click residual SD median 0.48 ms (max
  1.1). **Applied by default** (hardware; one slope per recording, in the single resample); ~11 ms per song.
- Glitches: S21 recording 1 song 22, one click 12+ ms off the line (dropped, `dropped_clicks_ms`).
- **Playback stall:** S02 recording 1, song 30 (its first trial): the 4th click comes 241 ms late (clicks at 1, 61,
  121 s, then 181 s + 241 ms, 241 s + 241 ms): the audio output stopped for 241 ms somewhere between 121 and
  181 s (or skipped content; the clicks cannot tell). Default `playback_gaps="cut"`: the trial ends at 121 s, the
  last click before the stall (aligned part only); `"keep"` gives the whole song, lagging by 241 ms after the
  stall. Recorded in the sidecar (`playback_gaps`, `playback_gap_handling`). The authors' epochs used the first
  click only.
- Software trigger lead: median 77 ms (48-96). Loudspeakers (Genelec 1030A; ~1.2 m per the companion datasets):
  a few ms acoustic delay, not corrected.
- Onset ERP at the click-derived onsets (`R/losorelli2017/onset_erp.{png,json}`): no clear onset
  response (largest deflections 2 uV at ~330 and ~490 ms, N1 window -0.2 uV): only 10 different song openings,
  most with soft or gradual intros, so this check is uninformative here (it worked for NMED-H and NMED-E).

## 7. Cross-subject duration check
- No end trigger; lengths from the authors' epochs (section 3).

## 8. Open questions (user)
1. Buy the songs / ask the authors for the stimuli? [Not now; hook `audio_dir`.]
2. S02 song 30 stall: cut at 121 s (default) or keep whole? [Cut.]

## Standardisation (2026-11-28)
- `R/losorelli2017/run2/standardised` (28 GB): 200 trials, 20 subjects, check_counts OK (records 200, table 200,
  files 200), 15.8 h (0.79 h per subject; S02 0.75 h with the cut trial).
- Validation: **none possible** (no stimulus): `validation_tier` none.
- Stimulus-free sanity (`R/losorelli2017/sanity.{json,tsv}`): 1 kHz, 129 channels; median channel SD after a 1 Hz
  high-pass 8.9 uV (trials 5.3-26.0 uV, none outside 1-200 uV); no flat (VREF excluded) or NaN channels; bad
  channels per trial median 1 (0-6).

## Alignment grade
- `none`: no stimulus. Onsets and drift are hardware (clicks; 0.5 ms residuals); with the audio the grade would be
  `good` once checked.
