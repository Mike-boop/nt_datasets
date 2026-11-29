# kaneshiro2024: NMED-E (Naturalistic Music EEG Dataset - Elgar), Stanford Digital Repository

Explored 2026-11-28 from the listing and README, downloaded and standardised 2026-11-28 (EEG **without stimuli**,
user decision 2026-11-28, straetmans2021 precedent). Shared code with the other NMED datasets: `nmed_base/`
(click timing, reader, bads); see kaneshiro2020/notes.md for the common points in more detail.

## 1. Source
- Stanford Digital Repository, druid `pp371jh5722` (https://purl.stanford.edu/pp371jh5722), CC BY (README v3,
  December 2025). Download entry `kaneshiro2024` (source `sdr`, md5-checked), excluding the aggregated cleaned EEG
  (`CleanEEG*`).
- Kaneshiro B, Nguyen DT, Norcia AM, Dmochowski JP, Berger J (2024). Inter-subject correlation of
  electroencephalographic and behavioural responses reflects time-varying engagement with natural music. Eur J
  Neurosci 59(12):3162-3183, doi:10.1111/ejn.16324 (`data_campaign/papers/kaneshiro2024.pdf`).
- No code in the release.

## 2. Layout
- `RawEEG_S01..S24.mat` (MATLAB v5: `X` 129 x T double, `fs` 1000, `DIN_1`), one continuous recording per
  participant (~24 min).
- `RawPhysio.zip` (README: "still under preparation", no documentation): `RawPhysio_S##.mat` with `ECG`,
  `Respiratory_Effort_Abdomen`, `Respiratory_Effort_Chest` (1 x T) and the same `DIN_1` and length as the EEG file
  of that participant (checked for all 24): the EGI physiology box of the same recording. Extracted into
  `download/unzip_physio/` (without `__MACOSX` / `._*`); the adaptor finds the files recursively.
- `RawCB.zip`, `CleanCB_All.mat` (continuous engagement ratings from a second listen without EEG),
  `CleanRatings_All.mat`: not used.

## 3. Stimulus <-> trial mapping
- 24 participants (S01..S24; S14 excluded from the paper for gross artefacts but kept here), each heard two 480 s
  stimuli once, in either order: 22 = first movement of Elgar's Cello Concerto in E minor, Op. 85 (du Pré, LSO,
  Barbirolli, 1965), 23 = phase-scrambled control scaled by the original's amplitude envelope. Each stimulus was
  preceded by a 60 s low-level pink-noise baseline, raw trigger 21 for both (README: renumbered 122 / 123 in the
  clean files; here `stimulus_id` 122 / 123 from the following stimulus).
- Trials: 4 per participant (baseline, stimulus, baseline, stimulus), 96 in total. The adaptor checks that each
  recording has exactly 22, 23, 122, 123.
- Lengths from the README (480 s, 60 s); the authors' clean epochs are 60001 / 7501 samples at 125 Hz. Events after
  each stimulus: 12 / 13 (end of stimulus 22 / 23) at 479.54 s (SD 9 ms, 479.520-479.556 s, 48 trials) after the
  click-derived onset, i.e. the end trigger (software) comes ~0.46 s before the documented end; kept 480 s as
  documented (the longer signal is cut at the point of use if needed). The next stimulus trigger follows a
  baseline's onset after 61.25 s (SD 32 ms), consistent with 60 s of pink noise.
- Baselines are pink noise (continuous sound): included as trials (condition `baseline`), with one click each
  (onset), the recording's drift applied.

## 4. Stimulus features
- **None included.** The recording is commercial; the control is derived from it ("contact Blair Kaneshiro for
  information on accessing the stimulus audio files", README). Pink noise not shipped either. Hook: adaptor option
  `audio_dir` (must stay None; not implemented).

## 5. Neural data
- EGI GES 300, 128-channel HydroCel GSN at 1 kHz, raw (unfiltered), vertex reference; `X` row 129 all zero (kept as
  `VREF`). Units uV (1-40 Hz SD median ~7 uV), read into V. GSN-HydroCel-129 template positions.
- Peripherals (RawPhysio): `ECG` (ecg; QRS ~2 mV peak to peak, so uV as shipped), `RESP_abdomen`, `RESP_chest`
  (resp; units not documented, values of the same order, read as uV into V). A peripheral channel with a 0.1-40 Hz
  SD below 10 uV is marked bad (S02 `RESP_chest`, SD 3 vs 60-300 elsewhere).
- Bad EEG channels per recording: 1-40 Hz SD > 5x or < 1/5 of the median (whole recording), in `info['bads']`.

## 6. Alignment
- Click trigger 128 (second audio channel to the EGI DIN, 1 s into the audio and every 60 s): onset = first click
  - 1 s; 8 clicks per stimulus (1..421 s), 1 per baseline.
- Drift (`R/kaneshiro2024/click_timing.{png,tsv}`): per recording median -36.7 ppm (IQR -37.2..-36.3, range
  -37.8..-34.4), per-trial fits SD 1.2 ppm; click residual SD median 0.44 ms (max 0.79). **Applied by default**
  (hardware, `drift="clicks"`), one slope per recording, also for the baselines; ~18 ms over 480 s.
- Software trigger lead (onset - trial trigger): median 76 ms (53-96).
- Loudspeakers 120 cm from the listener (~3.5 ms), not corrected.
- Onset ERP at the click-derived onsets (`R/kaneshiro2024/onset_erp.{png,json}`, all 96 trials of 24 subjects,
  pink-noise and music onsets mixed): N1 134 ms (-1.5 uV), P2 213 ms (+2.7 uV); at the software trigger ~70 ms
  later.

## 7. Cross-subject duration check
- No exact audio length available; the end trigger interval (479.54 s, SD 9 ms across 48 trials) is constant, as
  expected for a fixed-length stimulus.

## 8. Open questions (user)
1. Ask the authors for the stimulus audio? [Not now; hook `audio_dir`.]
2. Include the pink-noise baselines? [Included, condition `baseline`; filter them out with the `baseline` factor.]
3. Peripheral units undocumented (RawPhysio "under preparation"). [Read as uV; to be checked when documented.]

## Standardisation (2026-11-28)
- `R/kaneshiro2024/run2/standardised` (13 GB): 96 trials, 24 subjects, check_counts OK (records 96, table 96,
  files 96), 7.2 h (0.3 h per subject: 6.4 h music, 0.8 h pink noise).
- A first run with bads from the whole-recording SD (`run2/standardised_wholerecbads`, superseded) missed S07 E59,
  flat for most of the recording but with a burst at the end; bads now use the median SD over 10 s windows.
- Validation: **none possible** (no stimulus): `validation_tier` none.
- Stimulus-free sanity (`R/kaneshiro2024/sanity.{json,tsv}`): 1 kHz, 132 channels (129 EEG + 3 peripherals);
  median EEG channel SD after a 1 Hz high-pass 7.9 uV (trials 4.6-37.3 uV, none outside 1-200 uV); no flat (VREF
  excluded) or NaN channels; bad EEG channels per participant median 4 (0-14).

## Alignment grade
- `none`: no stimulus. Onsets and drift are hardware (clicks; 0.4 ms residuals) and an onset ERP is present; with
  the audio the grade would be `good` once checked.
