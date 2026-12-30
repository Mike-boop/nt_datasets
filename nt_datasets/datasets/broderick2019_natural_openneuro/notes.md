# broderick2019_natural_openneuro notes

Explored and standardised 2026-11-26/27 (overnight agent). Scratch: `tmp/review/broderick2019_natural_openneuro/`
(`inventory.tsv`, `runlags/`, `standardised/`, `validation/`); the download is shared with the ANM analysis at
`tmp/review/broderick2019_natural/ds004408/` (fetched with `tmp/review/scripts/fetch_ds004408.py`).

## 1. Source
- OpenNeuro ds004408 v1.0.8, "EEG responses to continuous naturalistic speech" (Di Liberto, Broderick, Bialas,
  Lalor), CC0, doi:10.18112/openneuro.ds004408.v1.0.8. BIDS 1.7.0, exported with pybv 0.7.5 (v1.0.2 "redo eeg
  files"; v1.0.8 removed the multi-speaker data).
- Papers: Di Liberto, O'Sullivan & Lalor (2015) Curr Biol 25:2457 (first subjects); Broderick et al. (2018) Curr
  Biol 28:803 (added subjects). The same experiment as `broderick2019_natural` (Dryad 10.5061/dryad.070jc, 128 Hz
  CND, envelopes only). No shared code.
- Name: `broderick2019_natural_openneuro`, the same experiment as `broderick2019_natural` from another release
  (512 Hz instead of 128 Hz, audio and phone TextGrids instead of envelopes).

## 2. Layout
- `sub-001..019/eeg/sub-XXX_task-listening_run-01..20_eeg.{vhdr,vmrk,eeg,json}` + `_channels.tsv`: BrainVision,
  IEEE float32, 128 channels, 512 Hz. 380 recordings, all present, every `.eeg` size = 128 x n_times x 4 bytes.
- `stimuli/audio01..20.wav` (44.1 kHz, 16-bit, stereo; L and R differ by a few LSB, r = 1.0000) and
  `audio01..20.TextGrid` (tiers `phones`, `words`; ARPAbet phones, upper-case words, `sp`/`sil` pauses,
  Prosodylab-Aligner, "inspected by eye"). TextGrid xmax is 0.02 s short of the wav duration. No overlaps.
- `stimuli/results.txt`: one row per segment with ~600-700 numbers (per-word values, probably the semantic
  dissimilarity of Broderick 2018); not used.
- `participants.tsv`: no demographics (all n/a).

## 3. Stimulus <-> trial mapping
- Run NN played `audioNN.wav` (BIDS run = audio segment, README). 19 subjects x 20 runs, 19.2 h of audio in total
  (1.01 h per subject; segments 165.7-202.1 s).
- **Subject numbers differ from Dryad.** Matching the per-run recording durations against the Dryad durations
  (`tmp/review/broderick2019/broderick2019_natural/validation.json`, `neural_s`) pairs seven subjects to within the
  128 Hz rounding (median |difference| 6-8 ms over 20 runs; next best >= 0.18 s): ds sub-002 = Dryad Subject2,
  sub-004 = 10, sub-008 = 7, sub-009 = 6, sub-010 = 8, sub-013 = 3, sub-016 = 1. Dryad Subjects 11-19 (and 4 = 9)
  were cut to a fixed length per run, so the others cannot be paired this way. The original labels are kept.
- Recordings are longer than the audio by 1.4-300 s (median 5.9 s; sub-017 run 1: +300 s), the excess at the end
  (README: "their starts are aligned").

## 4. Speech features
Raw audio (preferred) and word + phone TextGrids. The adaptor stores the wav as shipped (both channels, float32)
and a TextGrid rewritten by `iohelpers.textgrid`: tiers `words` then `phones`, labels and times as shipped
(including `sp`/`sil`), xmax = the wav duration.

## 5. Neural data
- 128 BioSemi ActiveTwo channels A1..D32 (all `EEG`), no mastoids, EOG or status channel (the Dryad release has
  M1/M2; this one does not). Unreferenced (BioSemi CMS/DRL), unfiltered, 512 Hz. Positions: MNE `biosemi128`.
- **Units: the files hold microvolts labelled as volts.** The header says µV at resolution 0.1 and channels.tsv
  says V, so MNE reads values like 3.9e3 "V" (DC offsets) and an average-referenced 1-40 Hz SD of ~6 "V". pybv
  writes `value_in_V * 1e6 / 0.1`, so the authors passed microvolt data as volts. Scaled by 1e-6 in the adaptor:
  DC offsets become ~4-40 mV (normal for unreferenced BioSemi) and the 1-40 Hz average-reference SD ~6 µV,
  matching the Dryad release of the same subjects (validator `median_std` 4-9 µV at 128 Hz). float32 at these
  magnitudes keeps a step of ~4e-4 µV; no precision issue.
- Bad channels: `_channels.tsv` marks bads per run (1-20 distinct lists per subject; none in sub-007/011/012/014),
  kept in the data and listed in `info['bads']`.
- No markers in any `.vmrk`, no annotations.

## 6. Alignment
- Onset: EEG sample 0 = audio onset (README). How the original BDF recordings were cut is undocumented (trigger
  source unknown). Drift cannot be estimated (no triggers, no stimtrack, trial ends cut arbitrarily); not
  corrected.
- Adaptor: each recording cut to `round(wav duration x 512)` samples from sample 0, native 512 Hz (no resampling).
- **Grade: medium.** Shipped onsets (trigger source unknown) kept; the 0.5-8 Hz TRF peaks at 172 ms, the 30-60 Hz
  TRF at 27/38 ms with nothing at negative lags, and per-run onset scans peak at 0 +- 16 ms in the subjects with a
  clear response. No correction applied or needed.

## 7. Checks (2026-11-27)
- **Inventory** (`tmp/review/scripts/broderick_on_explore.py` -> `inventory.tsv`): 380 runs, 512 Hz, same 128
  names everywhere, sizes consistent, no annotations, EEG always longer than the audio (1.4-300 s).
- **Dryad comparison.** The Dryad files are not on disk and Dryad needs a token (none in secrets.json), so EEG
  cross-correlation was not possible. Indirect evidence from the earlier Dryad validation
  (`tmp/review/broderick2019/broderick2019_natural/validation.json`):
  - envelope lengths `stim_s` of Dryad trial k = audio k.wav duration + 0.2-2.0 samples at 128 Hz, for all 20
    trials, and each is nearest to its own wav: Dryad trial k <-> audio k;
  - for the 7 subjects paired by recording durations (section 3), the ds004408 runs are either as long as the Dryad
    ones (to the 128 Hz rounding) or exactly 1.99 s longer (5-6 runs per subject), or ~180-193 s shorter (Dryad runs
    of ~360-377 s, 1-2 per subject). The per-run onset scan (below) puts the onset at 0 in the +1.99 s runs too
    (sub-016 runs 1, 7, 17), so the extra 2 s are at the end.
- **Per-run onset scan** (`tmp/review/scripts/broderick_on_runlags.py`, `runlags/`, `runlags_summary.tsv`,
  figure `tmp/review/broderick2019_natural_openneuro/runlags_per_subject.png`): forward TRF (0.5-8 Hz envelope,
  64 Hz, average reference over the subject's good channels), leave-one-run-out, held-out prediction r vs a global
  stimulus shift of +-3 s, first/last 4 s left out (the recordings start with a DC/filter transient that otherwise
  dominates). All 17 responding subjects' mean curves peak at 0 (sub-011, sub-014 at +16 ms = one 64 Hz sample);
  per subject, 5-20 runs peak within +-16 ms and weak runs scatter. No subject shows a consistent non-zero offset.
- **sub-001 and sub-015 show no speech response** (validator r 0.001 and -0.002, not significant; runlags flat).
  A wide scan with sub-004's TRF (`broderick_on_widescan.py`, +-20 s, pooled over runs) finds no peak for either
  (z 2.9 and 2.8; sub-003 for comparison: peak at 0, z 11.8). A run x audio permutation scan
  (`broderick_on_permscan.py`) is too weak per run to detect a permutation (sub-003 picks its own audio in 11/20
  runs). Every Dryad subject had r >= 0.010, so these two may be broken in the re-release (wrong files, wrong cut
  by more than 20 s, or bad recordings). Kept in the data; flagged (section 8, `tmp/review/upstream_issues.md`).
- **Validation** (`tmp/review/scripts/broderick_on_validate.py`, all 19 subjects, average reference, each
  subject's bads merged over runs because the validator needs one channel set per subject; figure
  `tmp/review/broderick2019_natural_openneuro/validation/validation.png`, json `.../validation/validation.json`):
  - low (0.5-8 Hz): mean r 0.041 (median 0.045), 17/19 subjects significant (not sub-001, sub-015), p_circ 0.020,
    p_mismatch 0.048, TRF peak 172 ms (second peak ~80 ms); lag-sweep jitter MAD 23 ms, 5 trial offsets at the
    search edge (the two silent subjects); drift estimate 29 +- 153 ppm (not significant).
  - mlr (30-60 Hz): SNR 1.53, p 0.010, 12/19 subjects; peaks at 27 and 38 ms, flat at negative lags.
  - brainstem (30-250 Hz, capped at 0.45 x 512 = 230 Hz by the validator): SNR 1.41, p 0.010, 7/19 subjects, but
    the response is the 15-35 ms middle-latency complex, not wave V (4-9 ms window ~1.3-1.9): a nominal pass, as in
    diliberto2020. Recorded tier: **mlr**.
  - For comparison, the Dryad 128 Hz release: mean r 0.043, TRF peak 172 ms, 18/19 significant.

## 8. Open questions
1. sub-001 and sub-015 (no response at any offset within +-20 s): keep as shipped (default) or exclude? Report
   upstream? Recommended: keep, flag in the README, report upstream.
2. Stimulus names are `audioNN` (the shipped file names); broderick2019_natural uses `nat-audio-NN` for the same
   audio. Recommended: keep the shipped names.
3. TextGrid labels are kept as shipped (upper case, `sp`/`sil` pauses, ARPAbet with stress digits). Recommended:
   keep.
4. Bads differ per run (shipped); the validator needs one set per subject (merged in the validation script only).
   Recommended: keep the per-run bads in the data.

## Data size
19 participants x 1.008 h (all 20 segments for everyone), 19.2 h in total,
one condition. Standardised output ~19 GB (0.95 GB EEG per subject + 1.3 GB stimuli).
