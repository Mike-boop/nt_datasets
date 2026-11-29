# fuglsang2018 notes

Condensed from the review notes of 2026-11-18 (`tmp/review/fuglsang2018/notes.md`, temporary).

## Data
- Zenodo 1199011. 18 participants x 70 trials of 50 s: 60 two-talker trials (male + female, attended ear L/R, three
  reverberation conditions `noRev`/`lowRev`/`highRev`, `expinfo.acoustic_condition` 1/2/3) and 10 single-talker
  "DSS" trials (`natural-{L|R}`). All 129 wavs are 50.000 s, 44.1 kHz mono, dry (the reverberation as presented is
  not shipped).
- `S*.mat`: continuous BioSemi recording (FieldTrip struct) at 512 Hz in microvolts: 64 scalp + EXG1-8 + Status.
  The authors' `preproc_data.m` uses EXG3/5 as VEOG and EXG4/7 as HEOG (typed `eog`); EXG1/2/6/8 are undocumented
  (EXG1/2 probably the mastoids), kept as `misc`. Status dropped.
- Per-subject experiment table: the MATLAB table `expinfo` saved next to `data` in each `S*.mat`, read by
  `expinfo.py` (see below; was: pre-extracted copies in `expinfos/`).

## Timing
- Onsets: the event with code `expinfo.trigger`, matched to the expinfo trials in order (stray events skipped: in
  S8, trial 46's end trigger is missing and an event coded 192 arrives 19.6 s after its onset). Each trial lasts
  exactly the stimulus duration.
- **FieldTrip `event.sample` is 1-based** (MATLAB indexing: sample 1 is the first sample of `data.eeg`). The
  adaptor uses `event.sample - 1` as the 0-based onset index into the EEG array (user decision 2026-11-25; before
  the restructure the 1-based value was used directly, i.e. every trial started one sample, ~2 ms, late).
- Onset-to-end-trigger intervals are 3-4 samples short of 50 s in every trial: either ~-120 ppm drift or a constant
  end-trigger latency, which 50 s trials cannot separate. A stretch sweep was inconclusive: no correction.

## Validation (before the restructure)
Low tier: 0.5-8 Hz mean r 0.033, 17/18 subjects significant, TRF peak 156 ms. 30-60 Hz passes weakly on the
no-reverb + single-talker trials only (SNR 1.09, p 0.01).

## Data size
18 participants, 0.97 h each, 17.5 h in total (estimated from the stimuli).

## Alignment grade
**medium**: onset triggers look hardware-timed (duration jitter <= 1 sample) but were never checked against audio;
-6..-8 ms per 50 s unresolved, not corrected; DNN -1.4 ms; low tier (mlr without reverb).

## Restructure 2026-11-25 (not yet re-validated on data)
- BaseAdaptor; sorted globs; the wav index raises on two files with one basename; a missing wav raises.
- Onsets are 0-based (`event.sample - 1`, see Timing): every trial starts one sample earlier than before.
- An unknown `acoustic_condition` code raises (was silently used as the condition name).
- Audio through `iohelpers.read_wav` (first channel, float32 scaled to [-1, 1); was unscaled int16 as float64).

## Shared helpers (2026-11-28, no output change)
- The wav index uses `iohelpers.unique_index` (same files, same error).

## expinfo read from the original files (2026-11-28, no output change)
- `expinfo` in `S*.mat` (MAT v5, zlib-compressed variables) is an MCOS `table` object: scipy (1.15) returns only
  an opaque reference and the raw subsystem bytes (and `whosmat` fails on it), pymatreader does not resolve it,
  h5py does not apply (not v7.3). This is why `get_expinfos.m` once pre-extracted the tables.
- `expinfo.read_table` resolves it: reads the reference and the subsystem with scipy's (private) MAT5 reader, skips
  the 0.9 GB `data` variable without reading it, decodes the MCOS metadata (version 2) and returns the table's
  `data`/`varnames` columns (pre-R2018 table layout). Doubles with whole values become int, as pymatreader gave
  for the old copies.
- Verified for all 18 subjects against the pre-extracted `expinfos/expinfo_S<n>.mat`: every column, value and type
  identical (S1-S3 on the full files of the run-2 pilot download; S1-S18 on the bytes after `data` taken from
  woody's EEG.zip, S1's equal to the local file). The only difference: an empty cell (the female wav of the 10
  single-talker trials, attended male, never read) is `''` instead of an empty array. Old vs new adaptor `parse()`
  on S1-S3: 210 trials identical (condition, onset sample, duration, stimuli). Log and scripts:
  `tmp/review/fuglsang2018/leftovers_download/compare.log`, `tmp/review/scripts/leftovers/fuglsang_*.py`.
- `expinfos/` (18 tables + `get_expinfos.m`) removed; they were also missing from the package data.
