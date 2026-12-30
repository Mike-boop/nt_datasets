# das2019 notes

## Data size
16 participants, ~1.3 h of EEG each (8 trials of ~6.5 min and 12 repeat trials of ~2 min per participant).

## Stimuli longer than the EEG (by convention)
The 12 `_rep` trials have ~124 s of EEG but carry the full ~6.5 min story track; trial 4 (fL dry) carries a 472 s
track against 399 s of EEG. Stimuli are not cut: the longer signal is cut where the data are used.

## Timing offset (not corrected by the adaptor)
A match-mismatch DNN trained on accou2023 (`fs128_1020-64_broadband`, 5 s windows over stimulus lags of +-500 ms)
finds the das2019 neural response **~81 ms later** than accou2023's (-81.5 ms, 95% CI -84.9 .. -78.3; every one of
the 16 subjects between -103 and -67 ms). Clean-speech datasets aligned by stimtrack (weissbart2019, fuglsang2018,
broderick2019 natural) sit within +-5 ms of accou2023, so this is most likely an alignment offset in the release
(the EEG is shipped preprocessed at 128 Hz: a causal filter delay or an onset convention would fit), not a real
latency difference. Unverified: the release has no stimtrack or triggers to check it against.

Users who need absolute timing can shift the EEG ~80 ms earlier relative to the stimulus. Evidence:
`tmp/review/timing.md`, `tmp/review/dnn_offsets/`.

TRF evidence (2026-11-28/29; full report `investigation/report.md`, method study
`docs/investigations/offset_check/report.md`, scripts `data_campaign/scripts/investigation/offset_check/`):
- The validator's old 0.5-8 Hz GFP-template offset (+97 ms) sat at its search edge: the 0.5-8 Hz TRF rings at
  ~5 Hz, so that estimate is cycle-ambiguous. A 1-15 Hz multichannel TRF match resolves it.
- 1-15 Hz match against fuglsang2018 alone: +86 ms (13/16 subjects +70..+109 ms). Against the validator's
  hardware-aligned template `eeg_hw` (accou2023 + fuglsang2018 + etard2019, `validate/templates.json`): **+79.9 ms**
  (bootstrap 95% CI 75-85), median subject +79.2 ms, all 16 subjects between +64 and +97 ms (no cycle jumps).
  Against the single templates: accou2023 +79, etard2019 +72, fuglsang2018 +89 ms (the references differ by ~10 ms
  among themselves).
- Polarity checked (blinks positive at Fp1/Fpz/Fp2 in all 16): a delay, not a sign flip. Constant over dry/HRTF,
  left/right, repetition trials and trial halves; no drift.
- Phase-only (whitened) regressors give the same das2019 offset (+81 ms) but are less reliable in general
  (method study, `investigation/report.md` section 4.3).

**Adaptor option** (added 2026-11-29, off by default; user decision pending): `onset="brain_trf"` starts the EEG
`BRAIN_OFFSET_S` = 0.080 s after its first sample, rounded to whole samples at 128 Hz (10 samples = 78.1 ms), i.e.
the sound is taken to start 78 ms into the shipped EEG. The trial then gets a provenance sidecar
(`alignment_method` brain_trf, `onset_correction_s`, `onset_correction_method`). `onset="shipped"` (default) leaves
the EEG as released (no sidecar, as before). The grade stays poor either way (brain-based).

## Alignment grade
Grade under the docs/ALIGNMENT.md rule (weakest part decides), accepted by the user 2026-11-24.
**poor**: Authors' 128 Hz preprocessed EEG, no triggers/stimtrack; DNN -81.5 ms in all 16 subj and 1-15 Hz TRF match +79.9 ms (CI 75-85) documented, not applied by default (opt-in `onset="brain_trf"`), read as an alignment offset in the release (timing error).

## Restructure 2026-11-25 (not yet re-validated on data)
- BaseAdaptor; sorted globs. The stimulus index covers every wav under `stimuli/` and raises on two files with one
  basename (was: last one silently won, `*dry.wav` preferred); the per-call fallback search is gone (the index
  already covers it).
- A channel-label count that does not match the EEG raises (was: silently renamed EEG01..).
- Audio through `iohelpers.read_wav` (first channel, float32 scaled to [-1, 1); was unscaled int16 as float64).

## Shared helpers (2026-11-28, no output change)
- The wav index uses `iohelpers.unique_index` (same files, same error).

## Investigation report
[`investigation/report.md`](investigation/report.md) (2026-11-29; question, data, method, results with figures,
alternatives, decision, caveats). The das2019 response is ~80 ms later than in hardware-aligned datasets, constant
over subjects, conditions and the session (1-15 Hz multichannel TRF match +79.9 ms, CI 75-85, against the accou2023 +
fuglsang2018 + etard2019 template; +86 ms against fuglsang2018 alone; DNN +81.5 ms); the 0.5-8 Hz estimates are
cycle-ambiguous. Read as an alignment offset in the release; documented with the opt-in `onset="brain_trf"` (+78 ms),
default shipped, grade poor.
