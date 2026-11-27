# Conventions

Binding for new and revised adaptors and shared code.

## Conventions for adaptors (details in `docs/FORMAT.md`, `docs/ALIGNMENT.md` and `data_campaign/WORKFLOW.md`)
- **Neural data.**
  - SI units.
  - Original reference.
  - Original subject names.
  - Mastoids named M1/M2.
  - EOG as VEOG/HEOG when the direction is known, otherwise EOG.
  - Peripherals kept; unused ports dropped.
  - Each EEG system in its own file; simultaneous EEG and MEG may share one fif.
  - Each montage in its own file too, even on one amplifier: scalp, around-ear (cEEGrid-type) and in-ear EEG are
    stored separately, all aligned to the same stimulus timeline (user, 2026-11-24).
  - Sessions labelled as accurately as the data allow.
- **Bad channels.** Keep them in the data and list them in `info['bads']`. Analysis code must exclude them itself:
  `raw.pick("eeg")` keeps bads.
- **Rates.** Output at 1000 or 1024 Hz (whichever resamples with fewer artefacts). Keep native rates ≤ 1024 Hz;
  never upsample.
- **Stimuli.**
  - Continuous stimuli only (music counts; clicks don't). No visual stimuli for now.
  - Don't cut stimuli to the neural data: the longer signal is cut at the point of use.
  - Model-derived regressors are off by default.
- **Drift.** Hardware-derived drift correction is on by default, folded into the single resample.
- **Alignment quality.** Every dataset is graded (`docs/ALIGNMENT.md`, "Alignment grades"; how the grade is
  recorded: `data_campaign/CLAUDE.md`).
