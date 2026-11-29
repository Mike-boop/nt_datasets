# Datasets not incorporated

Public releases the campaign examined but did not standardise, with the full explorer notes, so the decision and
what would be needed to revisit it stay on record. They have no dataset folder (no adaptor, no registry entry);
the former `dataset.json` (download source) is kept at the end of each file.

## Results-only releases
No neural time series and/or no stimuli, only analysis outputs.

| name | release | what is shipped | what is missing | related |
|---|---|---|---|---|
| [cervantesconstantino2018](cervantesconstantino2018.md) | DRUM hdl 1903/20259 (KIT MEG, 34 subj) | repetition-averaged, z-scored DSS components (6) + 50 Hz envelopes per condition, decoders, TRFs | sensor MEG, single trials, audio, probe times | request to the Simon lab drafted (`tmp/review/upstream_issues.md`) |
| [jaeger2025](jaeger2025.md) | Zenodo 15518573 (EEG, 20 subj) | TRF weights and prediction r (+ 100 permutations), analysis scripts | EEG, audio, regressors | the cEEGrid of 15 of these sessions is standardised in **holtze2021** (subjects 107-127, from OpenNeuro ds004015) |
