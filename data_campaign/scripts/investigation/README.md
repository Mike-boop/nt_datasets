# Investigation scripts

Analyses behind the investigation reports (`cnsp_datasets/datasets/<d>/investigation/report.md`, WORKFLOW step 6b).
Run from the repository root with `python -I` and `PYTHONPATH` set to the checkout. `paths.py` puts the repository on
`sys.path` and sets the scratch root `R` (env `CNSP_REVIEW`, default `/data_storage/gu08wuvu/datasets/tmp/review`);
caches and outputs go to `R/<dataset>/investigation/`.
Sign convention throughout: **d > 0 = the dataset's response comes later than the reference's**, i.e. the stated
onset is earlier than the sound (`docs/VALIDATION.md`, offset). DNN offsets (`../dnn_offsets.py`) have the opposite
sign.

## Current tools (2026-11-29)
| script | what |
|---|---|
| `trf_stats.py <standardised> <out>` | per-trial TRF statistics (autocorrelation, cross-correlation; no EEG copy) at 128 Hz, 1-15 Hz, from a standardised copy, loaded as the validator does; variants: shipped, onset moved (`--onset-delta`), trial halves (`--halves`) |
| `trf_offset.py <stats> <ref_stats> <out>` | multichannel TRF template match against a reference's grand TRF: per subject (trial bootstrap), pooled (subject bootstrap), per group, block of trial positions, condition token and trial half; reference leave-one-subject-out calibration; two figures |

## Scripts of the 2026-11-28/29 investigations
Moved from `tmp/review/scripts/investigation/` with machine paths removed; logic unchanged. They ran against the
`run2-validation` worktree (commit `3cf81a8`), whose `cnsp_datasets.validate` loading matches the run-2
validations; they work on pickled caches in `R/<d>/investigation/cache*/` (the EEG itself, 64 or 128 Hz).

| script | used for | what |
|---|---|---|
| `extract.py` | das2019, zhang2023, zhang2025, li2022, fuglsang2018 | per-subject cache of the low-tier arrays (64 Hz, 0.5-8 Hz); `INV_FS=128 INV_BAND=1,15 INV_CACHE=cache128` for the 1-15 Hz cache |
| `extract_multi.py` | peng2026, diliberto2023 | both caches in one pass, plus provenance and per-channel envelopes |
| `analyse.py`, `plot.py` | das2019, zhang2023, zhang2025 | 0.5-8 Hz wide TRF vs null, CV r vs global shift, fixed reference-model scans per trial, feature comparison, mapping test; figures |
| `hf_trf.py` | das2019, zhang2023, li2022 | 1-15 Hz multichannel TRF match against fuglsang2018 (6 subjects) |
| `trf_match.py` | das2019 | 0.5-8 Hz multichannel match against the validation grand TRFs (cycle-ambiguous) |
| `zhang2023_pairs.py` | zhang2023 | fixed-model per-trial offsets vs the DNN pair offsets |
| `inv_lib.py`, `shift_feats.py` | peng2026, diliberto2023 | shared helpers (position-based channel pairing for EGI) and per-feature shift / GFP / mapping checks |
| `peng2026_*.py` | peng2026 | per-group matches, regressor comparison, figures |
| `diliberto2023_inv.py`, `diliberto2023_plot.py` | diliberto2023 | per-age analysis (`stim`, `match`, `shift`) and figures |

`phase_offsets/`: the method study (2026-11-28/29) comparing envelope, phase-only and PSD-whitened regressors and
the multichannel vs GFP match for offset estimation, with hardware-aligned datasets (accou2023, fuglsang2018,
etard2019) as templates and truth (leave-one-subject-out and leave-one-dataset-out); das2019 and li2022 were the test
cases with known offsets. It ran on branch `phase-offsets` (`extract_pw.py` -> `compute_stats.py` -> `analyse.py`
-> `plot.py`; `val.py`, `mt.py` run the validator / `make_templates` from that checkout). Result: 1-15 Hz envelope
multichannel match is the most reliable (LOSO median |error| 7.5 ms, 5% cycle jumps).
