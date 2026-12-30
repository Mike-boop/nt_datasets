# nt_datasets documentation

The package spec: what a standardised dataset looks like and how its timing is established and checked. Feature
documentation (e.g. preprocessing, annotation) lives in the subpackages' READMEs; the data campaign that applies
this spec to dataset after dataset is in `data_campaign/`.

| file | contents |
|---|---|
| `FORMAT.md` | the standard format: files on disk and the reader, neural data, speech, provenance sidecar |
| `ALIGNMENT.md` | alignment rules (hardware vs brain-based corrections, triggers, drift, stimtracks) and the alignment grades |
| `VALIDATION.md` | the objective validation tiers (`low`, `mlr`, `brainstem`) and the coherence check |
| `CONVENTIONS.md` | conventions for adaptors and shared code |
| `DEFERRED.md` | engineering work agreed but not done yet |

## Scope of v2

**In**
- Sensor-level M/EEG. Head-shape digitisation is kept in the `.fif` files when available.
- Speech at the least-processed level available: raw audio > envelope (if only that was shared). Plus transcripts
  and word/phoneme annotations as TextGrids, when shared.
- Datasets without speech are still standardised (`stimulus=[]`, with the reason in the metadata).
- Best-effort alignment and drift correction from start/end triggers or stimtrack channels.
- Preprocessing as already implemented: band-pass filtering, decimation, fast Hilbert envelope
  (`HilbertEnvelope`), causal gammatone + half-wave rectification cochlear model (`GammatoneEnvelope`, non-linearity
  `'hwr'`), gammatone cochleogram (`Cochleogram`) and training copies of datasets (one neural rate,
  cochleograms, sensor positions: `preprocess/training.py`, `nt_datasets/preprocess/README.md`).

**Out (for now)**
- Anatomy and source localisation (`AnatRecord` stays, unused).
- CND output: removed (2026-11-26); third parties can convert from the default format.
- Applying brain-based alignment (DNN, TRF, decoders) in adaptors by default, except when a dataset is otherwise unusable
  without it (`ALIGNMENT.md`, "Brain-based corrections"). Otherwise `nt_datasets/align/` is used to check timing and,
  for poorly aligned data, to estimate onsets/drift that are documented (json/csv in the dataset folder), not
  applied.
