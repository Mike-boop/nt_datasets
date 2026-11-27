# PLAN: cnsp_datasets v2 (agentic): the data campaign

Goal: download public continuous-speech M/EEG datasets, align the neural data with the speech (best effort,
including clock drift correction), and store both in one standard format with common preprocessing utilities.
Most of the time goes into understanding each dataset; v2 hands that work to agents, with a human checkpoint and
objective validation before anything counts as done.

The package spec that was part of this plan (scope, standard format, alignment, validation) is in `docs/`.

## Agents and workflow

```
main session: download (background job + log monitoring)
   → data-explorer  → notes.md + alignment plan
   → HUMAN CHECKPOINT: approve the alignment plan
   → data-standardiser → adaptor.py, pilot run (size estimated from one trial; ~20 subjects if it fits)
   → validator  → validation report (pass/fail per tier)
   → reviewer   → style review of the adaptor
   → full standardisation run
   → data-documenter → dataset documentation
```

| agent | job | writes |
|---|---|---|
| (main session) | dispatches downloads in the background, monitors the log, reports when there are many failures (with log excerpt and message) | nothing in the repo |
| `data-explorer` | works out the dataset structure (template below); reads any shared code and READMEs | `datasets/<name>/notes.md` |
| `data-standardiser` | writes the adaptor (`TrialRecord`s), following the explorer's notes and any shared usage code | `datasets/<name>/adaptor.py` |
| `validator` | runs the objective checks in `docs/VALIDATION.md` and reports numbers, never impressions | `datasets/<name>/validation.json` (figures in `tmp/review/<name>/validation/`) |
| `reviewer` | PEP8, minimalistic style, docstrings present and short; reports findings, does not edit | review comments |
| `data-documenter` | user-facing documentation: content, provenance, caveats, licence, citation | dataset docs |

Agents say "unknown" rather than guess. Uncertain alignment decisions go to the human checkpoint.

### Explorer report template (`notes.md`)
1. **Source:** DOI, licence, citation, related paper(s) (`data_campaign/papers/<id>.pdf`), shared code.
2. **Layout:** where neural files, stimuli and annotations live; file formats.
3. **Stimulus ↔ trial mapping:** subjects, conditions, how each recording maps to stimulus files; same stimuli
   across subjects? Missing or incomplete data.
4. **Speech features available:** raw audio (preferred) or only derived features / transcript / word or phoneme
   annotations.
5. **Neural data:** modality, sample rate, units as shipped, channel list (scalp, mastoids, EOG, ECG, MEG
   reference sensors, stimtrack), reference, head-shape digitisation.
6. **Alignment:** trigger codes and meaning; hardware or software (documented / inferred / unknown; software
   triggers can have a random offset to the sound onset, mean + jitter); stimtrack content (a recorded audio channel
   usually gives precise onsets and drift; a second sound channel sent only to the acquisition system gives highly
   accurate ones); insert-earphone tube latency (often unknown); proposed alignment and drift-correction method.
7. **Cross-subject duration check:** trigger-derived durations vs stimulus durations; drift/jitter estimate if
   possible, per condition.
8. **Open questions** for the human checkpoint.

## Review checklist

Moved to `data_campaign/LESSONS.md` (with the lessons from later batches). The step-by-step
workflow per dataset, including coherence, DNN checks, data size and clean-up, is `data_campaign/WORKFLOW.md`.

## Order of work

Steps 1-4 of the original order (plan, agents, validation scripts, calibration on hand-aligned datasets,
new datasets) are done; new datasets continue through the campaign (`data_campaign/`). Still to do: a DNN aligner
trained on the validator's lag sweeps and the stimtrack datasets.

## Storage

The repository is the product: standardisation must be reproducible from code alone (downloaded and run on the
HPC server). Data is never kept long term here.

- `/data_storage/gu08wuvu/datasets/tmp/` is a working directory only:
  `tmp/review/<dataset>/{download,standardised,validation}`. Up to 1 TB while working (2 TB with the user's
  sign-off for data already scheduled for deletion).
- When a dataset is done, delete its download and standardised data (ask first). Before that, commit the small artefacts to the repo:
  `notes.md`, `adaptor.py` and the validation summary (`datasets/<name>/validation.json`, plus key figures if
  small).
- Never keep standardised data unless a later step in progress needs it.
- Existing downloads in `/data_storage/gu08wuvu/datasets/` are **read-only**: read from them instead of
  re-downloading.
- Enforced by `.claude/hooks/storage_guard.py` (PreToolUse): blocks writes outside `tmp/` under the datasets
  root, and blocks download/standardise commands while `tmp/` exceeds its limit (1 TB; a user-approved window is
  set in env `CNSP_TMP_LIMIT_GB` or the file `tmp/TMP_LIMIT_GB`).
- **Vault backup** (user, 2026-11-23): the raw data of DRUM and Zenodo downloads (slow, time out, rate-limit) are
  backed up to the NHR vault (`csnhr:/home/vault/iwpm/iwpm104h/<dataset>`) before anything local is deleted:
  manifest (paths, sizes, md5) + rsync, then check every file's size with `stat` (readdir on `/home/vault` is
  unreliable). chen2026 (SciDB) was backed up on request. Other sources are re-downloaded when needed.

### Zenodo usage limits (promised to the Zenodo moderators, 2026-11-21)
Zenodo blocked this server (HTTP 403, "unusual traffic") on 2026-11-21, and again on 2026-11-23 at 21:09 after an
access test had passed at ~20:30. The user promised:
- **at most three concurrent file downloads** from Zenodo at a time (`download_dataset` caps `max_workers` at 3
  for Zenodo sources; keep any other script at <= 3 too);
- **at most 1-2 Zenodo datasets downloaded per day** (log each one, with the date, in `data_campaign/HANDOVER.md`
  so other sessions can count).
Check access with a single request before starting; never work around a block (no user-agent changes, proxies or
other hosts). On a block, stop and report, and never retry from another machine. While
`tmp/review/ZENODO_BLOCKED` exists, `.claude/hooks/command_guard.py` blocks commands that contact Zenodo.
- Scripts that contact Zenodo identify themselves in the User-Agent (the tool's name; contact details only as the
  user configures them).
- An archival copy of the Zenodo datasets is pulled separately by the user's `zenodo_slowpull`
  (github.com/Mike-boop/zenodo_slowpull): one connection, rate limit, daily budget, md5, resume, hard stop on 403.
  It runs on the vault node, not from this server.

## Future work

- **BIDS re-uploads of weissbart2019 and etard2019** (the user moderates their Zenodo records): EEG-BIDS with the
  StimTrack `Sound` channel kept, the stimuli as played (etard: per-condition English sentences for
  lb/mb/hbDutch, which the current release copies from cleanDutch; noise/babble tracks), onsets/events from the
  stimtrack, drift estimates, and other material missing from the convenience releases (weissbart `onsets.mat`,
  transcripts and word-level features). Sources: original Zenodo records 7086168 (weissbart) and 7086209 (etard).
- **Drift and offset parameters applied by adaptors.** Estimate clock drift from stimtrack/aux channels where they
  exist (Theil-Sen through windowed lags, as `jehn2025_base/drift.py` and `tmp/review/scripts/guilleminot_drift.py`),
  store the values at dataset, session and trial level with each dataset, and let every adaptor apply them optionally
  (one `drift_correction` option with a shared resampling helper, like bentum2023 and jehn2025 now). Same for constant
  offsets estimated without a stimtrack (match-mismatch DNN vs accou2023): das2019 ~-80 ms, bentum2023 ~-68 ms,
  broderick2019 cocktail ~-45 ms are documented in their notes but not applied.
- **Interpolation method for drift correction.** Done 2026-11-27: `standardise/clock.py` (`resample_on_audio_clock`,
  `crop_on_audio_clock`, `to_audio_clock`) takes `interpolation="spline"` (default, quintic) `| "linear"`;
  accou2023 exposes it as an adaptor option (`Accou2023Adaptor(..., interpolation="linear")` for the authors'
  interpolation). Other adaptors can pass it to the clock functions when they need it. Compared on accou2023
  (12 subjects, 111 runs, 2026-11-20, `tmp/review/accou2023/resample_compare/`): linear
  interpolation scales the EEG by sqrt((2 + cos w) / 3) on average (0.97 at 100 Hz, 0.88 at 200 Hz, 0.77 at 300 Hz),
  signal and noise alike, so 30-300 Hz TRF SNR (2.39 vs 2.34), per-subject SNR and 1024 Hz coherence did not
  change; only absolute TRF amplitudes above ~100 Hz are smaller. No timing difference. Spline costs a few seconds
  and ~0.5 GB more per run.
- **Annotations in the standardised data.** Always carry word/phoneme alignments when they exist or can be made
  (e.g. guilleminot2021 tactile-condition TextGrids).
- **Authors' quality ratings in the standardised data.** Adaptors include all data, but the authors' own exclusions
  are lost on the way, so users cannot reproduce them. Cases so far:
  - bentum2023 rates blocks "bad" (103) or "doubtfull" (198). They are included by default; `exclude_usability`
    skips them.
  - brennan2018 excluded subjects in the original study (028, 029, 031, 033, 046, 047; 047 for noise). They are
    included, and their events.tsv has no word onsets.

  Option: carry such flags per trial or subject (e.g. in the provenance sidecar) so users can filter.

### Second pass (later)
- **varano2022 audio cut.** `_make_audio_loader` cuts `AVbook/A/<part>.wav` to the trial's EEG length, which only
  shortens the 95 mismatched AV trials (EEG stops at the shorter video). The stimulus is named by the part alone, so
  the stored `audio/<part>` is whichever trial was written first: if a mismatched trial came first, the matched
  trials that play the same part (other subjects, A/AV conditions) get the shortened audio too (onsets unaffected;
  their tail is lost). The `visual` stimulus used the same loader. The TextGrids were not cut. Cut removed from
  the adaptor 2026-11-20; still to do: re-standardise (needs `data_2020.zip` again; also lets varano be
  validated with an average reference). Check the old standardisation's `audio/*.npz` lengths against the wavs if
  it still exists anywhere.
- Same check for other adaptors whose stimulus loaders take trial-specific arguments: bentum2023 builds each block's
  audio from the block's file list and gaps (named by the wav file; confirm every block with that name has the same
  list), guilleminot2021 tactile (delay/roll are in the name: fine).
- **pkueeg2025 drift (NeuroScan days 1-2).** The adaptor applies the marker-based 76.8 ppm; brain-based estimates
  on uncorrected data give ~47 ppm (DNN lag slope) and ~22 ppm (backward-decoder lag slope), and the DNN residual
  on the corrected pilot suggests the marker value overshoots. Kept at 76.8 ppm for now (user, 2026-11-22); the
  alternatives, the weissbart2019 reference check and candidate scores are in `datasets/pkueeg2025/notes.md`
  ("Drift re-estimation"). Decide the value, and check whether the marker clock is the stimulus PC's rather than the
  sound card's.
- **Constant onset offsets documented, not applied** (user, 2026-11-22): pkueeg2025 (~-75 ms NeuroScan, ~-42 ms
  Neuracle, DNN vs accou2023) and wang2025 (~-0.19 s, DNN + TRF), alongside das2019 / bentum2023 /
  broderick2019_cocktail ("Future work" above). Applied because the data are unusable without them: li2025, chen2026,
  chen2023 drift, hassan2026 (`docs/ALIGNMENT.md`, "Brain-based corrections").
