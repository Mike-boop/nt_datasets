# Per-dataset workflow

The user's requirements are in `BRIEF.md` (overview: `README.md`); the spec (format, alignment, validation tiers) is `../docs/`; the campaign plan (agents, explorer template,
storage, Zenodo limits, future work) is `PLAN.md`; the campaign rules are `CLAUDE.md`; the checklist of
mistakes already made is `LESSONS.md`. Scratch for a dataset `<d>` lives in `R/<d>/`, where
`R=/data_storage/gu08wuvu/datasets/tmp/review`. Paths in `scripts/` are this folder's scripts.

Work through the `candidates` tab of the spreadsheet in batches of about 3, in `priority_rank` order unless the user
says otherwise. Do the heavy processing one dataset at a time within a batch.

## Rules for agents
Every agent in `.claude/agents/` follows these, on top of `../CLAUDE.md` and `CLAUDE.md` (this folder):
- **Commits.** Commit through a temporary index with explicit paths ("Parallel agents" below); never stage others'
  edits.
- **Records.** Never edit `STATUS.md`, `HANDOVER.md` or the spreadsheet: report what changed, and the main session
  writes it.
- **Size.** Estimate the output size from one written trial before any run, keep `tmp` lean, and run nothing in
  full without approval.
- **Alignment.** Hardware-derived corrections are on by default; brain-based ones only under the rule in `CLAUDE.md`
  (this folder) and `../docs/ALIGNMENT.md`. Propose an alignment grade (`../docs/ALIGNMENT.md`).
- **Access blocks.** On any block (HTTP 403, "unusual traffic", a proof-of-work gate) stop and report. Never retry
  from another machine or work around it.
- **Backups.** DRUM/Zenodo downloads get a vault backup (step 1).
- **Models (token budget).** The typed agents set their model and effort in their frontmatter: Sonnet for
  `reviewer`, `validator`, `data-documenter`, `data-explorer`; Opus only for `data-standardiser` (alignment code).
  Spawn other workers (queues, pruning, monitoring, record updates, reruns) with `model: sonnet`; keep Opus for
  investigations that need judgement (offsets, drift, unusual datasets). Prefer the typed agents over
  general-purpose ones, run at most 2–3 agents at once, and don't spawn a sub-worker for a check of a few calls.
- **Review.** Run the `reviewer` agent on your Python changes before committing and apply its findings; don't hand
  back while it is still running.

## Parallel agents
Several agents (and the main session) can share one worktree and its git index.
- **Commit through a temporary index** with explicit paths, then reset the shared index for your own paths only:
  ```
  I=$(git rev-parse --git-path index.<agent>)   # one file per agent; read-tree resets it each time
  GIT_INDEX_FILE=$I git read-tree HEAD
  GIT_INDEX_FILE=$I git add -- <paths>
  GIT_INDEX_FILE=$I git commit -m "..."
  git reset -q -- <paths>
  ```
- **One writer for the records.** Only the main session edits `STATUS.md`, `HANDOVER.md` and the spreadsheet.
- **Merge main → dev only when no agent is committing**, and afterwards check that the branch-only datasets survived.

Code conventions (adaptor base class, shared I/O, resampler, bads, logging, precomputed `alignment/`
tables): `../docs/CONVENTIONS.md`.

## 1. Download
- **Registry entry.** Create `cnsp_datasets/datasets/<d>/dataset.json` on `dev` (schema: `cnsp_datasets/registry.py`;
  its `downloads` hold the source, identifiers and include/exclude patterns) and check that the downloader supports
  the source.
  - Add a missing source to `cnsp_datasets/download/`, with a test: all downloading code lives in the repo.
  - If the source needs a key, ask the user to put it in `secrets.json` under its environment-variable name (read
    with `cnsp_datasets.config.get_secret`). Manual downloading is the worst case.
- **Check the listing first** (API metadata), before downloading anything:
  - stimuli: are the audio (or at least envelopes) in the release? Some releases ship none (straetmans2021);
  - total size, against `du -s --block-size=1G /data_storage/gu08wuvu/datasets/tmp`;
  - the `exclude`/`include` patterns in `dataset.json`, to skip MRI and anything not needed.
- **Run it in the background.** Use `scripts/download_retry.sh <d>` (resumable, `WORKERS` env, default 2), or
  `download_dataset(..., skip_existing=True, read_timeout=...)` under `nohup`. The output goes to `R/<d>/download/`.
- **Respect the limits.** Zenodo: ≤ 3 workers, ≤ 1-2 datasets per day, logged in `HANDOVER.md`. DRUM/SciDB are
  slow and time out; use 1 worker and a long read timeout.
- **Watch out for extraction.** `extract_archives=True` deletes each zip after extracting it. Keep the zips if they
  are needed for md5 checks or a backup.
- **Check every file afterwards** (size, md5, `unzip -t`): truncated uploads have happened.
- **Vault backup (DRUM/Zenodo only).** Once verified, back the raw download up to the NHR vault
  (`csnhr:/home/vault/iwpm/iwpm104h/<d>`): write a manifest (path, size, md5), rsync, then check every file's size
  with `stat` (readdir on the vault is unreliable). Keep the zips for this (see extraction above). Other sources are
  re-downloaded when needed.

## 2. Explore (agent `data-explorer`)
Read the paper (`papers/<id>.pdf`), the authors' code and the README first. The explorer then writes
`cnsp_datasets/datasets/<d>/notes.md` from the template in `PLAN.md` ("Explorer report template"). It covers:
- subjects;
- conditions;
- raw audio or only derived features;
- missing or incomplete data;
- units;
- channels (mastoids, EOG direction, peripherals, several EEG systems);
- triggers, and whether they are hardware or software;
- any audio or stimtrack channel;
- a proposed alignment and drift method.

It ends with **open questions, each with a recommended default**, and a proposed alignment grade.

**Human checkpoint:** the user approves the alignment plan and answers the open questions.

## 3. Standardise (agent `data-standardiser`)
- **Adaptor.** Write `cnsp_datasets/datasets/<d>/adaptor.py` following the approved plan and the conventions in
  `../docs/CONVENTIONS.md`.
- **Pilot.** First write one trial and estimate the total output size from it. Then run a pilot sized from that
  estimate (about 20 subjects if it fits) into `R/<d>/standardised/` (`scripts/standardise_validate.sh <d>` runs
  standardisation and validation in one go; leading `--adaptor-opt key=value` pairs are passed to the adaptor).
- **Adaptor options** (e.g. turning off a brain-based onset) are documented in `notes.md` and the README.
- **Drift.** Always measure it, and record the estimate in `notes.md`:
  - With an audio copy in the recording, use a positive-peak windowed fit (`jehn2025_base/alignment/xcorr.py:window_fit`).
  - Otherwise use the trigger durations across subjects (drift·length + jitter).
  - Apply drift correction automatically only when it comes from hardware triggers or an audio copy, and plot it
    in the review folder.
- **Bad channels.** Mark flat or electrical-noise-only channels in `info['bads']`, per participant.

## 4. Validate (agent `validator`)
Run `python -m cnsp_datasets.validate <d> --standardised-dir R/<d>/standardised --reference average --tiers
low,mlr,brainstem --json R/<d>/validation.json --fig-dir R/<d>`. For a filtered subset of trials, use
`scripts/validate_subset.py`.
- **Reference.** Use an average reference for 32 or more EEG channels and mastoids for fewer. The data themselves
  keep the original reference.
- **Low tier, 0.5-8 Hz.** Forward models with per-channel prediction r, null distributions and a lag sweep (the
  validator does this); backward models only where useful (attention contrasts).
- **Higher tiers** (data at ≥ 500 Hz): 30-60 Hz (mlr) and 30-250 Hz (brainstem). Run the brainstem tier on
  cortical montages too.
- **MEG.** Use magnetometers. Raw MEGIN data need tSSS in the validation only (`scripts/meg/*_validate.py` in
  `tmp/review/scripts` has examples); the stored data stay raw.
- **Per condition.** Validate each condition separately as well as pooled.
- **Look at the TRF figures**, not just the p-values. A stimulus-locked spike at negative lags in the 30-250 Hz TRF
  means a wrong onset delay.
- **Figures.** Four-panel forward-model figures go in `R/<d>/` (or `R/<d>/figures/`).
- **Attention datasets.** Add one selective contrast plot (e.g. `r-attended-vs-r-ignored.png`, 0.5-8 Hz only).

## 5. Coherence
The validator now reports 128 Hz envelope coherence itself (`coherence` check, on by default: per subject and
pooled, 100 global-shift nulls, in `validation.json` and the figure). The batch script below is still the way to
get the native-rate spectrum and tSSS variants.

The validator's coherence rejects outlier windows (since 2026-11-27, user-approved): per trial, windows with
channel-mean neural power > 5× the median window or stimulus power > 20× the median are dropped from the true and
the null coherency alike (`../docs/VALIDATION.md`). Why: on accou2023 a few windows with loud music jingles (3–5× the
speech RMS) and large EEG transients dominated the whole-run coherence with the rectified audio and beat the
frame-shift null at 150–250 Hz (`tmp/review/accou2023/anm/hf_edge_check/results.json`, `robust_heatmaps.png`).
Check `frac_rejected` per subject in `validation.json`: a few percent is normal (diliberto2020: mean 2.5 %, max
10 %, all neural; 0.5-8 Hz band coherence 0.0478 -> 0.0485, 19/20 subjects significant either way;
`tmp/review/diliberto2020/validation_fast/coherence_robust`; accou2023, 20 subjects: mean 1.5 %, max 5 %, 0.0293 ->
0.0296, the jingle artefact does not show at the 128 Hz envelope rate,
`tmp/review/accou2023/validation_fast_coherence`); much more means noisy data, and the coherence describes the
cleaner part only. `--coh-reject-neural 0 --coh-reject-stim 0` gives the unrejected numbers. The
batch script below does not reject windows: compare a striking narrow-band peak there with the validator's numbers
before trusting it.

Run `scripts/coherence_batch.py <out> 128` and `... native`, after adding a `DATASETS` entry. Settings:
- Welch, 5 s Hann windows, 4 s overlap.
- Complex coherency averaged over participants.
- 1 surrogate (a global circular shift) for the noise level.
- Analysis at 128 Hz (or 100/125 Hz) and at the native rate, capped at 1000/1024/1200 Hz; never upsample.
- MEG on magnetometers, optionally with tSSS (6th field of the entry).

Output goes to `R/coherence_batch/{128,native}/`.

## 6. DNN timing check (EEG)
Run `scripts/dnn_offsets.py <out> <d>`: the accou2023 match-mismatch classifier, ±500 ms scan, 5 s windows, 1 s hop.
For residual drift, run `scripts/dnn_drift_check.py`, which compares early and late windows.
- **Sign.** Offsets are relative to accou2023; negative means the neural data are later.
- **What to expect.** Clean speech sits within ±5 ms; speech in noise at about -15 ms.
- **Offsets are documented in `notes.md`, not applied** (user, 2026-11-22).
- **When alignment is very poor** (software triggers with large latency or jitter), estimate onset and drift per
  trial with `cnsp_datasets/align/scan.py` (`lag_scores`, `joint_fit`, `pooled_drift`, `refine_onset`).
  - Show the 4-panel validation before and after.
  - Store the estimates as a json/csv in the dataset's repo folder. They are normally not applied.
  - The values are circular: they come from the same EEG they would correct, so say so.

## 6b. Investigation report (whenever the alignment departs from the shipped timing)
User, 2026-11-29: every dataset whose alignment departs from the shipped or hardware timing gets an investigation
report in the repository. That covers brain-based onsets or drift (applied or opt-in), rebuilt onsets, mappings or
stimuli, and timing decisions taken on ambiguous evidence. `tmp` is deleted, so the report, its figures and the
code that made them must be in the repository.
- **Where.** `cnsp_datasets/datasets/<d>/investigation/`: `report.md` plus its figures (PNG, ~100-300 KB each,
  at most ~6 per dataset; downsize with `data_campaign/scripts/shrink_png.py`). The scripts that compute the
  numbers go in `<d>/alignment/` (if they make a table the adaptor reads) or `data_campaign/scripts/` (analyses).
  `notes.md` links the report and keeps a one-paragraph summary.
- **Template** (`report.md`, dated, numbers first, no raw data):
  1. *Question*: what looked wrong, or why the shipped timing could not be used.
  2. *Data*: subjects/trials used, standardised copy and commit, reference dataset(s).
  3. *Method*: each test in one or two lines, with the script path and the exact command.
  4. *Results*: numbers per test (per-subject spread, CIs), each figure with a one-line caption saying what it
     shows and what to look for.
  5. *Alternatives considered* and why they were rejected.
  6. *Decision*: what the adaptor does by default, the option that undoes it, who decided and when, the grade.
  7. *Caveats*: circularity (estimates from the same data they correct), what is not verifiable, open items.
- **Sign convention** as in `docs/ALIGNMENT.md` / `docs/VALIDATION.md`; state it at the top.

## 7. Document (agent `data-documenter`) and record
- **Alignment grade.** Settle the grade (`good`/`medium`/`poor`/`none`, `../docs/ALIGNMENT.md`; the weakest part
  decides) with one line of evidence, and record it in `notes.md`, the README, `STATUS.md` (`alignment`) and the
  spreadsheet (`alignment_quality`).
- **Documentation.**
  - Write the user-facing `cnsp_datasets/datasets/<d>/README.md`.
  - `notes.md` keeps the findings that explain the code, with validation numbers and figure paths.
  - Upstream errors go in `notes.md` ("Upstream issues") and in `R/upstream_issues.md`. The user sends them; never
    contact authors.
- **Data size.** Participants, and hours per participant (mean, range), overall and per condition, estimated from
  the stimuli (`scripts/data_size.py`). They go in `notes.md`, `R/data_size.md` and the spreadsheet. Measure before
  deleting.
- **Timing.** Add a row to `R/timing.md` (onset method, drift, DNN offset).
- **Review.** Run agent `reviewer` on the adaptor.
- **Commit** on `dev`, with explicit paths.
- **Records.** Update `STATUS.md` and the spreadsheet:
  - fill the status columns;
  - move the row from `candidates` to `incorporated` when done;
  - add a line to its `readme` tab.

## 8. Clean up
Ask the user before deleting the download and the standardised data (they usually agree once the results look
good). Copy `download_log.tsv` next to the results first. Keep the analysis, logs, notes and figures in `R/<d>/`.
