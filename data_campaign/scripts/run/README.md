# Run tooling: standardise and validate many datasets

The scripts that drove run 2 (2026-11-28/29, from `tmp/review/scripts/run2/`), parameterised and fixed. A run is a
list of datasets (one **spec file**) processed by two queues that talk only through marker files:

- `stdq.sh <spec>`: claim, size gate, optional fetch, standardise, completeness check (`check_counts.py`).
- `valq.py <spec>...`: validate each dataset (one validation per montage) as soon as it is ready.
- `prune_watch.py <spec>...`: delete raw downloads (keeping a few subjects) once everything using them has validated.

Rules that apply (`data_campaign/CLAUDE.md`): `tmp` stays under 1 TB; raw downloads are pruned only after validation;
deleting data other than raw downloads needs the user; never download from Zenodo here (use the woody mirror); never
write into a user's folder. Starting queues, downloads and prunes is a campaign decision: do not start them casually.

## Settings
On macOS, install the development dependencies (including `psutil`) for process start times and available memory.
Linux keeps the original `/proc` start times so running queues retain their claims. Both platforms use
`du -sk` to measure allocated disk space in KiB and convert it to GiB.

Each is an environment variable, else `paths.json` (`nt_datasets.config.get_path`) where it is a path, else the
documented default for this server (machine-specific: `data_campaign/LOCAL_PATHS.md`).

| name | meaning | default |
|---|---|---|
| `CNSP_REPO` | checkout whose code standardises (and validates) | the checkout containing these scripts |
| `CNSP_REVIEW` | review root, `<root>/<dataset>/run2/...` | `/data_storage/gu08wuvu/datasets/tmp/review` |
| `CNSP_PY` | python (always run with `-I`) | `<repo>/.venv/bin/python` |
| `CNSP_VALIDATOR_REPO` | checkout whose validator runs | `CNSP_REPO` |
| `CNSP_RUN` | per-dataset run folder `<review>/<dataset>/<run>/` (markers, standardised, default download) | `run2` |
| `CNSP_WOODY_HOST`, `CNSP_WOODY_ROOT` | woody mirror: `host:root/<dataset>/<record>/` | `csnhr.nhr.fau.de`, `/home/woody/iwpm/iwpm104h/zenodo` |
| `LIMIT_GB` | stdq.sh size gate | 930 |
| `CNSP_CHECK_COUNTS` | replacement for the completeness command (tests) | `check_counts.py` |

`python -I runlib.py env` prints the resolved settings.

## Spec lines
One line per dataset, fields separated by `|` (no `|` inside a field: put long commands in a script); `#` comments out a
line; blank lines are ignored. The same file drives all three tools.

    dataset | download dir | validator args | fetch command | options

- **download dir**: where the adaptor reads; empty or `x` = `<review>/<dataset>/run2/download`.
- **validator args**: passed to `nt_datasets.validate` (`--reference average --n-subjects 0 --n-jobs 2`, ...).
- **fetch command**: run with `bash -c` before standardising, output appended to `fetch.log`; empty = nothing to fetch.
- **options**, `;`-separated `key=value`:
  - `ns_types=eeg,around-ear-eeg`: one validation per montage, each with `--ns-type <t>`. The first goes to
    `validation/`, the others to `validation_<t>/`. `args.<t>=<more args>` adds arguments for one montage.
  - `std=<dir>`: standardised dir (default `<review>/<dataset>/run2/standardised`).
  - `std_args=<args>`: extra arguments for `format_dataset` (split on whitespace), e.g. `std_args=--layout continuous`
    for a pilot in the continuous layout without the dataset.json opt-in.
  - `validate_only=1`: stdq.sh skips the line; valq.py validates `std` if it exists.
- Placeholders in download dir, args, fetch, std, std_args: `{review}`, `{here}` (this folder), `{dataset}`,
  `{download}`.
  An unknown option key is an error (typos do not pass silently).

Examples:

    holtze2021||--reference average --n-subjects 0|{here}/fetch_reg_check.sh {download} holtze2021 holtze2021_audio holtze2021_ceegrid|ns_types=eeg,around-ear-eeg; args.around-ear-eeg=--tiers low
    zhang2025||--reference average --n-subjects 0 --n-jobs 2|PER_ZIP=1 {here}/fetch_woody.sh zhang2025 17393865 big.zip
    shan2024||--picks eeg --n-subjects 0 --align drift|INCLUDE="sub-01/* sub-03/* stimuli/*" {here}/fetch_reg_check.sh {download} shan2024|std_args=--layout continuous
    vanheusden2020||--picks eeg|FLATTEN=1 {here}/fetch_usercopy.sh /data_storage/gu08wuvu/datasets/vanheusden2020/download {download}
    broderick2019_natural|/data/shared/dl|--n-subjects 0|{here}/fetch_reg_check.sh {download} broderick2019_natural broderick2019_natural_audio
    broderick2019_reverse|/data/shared/dl|--n-subjects 0       # same download dir: shares the fetch above

## Markers (all in `<review>/<dataset>/run2/`)
| file | written by | meaning |
|---|---|---|
| `CLAIMED` | stdq.sh | a queue is working on this dataset: JSON with pid, process start time, host; released at the end |
| `DOWNLOAD_DIR` | stdq.sh | the download dir used (lets prune_watch.py find datasets sharing it) |
| `FETCHED` | stdq.sh | fetch succeeded (datasets sharing the download wait for it) |
| `FAILED_fetch.txt` | stdq.sh | fetch failed (log tail), or the shared download's fetch failed. **Terminal** |
| `STANDARDISED.ok` | stdq.sh | standardisation finished and the completeness check says `-> OK` |
| `FAILED_standardise.txt` | stdq.sh | standardisation failed (log tail) or the completeness check did not pass. **Terminal** |
| `counts.txt`, `standardise.log`, `fetch.log` | stdq.sh | logs |
| `validation*/validation.json` | validator | validated |
| `validation*/CLAIMED` | valq.py | a validator process (pid) is running it |
| `validation*/FAILED_validate.txt` | valq.py | validator exited non-zero (log tail). **Terminal** until `--retry-failed` |
| `PRUNED` | prune_watch.py | raw download pruned (or too small to prune) |
| `size_gb.txt` | sizes.py | size of this run folder, measured when a stage ended |

New runs write `STANDARDISED.ok` after the completeness check. Older `STANDARDISED` files still count.
The `standardised/` directory alone never marks a run complete, even on a case-insensitive volume.
The `claim` command returns 3 for an existing live claim. The queue skips that dataset and stops on other
claim errors. If measuring disk use fails, the queue releases its claim and stops before starting more work.

## Behaviour (what was fixed after run 2)
1. **Failed fetch is terminal.** stdq.sh writes `FAILED_fetch.txt` (log tail). valq.py treats it like a failed
   standardisation: the dataset is dropped, nothing waits for it. prune_watch.py keeps the raw data of a group with a
   failure (reported once).
2. **No head-of-line blocking.** valq.py rescans every `--poll` seconds and starts the first *ready* job in spec order
   (`STANDARDISED.ok`, a free slot: fewer than `--max-val` validators, `MemAvailable >= --min-gb`, `--settle` seconds since
   the last start). Several spec files may be given to one dispatcher.
3. **Several montages.** `ns_types=` makes one job per montage with `--ns-type`; outputs `validation/`,
   `validation_<ns>/`.
4. **Size gate without a tree `du`.** `sizes.py record <d>` measures one run folder when a stage ends (stdq.sh after
   fetch and standardise, prune_watch.py after a prune). The gate = baseline + sum of those files; baseline = what tmp
   holds outside run folders (`sizes.py set-baseline GB`, written to `GATE_BASELINE_GB`). Manual override: env
   `CNSP_TMP_USED_GB` or the file `<review>/GATE_OVERRIDE_GB`. `sizes.py total`, `sizes.py gate --limit N`,
   `sizes.py scan [--pause 30]` (optional slow re-measure, one folder at a time, `nice`/`ionice`).
   The storage hook (`.claude/hooks/storage_guard.py`) keeps its own cached `du`.
5. **Claims.** stdq.sh takes `<d>/run2/CLAIMED` (atomic `link`) with its pid; a second queue skips the dataset. A claim
   whose process is gone (same host, pid + start time) is taken over, so a killed queue is simply restarted. A claim
   from another host counts as live: remove the file by hand if that machine's queue is dead. valq.py claims each
   validation for the validator's pid. No more splitting specs by editing them in place.
6. **Shared downloads.** Datasets whose spec lines name the same download dir form a group. Only the first line
   fetches; the others wait for its `FETCHED` (or inherit its `FAILED_fetch.txt`). prune_watch.py prunes the dir after
   every member and montage validated (also members known only from `DOWNLOAD_DIR` markers: give it every spec file).
7. **Fetch from a user's copy.** `fetch_usercopy.sh <user copy> <out dir>` extracts archives (zip, Deflate64 via the
   repo's `unzip`/bsdtar fallback, tar, rar; macOS metadata skipped) from the user folder directly into the tmp
   download dir and copies other files; it never writes into the user folder and refuses an output inside it.

## Running
Start (always detached, logs next to the results; see the root `CLAUDE.md` for the load limits):

    S=data_campaign/scripts/run; SPEC=/path/to/spec.txt
    setsid nohup bash $S/stdq.sh $SPEC > $CNSP_REVIEW/stdq_A.log 2>&1 & disown
    setsid nohup $CNSP_PY -I $S/valq.py $SPEC --max-val 3 > $CNSP_REVIEW/valq_A.log 2>&1 & disown
    setsid nohup $CNSP_PY -I $S/prune_watch.py $SPEC > $CNSP_REVIEW/prune_A.log 2>&1 & disown

Preview without starting anything: `valq.py $SPEC --dry-run` (state of every job), `prune_watch.py $SPEC --dry-run`
(what would be deleted from settled groups).

Several queues in parallel: give each its own spec file *or* the same one (claims keep them apart). Do not edit a
running `.sh` file (bash reads it incrementally): copy it. Spec files may be edited while queues run (stdq.sh reads the
spec once at start, valq.py too: restart a dispatcher to pick up new lines; it only skips what is done or claimed).

Stop: `touch $CNSP_REVIEW/STOP_QUEUES` (stdq.sh stops before the next dataset, valq.py starts no more jobs; running
standardisations/validators finish); remove the file before restarting. To kill a queue use
`ps -eo pid,args | awk '/[s]tdq.sh/'` (never `pkill -f`); its claim is stale at once. Children (the standardiser, a
validator) keep running if only the queue is killed.

Resume: rerun the same command. Finished datasets are skipped, a failed one is retried by stdq.sh (it clears the
`FAILED_*` markers of a dataset it claims; the sink skips trials already written). Redo a failed validation:
`valq.py ... --retry-failed`, or delete its `FAILED_validate.txt`. Redo a validation that finished: delete its
`validation.json`.

Other tools: `check_counts.py` (completeness), `summary.py` (table of all `validation*/validation.json` into
`<review>/run_summary.tsv`, `--recompute` re-derives offsets/tier), `prune.py <d> [--download-dir D] [--go]` (one
dataset by hand; rules in `PRUNE_RULES`), `fetch_tools.py` (extraction), `validate_one.sh` (one validation by hand).
Tests: `tests/test_run_tooling.py`.
