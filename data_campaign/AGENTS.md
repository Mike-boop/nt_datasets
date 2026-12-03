# Data campaign

The campaign downloads, explores, standardises, validates and grades the datasets, one by one. These rules come
on top of the root `AGENTS.md` (repo-wide: running code, git, credentials, untrusted downloads).

## Start of a session
1. The root `AGENTS.md`, then this file.
2. `data_campaign/HANDOVER.md`: running jobs, the current task, next steps (overwritten each session).
3. `data_campaign/STATUS.md`: one row per dataset, open decisions.

As needed:
- `data_campaign/README.md`: overview of the campaign (objectives, approach, progress, plans); `data_campaign/BRIEF.md`:
  the user's original requirements.
- `data_campaign/WORKFLOW.md`: the per-dataset steps, from download to deletion.
- `data_campaign/LESSONS.md`: the checklist of mistakes already made once.
- `docs/` (`docs/README.md`): the standard format, the alignment rules and the validation tiers (the spec).
- `data_campaign/PLAN.md`: the campaign plan: agents and workflow, the explorer report template (`notes.md`),
  order of work, storage, Zenodo limits, future work and the second pass.
- `cnsp_datasets/datasets/<name>/notes.md`: per-dataset findings; read it before touching an adaptor.

## Where things are
- **Branches.**
  - `main`: public, reviewed datasets plus all infrastructure (docs, `.claude/`, `.agents/`, `data_campaign/`).
  - `dev`: main + new and experimental datasets.
  - Non-public datasets are not on any branch here: they live in the private repo `/home/gu08wuvu/cnsp_datasets_fau`
    (found through `CNSP_DATASET_PACKAGES=cnsp_datasets_fau.datasets`).
  - Infrastructure changes go on `main` first and are then merged into `dev`.
  - After a merge, check that the branch-only datasets survived: git rename detection once silently deleted
    `jehn2024`.
- **Scratch.** `/data_storage/gu08wuvu/datasets/tmp/review/<dataset>/` (`download/`, `standardised/`, `validation/`,
  figures, logs). Everything in `tmp` gets deleted.
  - The rest of `/data_storage/gu08wuvu/datasets/` is the user's and read-only; `.claude/hooks/storage_guard.py`
    (wired into both `.claude/settings.json` and `.agents/hooks.json`) enforces this.
- **Papers and spreadsheet.** `data_campaign/papers/<id>.pdf` and `data_campaign/cnsp-datasets-revised.xlsx`. Both
  are git-ignored.
- **Scripts.** Reusable ones are in `data_campaign/scripts/`. One-off, per-dataset ones go in
  `tmp/review/scripts/`, never in the session scratchpad.

## Ground rules (from the user)
- **Ask before anything data-altering**, and back it with per-subject plots. This covers:
  - onset or drift corrections;
  - resampling choices;
  - deleting downloads or standardised data;
  - pushing.

  Brain-based (DNN, TRF, decoder) offsets and drift are documented in the notes, not applied, with one
  exception: when a dataset is unusable without them (e.g. the shipped onset misses the sound by hundreds of ms),
  the brain-based alignment is applied by default (an option turns it off) and the dataset is graded `poor`.
  Examples: li2025, chen2026, chen2023's drift. Hardware-derived corrections are always on by default.
- **Storage.** `tmp` stays under 1 TB. Up to 2 TB only for data already scheduled for deletion, and only with the
  user's sign-off.
  - Standing permission (user, 2026-11-28): to meet the budget, delete without asking (1) the raw downloads in
    `tmp` (never the user's copies outside `tmp`), then (2) the standardised copies of the most trusted datasets
    (grade `good`, clean run-2 validation). Keep the copies of anomalous datasets. Log each deletion (path, size,
    date) in `HANDOVER.md` and the dataset's STATUS row. Any other deletion needs the user.
- **Zenodo** (promised to its moderators):
  - at most 3 concurrent downloads and 1-2 datasets per day;
  - log each one with its date in `data_campaign/HANDOVER.md`;
  - check access with one request first, and never work around a block.
- **Downloads.** Manual downloading is the worst case. If a source needs a key, ask the user to put it in
  `secrets.json`.
- **Notes as you go.** Anything that explains a choice in the adaptor goes into the dataset's `notes.md` as soon as
  it is established, because `tmp` is deleted. User-facing documentation goes in `README.md` next to it.
- **Keep the records current.** When a dataset's state changes, update `data_campaign/STATUS.md` and the
  spreadsheet:
  - `incorporated` and `candidates` tabs, columns `repo_name` … `status_updated`;
  - move a row from `candidates` to `incorporated` when the dataset is done;
  - edit it with openpyxl.

  At the end of a session, or when asked, rewrite `data_campaign/HANDOVER.md`.

## Alignment grades
- **Alignment quality.** Grade every dataset by the rules in `docs/ALIGNMENT.md` (Alignment grades: `good` /
  `medium` / `poor` / `none`, graded by the weakest part) and record the grade in `data_campaign/STATUS.md`
  (`alignment` column), the spreadsheet (`alignment_quality`) and the dataset's `notes.md`, with one line of
  evidence.

## Tooling
Campaign tooling is wired for both Claude Code (`.claude/`) and Antigravity (`.agents/`).
- **Hooks** (`.claude/settings.json` and `.agents/hooks.json`, PreToolUse; exit code 2 blocks in Claude Code,
  `{"decision": "deny"}` JSON blocks in Antigravity):
  - `.claude/hooks/storage_guard.py`, on every Bash/`run_command` and file-write/edit call: the datasets root is
    read-only except `tmp/`, and download/standardise commands are blocked while `tmp/` exceeds its limit (1 TB;
    a user-approved window via env `CNSP_TMP_LIMIT_GB` or the file `tmp/TMP_LIMIT_GB`).
  - `.claude/hooks/command_guard.py`, on every Bash/`run_command` call: blocks `pkill -f` / `pgrep -f`, `git add -A`
    / `--all` / `git add .`, and, while `tmp/review/ZENODO_BLOCKED` exists, commands that contact Zenodo or download
    a Zenodo-registered dataset.
  - Tests: `tests/test_hooks.py`.
- **Agents** (`.claude/agents/*.md` and `.agents/agents/*.md`), in the order of the pipeline in
  `data_campaign/PLAN.md` ("Agents and workflow"); all follow "Rules for agents" in `data_campaign/WORKFLOW.md`:
  - `data-explorer`: explores a download and writes `notes.md` from the explorer report template, with a
    proposed alignment plan and grade (before any adaptor);
  - `data-standardiser`: writes the adaptor from the approved `notes.md` and runs a size-estimated pilot;
  - `validator`: runs the checks in `docs/VALIDATION.md` and reports numbers per tier;
  - `reviewer`: style review of changed Python code; not campaign-specific, use it for any code change;
  - `data-documenter`: writes the dataset's user-facing `README.md` once it has passed validation.
