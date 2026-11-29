# cnsp_datasets: instructions for Claude

The repository downloads public continuous-speech M/EEG datasets, aligns the neural data with the stimuli
(onsets, clock drift), stores both in one standard format and validates the result by modelling. The repository is
the product: every standardisation must be reproducible from code alone. Data is never kept here long term.

**For dataset (campaign) work, read `data_campaign/CLAUDE.md` first**: downloading, exploring, standardising,
validating and grading datasets, and the rules for records, storage and Zenodo.

## Where things are
- `docs/`: the package spec: standard format, alignment rules and grades, validation tiers, code and adaptor
  conventions (index: `docs/README.md`).
- `data_campaign/`: the data campaign (rules: `data_campaign/CLAUDE.md`).
- `cnsp_datasets/datasets/<name>/notes.md`: per-dataset findings; read it before touching an adaptor.
- **Checkout.** `/home/gu08wuvu/cnsp_datasets` is the one checkout; switch with `git checkout main|dev`. New datasets
  are built on `dev`, so check out `dev` before running dataset code. (The `cnsp_datasets_dev` worktree was removed
  on 2026-11-24 so that `dev` can be checked out here; a branch can only be checked out in one place.)
- **Credentials.** `secrets.json` (git-ignored; older keys are in `tmp/api_keys.json`), read through
  `cnsp_datasets.config.get_secret(NAME)` (environment variable first). Local corpus paths: `paths.json` /
  `get_path`. Never print them.
- **Dataset metadata and code conventions.** `cnsp_datasets/datasets/<name>/dataset.json` (registry, downloads,
  catalogue fields); conventions for adaptors, shared helpers, logging and precomputed `alignment/` tables:
  `docs/CONVENTIONS.md`. Non-public datasets: the private repo `cnsp_datasets_fau`.

## Running code
- **Python.** Use `/home/gu08wuvu/cnsp_datasets/.venv/bin/python -I`, and in scripts
  `sys.path.insert(0, "/home/gu08wuvu/cnsp_datasets")` (with the branch you mean checked out).
  - `-I` matters because a data or script folder can shadow the stdlib (a stray `inspect.py` broke `import mne`).
  - `python -c` puts the cwd first on `sys.path`.
  - Run from the worktree, never from inside a data folder.
- **Untrusted downloads.** Give each download its own empty directory, and never run code shipped with a dataset:
  read it, port the logic.
- **Long jobs.**
  - Launch with `setsid nohup ... & disown`, make them resumable (cache per trial or run) and keep the log next to
    the results.
  - Up to ~3 heavy jobs in parallel, ≤ 4 threads each, ~20 GB RAM in total. Check `uptime` / `free -g` first.
- **Killing jobs.** Never `pkill -f` / `pgrep -f` with a pattern that is in your own command line: it kills the
  tool's shell. Use `ps -eo pid,args | awk '/[p]attern/'`.

## Ground rules (from the user)
- **Git.**
  - Pushes need explicit approval.
  - Commit with explicit paths (`git add -- <paths>`), never `git add -A` (`.venv` is an untracked symlink in the
    worktree).
- **Report with figures.** Give the path of every figure, under `tmp/review/<dataset>/`.
