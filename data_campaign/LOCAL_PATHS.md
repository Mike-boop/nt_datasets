# Machine-specific details to remove before the repository is published

The repository is public, but the campaign was run on one machine and its records still name that machine's paths,
hosts and arrangements. They are kept for now because the campaign scripts and agents use them (user, 2026-11-27:
"document local paths that should be removed at some point"). Before a release, replace them with configuration
(`cnsp_datasets.config.get_path`, environment variables) or generic placeholders, or move the text to a git-ignored
file (e.g. `data_campaign/LOCAL.md`, next to HANDOVER.md) or to the private repository `cnsp_datasets_fau`.

Inventory on `dev`, 2026-11-27 (`git grep -l` over tracked files; rerun the commands below to refresh):

| what | pattern | files |
|---|---|---|
| user home and checkouts | `/home/gu08wuvu` | 14 |
| scratch and data storage | `/data_storage` | 50 |
| cluster host and paths | `csnhr`, `woody`, `iwpm`, `/home/vault` | 6 / 16 / 11 / 7 |
| old key file | `api_keys.json` | 1 |
| Zenodo download helper and arrangement | `zenodo_slowpull`, the Zenodo moderator text in `data_campaign/PLAN.md` (Storage, Zenodo usage limits) and `data_campaign/CLAUDE.md` (Zenodo) | 4 + 2 |
| user name (any of the above) | `gu08wuvu` | 57 |

Where they are:
- **Instructions and tooling:** `CLAUDE.md`, `data_campaign/CLAUDE.md`, `data_campaign/PLAN.md`,
  `data_campaign/README.md`, `data_campaign/BRIEF.md`, `data_campaign/WORKFLOW.md`, `data_campaign/STATUS.md`,
  `.claude/agents/{data-explorer,data-standardiser,validator}.md`, `.claude/hooks/{storage_guard,command_guard}.py`
  (the hooks hard-code the storage root: make it a setting).
- **Campaign scripts:** `data_campaign/scripts/` (README, `validate_subset.py`, `standardise_validate.sh`,
  `download_retry.sh`, `dnn_offsets.py`, `dnn_drift_check.py`, `data_size.py`, `coherence_batch.py`, `annot_trf.py`).
- **Datasets:** 43 files under `cnsp_datasets/datasets/*/` — mostly `notes.md` / `README.md` pointing at review
  results in `tmp/review/<dataset>/`, plus a few adaptors and alignment scripts. In notes, a relative form
  ("the review folder, `tmp/review/<dataset>/`") is enough; adaptors and alignment scripts must not depend on these
  paths at all (check them first).
- Personal working notes ("(user, date)" tags) in `docs/` are harmless; they could be dropped from the package spec.

Refresh the inventory:

    git grep -l -E "/home/gu08wuvu|/data_storage|csnhr|/home/vault|iwpm|woody|api_keys.json|zenodo_slowpull" dev
