# ETL

## Purpose

`etl/` holds the Dagster pipelines that ingest M&A agreements from SEC EDGAR and turn them into the Pandects dataset: page classification, tagging, XML, sections, taxonomy labels, transaction metadata, embeddings and the reader index. `etl/ARCHITECTURE.md` describes the stages and the layers.

## What outside contributors can do here

- review and improve the code
- add tests and type-checking coverage
- improve docs and developer ergonomics
- make scoped changes that do not need the private data environment

The code is public, but running the pipeline needs the private MariaDB dataset and paid API keys.

## Required tools

- Python 3.11 (see `etl/.python-version`)
- the ETL virtualenv at `etl/.venv`, built from `etl/pyproject.toml` and `etl/uv.lock`

## Layout

| Path | Contents |
|---|---|
| `src/etl/definitions.py` | Re-exports `defs`, the Dagster entry point |
| `src/etl/defs/` | Dagster assets (one module per stage), `jobs.py` (jobs and `defs`), `resources.py` (DB, model and config resources) |
| `src/etl/agent/` | `python -m etl.agent`: one command per step on a list of agreement uuids. See "Agent commands" in `ARCHITECTURE.md`. |
| `src/etl/domain/` | Stage logic with no Dagster code. See `src/etl/domain/README.md`. |
| `src/etl/models/` | Model code: NER tagger, page classifier, exhibit classifier |
| `src/etl/utils/` | Shared helpers (DB, SEC, batches, run state) and operator tools |
| `configs/pipeline_config.yaml` | Default run config for `PipelineConfig` |
| `sql/migrations/` | Hand-applied MariaDB migrations |
| `taxonomy/` | Taxonomy packs (YAML). See `taxonomy/README.md`. |
| `data/dedupe_eval/` | Small labeled set for the duplicate-detection eval |
| `tests/` | Unit tests and `tests/fixtures/` |

## Tests

Run the tests from `etl/`, because some tests read fixtures by relative path:

```bash
cd etl && .venv/bin/python -m unittest discover -s tests
cd etl && .venv/bin/python -m unittest tests.test_resources -v
```

Type check the source and tests (settings in `[tool.basedpyright]` in `pyproject.toml`), and lint with ruff (settings in the root `ruff.toml`):

```bash
cd etl && .venv/bin/basedpyright -p .
uv tool run ruff@0.17.7 check etl   # from the repo root
```

CI runs these checks (see "Checks" in the root `ARCHITECTURE.md`). CI sets no database or API credentials, so a new test must run without them. Tests use `unittest`. Put fixtures in `tests/fixtures/`.

When a helper that tests patch or import moves to another module, make it public in its new home and update the `patch(...)` targets and imports in the same commit. Do not leave tests pointing at a private name in the old module.

### Duplicate-detection eval

`etl.tools.eval_dedupe_similarity` scores the duplicate check against the labeled pairs in `data/dedupe_eval/labels.json`. It reads the agreement texts from the local table `pdx.dedupe_eval_documents` (418 rows) and checks them against `data/dedupe_eval/corpus_manifest.json`.

The table was collected once, on 2026-08-05. It cannot be rebuilt from `pdx.pages`, because the duplicates it holds were later deleted. The maintainer keeps a copy on the backup drive, in `pdx-backups-2026-12-30/tables/dedupe_eval_documents.sql.zst`. If the table is lost, load that copy. The file drops and recreates the table:

```bash
zstd -dc dedupe_eval_documents.sql.zst | mariadb pdx
```

## Migrations

The ETL writes to the main MariaDB dataset. Schema changes are SQL files in `sql/migrations/`, named `YYYYMMDD_<what>.sql` and written with `IF NOT EXISTS` so a second run does no harm. The maintainer applies them by hand. Assets check their tables with `assert_tables_exist` (`src/etl/utils/schema_guards.py`). New code follows that pattern: put a new table, column or index in a migration, not in asset code.

`.gitignore` ignores `*.sql`, except in `sql/migrations/`, where a new file is tracked by default. It also ignores three old local drafts by name. Do not run those: one deletes the current tax clause taxonomy, and two create an old shape of `transaction_charts`.

## Data shape rules

- `sections.section_standard_id` holds a JSON list of ids, not one id. To filter for one id, join `latest_sections_search_standard_ids` or test for a member of the list. `section_standard_id_gold_label` and `gold_label_model` are retired and always NULL.
- In Python, parse these values with `parse_section_standard_ids` in `src/etl/domain/g_sections.py`. Do not write a new parser.

## Changing data by hand

Never make a backup table in the database. (The one exception is `legacy_taxonomy_bak_20261226_*`, which `taxonomy publish` made for the switch of 2026-12-26.) The old values go to one of two places:

- **A fix of single rows:** write the fixes to a JSON Lines file and run `etl.tools.row_fixes`. It changes the rows and writes each old and new value to `agent_review_log` in one transaction. `undo --name NAME` puts the run back, once. Columns that a trigger sets, such as `updated_date`, are not logged. It refuses an industry code that is not in the public catalog. Both commands are dry runs without `--apply`. The module docstring gives the file format and the limits.
- **A rewrite of a large part of a table:** first dump the rows to a file outside the database and outside every worktree. Put the date and the reason in the file name, and write down the day it can be deleted, at the latest after the next monthly push is verified. `mariadb-dump` rounds `FLOAT` columns to about six digits.

No code may read a backup or a dump as data. When a later step needs to know who wrote a value, store that with the value, as citations store `model`.

## Scratch and one-off work

Keep local one-off scripts, notebooks and data out of `src/etl/`. Put them in `etl/scratch/`. Git ignores everything there except its README, which gives the folder layout and how to run a script. The older ignored folders `etl/tmp/`, `etl/src/etl/tmp/` and `etl/backfills/` still exist. Never commit a file from these folders.

A one-off tool that stays useful goes to `src/etl/utils/` with a test.

## Environment variables

See `etl/.env.example` and the root `ENVIRONMENT.md` ("ETL"). Real ETL runs need `MARIADB_*`, `TYPESAFE_API_KEY` and `SEC_CONTACT_EMAIL` (the contact email that the SEC requires in the User-Agent of every EDGAR request). The paid keys `OPENAI_API_KEY` and `VOYAGE_API_KEY` are used only when billed providers are turned on (see "Billed providers" in `etl/ARCHITECTURE.md`); they are off by default.

## Maintainer-only work

- Running Dagster jobs or assets against real data. Several assets call paid APIs (see `etl/ARCHITECTURE.md`).
- Bulk backfills and repair flows.
- The local Dagster UI: `cd etl && .venv/bin/dg dev`.

## Taxonomy

The taxonomy is the provision taxonomy in `etl/taxonomy/` (release `2026.2`). `src/etl/domain/taxonomy_pack.py` loads and validates the packs. Claude agents label sections with it, `python -m etl.agent taxonomy load` stores the labels in `section_taxonomy_labels`, and `taxonomy publish` fills the tables that the site reads (see `etl/ARCHITECTURE.md`, "Taxonomy labels"). `etl/taxonomy/README.md` describes the packs.

The legacy taxonomy, two older trees, left the served tables on 2026-12-26. Its ids are in `etl/taxonomy/legacy/`, and its last labels are in the local `legacy_taxonomy_bak_20261226_*` tables. The served tables kept their names:

| Pack | Where the site reads it |
|---|---|
| `ma` (15 / 54 / 282 nodes) | `taxonomy_l1`, `taxonomy_l2`, `taxonomy_l3`; ids in `sections.section_standard_id` and the two `latest_sections_search*` tables |
| `tax` (10 / 48 / 102 nodes) | `tax_clause_taxonomy_l1`, `tax_clause_taxonomy_l2`, `tax_clause_taxonomy_l3`; clauses in `clauses`, ids in `tax_clause_assignments` |

## Related docs

- `etl/ARCHITECTURE.md`
- `etl/AGENT_RUNBOOK.md`: how an agent runs a full ingest with the agent commands
- root [README.md](../README.md) and [ENVIRONMENT.md](../ENVIRONMENT.md)
- [backend/README.md](../backend/README.md)
