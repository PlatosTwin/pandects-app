# ETL

## Purpose

`etl/` holds the Dagster pipelines that ingest M&A agreements from SEC EDGAR and turn them into the Pandects dataset: page classification, tagging, XML, sections, taxonomy, transaction metadata, embeddings and the reader index. `etl/ARCHITECTURE.md` describes the stages and the layers.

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
| `src/etl/models/` | Model code: NER tagger, page classifier, exhibit classifier, taxonomy models |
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

## Migrations

The ETL writes to the main MariaDB dataset. Schema changes are SQL files in `sql/migrations/`, named `YYYYMMDD_<what>.sql` and written with `IF NOT EXISTS` so a second run does no harm. The maintainer applies them by hand. Assets check their tables with `assert_tables_exist` (`src/etl/utils/schema_guards.py`). New code follows that pattern: put a new table, column or index in a migration, not in asset code.

`.gitignore` ignores `*.sql`, except in `sql/migrations/`, where a new file is tracked by default. It also ignores three old local drafts by name. Do not run those: one deletes the current tax clause taxonomy, and two create an old shape of `transaction_charts`.

## Data shape rules

- `sections.section_standard_id` and `sections.section_standard_id_gold_label` often hold a JSON list of ids, not one id. A filter for one id must match both shapes: a plain value, and a member of the JSON list. `COALESCE(section_standard_id_gold_label, section_standard_id) = :id` alone is not enough.
- In Python, parse these values with `parse_section_standard_ids` in `src/etl/domain/g_sections.py`. Do not write a new parser.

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

Three taxonomy trees exist. Each has its own source and its own readers.

| Tree | Where it lives | Code that reads it |
|---|---|---|
| Section tree (`section_v1`, 12 / 61 / 99 nodes) | DB tables `taxonomy_l1`, `taxonomy_l2`, `taxonomy_l3` | `defs/h_taxonomy_asset.py` labels sections with it, through an LLM (`taxonomy_mode: llm`, the default) or the classifier in `src/etl/models/taxonomy/ml/` (`taxonomy_mode: ml`). The backend serves it to the site and the API. |
| Tax clause tree (`tax_v1`, 9 / 45 / 96 nodes) | DB tables `tax_clause_taxonomy_l1`, `tax_clause_taxonomy_l2`, `tax_clause_taxonomy_l3` | `defs/k_tax_module_asset.py` and the backend. |
| Provision taxonomy packs (release `2026.1`) | YAML in `etl/taxonomy/` | `src/etl/domain/taxonomy_pack.py` (loader and validator), its tests, and the scripts in `design/full-taxonomy/`. No Dagster asset reads the packs. |

`src/etl/models/taxonomy/README.md` describes the classifier and how to train it. `etl/taxonomy/README.md` describes the packs.

## Related docs

- `etl/ARCHITECTURE.md`
- `etl/AGENT_RUNBOOK.md`: how an agent runs a full ingest with the agent commands
- root [README.md](../README.md) and [ENVIRONMENT.md](../ENVIRONMENT.md)
- [backend/README.md](../backend/README.md)
