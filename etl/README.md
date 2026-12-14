# ETL

## Purpose

`etl/` contains the Dagster jobs, assets, ML code, and data processing utilities used to ingest and enrich M&A agreements.

## What outside contributors can do here

- review and improve the code
- add tests and type-checking coverage
- improve docs and developer ergonomics
- make carefully scoped reviewed changes that do not require the maintainer's private data environment

This directory is partially public but operationally maintainer-gated.

## Required tools

- Python 3.11
- ETL virtualenv at `etl/.venv`
- Dagster tooling for local pipeline work

## Public-safe checks

Type check the ETL source and tests (the settings are in `[tool.basedpyright]` in `etl/pyproject.toml`):

```bash
cd etl && .venv/bin/basedpyright -p .
```

Run the ETL unit tests from `etl/` (some tests read files by relative path):

```bash
cd etl && .venv/bin/python -m unittest discover -s tests
```

The `ETL Quality` GitHub Actions workflow runs both checks on every pull request that touches `etl/`.

## Environment variables

See:

- `etl/.env.example`
- root `ENVIRONMENT.md`

Real ETL execution generally requires private MariaDB access and provider credentials such as `OPENAI_API_KEY` and `VOYAGE_API_KEY`.

## Maintainer-only dependencies and quirks

- many ETL assets assume the real main MariaDB dataset
- some utilities read local env files directly for operational workflows
- bulk backfills and repair flows are not part of normal outside-contributor onboarding
- running Dagster jobs against real data is maintainer-only

## Architecture notes

- canonical Dagster definitions live in `etl/src/etl/defs/jobs.py`
- `etl/src/etl/definitions.py` re-exports the canonical `defs`
- default run config lives in `etl/configs/pipeline_config.yaml`

## Taxonomy

Three taxonomy trees exist. Each has its own source and its own readers.

| Tree | Where it lives | Code that reads it |
|---|---|---|
| Section tree (`section_v1`, 12 / 61 / 99 nodes) | DB tables `taxonomy_l1`, `taxonomy_l2`, `taxonomy_l3` | `defs/h_taxonomy_asset.py` labels sections with it, through an LLM (`taxonomy_mode: llm`, the default) or the classifier in `src/etl/models/taxonomy/ml/` (`taxonomy_mode: ml`). The backend serves it to the site and the API. |
| Tax clause tree (`tax_v1`, 9 / 45 / 96 nodes) | DB tables `tax_clause_taxonomy_l1`, `tax_clause_taxonomy_l2`, `tax_clause_taxonomy_l3` | `defs/k_tax_module_asset.py` and the backend. |
| Provision taxonomy packs (release `2026.1`) | YAML in `etl/taxonomy/` | `src/etl/domain/taxonomy_pack.py` (loader and validator), its tests, and the scripts in `docs/plans/full-taxonomy/`. No Dagster asset reads the packs. |

`src/etl/models/taxonomy/README.md` describes the classifier and how to train it. `etl/taxonomy/README.md` describes the packs.

## Related docs

- root [README.md](../README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
- [backend/README.md](../backend/README.md)
