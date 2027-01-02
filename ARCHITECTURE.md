# Architecture

Pandects is a research platform for M&A agreements. This file maps the repository for people and AI agents: what each area does, how data moves between them, where new files go, what is generated, which checks to run, and which commands need the maintainer.

Each area has its own guide: `backend/ARCHITECTURE.md`, `frontend/ARCHITECTURE.md`, `etl/ARCHITECTURE.md`, and the `README.md` in each folder. `ENVIRONMENT.md` lists every environment variable.

## Areas

| Folder | What it is | Runs where |
|---|---|---|
| `etl/` | Dagster pipelines: ingest filings from SEC EDGAR, classify pages, tag, build XML, split sections, enrich | The maintainer's machine |
| `bulk/` | Dump the dataset, publish dumps to Cloudflare R2, restore production; dataset changelog and schema docs | The maintainer's machine and a Fly machine |
| `db/` | Fly config of the production MariaDB | Fly |
| `pg/` | Notes on the production auth Postgres | Fly |
| `backend/` | Flask API (`/v1`), auth, MCP server, OpenAPI source | Fly |
| `frontend/` | Vite + React web app, served by nginx | Fly |
| `docs/` | Docusaurus guides and API reference | Fly |
| `emails/` | React Email templates and Resend sync | Inside the backend image, which renders the templates at runtime; the Resend sync runs on the maintainer's machine |
| `branding/` | Shared links, docs colors and master logos | Both builds read `links.json`. Only the docs import `tokens.css`. See [branding/README.md](branding/README.md). |
| `examples/` | Public notebooks that call the API | Anywhere |
| `marketplace/` | Listing material for MCP directories | Not deployed |
| `paper/` | The Pandects paper (LaTeX) and its plots | Not deployed |
| `graphify-out/` | Generated code graph of the repo | Not deployed |
| `scripts/` | Repo-wide checks (`check_env_docs.py`) | Anywhere |

## Data flow

```
SEC EDGAR
   |  etl/ (Dagster)
   v
local MariaDB (schema pdx)
   |  bulk/push_to_r2.sh
   v
Cloudflare R2: public dumps + private backup
   |  bulk/restore_prod.sh
   v
production MariaDB (db/)
   |  read by
   v
backend/ (Flask on Fly) <--> auth DB (Postgres; pg/)
   |  /v1 REST, /mcp
   +--> frontend/ (web app)
   +--> API users and MCP clients
docs/ renders frontend/public/openapi.yaml
```

- The ETL writes only to the local database. Production gets new data only through a dump and a restore.
- The backend reads the main dataset and never writes to it. It writes users, sessions, API keys, favorites, usage, legal acceptances, MCP feedback and OAuth state to the auth database (SQLite in local work).
- The backend's OpenAPI specs feed the frontend's generated API types and the docs site's API reference.

## Where things go

| What | Where |
|---|---|
| Backend product code | `backend/routes/`, `backend/services/`, `backend/schemas/`, `backend/models/`, `backend/core/`, `backend/auth/`, `backend/mcp/` (see `backend/ARCHITECTURE.md`) |
| Backend tests | `backend/tests/` (`unittest`) |
| Backend developer and CI scripts | `backend/scripts/`, run as `python -m backend.scripts.<name>` |
| Auth DB schema changes | Alembic migrations in `backend/migrations/` |
| Frontend product code | `frontend/client/`, `frontend/shared/` (see `frontend/ARCHITECTURE.md`) |
| Frontend tests | `*.spec.ts` / `*.spec.tsx` next to the code (Vitest) |
| Frontend build and check scripts | `frontend/scripts/` |
| ETL product code | `etl/src/etl/defs/` (assets), `etl/src/etl/domain/` (logic), `etl/src/etl/models/`, `etl/src/etl/utils/` |
| ETL tests and fixtures | `etl/tests/`, `etl/tests/fixtures/` |
| Main DB schema changes | `etl/sql/migrations/` (applied by hand) |
| Public dataset changes | `bulk/public_tables.txt`, `bulk/schema_docs/table_docs.yml`, and an entry in `bulk/changelog/changelog.yml` |
| Public guides | `docs/docs/` |
| Repo-wide checks | `scripts/` |
| Local one-off scripts and scratch data | Git-ignored folders only. For ETL work use `etl/scratch/` (see its README). Never commit them. |
| Design notes and plans (not published) | `design/` (see its README) |

`CLAUDE.md` and `AGENTS.md` files are git-ignored. They hold local instructions and are never committed.

## Generated files

Never edit these by hand. Change the source and run the command.

| File | Command | Source |
|---|---|---|
| `frontend/public/openapi.yaml`, `backend/openapi/ui-openapi.json` | `python -m backend.scripts.export_openapi` (from the repo root, backend venv) | `backend/schemas/`, the Flask routes |
| `frontend/shared/api.gen.ts` | `npm run gen:api` in `frontend/` | `backend/openapi/ui-openapi.json` |
| `frontend/shared/csp-script-hashes.generated.json` | `npm run compute:csp` in `frontend/` (`npm run build` fails when it is out of date) | Inline scripts in the built HTML |
| `docs/docs/pandects/*` (API reference pages) | `yarn gen-api` in `docs/` (part of the docs build) | `frontend/public/openapi.yaml` |
| `docs/static/llms*` (git-ignored) | `yarn gen-llms` in `docs/` (part of the docs build) | Docs pages and the API spec |
| `bulk/changelog/CHANGELOG.md`, `docs/docs/guides/changelog.md` | `python3 bulk/changelog/render_changelog.py render` (needs PyYAML) | `bulk/changelog/changelog.yml` |
| `bulk/schema_docs/pandects.dbml`, `docs/docs/guides/bulk-data-schema.md` | `bulk/schema_docs/generate_schema_docs.py` (needs the live database; maintainer only) | `bulk/schema_docs/table_docs.yml` and the database schema |
| `etl/tests/fixtures/reader_offset_contract/expected.json` | `REGEN_READER_CONTRACT=1` with `tests.test_reader_offset_contract`, from `etl/` | `etl/src/etl/domain/reader_index/` |
| `graphify-out/**` | The `Graphify Graph` workflow, on each push to `main` | The whole repo |

CI fails on a stale spec (`export_openapi --check`, `npm run check:api`). `backend/tests/test_changelog.py` checks the changelog renders. Never commit `graphify-out/` from a branch.

## Checks

Run the checks for each area you change. Each command runs from the repo root unless it says `cd`.

| Area | Command |
|---|---|
| Backend tests | `SKIP_MAIN_DB_REFLECTION=1 backend/venv/bin/python -m unittest discover -s backend/tests -t . -v` |
| Backend types | `backend/venv/bin/python -m basedpyright -p backend/pyrightconfig.json` |
| Backend and bulk lint | `make backend-lint` |
| OpenAPI specs | `backend/venv/bin/python -m backend.scripts.export_openapi --check` |
| Frontend | `cd frontend && npm ci && npm run check:api && npm test && npm run typecheck && npm run lint && npm run check:unused && npm run build` |
| ETL tests | `cd etl && .venv/bin/python -m unittest discover -s tests` |
| ETL types | `cd etl && .venv/bin/basedpyright -p .` (settings in `[tool.basedpyright]` in `etl/pyproject.toml`) |
| ETL lint | `uv tool run ruff@0.17.7 check etl` (settings in the root `ruff.toml`) |
| Docs | `cd docs && yarn install --frozen-lockfile && yarn build` |
| Email templates | `cd emails && npm ci && npm run check` |
| Env docs | `python3 scripts/check_env_docs.py` |

The backend venv uses Python 3.11. `backend/requirements.txt` holds the runtime packages only. Install `backend/requirements-dev.txt` (runtime plus test and type-check tools) to run the backend checks. The ETL venv is built from `etl/uv.lock`. `make help` lists short forms of these, and `make ci-local` runs the main ones in CI order.

CI: `Backend Quality` runs on pull requests that touch `backend/`, `emails/`, `bulk/` or a few other files its tests read (the workflow lists them), and before each backend deploy. `Frontend Quality` runs before each frontend deploy, and on pull requests and other pushes that touch `frontend/`, `branding/` or a few other files the frontend reads (the workflow lists them). It builds the client with the `[build.args]` from `frontend/fly.toml`. `Docs Quality` builds the docs site, and `Emails Quality` type-checks and renders the email templates. `OSS Quality` checks that the contributor docs exist and runs `scripts/check_env_docs.py`. `ETL Quality` runs on pull requests and pushes that touch `etl/` or `ruff.toml`. It runs the same `check_env_docs.py` step, ruff, basedpyright and the ETL unit tests. `Changelog Guard` fails a change to the public dataset files, `backend/schemas/public_api.py`, `backend/mcp/` or `frontend/public/openapi.yaml` that has no changelog entry. `All Checks` runs on every pull request, waits for the other workflows that started, and fails if one of them failed. Its check `all-checks` is the one to require on `main`, because the others do not run on every pull request. No CI check runs the code in `db/`.

## Commands

Safe to run at any time:

- every command in "Checks";
- `python -m backend.scripts.export_openapi`, `npm run gen:api`, `npm run compute:csp`, `python3 bulk/changelog/render_changelog.py render`;
- `npm run dev` in `frontend/` and `yarn start` in `docs/`.

Before starting Flask, follow [Run the local API](backend/README.md#run-the-local-api) to set the main and auth connections to SQLite. `make dev-backend-safe` skips main database reflection and still reads the configured database URIs.

Never run without the maintainer:

- `bulk/push_to_r2.sh`: dumps the database and publishes to R2;
- `bulk/restore_prod.sh`: restores the production database;
- `flyctl` or `fly` commands, and manual runs (`workflow_dispatch`) of deploy workflows;
- `pg/nuke_auth_postgres.py` clears auth Postgres tables when confirmed. It keeps `alembic_version` by default.
- `bulk/schema_docs/generate_schema_docs.py` and any command that writes to a database;
- materializing an ETL asset or job that calls a paid API: pre-processing (TypeSafe), AI repair, XML verify and the repair cycle, transaction metadata, embeddings (see `etl/ARCHITECTURE.md`);
- any script that calls OpenAI, Voyage, TypeSafe or DeepSeek.

## What a merge to `main` deploys

| Paths changed | Workflow | Result |
|---|---|---|
| `backend/**`, `emails/**` (except `.md` files under `emails/`) | `deploy-backend.yml` | Backend Quality, then a Fly deploy of the API. The release command runs the Alembic migrations on the production auth database. |
| `frontend/**`, `branding/**`, `LICENSE.md` | `deploy-frontend.yml` | Frontend Quality, then a Fly deploy of the web app |
| `docs/**`, `branding/**`, `frontend/public/openapi.yaml` | `deploy-docs.yml` | Fly deploy of the docs site |
| `db/**` (not `.md` or `.sql` files) | `deploy-db.yml` | Fly deploy of the production MariaDB |
| `bulk/schema_docs/pandects.dbml` | `publish-dbdocs.yml` | Publishes the schema to dbdocs.io |
| most code folders | `graphify-graph.yml` | Rebuilds `graphify-out/` and pushes it to `main` |

A doc-only change inside `backend/` or `frontend/` still deploys that service. Nothing deploys `etl/`, `bulk/` scripts or `pg/`.

The four Fly deploys run in the GitHub environment `production`. A secret kept there, with the environment limited to `main`, is out of reach of workflows on other branches.
