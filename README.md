# Pandects

[Pandects](https://pandects.org) is an open dataset of M&A agreements from SEC filings. It includes the full text, deal terms, counsel and section labels.

- [Connect via MCP](https://docs.pandects.org/docs/mcp/setup) to use Pandects in Claude, ChatGPT or Codex.
- [Use the REST API](https://docs.pandects.org/docs/guides/getting-started) to query deals and sections as JSON. See the [example notebooks](examples/README.md).
- [Download the database](https://pandects.org/bulk-data) to work with a MariaDB snapshot. See the [table and column reference](https://docs.pandects.org/docs/guides/bulk-data-schema).

To contribute, start with the [local setup](#public-safe-local-mode-quickstart). You can run the tests, web app and docs without a MariaDB snapshot or production credentials.

## Repo layout

[ARCHITECTURE.md](ARCHITECTURE.md) maps the areas, the data flow, where new files go, the generated files, the checks, and what each merge deploys.

- `frontend/`: Vite + React client, build-time prerender code, shared frontend types
- `backend/`: Flask API, auth/session logic, MCP routes, OpenAPI source
- `docs/`: Docusaurus guides and API reference site
- `etl/`: Dagster pipelines and ML/data processing code
- `emails/`: existing React Email templates plus maintainer-only delivery tooling
- `bulk/`: maintainer-only bulk export and R2 sync scripts
- `db/`: maintainer-only Fly deployment config for the main MariaDB instance
- `branding/`: shared links, docs colors and master logos
- `examples/`: public notebooks and API usage examples
- `pg/`: maintainer notes for Fly Postgres auth DB access
- `marketplace/`: listing material for MCP server directories
- `paper/`: the Pandects paper (LaTeX) and its plots
- `scripts/`: repo-wide checks such as `check_env_docs.py`
- `graphify-out/`: generated code graph of the repo, rebuilt by CI on `main`; never edit or commit it from a branch

## Supported contribution paths

### Fully contributor-friendly

- `frontend/`
- `docs/`
- most documentation changes at the repo root

### Contributor-friendly in public-safe local mode

- `backend/` with the local settings below
- auth-related backend work that can use SQLite
- tests, type checks, docs, and UI work that do not need live private integrations

### Partially public, operationally maintainer-gated

- `etl/`
- `bulk/`
- `db/`
- credential-backed integrations such as Resend, Cloudflare R2, Zitadel, Fly, and private MariaDB access

These areas are still open-source code, but many workflows assume private infrastructure that outside contributors will not have.

For `etl/`, `bulk/`, `db/`, `pg/`, and credential-backed parts of `emails/`, contributors should treat the code as readable and patchable, but not assume the operational commands are runnable without maintainer coordination.

## Prerequisites

- Python 3.11
- Node.js 24.x
- npm 10+ (for `frontend/` and `emails/`)
- Yarn 1.22 for `docs/` (`corepack enable` provides it)
- Make for the repository shortcuts
- `caffeinate` if you want to use the repo's preferred long-running command style on macOS

Optional maintainer tooling:

- Fly CLI
- WireGuard
- MariaDB client tools
- `mydumper` / `myloader`

## Public-safe local mode quickstart

This is the default onboarding path for outside contributors.

### 1. Clone and inspect environment examples

```bash
git clone https://github.com/PlatosTwin/pandects-app.git
cd pandects-app
```

Copy only the env files you actually need:

```bash
cp -n backend/.env.example backend/.env
cp -n frontend/.env.example frontend/.env.local
```

You do not need real secrets for routine frontend, docs, or most backend test work.

### 2. Backend safe mode

```bash
python3.11 -m venv backend/venv
backend/venv/bin/python -m pip install -r backend/requirements-dev.txt
SKIP_MAIN_DB_REFLECTION=1 backend/venv/bin/python -m unittest discover -s backend/tests -t . -v
```

To run Flask from the repository root, use a local SQLite file for accounts and an empty in-memory database for the main connection. Initialize the account tables before starting Flask.

```bash
export AUTH_DATABASE_URI="sqlite:///$PWD/backend/auth_dev.sqlite"
export MAIN_DATABASE_URI=sqlite://
export SKIP_MAIN_DB_REFLECTION=1
backend/venv/bin/python -m backend.init_auth_db
make dev-backend-safe
```

Check [the local health endpoint](http://localhost:5113/healthz). The backend loads `backend/.env` automatically. The exports above override its database settings in this shell. `SKIP_MAIN_DB_REFLECTION` skips loading the main table definitions. Endpoints that query agreements still need the dataset.

### 3. Frontend

Start a new shell at the repository root.

```bash
cd frontend
npm ci
npm run dev
```

Default local frontend URL: `http://localhost:8080`

You can point the frontend at:

- a local backend via `VITE_API_BASE_URL=http://localhost:5113`
- the public API if you are doing purely UI work that does not need unsafe mutations or private auth flows

### 4. Docs

```bash
cd docs
corepack enable
yarn install --frozen-lockfile
yarn build
```

For local docs development:

```bash
cd docs
yarn dev:clean
```

Default local docs URL: `http://localhost:3001`

## Root helper commands

A small contributor-focused `Makefile` is provided:

- `make help`
- `make backend-test`
- `make dev-backend-safe`
- `make frontend-test`
- `make frontend-typecheck`
- `make dev-frontend`
- `make docs-build`
- `make etl-typecheck`
- `make backend-typecheck`
- `make backend-lint`
- `make api-check`
- `make regen-api`
- `make frontend-lint`
- `make etl-test`
- `make etl-lint`
- `make env-docs-check`
- `make changelog-render`
- `make ci-local`


## Environment files

Each subsystem that reads env vars now has a colocated example file where that makes sense:

- `backend/.env.example`
- `frontend/.env.example`
- `etl/.env.example`
- `bulk/.env.example`
- `emails/.env.example`
- `db/.env.example`

[ENVIRONMENT.md](ENVIRONMENT.md) lists every variable the code reads. `python3 scripts/check_env_docs.py` checks that it stays complete.

## Maintainer-only infrastructure

These systems are part of the production or private-maintainer setup and are not required for normal public contributions:

- main MariaDB data on the maintainer machine
- Resend template syncing and live email delivery
- Cloudflare R2 bulk dump publishing
- Zitadel-backed auth and MCP identity configuration
- Fly deployment and Fly-internal networking
- Fly Postgres / WireGuard access described in `pg/README.md`

The documentation should label these clearly instead of treating them as default onboarding steps.

## Changelog

Changes to the public dataset, API, and MCP surface are recorded per bulk release:

- published: the [Changelog](https://docs.pandects.org/docs/guides/changelog) on the docs site, and [`dumps/changelog.json`](https://bulk.pandects.org/dumps/changelog.json) next to the dumps
- source of truth: `bulk/changelog/changelog.yml`

If a change alters the public dataset or its meaning, it needs an entry in the same commit. See [CONTRIBUTING.md](CONTRIBUTING.md#dataset-changelog) for the rule, the entry template, and the regeneration step.

## Contributing

Start with:

- [CONTRIBUTING.md](CONTRIBUTING.md)
- [SECURITY.md](SECURITY.md)
- [SUPPORT.md](SUPPORT.md)

When in doubt, prefer work that is fully reproducible in public-safe local mode and call out any maintainer-only assumptions in your PR.

## License

The [GPLv3](LICENSE.md) covers the software. See the [license overview](https://pandects.org/license) for the database license and the terms for third-party source materials.
