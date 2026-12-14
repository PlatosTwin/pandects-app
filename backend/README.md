# Backend

## Purpose

`backend/` contains the Flask API, auth/session logic, MCP routes, OpenAPI generation, and the backend-side schemas and services used by Pandects.

## What outside contributors can do here

- run backend unit tests in public-safe mode
- work on route contracts, schemas, auth flows that use the local sqlite auth DB, and documentation
- improve error handling, tests, and internal refactors that do not require the live main MariaDB schema

## Required tools

- Python 3.11
- a local virtualenv at `backend/venv`

## Local setup

```bash
python3 -m venv backend/venv
backend/venv/bin/python -m pip install -r backend/requirements-dev.txt
cp backend/.env.example backend/.env
```

`requirements.txt` lists the packages of the production image, and `requirements-dev.txt` adds development tools. Both are edited by hand; never write a `pip freeze` into them. To change a pin, edit the line in the right file, run `backend/venv/bin/python -m pip install -r backend/requirements-dev.txt`, then run the tests.

## Public-safe local commands

Run tests:

```bash
caffeinate -i env SKIP_MAIN_DB_REFLECTION=1 backend/venv/bin/python -m unittest discover -s backend/tests -t . -v
```

The tests never read `backend/.env` and never connect to a database other than SQLite. `backend/tests/support/env.py` sets this up when the `backend.tests` package is imported, so always run the tests as that package (`-s backend/tests -t .`, or `python -m unittest backend.tests.test_x`).

Run the backend without touching the main MariaDB reflection path:

```bash
caffeinate -i env SKIP_MAIN_DB_REFLECTION=1 FLASK_APP=backend.app backend/venv/bin/flask run --port 5113
```

Regenerate the OpenAPI specs after changing a route or response schema (no database needed; CI fails when they are stale):

```bash
backend/venv/bin/python -m backend.scripts.export_openapi          # writes frontend/public/openapi.yaml + backend/openapi/ui-openapi.json
backend/venv/bin/python -m backend.scripts.export_openapi --check  # what CI runs
```

Then run `npm run gen:api` in `frontend/` to refresh `frontend/shared/api.gen.ts`. See `ARCHITECTURE.md` ("API Contract").

## Environment variables

See:

- `backend/.env.example`
- root `ENVIRONMENT.md`

Most outside contributors only need:

- `PUBLIC_API_BASE_URL`
- `PUBLIC_FRONTEND_BASE_URL`
- `SKIP_MAIN_DB_REFLECTION=1`
- optionally `AUTH_SESSION_TRANSPORT=bearer`

The auth DB defaults to local sqlite when `AUTH_DATABASE_URI` is not set.

## Auth DB schema migrations (Alembic)

The auth database schema is managed by Alembic (`backend/alembic.ini`,
`backend/migrations/`). The main MariaDB database is reflected, never
migrated from here.

- Apply migrations (also bootstraps a brand-new database):

  ```bash
  caffeinate -i backend/venv/bin/python -m backend.init_auth_db
  ```

  In production this runs automatically as the Fly release command.

- Create a new migration after changing auth models:

  ```bash
  caffeinate -i backend/venv/bin/python -m alembic -c backend/alembic.ini revision --autogenerate -m "describe the change"
  ```

- App startup only runs `create_all` for the implicit local dev/test sqlite
  (no `AUTH_DATABASE_URI`). Configured databases are never altered at
  startup — schema changes go through migrations. If your local sqlite
  predates a migration, either delete it or run `backend.init_auth_db`.

## Maintainer-only dependencies and quirks

- The main application data lives in a MariaDB database that outside contributors will not have.
- Real OAuth, Resend, Turnstile, MCP identity, and Zitadel integration require private credentials.
- Live main DB inspection is maintainer-only and intentionally not part of the public contributor workflow.

## Related docs

- root [README.md](../README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
- [pg/README.md](../pg/README.md) for auth Postgres maintainer notes
