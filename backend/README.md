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

`backend/tests/support/env.py` keeps the tests away from `backend/.env` and from every database except SQLite. It loads when Python imports the `backend.tests` package. These commands, run from the repository root, always load it:

- `make backend-test` and the full-suite command above.
- `make backend-test-one T=...`, and any `python -m unittest backend.tests.<module>[.<Class>.<test>]`.
- Any `discover` with `-s backend/tests -t .`, including one with `-p test_x.py`.

Without `-t .`, or from inside `backend/tests` (for example `discover -s backend/tests -p test_x.py` or `cd backend/tests && python -m unittest test_x`), Python imports the test file as a top-level module and `backend.tests` is not imported. No test file imports a module that reads `backend/.env` before it imports `backend.tests.support`, which loads the guard, so these forms are safe too. `test_support_imports.py` checks this for every test file.

Run one file, or one test:

```bash
make backend-test-one T=backend.tests.test_favorites
make backend-test-one T=backend.tests.test_favorites.FavoritesRoutesTests.test_patch_note_and_delete
```

The MCP contract tests compare `tools/list` and `get_server_capabilities` with `backend/tests/fixtures/mcp_tools_list_snapshot.json` and `mcp_server_capabilities_snapshot.json`. After an intended change to a tool or to the capabilities payload, rewrite both fixtures, review their diff, and run the tests again without the variable:

```bash
UPDATE_MCP_SNAPSHOTS=1 make backend-test-one T=backend.tests.test_mcp
```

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
