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
- Make for the repository shortcuts

## Local setup

```bash
python3.11 -m venv backend/venv
backend/venv/bin/python -m pip install -r backend/requirements-dev.txt
cp -n backend/.env.example backend/.env
```

`requirements.txt` lists the packages of the production image, and `requirements-dev.txt` adds development tools. Both are edited by hand; never write a `pip freeze` into them. To change a pin, edit the line in the right file, run `backend/venv/bin/python -m pip install -r backend/requirements-dev.txt`, then run the tests.

## Public-safe local commands

Run tests:

```bash
make backend-test
```

`backend/tests/support/env.py` keeps the tests away from `backend/.env` and from every database except SQLite. It loads when Python imports the `backend.tests` package. These commands, run from the repository root, always load it:

- `make backend-test`.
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

SQLite cannot run the MariaDB full-text queries. After a release, run this optional check from the repository root. It sends the MCP text examples to the public REST section index, reports elapsed time and fails on an empty example or missing exact totals in the counting example. It makes only anonymous GET requests.

```bash
AUTH_DATABASE_URI=sqlite:// MAIN_DATABASE_URI=sqlite:// SKIP_MAIN_DB_REFLECTION=1 backend/venv/bin/python -m backend.scripts.check_search_examples
```

### Run the local API

From the repository root, set both connections in the shell that will run Flask. The app still requires a main database URI when it skips reflection. The in-memory SQLite connection below has no agreement data.

```bash
export AUTH_DATABASE_URI="sqlite:///$PWD/backend/auth_dev.sqlite"
export MAIN_DATABASE_URI=sqlite://
export SKIP_MAIN_DB_REFLECTION=1
backend/venv/bin/python -m backend.init_auth_db
make dev-backend-safe
```

Check `http://localhost:5113/healthz`. The Flask app and Alembic load `backend/.env`. Set these variables again when you start a new shell.

### OpenAPI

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

For local development, use the settings in [Run the local API](#run-the-local-api) and these values from `.env.example`.

- `PUBLIC_API_BASE_URL=http://localhost:5113`
- `PUBLIC_FRONTEND_BASE_URL=http://localhost:8080`
- `AUTH_SESSION_TRANSPORT=bearer`

The app uses the first nonempty value of `AUTH_DATABASE_URI` and `DATABASE_URL`. If both are empty, it uses `backend/auth_dev.sqlite`.

## Auth DB schema migrations (Alembic)

The auth database schema is managed by Alembic (`backend/alembic.ini`,
`backend/migrations/`). The main MariaDB database is reflected, never
migrated from here.

- Apply migrations to the local SQLite database, including a new database, from the repository root.

  ```bash
  AUTH_DATABASE_URI="sqlite:///$PWD/backend/auth_dev.sqlite" \
    backend/venv/bin/python -m backend.init_auth_db
  ```

  In production this runs automatically as the Fly release command.

- Create a new migration after changing auth models. Start with a local database at the current Alembic revision.

  ```bash
  AUTH_DATABASE_URI="sqlite:///$PWD/backend/auth_dev.sqlite" \
    backend/venv/bin/python -m alembic -c backend/alembic.ini \
    revision --autogenerate -m "describe the change"
  ```

- Startup runs `create_all` only for the implicit SQLite database, when both URI variables are empty. Use `backend.init_auth_db` to apply migrations, including when you set the SQLite URI explicitly.

## Maintainer-only dependencies and quirks

- The main application data lives in a MariaDB database that outside contributors will not have.
- Real OAuth, Resend, Turnstile, MCP identity, and Zitadel integration require private credentials.
- Live main DB inspection is maintainer-only and intentionally not part of the public contributor workflow.

## Related docs

- root [README.md](../README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
- [pg/README.md](../pg/README.md) for auth Postgres maintainer notes
