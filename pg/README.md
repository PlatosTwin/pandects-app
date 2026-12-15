# Auth database (Fly Postgres)

This folder is for maintainers. Outside contributors do not need it: without `AUTH_DATABASE_URI`, the backend uses a local SQLite file (see [ENVIRONMENT.md](../ENVIRONMENT.md)).

## What runs in production

- The production auth database (users, sessions, API keys, legal acceptances) is a Fly Postgres app. It is separate from the main MariaDB database that holds the agreements.
- The backend reaches it over the Fly private network. `fly.toml` here records the app's machine size, volume, services and health checks.
- Nothing in this repository deploys this app. No workflow reads `pg/`, and `fly.toml` here changes nothing until a maintainer runs `fly deploy` by hand.
- Only Alembic changes the schema. The backend's Fly release command (`python3 -m backend.init_auth_db`, see `backend/fly.toml`) runs the migrations in `backend/migrations/` before each backend deploy. See "Auth DB schema migrations" in [backend/README.md](../backend/README.md).

## Wiping the auth tables

`nuke_auth_postgres.py` truncates every table in an auth Postgres database (except `alembic_version`).

- It reads no `.env` file. Pass the target with `--uri`. Before it connects, it removes the libpq variables that can change the target (`PGHOST`, `PGHOSTADDR`, `PGSERVICE`, `PGSERVICEFILE`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGOPTIONS`).
- The URI may carry only the query parameters `sslmode`, `connect_timeout` and `application_name`. A URI without a host needs `--unix-socket`. A host other than `localhost`, `127.0.0.1` or `::1` needs `--confirm-host <host>`.
- Without `--yes` it connects, shows the server address, port, database name, server version and the number of rows in `auth_users`, and lists the tables. It changes nothing.
- A real run needs `--yes --confirm-database <name>`, and `<name>` must equal the database the server reports.

Keep the password off the command line, where it stays in shell history. Put it in `~/.pgpass`, or leave it out of the URI and pass `--password-prompt`:

```bash
backend/venv/bin/python pg/nuke_auth_postgres.py --uri postgresql://user@localhost:5432/auth --password-prompt
backend/venv/bin/python pg/nuke_auth_postgres.py --uri postgresql://user@localhost:5432/auth --password-prompt --yes --confirm-database auth
```

**Warning: `localhost` does not prove the database is local.** `fly proxy`, `fly mpg proxy` or an SSH tunnel makes a `localhost` port lead to production. Stop every proxy and tunnel first. Then read the server address, database name and user count in the dry run before you add `--yes`.

## Related docs

- [backend/README.md](../backend/README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
