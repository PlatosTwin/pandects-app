# Fly Postgres Notes

## Purpose

`pg/` documents maintainer access patterns for the separate auth database when it is hosted on Fly Postgres.

## Who this is for

This directory is maintainer-oriented. Outside contributors normally do not need anything here because local auth defaults to sqlite.

## Main use case

This directory exists only as maintainer reference for auth DB access patterns.

## Important note

Do not treat anything in this directory as part of normal public onboarding. It is optional and maintainer-only.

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
