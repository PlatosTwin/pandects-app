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

`nuke_auth_postgres.py` truncates every table in an auth Postgres database (except `alembic_version`). It reads no `.env` file and no environment variable: pass the URI with `--uri`. Without `--yes` it only lists the tables. A host other than `localhost`, `127.0.0.1` or `::1` also needs `--confirm-host <host>`.

```bash
backend/venv/bin/python pg/nuke_auth_postgres.py --uri postgresql://user:pass@localhost:5432/auth
backend/venv/bin/python pg/nuke_auth_postgres.py --uri postgresql://user:pass@localhost:5432/auth --yes
```

## Related docs

- [backend/README.md](../backend/README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
