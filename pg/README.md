# Auth database (Fly Postgres)

This folder is for maintainers. Outside contributors do not need it: without `AUTH_DATABASE_URI`, the backend uses a local SQLite file (see [ENVIRONMENT.md](../ENVIRONMENT.md)).

## What runs in production

- The production auth database (users, sessions, API keys, legal acceptances) is a Fly Postgres app. It is separate from the main MariaDB database that holds the agreements.
- The backend reaches it over the Fly private network. `fly.toml` here records the app's machine size, volume, services and health checks.
- Nothing in this repository deploys this app. No workflow reads `pg/`, and `fly.toml` here changes nothing until a maintainer runs `fly deploy` by hand.
- Only Alembic changes the schema. The backend's Fly release command (`python3 -m backend.init_auth_db`, see `backend/fly.toml`) runs the migrations in `backend/migrations/` before each backend deploy. See "Auth DB schema migrations" in [backend/README.md](../backend/README.md).

## Backups and restoring

Fly takes a snapshot of the volume once a day. A restore can therefore lose up to a day of changes. The snapshots are kept at Fly only, for the number of days that `fly volumes snapshots list` shows. This sets it for new snapshots:

```bash
fly volumes update <volume-id> --snapshot-retention 30
```

Restore a snapshot into a new app. This does not touch the live database.

1. Find the volume, its snapshots, and the image version (the `TAG` column):

   ```bash
   fly volumes list -a pandects-pg
   fly volumes snapshots list <volume-id>
   fly image show -a pandects-pg
   ```

2. Create the copy. Use the same image version, and a volume at least as large as the live one:

   ```bash
   fly postgres create --name auth-restore-test --region iad --snapshot-id <snapshot-id> --image-ref flyio/postgres-flex:<tag> --initial-cluster-size 1 --vm-size shared-cpu-2x --volume-size <size-in-gb>
   ```

   If this stops with a 504 error, Fly made the app name but no database. Delete the app as in step 4, then try again.

3. Run this query in the copy and in the live database (`-a pandects-pg`). Only rows newer than the snapshot may be missing from the copy:

   ```bash
   fly postgres connect -a auth-restore-test -d pandects_api
   ```

   ```sql
   SELECT 'users' AS what, count(*), max(created_at) AS newest FROM auth_users
   UNION ALL SELECT 'sign-in links', count(*), max(created_at) FROM auth_external_subjects
   UNION ALL SELECT 'sessions', count(*), max(created_at) FROM auth_sessions
   UNION ALL SELECT 'api keys', count(*), max(created_at) FROM api_keys
   UNION ALL SELECT 'favorites', count(*), max(created_at) FROM favorites
   UNION ALL SELECT 'legal acceptances', count(*), max(submitted_at) FROM legal_acceptances
   UNION ALL SELECT 'page views', count(*), max(occurred_at) FROM page_views;
   ```

4. After a test, delete the copy, because it holds real user data. **Read the app name before you confirm.** It must not be `pandects-pg`:

   ```bash
   fly apps destroy auth-restore-test
   ```

These steps were last tested on January 1, 2027, with Postgres 17.7. Moving the live API to a restored copy has not been tested. The API reads the address of the database from the secret `AUTH_DATABASE_URI`, or from `DATABASE_URL` if that one is not set.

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
