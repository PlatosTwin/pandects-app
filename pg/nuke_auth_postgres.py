import argparse
import getpass
import os
import sys
from typing import cast

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine.url import URL, make_url

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_ALLOWED_QUERY_KEYS = frozenset({"sslmode", "connect_timeout", "application_name"})
_ALLOWED_CONNECT_KEYS = _ALLOWED_QUERY_KEYS | {"host", "port", "dbname", "user", "password"}
# libpq reads these when the connect arguments leave a value out, so they could
# send the connection to a different server than the one the guard checked.
_LIBPQ_TARGET_ENV_VARS = (
    "PGHOST",
    "PGHOSTADDR",
    "PGSERVICE",
    "PGSERVICEFILE",
    "PGPORT",
    "PGDATABASE",
    "PGUSER",
    "PGOPTIONS",
)
_USERS_TABLE = "auth_users"


class TargetError(RuntimeError):
    pass


def _normalize_database_uri(uri: str) -> str:
    normalized = uri.strip()
    # SQLAlchemy 2.1 maps a bare postgresql:// URI to psycopg 3, which is not
    # installed; pin the installed psycopg2 driver.
    for bare_prefix in ("postgres://", "postgresql://"):
        if normalized.startswith(bare_prefix):
            normalized = f"postgresql+psycopg2://{normalized[len(bare_prefix):]}"
            break
    if normalized.startswith("postgresql+psycopg2://") and "connect_timeout=" not in normalized:
        joiner = "?" if "?" not in normalized else ("" if normalized.endswith("?") else "&")
        normalized = f"{normalized}{joiner}connect_timeout=5"
    return normalized


def _authority(uri: str) -> str:
    rest = uri.split("://", 1)[1] if "://" in uri else uri
    for stop in ("/", "?", "#"):
        rest = rest.split(stop, 1)[0]
    return rest


def _resolve_target(
    uri: str, *, confirm_host: str | None, unix_socket: bool
) -> tuple[URL, dict[str, object]]:
    """Return the URL and the exact connect arguments psycopg2 will get, or refuse.

    Error messages never echo the URI or a host parsed from a URI that may hold
    an unencoded password.
    """
    if _authority(uri).count("@") > 1:
        raise TargetError(
            "Could not parse the host in --uri. Percent-encode '@' in the user name or password as %40."
        )
    try:
        url = make_url(uri)
    except Exception:
        raise TargetError("Could not parse --uri.") from None
    if url.get_backend_name() != "postgresql":
        raise TargetError(f"Refusing to truncate non-Postgres database ({url.get_backend_name()}).")
    bad_keys = sorted(set(url.query) - _ALLOWED_QUERY_KEYS)
    if bad_keys:
        raise TargetError(
            f"Refusing query parameters {bad_keys} in --uri. Allowed: {sorted(_ALLOWED_QUERY_KEYS)}."
        )
    try:
        _, connect_args = url.get_dialect()().create_connect_args(url)
    except Exception:
        raise TargetError("Could not parse the host in --uri.") from None
    params = dict(connect_args)
    extra_keys = sorted(set(params) - _ALLOWED_CONNECT_KEYS)
    if extra_keys:
        raise TargetError(f"Refusing connect arguments {extra_keys} built from --uri.")

    host = params.get("host")
    if not host:
        if not unix_socket:
            raise TargetError("--uri has no host. Pass --unix-socket to use the local Unix socket.")
        return url, params
    if unix_socket:
        raise TargetError("--unix-socket needs a URI without a host.")
    if not isinstance(host, str) or any(ch in host for ch in ",/%@ "):
        raise TargetError("Could not parse a single host in --uri.")
    if host.lower() in _LOCAL_HOSTS:
        return url, params
    if confirm_host is None:
        raise TargetError(
            f"Refusing non-local host {host!r}. Pass --confirm-host {host} to allow it."
        )
    if confirm_host != host:
        raise TargetError(f"--confirm-host does not match the host in --uri ({host!r}).")
    return url, params


class _Args(argparse.Namespace):
    uri: str = ""
    confirm_host: str | None = None
    confirm_database: str | None = None
    unix_socket: bool = False
    password_prompt: bool = False
    schema: str = ""
    tables: list[str] | None = None
    include_alembic_version: bool = False
    dry_run: bool = False
    yes: bool = False


def _parse_args(argv: list[str]) -> _Args:
    parser = argparse.ArgumentParser(
        prog="nuke_auth_postgres.py",
        description=(
            "Truncate (wipe) all tables in an auth Postgres database. "
            "Without --yes it only shows the server and lists the tables. "
            "A host other than localhost needs --confirm-host, and a real run "
            "needs --confirm-database."
        ),
    )
    _ = parser.add_argument(
        "--uri",
        required=True,
        help="Postgres URI. Leave the password out and use ~/.pgpass or --password-prompt.",
    )
    _ = parser.add_argument(
        "--confirm-host",
        help="Allow a host other than localhost. Must equal the host in --uri.",
    )
    _ = parser.add_argument(
        "--confirm-database",
        help="Required with --yes. Must equal the server's current_database().",
    )
    _ = parser.add_argument(
        "--unix-socket",
        action="store_true",
        help="Allow a URI without a host (libpq's default local Unix socket).",
    )
    _ = parser.add_argument(
        "--password-prompt",
        action="store_true",
        help="Ask for the password instead of reading it from the URI or ~/.pgpass.",
    )
    _ = parser.add_argument(
        "--schema",
        default="public",
        help="Schema to truncate tables from (default: public).",
    )
    _ = parser.add_argument(
        "--tables",
        nargs="+",
        help="Optional explicit table list to truncate (default: all tables in schema).",
    )
    _ = parser.add_argument(
        "--include-alembic-version",
        action="store_true",
        help="Also truncate alembic_version if present (default: keep it).",
    )
    _ = parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be truncated, without executing, even with --yes.",
    )
    _ = parser.add_argument(
        "--yes",
        action="store_true",
        help="Truncate the tables. Without it the script only lists them.",
    )
    return parser.parse_args(argv, namespace=_Args())


def main(argv: list[str]) -> int:
    args = _parse_args(argv)
    if args.confirm_host is not None and not args.confirm_host.strip():
        raise TargetError("--confirm-host must not be empty.")
    real_run = args.yes and not args.dry_run
    if real_run and not (args.confirm_database or "").strip():
        raise TargetError("--yes needs --confirm-database <name>. Run without --yes first to see it.")

    url, _ = _resolve_target(
        _normalize_database_uri(args.uri),
        confirm_host=args.confirm_host,
        unix_socket=args.unix_socket,
    )
    if args.password_prompt:
        url = url.set(password=getpass.getpass("Password: "))
    for name in _LIBPQ_TARGET_ENV_VARS:
        _ = os.environ.pop(name, None)

    safe_url = url.render_as_string(hide_password=True)
    schema = args.schema.strip() or "public"
    engine = create_engine(url)
    preparer = engine.dialect.identifier_preparer
    schema_sql = preparer.quote_schema(schema)

    with engine.begin() as conn:
        row = conn.execute(
            text(
                "SELECT inet_server_addr()::text, inet_server_port(), "
                + "current_database(), current_setting('server_version')"
            )
        ).one()
        server_addr = cast("str | None", row[0])
        server_port = cast("int | None", row[1])
        database = cast(str, row[2])
        version = cast(str, row[3])
        all_tables = inspect(conn).get_table_names(schema=schema)
        users: int | None = None
        if _USERS_TABLE in all_tables:
            users = cast(int, conn.execute(
                text(f"SELECT count(*) FROM {schema_sql}.{preparer.quote(_USERS_TABLE)}")
            ).scalar_one())

        tables = list(dict.fromkeys(args.tables)) if args.tables is not None else list(all_tables)
        if not args.include_alembic_version:
            tables = [name for name in tables if name != "alembic_version"]
        if not tables:
            raise TargetError(f"No tables found to truncate (schema={schema!r}).")
        tables_sorted = sorted(tables)

        print(f"Target URI: {safe_url}")
        print(f"Server address: {server_addr or 'Unix socket'}, port {server_port}")
        print(f"Database: {database}")
        print(f"Server version: {version}")
        print(f"Rows in {schema}.{_USERS_TABLE}: {'no such table' if users is None else users}")

        if not real_run:
            print("Dry run: would TRUNCATE the following tables:")
            for name in tables_sorted:
                print(f"  - {schema}.{name}")
            if not args.dry_run:
                print(f"Re-run with --yes --confirm-database {database} to truncate them.")
            return 0

        if args.confirm_database != database:
            raise TargetError(
                f"--confirm-database does not match the server's database ({database!r}). Nothing was changed."
            )
        qualified = [f"{schema_sql}.{preparer.quote(name)}" for name in tables_sorted]
        _ = conn.execute(text(f"TRUNCATE TABLE {', '.join(qualified)} RESTART IDENTITY CASCADE"))

    print(f"Truncated {len(tables_sorted)} tables in {database}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
