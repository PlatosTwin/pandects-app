import argparse
import sys

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine.url import make_url

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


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


class _Args(argparse.Namespace):
    uri: str = ""
    confirm_host: str | None = None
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
            "Without --yes it only lists the tables. A host other than "
            "localhost needs --confirm-host with the same host."
        ),
    )
    _ = parser.add_argument("--uri", required=True, help="Postgres connection URI.")
    _ = parser.add_argument(
        "--confirm-host",
        help="Allow a host other than localhost. Must equal the host in --uri.",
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
    uri = _normalize_database_uri(args.uri)

    url = make_url(uri)
    if url.get_backend_name() != "postgresql":
        raise RuntimeError(f"Refusing to truncate non-Postgres database ({url.get_backend_name()}).")
    host = (url.host or "").strip("[]").lower()
    if host not in _LOCAL_HOSTS and args.confirm_host != host:
        raise RuntimeError(
            f"Refusing to touch non-local host {host!r}. "
            + "Pass --confirm-host with the same host to allow it."
        )

    safe_url = url.render_as_string(hide_password=True)
    engine = create_engine(uri, future=True)

    inspector = inspect(engine)
    schema = args.schema.strip()
    schema = schema or "public"

    if args.tables is not None:
        tables = list(dict.fromkeys(args.tables))
    else:
        tables = inspector.get_table_names(schema=schema)

    if not args.include_alembic_version:
        tables = [name for name in tables if name != "alembic_version"]

    if not tables:
        raise RuntimeError(f"No tables found to truncate (schema={schema!r}).")

    tables_sorted = sorted(tables)

    if args.dry_run or not args.yes:
        print("Dry run: would TRUNCATE the following tables:")
        for name in tables_sorted:
            print(f"  - {schema}.{name}")
        print(f"Target database: {safe_url}")
        if not args.dry_run:
            print("Re-run with --yes to truncate them.")
        return 0

    preparer = engine.dialect.identifier_preparer
    schema_sql = preparer.quote_schema(schema)
    qualified = [f"{schema_sql}.{preparer.quote(name)}" for name in tables_sorted]
    stmt = f"TRUNCATE TABLE {', '.join(qualified)} RESTART IDENTITY CASCADE"

    with engine.begin() as conn:
        _ = conn.execute(text(stmt))

    print(f"Truncated {len(tables_sorted)} tables ({safe_url}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
