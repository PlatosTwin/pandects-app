# pyright: reportAny=false, reportExplicitAny=false
"""Apply a file of row fixes to the local database, log every old value, and undo a run.

Use this for one-off data fixes in place of a backup table. Each changed row goes
to `agent_review_log` with its old and new values, in the same transaction as the
change. The log is the backup, and `undo` puts a run back.

The fix file is JSON Lines, one row per line:

    {"table": "agreements", "key": {"agreement_uuid": "..."}, "set": {"target": "Acme"}}
    {"table": "clauses", "key": {"clause_uuid": "..."}, "delete": true, "agreement_uuid": "..."}

- `key` holds exactly the primary key of the table.
- `agreement_uuid` is the agreement that the log row is filed under. It is optional
  when the row itself has an `agreement_uuid` column.

Usage (from etl/). Both commands are dry runs without --apply:
    .venv/bin/python -m etl.tools.row_fixes apply FIXES.jsonl --name 20261230-target-names
    .venv/bin/python -m etl.tools.row_fixes undo --name 20261230-target-names

A run is one transaction: either every row changes or none does. A row that already
has the wanted values is counted and not logged, so a second run changes nothing.
`undo` stops without a change if a row was changed again after the run.

It does not take rows with binary or vector columns that would have to be logged,
and it does not delete from a table whose foreign keys delete rows of other tables:
those rows would be lost without a log. For a rewrite of a large part of a table,
make a dump file outside the database (see "Changing data by hand" in etl/README.md).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from sqlalchemy import text
from sqlalchemy.engine import Connection

from etl.agent.review.base import REVIEW_LOG_TABLE, ReviewLog
from etl.agent.runtime import writer_lock
from etl.utils.db_env import ETL_ENV_PATH, db_resource_from_env, load_env_file, validate_schema_name
from etl.utils.schema_guards import assert_tables_exist

CONTRACT: Final = "row-fix"
UNDO_PREFIX: Final = "undo:"
MAX_NAME: Final = 64 - len(UNDO_PREFIX)
MAX_KEY: Final = 128
MAX_PROVIDER: Final = 64
UNSUPPORTED_TYPES: Final = frozenset(
    {"binary", "varbinary", "tinyblob", "blob", "mediumblob", "longblob", "bit", "vector", "time", "geometry"}
)

Row = dict[str, Any]


class RowFixError(ValueError):
    """The fix file or the database does not allow the change. Nothing was written."""


@dataclass(frozen=True)
class Fix:
    table: str
    key: Row
    values: Row | None  # None deletes the row
    agreement_uuid: str | None


@dataclass(frozen=True)
class Table:
    name: str
    types: dict[str, str]  # column -> data type, generated columns left out
    primary_key: tuple[str, ...]
    cascades: bool


def quoted(name: str) -> str:
    if not name or "`" in name or "\\" in name:
        raise RowFixError(f"not a column or table name: {name!r}")
    return f"`{name}`"


def plain(value: Any) -> Any:
    """The value as JSON holds it, so a stored and a live value compare equal."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def parse_fixes(lines: Sequence[str]) -> list[Fix]:
    fixes: list[Fix] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            parsed: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RowFixError(f"line {number}: not JSON ({exc})") from exc
        if not isinstance(parsed, dict):
            raise RowFixError(f"line {number}: not a JSON object")
        raw = cast(Row, parsed)
        unknown = set(raw) - {"table", "key", "set", "delete", "agreement_uuid"}
        if unknown:
            raise RowFixError(f"line {number}: unknown names {sorted(unknown)}")
        table = raw.get("table")
        if not isinstance(table, str) or not isinstance(raw.get("key"), dict) or not raw["key"]:
            raise RowFixError(f"line {number}: needs a table and a key")
        key = cast(Row, raw["key"])
        delete = raw.get("delete", False)
        if not isinstance(delete, bool) or delete == ("set" in raw):
            raise RowFixError(f"line {number}: needs either set or delete: true")
        if not delete and (not isinstance(raw["set"], dict) or not raw["set"]):
            raise RowFixError(f"line {number}: set must name at least one column")
        values = {} if delete else cast(Row, raw["set"])
        for value in [*key.values(), *values.values()]:
            if isinstance(value, (dict, list)):
                raise RowFixError(f"line {number}: write a JSON column as a string, not as an object")
        mark = json.dumps([table, sorted(key.items())], default=str)
        if mark in seen:
            raise RowFixError(f"line {number}: the same row is in the file twice")
        seen.add(mark)
        fixes.append(Fix(table, key, None if delete else values, raw.get("agreement_uuid")))
    if not fixes:
        raise RowFixError("the fix file is empty")
    return fixes


def load_table(conn: Connection, schema: str, name: str) -> Table:
    _ = quoted(name)
    if name == REVIEW_LOG_TABLE:
        raise RowFixError(f"{REVIEW_LOG_TABLE} is the log; a fix never changes it")
    params = {"schema": schema, "name": name}
    columns = conn.execute(
        text(
            """
            SELECT column_name AS name, data_type AS type, column_key AS col_key, extra AS extra
            FROM information_schema.columns
            WHERE table_schema = :schema AND table_name = :name
            ORDER BY ordinal_position
            """
        ),
        params,
    ).mappings().all()
    if not columns:
        raise RowFixError(f"no table {schema}.{name}")
    cascades = conn.execute(
        text(
            """
            SELECT COUNT(*) FROM information_schema.referential_constraints
            WHERE unique_constraint_schema = :schema AND referenced_table_name = :name
              AND delete_rule IN ('CASCADE', 'SET NULL')
            """
        ),
        params,
    ).scalar()
    return Table(
        name=name,
        types={
            str(c["name"]): str(c["type"]).lower() for c in columns if "GENERATED" not in str(c["extra"]).upper()
        },
        primary_key=tuple(str(c["name"]) for c in columns if c["col_key"] == "PRI"),
        cascades=bool(cascades),
    )


def check_fix(table: Table, fix: Fix) -> None:
    where = f"{table.name} {fix.key}"
    if not table.primary_key or set(fix.key) != set(table.primary_key):
        raise RowFixError(f"{where}: the key must be the primary key {list(table.primary_key)}")
    if len(target_key(table, fix.key)) > MAX_KEY:
        raise RowFixError(f"{where}: the key is longer than {MAX_KEY} characters")
    if fix.values is None:
        if table.cascades:
            raise RowFixError(f"{where}: a delete here also changes rows of other tables, which would not be logged")
        logged = set(table.types)
    else:
        logged = set(fix.values)
        missing = logged - set(table.types)
        if missing:
            raise RowFixError(f"{where}: no such column, or a generated one: {sorted(missing)}")
        if logged & set(table.primary_key):
            raise RowFixError(f"{where}: a fix cannot change the primary key")
    unsupported = sorted(c for c in logged if table.types[c] in UNSUPPORTED_TYPES)
    if unsupported:
        raise RowFixError(f"{where}: cannot log these columns: {unsupported}")


def target_key(table: Table, key: Mapping[str, Any]) -> str:
    if len(table.primary_key) == 1:
        return str(key[table.primary_key[0]])
    return json.dumps({c: key[c] for c in table.primary_key}, ensure_ascii=False, default=str)


def parse_target_key(table: Table, stored: str) -> Row:
    if len(table.primary_key) == 1:
        return {table.primary_key[0]: stored}
    return json.loads(stored)


def _where(key: Mapping[str, Any]) -> tuple[str, Row]:
    names = list(key)
    return (
        " AND ".join(f"{quoted(c)} = :k{i}" for i, c in enumerate(names)),
        {f"k{i}": key[c] for i, c in enumerate(names)},
    )


def read_row(conn: Connection, schema: str, table: Table, key: Mapping[str, Any], columns: Sequence[str]) -> Row | None:
    """The row's columns, locked until the transaction ends. None if the row does not exist."""
    # A FLOAT prints with six digits; as DOUBLE it keeps its exact value.
    select = ", ".join(
        f"CAST({quoted(c)} AS DOUBLE) AS {quoted(c)}" if table.types[c] == "float" else quoted(c) for c in columns
    )
    where, params = _where(key)
    rows = conn.execute(
        text(f"SELECT {select} FROM {schema}.{quoted(table.name)} WHERE {where} FOR UPDATE"), params
    ).mappings().all()
    return {c: plain(rows[0][c]) for c in columns} if rows else None


def _update(conn: Connection, schema: str, table: Table, key: Mapping[str, Any], values: Row) -> None:
    where, params = _where(key)
    sets = ", ".join(f"{quoted(c)} = :v{i}" for i, c in enumerate(values))
    params |= {f"v{i}": v for i, v in enumerate(values.values())}
    _ = conn.execute(text(f"UPDATE {schema}.{quoted(table.name)} SET {sets} WHERE {where}"), params)


def _delete(conn: Connection, schema: str, table: Table, key: Mapping[str, Any]) -> None:
    where, params = _where(key)
    _ = conn.execute(text(f"DELETE FROM {schema}.{quoted(table.name)} WHERE {where}"), params)


def _insert(conn: Connection, schema: str, table: Table, values: Row) -> None:
    names = ", ".join(quoted(c) for c in values)
    marks = ", ".join(f":v{i}" for i in range(len(values)))
    params = {f"v{i}": v for i, v in enumerate(values.values())}
    _ = conn.execute(text(f"INSERT INTO {schema}.{quoted(table.name)} ({names}) VALUES ({marks})"), params)


def apply_fixes(conn: Connection, schema: str, fixes: Sequence[Fix], log: ReviewLog) -> Counter[str]:
    """Apply every fix on `conn`. The caller owns the transaction; any exception must roll it back."""
    tables: dict[str, Table] = {}
    for fix in fixes:
        if fix.table not in tables:
            tables[fix.table] = load_table(conn, schema, fix.table)
        check_fix(tables[fix.table], fix)
    counts: Counter[str] = Counter()
    for fix in fixes:
        table = tables[fix.table]
        columns = list(table.types) if fix.values is None else list(fix.values)
        extra = ["agreement_uuid"] if "agreement_uuid" in table.types and "agreement_uuid" not in columns else []
        row = read_row(conn, schema, table, fix.key, [*columns, *extra])
        if row is None:
            if fix.values is None:
                counts["already_gone"] += 1
                continue
            raise RowFixError(f"{table.name} {fix.key}: no such row")
        agreement_uuid = fix.agreement_uuid or row.get("agreement_uuid")
        if not agreement_uuid:
            raise RowFixError(f"{table.name} {fix.key}: the fix needs an agreement_uuid")
        before = {c: row[c] for c in columns}
        if fix.values is None:
            _delete(conn, schema, table, fix.key)
            after = None
            action = "delete"
        else:
            _update(conn, schema, table, fix.key, fix.values)
            # Read back, so the log holds what the database stored (rounding, trimming, enum values).
            stored = read_row(conn, schema, table, fix.key, columns)
            if stored is None:
                raise RowFixError(f"{table.name} {fix.key}: the row is gone after the update")
            changed = [c for c in columns if stored[c] != before[c]]
            if not changed:
                counts["unchanged"] += 1
                continue
            before, after = {c: before[c] for c in changed}, {c: stored[c] for c in changed}
            action = "update"
        log.record(
            agreement_uuid=str(agreement_uuid),
            target_table=table.name,
            target_key=target_key(table, fix.key),
            action=action,
            before=before,
            after=after,
        )
        counts[action] += 1
    return counts


def undo_run(conn: Connection, schema: str, name: str, log: ReviewLog) -> Counter[str]:
    """Put back every row that the run `name` changed, newest first. The caller owns the transaction."""
    logged = conn.execute(
        text(
            f"""
            SELECT agreement_uuid, target_table, target_key, action, before_json, after_json
            FROM {schema}.{REVIEW_LOG_TABLE}
            WHERE contract = :contract AND run_tag = :name
            ORDER BY id DESC
            """
        ),
        {"contract": CONTRACT, "name": name},
    ).mappings().all()
    if not logged:
        raise RowFixError(f"no logged run named {name!r}")
    tables: dict[str, Table] = {}
    counts: Counter[str] = Counter()
    for entry in logged:
        table_name = str(entry["target_table"])
        if table_name not in tables:
            tables[table_name] = load_table(conn, schema, table_name)
        table = tables[table_name]
        key = parse_target_key(table, str(entry["target_key"]))
        before: Row = json.loads(entry["before_json"])
        after: Row | None = None if entry["after_json"] is None else json.loads(entry["after_json"])
        gone = sorted(set(before) - set(table.types))
        if gone:
            raise RowFixError(f"{table_name} {key}: these logged columns no longer exist: {gone}")
        live = read_row(conn, schema, table, key, list(before))
        if live == before:
            counts["already_undone"] += 1
            continue
        if live != after:
            raise RowFixError(f"{table_name} {key}: the row was changed again after the run")
        if after is None:
            _insert(conn, schema, table, before)
        else:
            _update(conn, schema, table, key, before)
        if read_row(conn, schema, table, key, list(before)) != before:
            raise RowFixError(f"{table_name} {key}: the old values did not come back exactly")
        log.record(
            agreement_uuid=str(entry["agreement_uuid"]),
            target_table=table_name,
            target_key=str(entry["target_key"]),
            action="undo",
            before=after,
            after=before,
        )
        counts["undone"] += 1
    return counts


def run_exists(conn: Connection, schema: str, name: str) -> bool:
    return bool(
        conn.execute(
            text(f"SELECT 1 FROM {schema}.{REVIEW_LOG_TABLE} WHERE contract = :contract AND run_tag = :name LIMIT 1"),
            {"contract": CONTRACT, "name": name},
        ).scalar()
    )


def _run_name(value: str) -> str:
    if not value.strip() or len(value) > MAX_NAME or value.startswith(UNDO_PREFIX):
        raise argparse.ArgumentTypeError(f"use 1 to {MAX_NAME} characters, not starting with {UNDO_PREFIX!r}")
    return value


def _provider(value: str) -> str:
    if not value.strip() or len(value) > MAX_PROVIDER:
        raise argparse.ArgumentTypeError(f"use 1 to {MAX_PROVIDER} characters")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    apply = commands.add_parser("apply", help="apply a fix file")
    _ = apply.add_argument("file", type=Path)
    undo = commands.add_parser("undo", help="put back the rows a run changed")
    for command in (apply, undo):
        _ = command.add_argument("--name", required=True, type=_run_name, help="the run's name in the log")
        _ = command.add_argument("--by", default="agent", type=_provider, help="who decided the fix: a model ID or a person")
        _ = command.add_argument("--apply", action="store_true", help="write the change; without it, a dry run")
        _ = command.add_argument("--wait-lock", type=int, default=0, metavar="SECONDS")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    undo = args.command == "undo"
    fixes = [] if undo else parse_fixes(args.file.read_text(encoding="utf-8").splitlines())
    _ = load_env_file(ETL_ENV_PATH)
    db = db_resource_from_env()
    schema = validate_schema_name(db.database)
    with writer_lock(db, holder=f"row_fixes {args.command}", wait_seconds=args.wait_lock), db.get_engine().connect() as conn:
        assert_tables_exist(conn, schema=schema, table_names=(REVIEW_LOG_TABLE,))
        conn.rollback()
        with conn.begin() as transaction:
            log = ReviewLog(
                conn,
                schema,
                contract=CONTRACT,
                provider=args.by,
                run_tag=f"{UNDO_PREFIX}{args.name}" if undo else args.name,
                source_dir="" if undo else str(args.file.resolve()),
            )
            if undo:
                counts = undo_run(conn, schema, args.name, log)
            else:
                if run_exists(conn, schema, args.name):
                    print(f"note: a run named {args.name!r} exists; undo takes both together")
                counts = apply_fixes(conn, schema, fixes, log)
            # A dry run does the same work and rolls it back, so it finds the same problems.
            if not args.apply:
                transaction.rollback()
    print(json.dumps({"command": args.command, "name": args.name, "applied": args.apply, "counts": counts}))


if __name__ == "__main__":
    main()
