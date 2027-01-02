# pyright: reportAny=false, reportExplicitAny=false
"""Apply a file of row fixes to the local database, log every old value, and undo a run.

Use this for one-off data fixes in place of a backup table. Each changed row goes
to `agent_review_log` with its old and new values, in the same transaction as the
change. The log is the backup, and `undo` puts a run back.

The fix file is JSON Lines, one row per line:

    {"table": "agreements", "key": {"agreement_uuid": "..."}, "set": {"target": "Acme"}}
    {"table": "clauses", "key": {"clause_uuid": "..."}, "delete": true, "agreement_uuid": "..."}

- `key` holds exactly the primary key of the table: a string for a text column, an
  integer for an integer column.
- `agreement_uuid` is the agreement that the log row is filed under. It is optional
  when the row itself has an `agreement_uuid` column.

Usage (from etl/). Both commands are dry runs without --apply:
    .venv/bin/python -m etl.tools.row_fixes apply FIXES.jsonl --name 20261230-target-names
    .venv/bin/python -m etl.tools.row_fixes undo --name 20261230-target-names

A run is one transaction: either every row changes or none does. For each row the
tool first proves that the change can be undone: it makes the change, puts the old
values back, checks that they came back exactly, and makes the change again. A
column that a trigger sets fails this check, and the run stops. A row that already
has the wanted values is counted, and it is neither changed nor logged.

A run name is used once, and a run is undone once. `undo` stops without a change if
a row was changed again after the run, or if a later run that still stands touched it.
It cannot see a change that something other than this tool made and then took back. If
undo stops for good, write the old values from the log to a new fix file.

Columns that a trigger or ON UPDATE sets by itself, such as `updated_date`, are not
logged and not put back. A trigger runs up to three times for each fix, because of the
proof above. The session runs in UTC: write a TIMESTAMP value in UTC, and expect UTC in
a column that ON UPDATE sets.

An industry code of an agreement must be in the public industry catalog, as in the
deal-details review. `undo` puts back any old value.

It does not take rows with binary or vector columns that would have to be logged,
and it does not delete from a table whose foreign keys delete rows of other tables:
those rows would be lost without a log. For a rewrite of a large part of a table,
make a dump file outside the database (see "Changing data by hand" in etl/README.md).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from sqlalchemy import RowMapping, text
from sqlalchemy.engine import Connection

from etl.agent.review.base import REVIEW_LOG_TABLE, ReviewLog
from etl.agent.runtime import writer_lock
from etl.domain.i_tx_metadata_update_params import validate_naics
from etl.utils.db_env import ETL_ENV_PATH, db_resource_from_env, load_env_file, validate_schema_name
from etl.utils.schema_guards import assert_tables_exist

CONTRACT: Final = "row-fix"
UNDO_PREFIX: Final = "undo:"
MAX_NAME: Final = 64 - len(UNDO_PREFIX)
MAX_KEY: Final = 128
SAVEPOINT: Final = "row_fix"
# ASCII only: the log compares names without case or accents. No colon, so no name looks like an undo.
NAME_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
UUID_RE: Final = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
INTEGER_TYPES: Final = frozenset({"tinyint", "smallint", "mediumint", "int", "bigint"})
# Read as text: the driver returns None for a zero or partial date.
DATE_TYPES: Final = frozenset({"date", "datetime", "timestamp"})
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
    cascades: bool  # a delete here deletes or changes rows of other tables
    cascading_columns: frozenset[str]  # an update of these changes rows of other tables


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
        agreement_uuid = raw.get("agreement_uuid")
        if agreement_uuid is not None and not (isinstance(agreement_uuid, str) and UUID_RE.fullmatch(agreement_uuid)):
            raise RowFixError(f"line {number}: agreement_uuid is not a lowercase UUID")
        fixes.append(Fix(table, key, None if delete else values, agreement_uuid))
    if not fixes:
        raise RowFixError("the fix file is empty")
    return fixes


def load_table(conn: Connection, schema: str, name: str) -> Table:
    _ = quoted(name)
    params = {"schema": schema, "name": name}
    found = conn.execute(
        text(
            """
            SELECT table_name AS name, engine AS engine FROM information_schema.tables
            WHERE table_schema = :schema AND table_name = :name AND table_type = 'BASE TABLE'
            """
        ),
        params,
    ).mappings().all()
    # The server may match names without case, so an exact match is required here.
    if len(found) != 1 or found[0]["name"] != name:
        raise RowFixError(f"no table {schema}.{name} (names are case-sensitive here)")
    if name.lower() == REVIEW_LOG_TABLE:
        raise RowFixError(f"{REVIEW_LOG_TABLE} is the log; a fix never changes it")
    if str(found[0]["engine"]).lower() != "innodb":
        raise RowFixError(f"{name} is not an InnoDB table, so a change to it cannot be rolled back")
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
    cascading = conn.execute(
        text(
            """
            SELECT DISTINCT k.referenced_column_name AS name
            FROM information_schema.referential_constraints r
            JOIN information_schema.key_column_usage k
              ON k.constraint_schema = r.constraint_schema AND k.constraint_name = r.constraint_name
             AND k.table_name = r.table_name
            WHERE r.unique_constraint_schema = :schema AND r.referenced_table_name = :name
              AND r.update_rule IN ('CASCADE', 'SET NULL')
            """
        ),
        params,
    ).mappings().all()
    return Table(
        name=name,
        types={
            str(c["name"]): str(c["type"]).lower() for c in columns if "GENERATED" not in str(c["extra"]).upper()
        },
        primary_key=tuple(str(c["name"]) for c in columns if c["col_key"] == "PRI"),
        cascades=bool(cascades),
        cascading_columns=frozenset(str(c["name"]) for c in cascading),
    )


def check_fix(table: Table, fix: Fix) -> None:
    where = f"{table.name} {fix.key}"
    if not table.primary_key or set(fix.key) != set(table.primary_key):
        raise RowFixError(f"{where}: the key must be the primary key {list(table.primary_key)}")
    for column, value in fix.key.items():
        # MariaDB compares a text column with a number as numbers, which can match many rows.
        wanted = int if table.types[column] in INTEGER_TYPES else str
        if type(value) is not wanted:
            raise RowFixError(f"{where}: {column} must be {'an integer' if wanted is int else 'a string'}")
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
        if logged & table.cascading_columns:
            raise RowFixError(f"{where}: this update also changes rows of other tables, which would not be logged")
        if table.name == "agreements":
            for column in sorted(logged & {"target_industry", "acquirer_industry"}):
                value = fix.values[column]
                try:
                    code = validate_naics(value, field_name=column)
                except TypeError as exc:
                    raise RowFixError(f"{where}: {exc}") from exc
                if code != value:  # validate_naics strips spaces, and the fix writes the value as it is
                    raise RowFixError(f"{where}: {column} must be the NAICS code without spaces: {code!r}")
    unsupported = sorted(c for c in logged if table.types[c] in UNSUPPORTED_TYPES)
    if unsupported:
        raise RowFixError(f"{where}: cannot log these columns: {unsupported}")


def target_key(table: Table, key: Mapping[str, Any]) -> str:
    if len(table.primary_key) == 1:
        return str(key[table.primary_key[0]])
    return json.dumps({c: key[c] for c in table.primary_key}, ensure_ascii=False, default=str)


def parse_target_key(table: Table, stored: str) -> Row:
    if len(table.primary_key) > 1:
        return json.loads(stored)
    return {c: int(stored) if table.types[c] in INTEGER_TYPES else stored for c in table.primary_key}


def _where(key: Mapping[str, Any]) -> tuple[str, Row]:
    names = list(key)
    return (
        " AND ".join(f"{quoted(c)} = :k{i}" for i, c in enumerate(names)),
        {f"k{i}": key[c] for i, c in enumerate(names)},
    )


def _selected(table: Table, column: str) -> str:
    kind = table.types[column]
    if kind == "float":  # a FLOAT prints with six digits; as DOUBLE it keeps its exact value
        return f"CAST({quoted(column)} AS DOUBLE) AS {quoted(column)}"
    if kind in DATE_TYPES:
        return f"CAST({quoted(column)} AS CHAR) AS {quoted(column)}"
    return quoted(column)


def read_row(conn: Connection, schema: str, table: Table, key: Mapping[str, Any], columns: Sequence[str]) -> Row | None:
    """The row's columns, locked until the transaction ends. None if the row does not exist."""
    select = ", ".join(_selected(table, c) for c in columns)
    where, params = _where(key)
    rows = conn.execute(
        text(f"SELECT {select} FROM {schema}.{quoted(table.name)} WHERE {where} FOR UPDATE"), params
    ).mappings().all()
    if len(rows) > 1:
        raise RowFixError(f"{table.name} {dict(key)}: the key matches {len(rows)} rows")
    return {c: plain(rows[0][c]) for c in columns} if rows else None


def _one_row(rowcount: int, table: Table, key: Mapping[str, Any]) -> None:
    if rowcount != 1:
        raise RowFixError(f"{table.name} {dict(key)}: the statement matched {rowcount} rows, not one")


def _update(conn: Connection, schema: str, table: Table, key: Mapping[str, Any], values: Row) -> None:
    where, params = _where(key)
    sets = ", ".join(f"{quoted(c)} = :v{i}" for i, c in enumerate(values))
    params |= {f"v{i}": v for i, v in enumerate(values.values())}
    done = conn.execute(text(f"UPDATE {schema}.{quoted(table.name)} SET {sets} WHERE {where}"), params)
    _one_row(done.rowcount, table, key)


def _delete(conn: Connection, schema: str, table: Table, key: Mapping[str, Any]) -> None:
    where, params = _where(key)
    done = conn.execute(text(f"DELETE FROM {schema}.{quoted(table.name)} WHERE {where}"), params)
    _one_row(done.rowcount, table, key)


def _insert(conn: Connection, schema: str, table: Table, values: Row) -> None:
    names = ", ".join(quoted(c) for c in values)
    marks = ", ".join(f":v{i}" for i in range(len(values)))
    params = {f"v{i}": v for i, v in enumerate(values.values())}
    _ = conn.execute(text(f"INSERT INTO {schema}.{quoted(table.name)} ({names}) VALUES ({marks})"), params)


def _change(conn: Connection, schema: str, table: Table, key: Row, values: Row | None, before: Row) -> Row | None:
    """Make one change and return the stored values, or None after a delete.

    The change is made, put back, checked and made again, so nothing is logged
    that `undo` could not restore.
    """
    columns = list(before)

    def refuse(what: str) -> RowFixError:
        return RowFixError(f"{table.name} {key}: {what}; a trigger may set one of these columns: {columns}")

    if values is None:
        _delete(conn, schema, table, key)
        _insert(conn, schema, table, before)
        if read_row(conn, schema, table, key, columns) != before:
            raise refuse("the deleted row cannot be put back exactly")
        _delete(conn, schema, table, key)
        if read_row(conn, schema, table, key, columns) is not None:
            raise refuse("the row is still there after the delete")
        return None
    _update(conn, schema, table, key, values)
    stored = read_row(conn, schema, table, key, columns)
    if stored == before:
        return stored
    _update(conn, schema, table, key, before)
    if read_row(conn, schema, table, key, columns) != before:
        raise refuse("the old values cannot be put back exactly")
    _update(conn, schema, table, key, values)
    if stored is None or read_row(conn, schema, table, key, columns) != stored:
        raise refuse("the change does not give the same values twice")
    return stored


def apply_fixes(conn: Connection, schema: str, fixes: Sequence[Fix], log: ReviewLog) -> Counter[str]:
    """Apply every fix on `conn`. The caller owns the transaction; any exception must roll it back."""
    if run_exists(conn, schema, log.run_tag):
        raise RowFixError(f"a run named {log.run_tag!r} is in the log already (names match without case)")
    tables: dict[str, Table] = {}
    for fix in fixes:
        if fix.table not in tables:
            tables[fix.table] = load_table(conn, schema, fix.table)
        check_fix(tables[fix.table], fix)
    counts: Counter[str] = Counter()
    done: set[tuple[str, str]] = set()
    for fix in fixes:
        table = tables[fix.table]
        columns = list(table.types) if fix.values is None else list(fix.values)
        extra = [c for c in (*table.primary_key, "agreement_uuid") if c in table.types and c not in columns]
        row = read_row(conn, schema, table, fix.key, [*columns, *dict.fromkeys(extra)])
        if row is None:
            if fix.values is None:
                counts["already_gone"] += 1
                continue
            raise RowFixError(f"{table.name} {fix.key}: no such row")
        # The key as the database holds it: a text key can match with other case or trailing spaces.
        key = {c: row[c] for c in table.primary_key}
        stored_key = target_key(table, key)
        if len(stored_key) > MAX_KEY:
            raise RowFixError(f"{table.name} {key}: the key is longer than {MAX_KEY} characters")
        if (table.name, stored_key) in done:
            raise RowFixError(f"{table.name} {key}: the same row is in the file twice")
        done.add((table.name, stored_key))
        agreement_uuid = fix.agreement_uuid or row.get("agreement_uuid")
        if not agreement_uuid:
            raise RowFixError(f"{table.name} {key}: the fix needs an agreement_uuid")
        before = {c: row[c] for c in columns}
        _ = conn.execute(text(f"SAVEPOINT {SAVEPOINT}"))
        after = _change(conn, schema, table, key, fix.values, before)
        if after == before:
            # Also takes back what a trigger did, such as a new updated_date.
            _ = conn.execute(text(f"ROLLBACK TO SAVEPOINT {SAVEPOINT}"))
            counts["unchanged"] += 1
            continue
        action = "delete" if after is None else "update"
        changed = columns if after is None else [c for c in columns if after[c] != before[c]]
        log.record(
            agreement_uuid=str(agreement_uuid),
            target_table=table.name,
            target_key=stored_key,
            action=action,
            before={c: before[c] for c in changed},
            after=None if after is None else {c: after[c] for c in changed},
        )
        counts[action] += 1
    return counts


def later_run(conn: Connection, schema: str, name: str, entry: RowMapping) -> str | None:
    """A run that changed the same row after this log entry and was not undone itself."""
    found = conn.execute(
        text(
            f"""
            SELECT l.run_tag FROM {schema}.{REVIEW_LOG_TABLE} l
            WHERE l.contract = :contract AND l.target_table = :table AND l.target_key = :key
              AND l.id > :id AND l.run_tag <> :name AND l.run_tag NOT LIKE :undone
              AND NOT EXISTS (
                SELECT 1 FROM {schema}.{REVIEW_LOG_TABLE} u
                WHERE u.contract = :contract AND u.run_tag = CONCAT(:prefix, l.run_tag)
              )
            LIMIT 1
            """
        ),
        {
            "contract": CONTRACT, "table": entry["target_table"], "key": entry["target_key"], "id": entry["id"],
            "name": name, "undone": f"{UNDO_PREFIX}%", "prefix": UNDO_PREFIX,
        },
    ).scalar()
    return None if found is None else str(found)


def undo_run(conn: Connection, schema: str, name: str, log: ReviewLog) -> Counter[str]:
    """Put back every row that the run `name` changed, newest first. The caller owns the transaction."""
    if run_exists(conn, schema, f"{UNDO_PREFIX}{name}"):
        raise RowFixError(f"the run {name!r} was undone already")
    logged = conn.execute(
        text(
            f"""
            SELECT id, agreement_uuid, target_table, target_key, action, before_json, after_json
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
        later = later_run(conn, schema, name, entry)
        if later is not None:
            raise RowFixError(f"{table_name} {key}: the later run {later!r} changed this row too; undo that one first")
        gone = sorted(set(before) - set(table.types))
        if gone:
            raise RowFixError(f"{table_name} {key}: these logged columns no longer exist: {gone}")
        live = read_row(conn, schema, table, key, list(before))
        # A row that someone put back by hand is logged too, so the run counts as undone.
        already_old = live == before
        if not already_old:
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
            action="already_old" if already_old else "undo",
            before=live,
            after=before,
        )
        counts["already_old" if already_old else "undone"] += 1
    return counts


def run_exists(conn: Connection, schema: str, name: str) -> bool:
    return bool(
        conn.execute(
            text(f"SELECT 1 FROM {schema}.{REVIEW_LOG_TABLE} WHERE contract = :contract AND run_tag = :name LIMIT 1"),
            {"contract": CONTRACT, "name": name},
        ).scalar()
    )


def _run_name(value: str) -> str:
    if len(value) > MAX_NAME or not NAME_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(f"use 1 to {MAX_NAME} ASCII letters, digits, dots, underscores or hyphens")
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
    fixes = [] if undo else parse_fixes(args.file.read_text(encoding="utf-8").split("\n"))
    _ = load_env_file(ETL_ENV_PATH)
    db = db_resource_from_env()
    schema = validate_schema_name(db.database)
    with (
        writer_lock(db, holder=f"row_fixes {args.command}", wait_seconds=args.wait_lock) as lock,
        db.get_engine().connect() as conn,
    ):
        assert_tables_exist(conn, schema=schema, table_names=(REVIEW_LOG_TABLE,))
        # A TIMESTAMP reads in the session's zone; UTC has no repeated hour.
        _ = conn.execute(text("SET time_zone = '+00:00'"))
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
                counts = apply_fixes(conn, schema, fixes, log)
            # A dry run does the same work and rolls it back, so it finds the same problems.
            if args.apply:
                lock.ensure_held()
            else:
                transaction.rollback()
    print(json.dumps({"command": args.command, "name": args.name, "applied": args.apply, "counts": counts}))


if __name__ == "__main__":
    main()
