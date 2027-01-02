"""`python -m etl.agent taxonomy publish`: put the taxonomy into the tables that the site reads.

The site, the API and the MCP tools read `taxonomy_l1..l3`,
`tax_clause_taxonomy_l1..l3`, `sections.section_standard_id`, the two
`latest_sections_search*` tables, `clauses` and `tax_clause_assignments`. This
command fills them from `taxonomy_nodes` and `section_taxonomy_labels`. The
switch reaches the site with the next restore of production from a dump.

Steps, in order:

1. `backup`: on the first run, copy the legacy values into
   `legacy_taxonomy_bak_20261226_*` tables. Each copy is built under another
   name and renamed when it is complete, so a table with the final name is
   always whole. An existing backup is never written again.
2. `columns`: run etl/sql/migrations/20261226_served_taxonomy_columns.sql when a
   column is still too narrow.
3. `levels`: refill the six level tables in one transaction.
4. `sections`: in batches of agreements, one transaction each: the section ids,
   both search tables, the tax clauses and their ids.
5. `xml`: the `standardId` attributes of the latest XML, in parallel processes.
6. `summary`: rebuild the summary tables.
7. `verify`: count rows that are still legacy or do not agree, and labeled
   agreements with no search ids. Each count must be 0.

Every step changes only rows that differ, so a run that stopped is run again
from the start, and a second run changes nothing. After new labels are loaded,
run it again. The command is a dry run without `--apply`.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection, Engine

from etl.agent.runtime import (
    ETL_ROOT,
    Runtime,
    WriterLock,
    WriterLockLost,
    build_logger,
    db_resource_from_env,
    run_with_lock_retry,
    writer_lock,
)
from etl.agent.taxonomy import missing_tables, missing_tables_message
from etl.utils.served_taxonomy import (
    backup_xml_standard_ids,
    refresh_section_and_search_ids,
    refresh_tax_clauses,
    refresh_xml_standard_ids,
)
from etl.utils.summary_data import (
    _summary_eligible_agreement_where_sql,  # pyright: ignore[reportPrivateUsage]
    refresh_summary_data,
)

COLUMNS_MIGRATION = "sql/migrations/20261226_served_taxonomy_columns.sql"
BACKUP_PREFIX = "legacy_taxonomy_bak_20261226_"
# MariaDB allows 64 characters in a table name, and the longest backup name uses all of them.
PARTIAL_PREFIX = "legacy_taxonomy_bak_partial_"
LEVEL_TABLES = {
    "ma": ("taxonomy_l1", "taxonomy_l2", "taxonomy_l3"),
    "tax": ("tax_clause_taxonomy_l1", "tax_clause_taxonomy_l2", "tax_clause_taxonomy_l3"),
}
FULL_COPIES = (
    *LEVEL_TABLES["ma"],
    *LEVEL_TABLES["tax"],
    "clauses",
    "tax_clause_assignments",
    "latest_sections_search_standard_ids",
)
BACKUP_TABLES = (*FULL_COPIES, "sections", "xml")
MIN_ID_LENGTH = 64
MIN_LIST_LENGTH = 2048
MAX_LABEL_LENGTH = 128
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
SECTION_BATCH = 100
XML_BATCH = 25
DEFAULT_WORKERS = 6

Printer = Callable[[str], None]
XmlMode = Literal["backup", "write"]


# --- checks and plans ---------------------------------------------------------------------


def check_local(runtime: Runtime, conn: Connection) -> None:
    """Refuse a database that is not the maintainer's local one.

    A tunnel to production also listens on 127.0.0.1, so the host name is not
    enough. Production has no `pages` table: only the ETL's own database does.
    """
    if runtime.db.host.strip().lower() not in LOCAL_HOSTS:
        raise ValueError(f"taxonomy publish writes to a local database only, not to {runtime.db.host!r}")
    pages = conn.execute(
        text("SELECT COUNT(*) FROM information_schema.TABLES WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = 'pages'"),
        {"schema": runtime.db.database},
    ).scalar()
    if not pages:
        raise ValueError(
            f"{runtime.db.database} has no `pages` table, so it is not the ETL's database (a tunnel to production?)"
        )


def plan_levels(nodes: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, str | None]]]:
    """The rows of the six level tables: each node by its depth below its branch."""
    by_id = {str(n["node_id"]): n for n in nodes}
    rows: dict[str, list[dict[str, str | None]]] = {t: [] for tables in LEVEL_TABLES.values() for t in tables}
    for node_id, node in by_id.items():
        pack = str(node["pack"])
        depth = 0
        parent = node["nav_parent"]
        while parent is not None:
            depth += 1
            if parent not in by_id:
                raise ValueError(f"taxonomy node {node_id}: its parent {parent} is not in taxonomy_nodes")
            if depth >= len(LEVEL_TABLES[pack]):
                raise ValueError(f"taxonomy node {node_id} is more than {len(LEVEL_TABLES[pack])} levels deep")
            parent = by_id[parent]["nav_parent"]
        if len(node_id) > MIN_ID_LENGTH or len(str(node["label"])) > MAX_LABEL_LENGTH:
            raise ValueError(f"taxonomy node {node_id}: its id or label is wider than the level tables")
        rows[LEVEL_TABLES[pack][depth]].append(
            {"standard_id": node_id, "label": str(node["label"]), "parent_id": node["nav_parent"]}
        )
    return rows


def _nodes(conn: Connection, schema: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        text(f"SELECT node_id, pack, label, nav_parent FROM {schema}.taxonomy_nodes ORDER BY pack, sort_order, node_id")
    ).mappings().fetchall()
    return [dict(r) for r in rows]


def _unknown_concepts(conn: Connection, schema: str) -> list[str]:
    rows = conn.execute(
        text(
            f"""
            SELECT DISTINCT l.concept_id
            FROM {schema}.section_taxonomy_labels l
            LEFT JOIN {schema}.taxonomy_nodes n
              ON n.node_id = l.concept_id
            WHERE n.node_id IS NULL
              AND l.superseded_by IS NULL
            """
        )
    ).scalars().all()
    return sorted(str(r) for r in rows)


def _agreements(conn: Connection, schema: str, limit: int | None) -> list[str]:
    """Every agreement that holds a row this command may change."""
    rows = conn.execute(
        text(
            f"""
            SELECT agreement_uuid FROM {schema}.sections
            UNION SELECT agreement_uuid FROM {schema}.latest_sections_search
            UNION SELECT agreement_uuid FROM {schema}.latest_sections_search_standard_ids
            UNION SELECT agreement_uuid FROM {schema}.clauses
            UNION SELECT agreement_uuid FROM {schema}.xml WHERE latest = 1
            """
        )
    ).scalars().all()
    uuids = sorted(str(r) for r in rows)
    return uuids if limit is None else uuids[:limit]


def _narrow_columns(conn: Connection, schema: str) -> list[str]:
    rows = conn.execute(
        text(
            """
            SELECT TABLE_NAME, COLUMN_NAME, CHARACTER_MAXIMUM_LENGTH AS width
            FROM information_schema.COLUMNS
            WHERE TABLE_SCHEMA = :schema
              AND (
                  (TABLE_NAME IN :levels AND COLUMN_NAME IN ('standard_id', 'parent_id'))
                  OR (TABLE_NAME = 'latest_sections_search' AND COLUMN_NAME = 'section_standard_ids')
              )
            """
        ).bindparams(bindparam("levels", expanding=True)),
        {"schema": schema, "levels": LEVEL_TABLES["ma"] + LEVEL_TABLES["tax"]},
    ).mappings().fetchall()
    return sorted(
        f"{r['TABLE_NAME']}.{r['COLUMN_NAME']}"
        for r in rows
        if int(r["width"]) < (MIN_LIST_LENGTH if r["TABLE_NAME"] == "latest_sections_search" else MIN_ID_LENGTH)
    )


def _existing_backups(conn: Connection, schema: str) -> set[str]:
    names = {BACKUP_PREFIX + t: t for t in BACKUP_TABLES}
    rows = conn.execute(
        text(
            "SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA = :schema AND TABLE_NAME IN :backups"
        ).bindparams(bindparam("backups", expanding=True)),
        {"schema": schema, "backups": tuple(names)},
    ).scalars().all()
    return {names[str(r)] for r in rows}


def _is_published(conn: Connection, schema: str) -> bool:
    """True when taxonomy_l1 already holds ids of the packs, so no legacy value is left to back up."""
    found = conn.execute(
        text(
            f"SELECT COUNT(*) FROM {schema}.taxonomy_l1 l JOIN {schema}.taxonomy_nodes n ON n.node_id = l.standard_id"
        )
    ).scalar()
    return bool(found)


def _label_counts(conn: Connection, schema: str, uuids: Sequence[str]) -> dict[str, int]:
    """What the labels give, for the agreements in scope: the numbers that a dry run reports."""
    totals: Counter[str] = Counter()
    query = text(
        f"""
        SELECT COUNT(DISTINCT l.agreement_uuid) AS labeled_agreements,
               COUNT(DISTINCT CASE WHEN n.pack = 'ma' THEN l.section_uuid END) AS sections_with_ids,
               COUNT(DISTINCT CASE WHEN n.pack = 'ma' THEN CONCAT(l.section_uuid, l.concept_id) END) AS section_ids,
               COUNT(DISTINCT CASE WHEN n.pack = 'tax' THEN l.section_uuid END) AS sections_with_tax_ids
        FROM {schema}.section_taxonomy_labels l
        JOIN {schema}.taxonomy_nodes n
          ON n.node_id = l.concept_id
        JOIN {schema}.sections s
          ON s.section_uuid = l.section_uuid
         AND s.agreement_uuid = l.agreement_uuid
        WHERE l.agreement_uuid IN :auuids
          AND l.superseded_by IS NULL
        """
    ).bindparams(bindparam("auuids", expanding=True))
    for batch in _batches(uuids, SECTION_BATCH):
        for row in conn.execute(query, {"auuids": tuple(batch)}).mappings().fetchall():
            totals.update({str(k): int(v or 0) for k, v in dict(row).items()})
    return dict(totals)


# --- writes -------------------------------------------------------------------------------


def migration_statements(path: Path) -> list[str]:
    sql = re.sub(r"^\s*--.*$", "", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return [statement.strip() for statement in sql.split(";") if statement.strip()]


def _backup_table(engine: Engine, schema: str, table: str, fill: Callable[[str], None] | None = None) -> None:
    """Build the copy under a partial name, then rename it. The caller checked that no backup exists."""
    partial, final = PARTIAL_PREFIX + table, BACKUP_PREFIX + table
    with engine.begin() as conn:
        _ = conn.execute(text(f"DROP TABLE IF EXISTS {schema}.{partial}"))
        if table in FULL_COPIES:
            _ = conn.execute(text(f"CREATE TABLE {schema}.{partial} LIKE {schema}.{table}"))
        elif table == "sections":
            _ = conn.execute(
                text(
                    f"""
                    CREATE TABLE {schema}.{partial} (PRIMARY KEY (section_uuid))
                    SELECT section_uuid, section_standard_id, section_standard_id_gold_label, gold_label_model
                    FROM {schema}.sections
                    WHERE section_standard_id IS NOT NULL
                       OR section_standard_id_gold_label IS NOT NULL
                       OR gold_label_model IS NOT NULL
                    """
                )
            )
        else:
            _ = conn.execute(
                text(
                    f"""
                    CREATE TABLE {schema}.{partial} (
                        agreement_uuid CHAR(36) NOT NULL,
                        version INT NOT NULL,
                        standard_ids LONGTEXT NOT NULL,
                        PRIMARY KEY (agreement_uuid, version)
                    ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                    """
                )
            )
    if table in FULL_COPIES:
        with engine.begin() as conn:
            _ = conn.execute(text(f"INSERT INTO {schema}.{partial} SELECT * FROM {schema}.{table}"))
    if fill is not None:
        fill(partial)
    with engine.begin() as conn:
        _ = conn.execute(text(f"RENAME TABLE {schema}.{partial} TO {schema}.{final}"))


def _write_levels(conn: Connection, schema: str, levels: dict[str, list[dict[str, str | None]]]) -> list[str]:
    """Refill each level table that differs from the packs. DELETE, not TRUNCATE: it can roll back."""
    changed: list[str] = []
    for table, rows in levels.items():
        has_parent = not table.endswith("_l1") or table == "taxonomy_l1"
        columns = ("standard_id", "label", "parent_id") if has_parent else ("standard_id", "label")
        stored = {
            tuple(row[c] for c in columns)
            for row in conn.execute(text(f"SELECT {', '.join(columns)} FROM {schema}.{table}")).mappings().fetchall()
        }
        if stored == {tuple(row[c] for c in columns) for row in rows}:
            continue
        _ = conn.execute(text(f"DELETE FROM {schema}.{table}"))
        _ = conn.execute(
            text(
                f"INSERT INTO {schema}.{table} ({', '.join(columns)}) VALUES ({', '.join(':' + c for c in columns)})"
            ),
            [{c: row[c] for c in columns} for row in rows],
        )
        changed.append(table)
    return changed


def _verify(conn: Connection, schema: str) -> dict[str, int]:
    """Rows that a full run must not leave behind. Each count must be 0."""
    checks = {
        "search_ids_not_in_taxonomy": f"""
            SELECT COUNT(*) FROM {schema}.latest_sections_search_standard_ids i
            LEFT JOIN {schema}.taxonomy_nodes n ON n.node_id = i.standard_id AND n.pack = 'ma'
            WHERE n.node_id IS NULL""",
        "tax_ids_not_in_taxonomy": f"""
            SELECT COUNT(*) FROM {schema}.tax_clause_assignments a
            LEFT JOIN {schema}.taxonomy_nodes n ON n.node_id = a.standard_id AND n.pack = 'tax'
            WHERE n.node_id IS NULL""",
        "tax_ids_without_a_clause": f"""
            SELECT COUNT(*) FROM {schema}.tax_clause_assignments a
            LEFT JOIN {schema}.clauses c ON c.clause_uuid = a.clause_uuid
            WHERE c.clause_uuid IS NULL""",
        "sections_with_a_gold_label": f"""
            SELECT COUNT(*) FROM {schema}.sections WHERE section_standard_id_gold_label IS NOT NULL""",
        "search_rows_that_differ_from_sections": f"""
            SELECT COUNT(*) FROM {schema}.latest_sections_search lss
            JOIN {schema}.sections s ON s.section_uuid = lss.section_uuid
            WHERE NOT (lss.section_standard_ids <=> s.section_standard_id)""",
        "search_rows_with_ids_but_no_id_row": f"""
            SELECT COUNT(*) FROM {schema}.latest_sections_search lss
            LEFT JOIN {schema}.latest_sections_search_standard_ids i ON i.section_uuid = lss.section_uuid
            WHERE lss.section_standard_ids IS NOT NULL AND i.section_uuid IS NULL""",
        # The API says "no tax clauses" only for a record with `ma.*` ids here.
        "labeled_agreements_without_search_ids": f"""
            SELECT COUNT(*) FROM {schema}.taxonomy_labeled_agreements t
            WHERE EXISTS (
                SELECT 1 FROM {schema}.latest_sections_search lss WHERE lss.agreement_uuid = t.agreement_uuid
            )
              AND NOT EXISTS (
                SELECT 1 FROM {schema}.latest_sections_search_standard_ids i
                WHERE i.agreement_uuid = t.agreement_uuid
            )""",
        # Counts the sections that the overview counts: a retired agreement or an old
        # XML version can keep sections with ids, and the site serves none of them.
        "summary_sections_that_differ": f"""
            SELECT ABS(
                (SELECT COALESCE(SUM(taxonomy_covered_sections), 0) FROM {schema}.agreement_overview_summary)
                - (
                    SELECT COUNT(*) FROM {schema}.sections s
                    JOIN {schema}.xml x
                      ON x.agreement_uuid = s.agreement_uuid
                     AND x.version = s.xml_version
                     AND x.latest = 1
                     AND x.status = 'verified'
                    JOIN {schema}.agreements a ON a.agreement_uuid = s.agreement_uuid
                    WHERE s.section_standard_id IS NOT NULL
                      AND {_summary_eligible_agreement_where_sql(alias='a')}
                )
            )""",
        "latest_xml_with_a_legacy_id": f"""
            SELECT COUNT(*) FROM {schema}.xml
            WHERE latest = 1 AND xml REGEXP 'standardId="\\\\[&quot;(?!ma[.])'""",
    }
    return {name: int(conn.execute(text(sql)).scalar() or 0) for name, sql in checks.items()}


# --- the XML process pool -----------------------------------------------------------------

_worker_engine: Engine | None = None


def _xml_batch(engine: Engine, schema: str, uuids: Sequence[str], mode: XmlMode, table: str) -> int:
    def run() -> int:
        with engine.begin() as conn:
            if mode == "backup":
                return backup_xml_standard_ids(conn, schema, uuids, table)
            return refresh_xml_standard_ids(conn, schema, uuids)

    return run_with_lock_retry(run, log=build_logger(quiet=True), what=f"taxonomy_publish xml {mode}")


def _xml_worker(schema: str, uuids: list[str], mode: XmlMode, table: str) -> int:
    """One batch in a child process. The child builds its own engine from the MARIADB_* settings."""
    global _worker_engine
    if _worker_engine is None:
        db = db_resource_from_env()
        if db.database != schema:
            raise RuntimeError(f"the worker's database is {db.database}, not {schema}")
        _worker_engine = db.get_engine()
    return _xml_batch(_worker_engine, schema, uuids, mode, table)


def _run_xml(
    runtime: Runtime,
    lock: WriterLock,
    uuids: Sequence[str],
    *,
    mode: XmlMode,
    workers: int,
    emit: Printer,
    table: str = "",
) -> int:
    schema = runtime.db.database
    phase = "taxonomy_publish.xml_backup" if mode == "backup" else "taxonomy_publish.xml"
    batches = _batches(uuids, XML_BATCH)
    done = rows = 0
    emit(f"PROGRESS {phase} 0/{len(uuids)}")
    if workers <= 1:
        engine = runtime.db.get_engine()
        for batch in batches:
            lock.ensure_held()
            rows += _xml_batch(engine, schema, batch, mode, table)
            done += len(batch)
            emit(f"PROGRESS {phase} {done}/{len(uuids)} rows={rows}")
        return rows
    with ProcessPoolExecutor(max_workers=workers) as pool:
        waiting: dict[Future[int], int] = {}
        source = iter(batches)
        try:
            while True:
                for batch in _take(source, workers * 2 - len(waiting)):
                    waiting[pool.submit(_xml_worker, schema, batch, mode, table)] = len(batch)
                if not waiting:
                    return rows
                lock.ensure_held()
                finished, _ = wait(waiting, return_when=FIRST_COMPLETED)
                for future in finished:
                    done += waiting.pop(future)
                    rows += future.result()
                emit(f"PROGRESS {phase} {done}/{len(uuids)} rows={rows}")
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise


def _take(source: Iterator[list[str]], count: int) -> Iterable[list[str]]:
    for _ in range(count):
        batch = next(source, None)
        if batch is None:
            return
        yield batch


def _batches(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


# --- the command --------------------------------------------------------------------------


def run_publish(
    runtime: Runtime,
    *,
    dry_run: bool,
    limit_agreements: int | None = None,
    wait_lock_seconds: int = 0,
    workers: int = DEFAULT_WORKERS,
    emit: Printer,
) -> tuple[dict[str, Any], bool, bool]:
    """Returns (result, ok, aborted)."""
    if limit_agreements is not None and limit_agreements < 1:
        raise ValueError("--limit-agreements must be 1 or more")
    schema = runtime.db.database
    engine = runtime.db.get_engine()
    with engine.connect() as conn:
        check_local(runtime, conn)
        missing = missing_tables(conn, schema)
        if missing:
            raise RuntimeError(missing_tables_message(missing))
        nodes = _nodes(conn, schema)
        if not nodes:
            raise RuntimeError("taxonomy_nodes is empty: run `taxonomy load --apply` first")
        levels = plan_levels(nodes)
        unknown = _unknown_concepts(conn, schema)
        if unknown:
            raise RuntimeError(f"labels name {len(unknown)} concepts that are not in taxonomy_nodes: {unknown[:5]}")
        uuids = _agreements(conn, schema, limit_agreements)
        narrow = _narrow_columns(conn, schema)
        backups = _existing_backups(conn, schema)
        published = _is_published(conn, schema)
        counts = _label_counts(conn, schema, uuids)
    owed_backups = [] if published else [t for t in BACKUP_TABLES if t not in backups]
    result: dict[str, Any] = {
        "command": "taxonomy publish",
        "dry_run": dry_run,
        "database": schema,
        "partial": limit_agreements is not None,
        "already_published": published,
        "agreements": len(uuids),
        "levels": {table: len(rows) for table, rows in levels.items()},
        "labels": counts,
        "narrow_columns": narrow,
        "backups_present": sorted(BACKUP_PREFIX + t for t in backups),
    }
    batches = _batches(uuids, SECTION_BATCH)
    clause_totals: Counter[str] = Counter()

    if dry_run:
        result["would_back_up"] = [BACKUP_PREFIX + t for t in owed_backups]
        emit(f"PROGRESS taxonomy_publish.sections 0/{len(uuids)} dry_run=1")
        done = 0
        with engine.connect() as conn:
            for batch in batches:
                clause_totals.update(asdict(refresh_tax_clauses(conn, schema, batch, write=False)))
                done += len(batch)
                emit(f"PROGRESS taxonomy_publish.sections {done}/{len(uuids)} dry_run=1")
        result["tax_clauses"] = {k: clause_totals[k] for k in ("clauses", "assignments", "quote_only_clauses")}
        return result, True, False

    aborted = False
    with writer_lock(runtime.db, holder="taxonomy_publish", wait_seconds=wait_lock_seconds) as lock:
        try:
            emit(f"PROGRESS taxonomy_publish.backup 0/{len(owed_backups)}")
            for index, table in enumerate(owed_backups, start=1):
                lock.ensure_held()

                def fill_xml(partial: str) -> None:
                    # Always every agreement: a backup of a part would block the backup of the rest.
                    with engine.connect() as conn:
                        everything = _agreements(conn, schema, None)
                    _ = _run_xml(
                        runtime, lock, everything, mode="backup", workers=workers, emit=emit, table=partial
                    )

                _backup_table(engine, schema, table, fill_xml if table == "xml" else None)
                emit(f"PROGRESS taxonomy_publish.backup {index}/{len(owed_backups)} {table}")
            result["backed_up"] = [BACKUP_PREFIX + t for t in owed_backups]

            if narrow:
                emit("PROGRESS taxonomy_publish.columns 0/1")
                with engine.begin() as conn:
                    for statement in migration_statements(ETL_ROOT / COLUMNS_MIGRATION):
                        _ = conn.execute(text(statement))
                emit("PROGRESS taxonomy_publish.columns 1/1")

            lock.ensure_held()
            with engine.begin() as conn:
                result["levels_changed"] = _write_levels(conn, schema, levels)
            emit(f"PROGRESS taxonomy_publish.levels {len(levels)}/{len(levels)}")

            id_totals: Counter[str] = Counter()
            done = 0
            emit(f"PROGRESS taxonomy_publish.sections 0/{len(uuids)}")
            for batch in batches:
                lock.ensure_held()

                def run(batch: list[str] = batch) -> tuple[dict[str, int], dict[str, int]]:
                    with engine.begin() as conn:
                        return (
                            asdict(refresh_section_and_search_ids(conn, schema, batch)),
                            asdict(refresh_tax_clauses(conn, schema, batch)),
                        )

                ids, clauses = run_with_lock_retry(run, log=runtime.context.log, what="taxonomy_publish sections")
                id_totals.update(ids)
                clause_totals.update(clauses)
                done += len(batch)
                emit(f"PROGRESS taxonomy_publish.sections {done}/{len(uuids)} changed={id_totals['sections_changed']}")
            result["section_ids"] = dict(id_totals)
            result["tax_clauses"] = dict(clause_totals)

            result["xml_rewritten"] = _run_xml(runtime, lock, uuids, mode="write", workers=workers, emit=emit)

            lock.ensure_held()
            emit("PROGRESS taxonomy_publish.summary 0/1")
            refresh_summary_data(None, runtime.db)
            emit("PROGRESS taxonomy_publish.summary 1/1")
        except WriterLockLost as exc:
            aborted = True
            result["aborted"] = str(exc)
    if aborted:
        return result, False, True
    if limit_agreements is not None:
        result["message"] = "partial run (--limit-agreements): run again without it, or the tables hold both taxonomies"
        return result, True, False
    with engine.connect() as conn:
        result["verify"] = _verify(conn, schema)
    emit("PROGRESS taxonomy_publish.verify 1/1")
    return result, not any(result["verify"].values()), False
