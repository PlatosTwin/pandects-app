"""`python -m etl.agent companies load`: fill `company` and `agreement_company`.

The load recomputes both tables from `agreements` and writes only the rows that
differ, so a second run changes nothing and a company keeps its company_id
while its identity_key is unchanged. It reads every agreement that is not
marked invalid. It is a dry run without `--apply`, it never issues DDL (see
etl/sql/migrations/20261229_company_entities.sql), and it writes no other table.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import gzip
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.runtime import Runtime, writer_lock
from etl.domain.company_entities import (
    CompanyEntities,
    PartyLink,
    build_company_entities,
    filing_ciks,
    sec_names_by_cik,
)
from etl.utils.schema_guards import validate_schema_name

TABLES = ("company", "agreement_company")
_BATCH = 1000

Printer = Callable[[str], None]


def missing_tables(conn: Connection, schema: str) -> list[str]:
    query = text(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = :schema AND table_name IN :names
        """
    ).bindparams(bindparam("names", expanding=True))
    found = {str(row[0]).lower() for row in conn.execute(query, {"schema": schema, "names": TABLES})}
    return [name for name in TABLES if name not in found]


def uses_sec_names(conn: Connection, schema: str) -> bool:
    """Whether stored links came from SEC's name list, so a load without it undoes them."""
    query = text(f"SELECT 1 FROM {schema}.agreement_company WHERE method = 'filer_former' LIMIT 1")
    return conn.execute(query).first() is not None


def read_entities(conn: Connection, schema: str, sec_names_path: Path | None = None) -> CompanyEntities:
    result = conn.execute(
        text(
            f"""
            SELECT agreement_uuid, target, acquirer, filing_date,
                   deal_type, deal_status, filing_company_name, filing_company_cik
            FROM {schema}.agreements
            WHERE status IS NULL OR status <> 'invalid'
            """
        )
    ).mappings()
    rows = [dict(row) for row in result]
    sec_names: dict[int, set[str]] = {}
    if sec_names_path is not None:
        opener = gzip.open if sec_names_path.suffix == ".gz" else open
        with opener(sec_names_path, "rt", encoding="latin-1") as lines:
            sec_names = sec_names_by_cik(lines, filing_ciks(rows))
        if not sec_names:
            raise ValueError(f"no name of any filer found in {sec_names_path}: not SEC's cik-lookup-data.txt?")
    return build_company_entities(rows, sec_names)


@dataclass
class Changes:
    new_companies: list[dict[str, Any]]
    changed_companies: list[dict[str, Any]]
    removed_company_ids: list[int]
    # Keys of links that are gone or differ, then the links to write.
    removed_links: list[dict[str, Any]]
    new_links: list[PartyLink]

    def counts(self) -> dict[str, int]:
        return {
            "companies_added": len(self.new_companies),
            "companies_changed": len(self.changed_companies),
            "companies_removed": len(self.removed_company_ids),
            "links_removed": len(self.removed_links),
            "links_added": len(self.new_links),
        }


def plan_changes(conn: Connection, schema: str, entities: CompanyEntities) -> Changes:
    stored = {
        str(row["identity_key"]): row
        for row in conn.execute(
            text(f"SELECT company_id, identity_key, name, cik, is_shared_name FROM {schema}.company")
        ).mappings()
    }
    new: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    for key, company in entities.companies.items():
        values = {
            "identity_key": key,
            "name": company.name,
            "cik": company.cik,
            "is_shared_name": int(company.is_shared_name),
        }
        row = stored.get(key)
        if row is None:
            new.append(values)
        elif (row["name"], row["cik"], int(row["is_shared_name"])) != (
            company.name,
            company.cik,
            int(company.is_shared_name),
        ):
            changed.append(values)
    removed_ids = sorted(int(row["company_id"]) for key, row in stored.items() if key not in entities.companies)

    key_of_id = {int(row["company_id"]): key for key, row in stored.items()}
    stored_links = {
        (str(row["agreement_uuid"]), str(row["side"]), int(row["position"])): (
            row["raw_name"],
            key_of_id.get(int(row["company_id"])),
            row["method"],
            row["filer_cik"],
            row["filer_name"],
        )
        for row in conn.execute(
            text(
                f"""
                SELECT agreement_uuid, side, position, raw_name, company_id, method, filer_cik, filer_name
                FROM {schema}.agreement_company
                """
            )
        ).mappings()
    }
    wanted = {(link.agreement_uuid, str(link.side), link.position): link for link in entities.links}
    new_links = [
        link
        for key, link in wanted.items()
        if stored_links.get(key)
        != (link.raw_name, link.identity_key, link.method, link.filer_cik, link.filer_name)
    ]
    rewritten = {(link.agreement_uuid, str(link.side), link.position) for link in new_links}
    removed_links = [
        {"agreement_uuid": key[0], "side": key[1], "position": key[2]}
        for key in stored_links
        if key not in wanted or key in rewritten
    ]
    return Changes(new, changed, removed_ids, removed_links, new_links)


def _batches(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    return [rows[start : start + _BATCH] for start in range(0, len(rows), _BATCH)]


def apply_changes(conn: Connection, schema: str, changes: Changes) -> None:
    """Write one plan. The caller holds the transaction."""
    for batch in _batches(changes.new_companies):
        _ = conn.execute(
            text(
                f"""
                INSERT INTO {schema}.company (identity_key, name, cik, is_shared_name)
                VALUES (:identity_key, :name, :cik, :is_shared_name)
                """
            ),
            batch,
        )
    for batch in _batches(changes.changed_companies):
        _ = conn.execute(
            text(
                f"""
                UPDATE {schema}.company
                SET name = :name, cik = :cik, is_shared_name = :is_shared_name
                WHERE identity_key = :identity_key
                """
            ),
            batch,
        )
    for batch in _batches(changes.removed_links):
        _ = conn.execute(
            text(
                f"""
                DELETE FROM {schema}.agreement_company
                WHERE agreement_uuid = :agreement_uuid AND side = :side AND position = :position
                """
            ),
            batch,
        )
    ids = {
        str(row[1]): int(row[0])
        for row in conn.execute(text(f"SELECT company_id, identity_key FROM {schema}.company"))
    }
    rows: list[dict[str, Any]] = [
        {
            "agreement_uuid": link.agreement_uuid,
            "side": link.side,
            "position": link.position,
            "raw_name": link.raw_name,
            "company_id": ids[link.identity_key],
            "method": link.method,
            "filer_cik": link.filer_cik,
            "filer_name": link.filer_name,
        }
        for link in changes.new_links
    ]
    for batch in _batches(rows):
        _ = conn.execute(
            text(
                f"""
                INSERT INTO {schema}.agreement_company
                    (agreement_uuid, side, position, raw_name, company_id, method, filer_cik, filer_name)
                VALUES
                    (:agreement_uuid, :side, :position, :raw_name, :company_id, :method, :filer_cik, :filer_name)
                """
            ),
            batch,
        )
    for batch in _batches([{"company_id": company_id} for company_id in changes.removed_company_ids]):
        _ = conn.execute(text(f"DELETE FROM {schema}.company WHERE company_id = :company_id"), batch)


def _summary(entities: CompanyEntities) -> dict[str, Any]:
    companies = entities.companies.values()
    return {
        "companies": len(entities.companies),
        "companies_with_cik": sum(company.cik is not None for company in companies),
        "shared_name_rows": sum(company.is_shared_name for company in companies),
        "links": len(entities.links),
        "links_by_method": dict(sorted(Counter(link.method for link in entities.links).items())),
        "skipped_names": len(entities.skipped),
    }


def run_load(
    runtime: Runtime,
    *,
    dry_run: bool,
    wait_lock_seconds: int = 0,
    sec_names_path: Path | None = None,
    emit: Printer,
) -> dict[str, Any]:
    schema = validate_schema_name(runtime.db.database)
    engine = runtime.db.get_engine()
    emit("PROGRESS companies_load 0/2 reading agreements")
    with engine.connect() as conn:
        missing = missing_tables(conn, schema)
        if missing and not dry_run:
            raise RuntimeError(
                f"missing tables {', '.join(missing)}: apply etl/sql/migrations/20261229_company_entities.sql"
            )
        if not missing and not dry_run and sec_names_path is None and uses_sec_names(conn, schema):
            raise RuntimeError(
                "stored links use SEC's name list: pass --sec-names, or this load would undo them"
            )
        entities = read_entities(conn, schema, sec_names_path)
        changes = None if missing else plan_changes(conn, schema, entities)
    result: dict[str, Any] = {"command": "companies load", "dry_run": dry_run, **_summary(entities)}
    if missing:
        result["missing_tables"] = missing
    if changes is not None:
        result["changes"] = changes.counts()
    emit("PROGRESS companies_load 1/2 computed")
    if dry_run:
        return result

    with writer_lock(runtime.db, holder="companies_load", wait_seconds=wait_lock_seconds) as lock:
        with engine.begin() as conn:
            # Read and planned again under the lock: another step may have written since.
            changes = plan_changes(conn, schema, read_entities(conn, schema, sec_names_path))
            lock.ensure_held()
            apply_changes(conn, schema, changes)
    result["changes"] = changes.counts()
    emit("PROGRESS companies_load 2/2 written")
    return result
