# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection
from sqlalchemy import inspect

from etl.domain.g_sections import parse_section_standard_ids
from etl.utils.section_text_search import prune_section_text_search
from etl.utils.sql_dialect import qualified_table


# The columns each search row copies from its agreement. The insert, the column
# check and the drift check all read these lists, so they cannot differ.
AGREEMENT_COLUMNS: tuple[str, ...] = (
    "filing_date",
    "prob_filing",
    "filing_company_name",
    "filing_company_cik",
    "form_type",
    "exhibit_type",
    "target",
    "acquirer",
    "transaction_price_total",
    "transaction_price_stock",
    "transaction_price_cash",
    "transaction_price_assets",
    "transaction_price_rollover",
    "transaction_price_buyer_owned",
    "transaction_consideration",
    "target_type",
    "acquirer_type",
    "target_counsel",
    "acquirer_counsel",
    "target_industry",
    "acquirer_industry",
    "announce_date",
    "close_date",
    "deal_status",
    "attitude",
    "deal_type",
    "purpose",
    "target_pe",
    "acquirer_pe",
    "verified",
    "url",
)
# Search column -> the `sections` column it copies.
SECTION_COLUMNS: dict[str, str] = {
    "section_standard_ids": "section_standard_id",
    "article_title": "article_title",
    "section_title": "section_title",
}
MISSING_ROWS = "missing_rows"
EXTRA_ROWS = "extra_rows"
WRONG_AGREEMENT = "agreement_uuid"


def _search_columns() -> list[str]:
    return ["section_uuid", "agreement_uuid", *AGREEMENT_COLUMNS, *SECTION_COLUMNS]


def _served_sections_from_sql(schema: str) -> str:
    """The sections that belong in the search table, as `s` with `a` and `x` joined."""
    return f"""
        FROM {qualified_table(schema, "sections")} s
        JOIN {qualified_table(schema, "agreements")} a
            ON a.agreement_uuid = s.agreement_uuid
        JOIN {qualified_table(schema, "xml")} x
            ON x.agreement_uuid = s.agreement_uuid
           AND x.version = s.xml_version
           AND x.latest = 1
           -- Same rule as the backend's xml_latest_ok_filter(): only a validated
           -- latest XML is served. A NULL status means not validated yet.
           AND x.status = 'verified'
    """


def _assert_latest_sections_search_columns(conn: Connection, schema: str) -> None:
    inspector = inspect(conn)
    table_schema = schema or None
    existing_columns = {
        str(column["name"])
        for column in inspector.get_columns("latest_sections_search", schema=table_schema)
    }
    missing = [column for column in _search_columns() if column not in existing_columns]
    if missing:
        missing_csv = ", ".join(missing)
        table = qualified_table(schema, "latest_sections_search")
        raise RuntimeError(
            f"{table} is missing required columns: {missing_csv}. "
            + "Apply the latest schema migration before refreshing latest_sections_search."
        )


def refresh_latest_sections_search(
    conn: Connection,
    schema: str,
    agreement_uuids: Sequence[str],
) -> int:
    target_uuids = tuple(sorted({agreement_uuid for agreement_uuid in agreement_uuids if agreement_uuid}))
    if not target_uuids:
        return 0

    _assert_latest_sections_search_columns(conn, schema)

    latest_sections_search_table = qualified_table(schema, "latest_sections_search")
    latest_sections_search_standard_ids_table = qualified_table(
        schema,
        "latest_sections_search_standard_ids",
    )
    delete_sql = text(
        f"""
        DELETE FROM {latest_sections_search_table}
        WHERE agreement_uuid IN :agreement_uuids
        """
    ).bindparams(bindparam("agreement_uuids", expanding=True))
    _ = conn.execute(delete_sql, {"agreement_uuids": target_uuids})

    delete_standard_ids_sql = text(
        f"""
        DELETE FROM {latest_sections_search_standard_ids_table}
        WHERE agreement_uuid IN :agreement_uuids
        """
    ).bindparams(bindparam("agreement_uuids", expanding=True))
    _ = conn.execute(delete_standard_ids_sql, {"agreement_uuids": target_uuids})

    source_columns = [
        "s.section_uuid",
        "s.agreement_uuid",
        *(f"a.{column}" for column in AGREEMENT_COLUMNS),
        *(f"s.{column}" for column in SECTION_COLUMNS.values()),
    ]
    insert_sql = text(
        f"""
        INSERT INTO {latest_sections_search_table} ({", ".join(_search_columns())})
        SELECT {", ".join(source_columns)}
        {_served_sections_from_sql(schema)}
        WHERE s.agreement_uuid IN :agreement_uuids
        """
    ).bindparams(bindparam("agreement_uuids", expanding=True))
    result = conn.execute(insert_sql, {"agreement_uuids": target_uuids})

    standard_id_source_rows = conn.execute(
        text(
            f"""
            SELECT section_uuid, agreement_uuid, section_standard_ids
            FROM {latest_sections_search_table}
            WHERE agreement_uuid IN :agreement_uuids
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True)),
        {"agreement_uuids": target_uuids},
    ).mappings()

    standard_id_rows: list[dict[str, str]] = []
    for row in standard_id_source_rows:
        section_uuid = str(row["section_uuid"])
        agreement_uuid = str(row["agreement_uuid"])
        for standard_id in parse_section_standard_ids(row["section_standard_ids"]):
            standard_id_rows.append(
                {
                    "standard_id": standard_id,
                    "section_uuid": section_uuid,
                    "agreement_uuid": agreement_uuid,
                }
            )

    if standard_id_rows:
        _ = conn.execute(
            text(
                f"""
                INSERT INTO {latest_sections_search_standard_ids_table} (
                    standard_id,
                    section_uuid,
                    agreement_uuid
                ) VALUES (
                    :standard_id,
                    :section_uuid,
                    :agreement_uuid
                )
                """
            ),
            standard_id_rows,
        )
    _ = prune_section_text_search(conn, schema, target_uuids)
    return int(result.rowcount or 0)


def find_unlisted_industry_codes(conn: Connection, schema: str) -> dict[str, list[str]]:
    """Agreements with search rows whose industry code is not in the public catalog tables.

    Maps each agreement uuid to those codes. The site has no name for such a code, and a
    filter on the right industry misses the agreement.
    """
    catalog = {
        str(code)
        for code in conn.execute(
            text(
                f"""
                SELECT sector_code FROM {qualified_table(schema, "naics_sectors")}
                UNION
                SELECT sub_sector_code FROM {qualified_table(schema, "naics_sub_sectors")}
                """
            )
        ).scalars()
    }
    rows = conn.execute(
        text(
            f"""
            SELECT a.agreement_uuid, a.target_industry, a.acquirer_industry
            FROM {qualified_table(schema, "agreements")} a
            WHERE (a.target_industry IS NOT NULL OR a.acquirer_industry IS NOT NULL)
              AND EXISTS (
                SELECT 1 FROM {qualified_table(schema, "latest_sections_search")} l
                WHERE l.agreement_uuid = a.agreement_uuid
              )
            """
        )
    )
    unlisted = {
        str(uuid): sorted({str(code) for code in codes if code is not None} - catalog) for uuid, *codes in rows
    }
    return {uuid: codes for uuid, codes in sorted(unlisted.items()) if codes}


def find_search_row_drift(conn: Connection, schema: str) -> dict[str, list[str]]:
    """Agreements whose search rows differ from what a refresh would write now.

    Maps each agreement uuid to the columns that differ, plus `missing_rows` when a
    served section has no search row, `extra_rows` when a search row has no served
    section, and `agreement_uuid` when the row of a section names another agreement.
    Read only. A correction written with plain SQL to `agreements` or
    `sections` does not reach the search table, and this finds it.

    It does not compare `latest_sections_search_standard_ids`.
    """
    _assert_latest_sections_search_columns(conn, schema)
    search_table = qualified_table(schema, "latest_sections_search")
    served_sections = _served_sections_from_sql(schema)
    pairs = [(column, f"a.{column}") for column in AGREEMENT_COLUMNS]
    pairs += [(column, f"s.{source}") for column, source in SECTION_COLUMNS.items()]
    differs = {
        column: _differs_expression(conn.dialect.name, f"l.{column}", source) for column, source in pairs
    }
    drift: dict[str, list[str]] = {}

    changed_rows = conn.execute(
        text(
            f"""
            SELECT
                s.agreement_uuid AS agreement_uuid,
                MAX(CASE WHEN l.agreement_uuid <> s.agreement_uuid THEN 1 ELSE 0 END) AS wrong_agreement,
                {", ".join(f"MAX(CASE WHEN {sql} THEN 1 ELSE 0 END) AS d_{column}" for column, sql in differs.items())}
            {served_sections}
            JOIN {search_table} l
                ON l.section_uuid = s.section_uuid
            WHERE {" OR ".join(differs.values())}
               OR l.agreement_uuid <> s.agreement_uuid
            GROUP BY s.agreement_uuid
            """
        )
    ).mappings()
    for row in changed_rows:
        columns = [column for column in differs if row[f"d_{column}"]]
        drift[str(row["agreement_uuid"])] = [WRONG_AGREEMENT, *columns] if row["wrong_agreement"] else columns

    missing = conn.execute(
        text(
            f"""
            SELECT DISTINCT s.agreement_uuid
            {served_sections}
            LEFT JOIN {search_table} l
                ON l.section_uuid = s.section_uuid
            WHERE l.section_uuid IS NULL
            """
        )
    ).scalars()
    for agreement_uuid in missing:
        drift.setdefault(str(agreement_uuid), []).append(MISSING_ROWS)

    extra = conn.execute(
        text(
            f"""
            SELECT DISTINCT l.agreement_uuid
            FROM {search_table} l
            LEFT JOIN (
                SELECT s.section_uuid, s.agreement_uuid
                {served_sections}
            ) served
                ON served.section_uuid = l.section_uuid
               AND served.agreement_uuid = l.agreement_uuid
            WHERE served.section_uuid IS NULL
            """
        )
    ).scalars()
    for agreement_uuid in extra:
        drift.setdefault(str(agreement_uuid), []).append(EXTRA_ROWS)

    return dict(sorted(drift.items()))


def delete_wrong_agreement_rows(conn: Connection, schema: str) -> int:
    """Delete search and label rows that name another agreement than their section does.

    A refresh deletes by agreement. Such a row would survive the refresh of the right
    agreement, and the insert would then fail on the primary key.
    """
    sections_table = qualified_table(schema, "sections")
    deleted = 0
    for table_name in ("latest_sections_search_standard_ids", "latest_sections_search"):
        table = qualified_table(schema, table_name)
        result = conn.execute(
            text(
                f"""
                DELETE FROM {table}
                WHERE EXISTS (
                    SELECT 1
                    FROM {sections_table} s
                    WHERE s.section_uuid = {table}.section_uuid
                      AND s.agreement_uuid <> {table}.agreement_uuid
                )
                """
            )
        )
        deleted = int(result.rowcount or 0)
    return deleted


def _differs_expression(dialect_name: str, left: str, right: str) -> str:
    """True when two values differ, with NULL equal to NULL.

    `BINARY` because the tables' collation ignores case and accents, and a corrected
    name may differ only in those.
    """
    if dialect_name == "sqlite":
        return f"{left} IS NOT {right}"
    return f"NOT (BINARY {left} <=> BINARY {right})"
