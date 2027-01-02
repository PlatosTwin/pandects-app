# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false
"""Hard-delete agreements and every row keyed on them, except KEPT_TABLES.

Every table with an `agreement_uuid` or a `page_uuid` column must be in one
of the tuples below. etl/tests/test_agreement_delete.py checks the tables
whose DDL is committed (bulk/schema_docs/pandects.dbml and the SQL files it
names) and fails when a new keyed table is in none of them.
"""

from collections.abc import Sequence

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

AGREEMENT_KEYED_DELETE_TABLES = (
    "xml_status_reasons",
    "latest_sections_search_standard_ids",
    "latest_sections_search",
    "section_text_search",
    "clauses",
    "sections",
    "xml",
    "agreement_counsel",
    "agreement_index_summary",
    "ai_repair_source_verdicts",
    "transaction_charts",
    "reader_index",
    "tx_metadata_web_failures",
    "tax_module_llm_requests",
    "pipeline_job_run_agreements",
)
# Keyed on agreement_uuid and deleted like the tables above, but only where they
# exist: the migration that creates them may not have run yet.
OPTIONAL_AGREEMENT_KEYED_DELETE_TABLES = (
    "agreement_company",
    "section_taxonomy_labels",
    "taxonomy_labeled_agreements",
)
PAGE_KEYED_DELETE_TABLES = (
    "ai_repair_processed_spans",
    "ai_repair_rulings",
    "ai_repair_requests",
    "ai_repair_full_pages",
    "tagged_outputs",
    "ner_training_data",
    "ner_training_realign_tracking",
    "preprocess_backfill_tracking",
)
# Keyed on agreement_uuid, but the staging dedupe clears them with the
# agreement_signature_store helpers right after delete_duplicate_agreements.
SIGNATURE_STORE_TABLES = (
    "agreement_signatures",
    "agreement_signature_pending",
)
# Keyed on agreement_uuid, but kept when the agreement goes: the record of what
# agents changed. Owner ruling 2026-12-15.
KEPT_TABLES = ("agent_review_log",)


def delete_duplicate_agreements(
    conn: Connection,
    schema: str,
    loser_uuids: Sequence[str],
) -> None:
    target_uuids = tuple(sorted({agreement_uuid for agreement_uuid in loser_uuids if agreement_uuid}))
    if not target_uuids:
        return

    # Page-keyed tables first (they join through pages), then agreement-keyed
    # tables, then pages, then the agreements row last.
    for table_name in PAGE_KEYED_DELETE_TABLES:
        delete_sql = text(
            f"""
            DELETE d
            FROM {schema}.{table_name} d
            JOIN {schema}.pages p
                ON p.page_uuid = d.page_uuid
            WHERE p.agreement_uuid IN :agreement_uuids
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True))
        _ = conn.execute(delete_sql, {"agreement_uuids": target_uuids})

    for table_name in AGREEMENT_KEYED_DELETE_TABLES:
        delete_sql = text(
            f"DELETE FROM {schema}.{table_name} WHERE agreement_uuid IN :agreement_uuids"
        ).bindparams(bindparam("agreement_uuids", expanding=True))
        _ = conn.execute(delete_sql, {"agreement_uuids": target_uuids})

    present = set(
        conn.execute(
            text(
                """
                SELECT TABLE_NAME
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = :schema AND TABLE_NAME IN :names
                """
            ).bindparams(bindparam("names", expanding=True)),
            {"schema": schema, "names": OPTIONAL_AGREEMENT_KEYED_DELETE_TABLES},
        ).scalars().all()
    )
    for table_name in OPTIONAL_AGREEMENT_KEYED_DELETE_TABLES:
        if table_name not in present:
            continue
        delete_sql = text(
            f"DELETE FROM {schema}.{table_name} WHERE agreement_uuid IN :agreement_uuids"
        ).bindparams(bindparam("agreement_uuids", expanding=True))
        _ = conn.execute(delete_sql, {"agreement_uuids": target_uuids})

    delete_pages_sql = text(
        f"DELETE FROM {schema}.pages WHERE agreement_uuid IN :agreement_uuids"
    ).bindparams(bindparam("agreement_uuids", expanding=True))
    _ = conn.execute(delete_pages_sql, {"agreement_uuids": target_uuids})

    delete_agreements_sql = text(
        f"DELETE FROM {schema}.agreements WHERE agreement_uuid IN :agreement_uuids"
    ).bindparams(bindparam("agreement_uuids", expanding=True))
    _ = conn.execute(delete_agreements_sql, {"agreement_uuids": target_uuids})
