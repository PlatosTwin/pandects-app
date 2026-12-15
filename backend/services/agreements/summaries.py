"""Corpus summary payloads (the routes cache them)."""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import cast

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.core.deps import AgreementsDeps
from backend.services.agreements.metadata import to_float_or_none
from backend.services.counsel_leaderboards import build_counsel_leaderboards_from_summary_rows

logger = logging.getLogger(__name__)


def _iso_date_or_none(value: object) -> object:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if value is not None:
        return str(value)
    return None


# ---------------------------------------------------------------------------
# Corpus summaries (cached by the routes)
# ---------------------------------------------------------------------------

# Display order of the coverage rows. The ETL (etl/src/etl/utils/summary_data.py)
# owns the coverage rules; this list only orders its rows.
_METADATA_FIELD_COVERAGE_FIELDS: tuple[str, ...] = (
    "transaction_consideration",
    "transaction_price_total",
    "transaction_price_cash",
    "transaction_price_stock",
    "transaction_price_assets",
    "target_type",
    "acquirer_type",
    "target_counsel",
    "acquirer_counsel",
    "target_pe",
    "acquirer_pe",
    "target_industry",
    "acquirer_industry",
    "announce_date",
    "close_date",
    "deal_status",
    "attitude",
    "deal_type",
    "purpose",
)
_METADATA_FIELD_COVERAGE_DISPLAY_ORDER = {
    field: index for index, field in enumerate(_METADATA_FIELD_COVERAGE_FIELDS)
}


def metadata_field_coverage_sort_key(row_dict: dict[str, object]) -> tuple[int, str]:
    field_name = row_dict.get("field_name")
    normalized_field_name = field_name if isinstance(field_name, str) else ""
    return (
        _METADATA_FIELD_COVERAGE_DISPLAY_ORDER.get(
            normalized_field_name,
            len(_METADATA_FIELD_COVERAGE_DISPLAY_ORDER),
        ),
        normalized_field_name,
    )


def metadata_field_coverage(deps: AgreementsDeps) -> list[dict[str, object]]:
    rows = (
        deps.db.session.execute(
            text(
                f"""
                SELECT
                    field_name,
                    label,
                    ingested_eligible_agreements,
                    ingested_covered_agreements,
                    ingested_coverage_pct,
                    processed_eligible_agreements,
                    processed_covered_agreements,
                    processed_coverage_pct,
                    note
                FROM {deps._schema_prefix()}agreement_metadata_field_coverage_summary
                """
            )
        )
        .mappings()
        .all()
    )
    sorted_rows = sorted(
        (deps._row_mapping_as_dict(cast(object, row)) for row in rows),
        key=metadata_field_coverage_sort_key,
    )
    return [
        {
            "field": row_dict.get("field_name"),
            "label": row_dict.get("label"),
            "ingested_eligible_agreements": deps._to_int(row_dict.get("ingested_eligible_agreements")),
            "ingested_covered_agreements": deps._to_int(row_dict.get("ingested_covered_agreements")),
            "ingested_coverage_pct": to_float_or_none(row_dict.get("ingested_coverage_pct")),
            "processed_eligible_agreements": deps._to_int(row_dict.get("processed_eligible_agreements")),
            "processed_covered_agreements": deps._to_int(row_dict.get("processed_covered_agreements")),
            "processed_coverage_pct": to_float_or_none(row_dict.get("processed_coverage_pct")),
            "note": row_dict.get("note"),
        }
        for row_dict in sorted_rows
    ]


def agreements_status_summary_payload(deps: AgreementsDeps) -> dict[str, object]:
    db = deps.db
    overview_row = (
        db.session.execute(
            text(
                f"""
                SELECT
                    metadata_covered_agreements,
                    metadata_coverage_pct,
                    taxonomy_covered_sections,
                    taxonomy_coverage_pct,
                    latest_filing_date
                FROM {deps._schema_prefix()}agreement_overview_summary
                LIMIT 1
                """
            )
        )
        .mappings()
        .first()
    )
    overview = (
        deps._row_mapping_as_dict(cast(object, overview_row)) if overview_row is not None else {}
    )
    rows = (
        db.session.execute(
            text(
                f"""
                SELECT year, color, current_stage, count
                FROM {deps._schema_prefix()}agreement_status_summary
                WHERE year IS NOT NULL
                ORDER BY year ASC, current_stage ASC, color ASC
                """
            )
        )
        .mappings()
        .all()
    )
    years: list[dict[str, object]] = []
    for row in rows:
        row_dict = deps._row_mapping_as_dict(cast(object, row))
        years.append(
            {
                "year": deps._to_int(row_dict.get("year")),
                "color": row_dict.get("color"),
                "current_stage": row_dict.get("current_stage"),
                "count": deps._to_int(row_dict.get("count")),
            }
        )
    return {
        "years": years,
        "latest_filing_date": _iso_date_or_none(overview.get("latest_filing_date")),
        "metadata_covered_agreements": deps._to_int(overview.get("metadata_covered_agreements")),
        "metadata_coverage_pct": to_float_or_none(overview.get("metadata_coverage_pct")),
        "taxonomy_covered_sections": deps._to_int(overview.get("taxonomy_covered_sections")),
        "taxonomy_coverage_pct": to_float_or_none(overview.get("taxonomy_coverage_pct")),
        "metadata_field_coverage": metadata_field_coverage(deps),
    }


def agreements_deal_types_summary_payload(deps: AgreementsDeps) -> dict[str, object]:
    rows = (
        deps.db.session.execute(
            text(
                f"""
                SELECT year, deal_type, `count`
                FROM {deps._schema_prefix()}agreement_deal_type_summary
                WHERE year IS NOT NULL
                ORDER BY year ASC, deal_type ASC
                """
            )
        )
        .mappings()
        .all()
    )
    years: list[dict[str, object]] = []
    for row in rows:
        row_dict = deps._row_mapping_as_dict(cast(object, row))
        years.append(
            {
                "year": deps._to_int(row_dict.get("year")),
                "deal_type": str(row_dict.get("deal_type") or "unknown"),
                "count": deps._to_int(row_dict.get("count")),
            }
        )
    return {"years": years}


def agreements_corpus_summary_payload(deps: AgreementsDeps) -> dict[str, object]:
    db = deps.db
    row = db.session.execute(
        text(
            f"""
            SELECT
              COALESCE(SUM(count_agreements), 0) AS agreements,
              COALESCE(SUM(count_sections), 0) AS sections,
              COALESCE(SUM(count_pages), 0) AS pages
            FROM {deps._schema_prefix()}summary_data
            """
        )
    ).mappings().first()
    try:
        overview_row = db.session.execute(
            text(
                f"""
                SELECT latest_filing_date
                FROM {deps._schema_prefix()}agreement_overview_summary
                LIMIT 1
                """
            )
        ).mappings().first()
    except SQLAlchemyError:
        logger.warning("agreement_overview_summary_read_failed", exc_info=True)
        overview_row = None
    # Agreements a user can browse and search (eligible, latest XML verified);
    # `agreements` counts every eligible agreement ingested.
    try:
        processed_agreements = deps._to_int(
            cast(
                object,
                db.session.execute(
                    text(f"SELECT COUNT(*) FROM {deps._schema_prefix()}agreement_index_summary")
                ).scalar(),
            )
        )
    except SQLAlchemyError:
        logger.warning("agreement_index_summary_count_failed", exc_info=True)
        processed_agreements = None
    row_dict = deps._row_mapping_as_dict(cast(object, row)) if row is not None else {}
    overview = (
        deps._row_mapping_as_dict(cast(object, overview_row)) if overview_row is not None else {}
    )
    return {
        "agreements": deps._to_int(row_dict.get("agreements")),
        "processed_agreements": processed_agreements,
        "sections": deps._to_int(row_dict.get("sections")),
        "pages": deps._to_int(row_dict.get("pages")),
        "latest_filing_date": _iso_date_or_none(overview.get("latest_filing_date")),
    }


def counsel_leaderboards_payload(deps: AgreementsDeps) -> dict[str, object]:
    rows = (
        deps.db.session.execute(
            text(
                f"""
                SELECT side, counsel_key, counsel, year, deal_count, total_transaction_value
                FROM {deps._schema_prefix()}agreement_counsel_leaderboard_summary a
                ORDER BY year ASC, side ASC, counsel ASC
                """
            )
        )
        .mappings()
        .all()
    )
    return build_counsel_leaderboards_from_summary_rows(
        [deps._row_mapping_as_dict(cast(object, row)) for row in rows]
    )
