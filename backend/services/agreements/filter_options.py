"""Filter option payloads for the web client and MCP."""

from __future__ import annotations

import json
from typing import Any, cast

from sqlalchemy import bindparam, func, text

from backend.core.caching import current_dump_version_token, ttl_cached
from backend.core.deps import AgreementsDeps
from backend.services.filtering import agreement_is_public_eligible_expr, escape_like_literal
from backend.models.main_db import xml_latest_ok_filter
from backend.services import taxonomy_service
from backend.services.reference_labels import industry_labels_for
from backend.core.runtime_utils import row_mapping_as_dict, to_int


# ---------------------------------------------------------------------------
# Filter options
# ---------------------------------------------------------------------------

FILTER_OPTION_FIELDS: tuple[str, ...] = (
    "targets",
    "acquirers",
    "target_counsels",
    "acquirer_counsels",
    "target_industries",
    "acquirer_industries",
    "clause_types",
)


def clause_types_tree() -> dict[str, object]:
    """Deprecated ``clause_types`` filter option: the ``GET /v1/taxonomy`` tree, verbatim."""
    return taxonomy_service.taxonomy_tree("clauses")


def filter_options_payload(deps: AgreementsDeps, requested_fields: tuple[str, ...]) -> dict[str, object]:
    summary_fields = tuple(field for field in requested_fields if field != "clause_types")
    payload: dict[str, object] = {}
    if summary_fields:
        rows = (
            deps.db.session.execute(
                text(
                    f"""
                    SELECT field_name, option_value
                    FROM {deps._schema_prefix()}agreement_filter_option_summary
                    WHERE field_name IN :field_names
                    ORDER BY field_name ASC, option_value ASC
                    """
                ).bindparams(bindparam("field_names", expanding=True)),
                {"field_names": list(summary_fields)},
            )
            .mappings()
            .all()
        )
        for field_name in summary_fields:
            payload[field_name] = []
        for row in rows:
            row_dict = row_mapping_as_dict(cast(object, row))
            field_name = row_dict.get("field_name")
            option_value = row_dict.get("option_value")
            if isinstance(field_name, str) and isinstance(option_value, str):
                field_values = payload.setdefault(field_name, [])
                if isinstance(field_values, list):
                    cast(list[str], field_values).append(option_value)
    industry_fields = [
        field for field in ("target_industries", "acquirer_industries") if field in payload
    ]
    if industry_fields:
        payload["industry_labels"] = industry_labels_for(
            sorted(
                {
                    value
                    for field in industry_fields
                    for value in cast(list[str], payload[field])
                }
            )
        )
    if "clause_types" in requested_fields:
        payload["clause_types"] = clause_types_tree()
    return payload


def filter_option_counts(deps: AgreementsDeps, fields: tuple[str, ...]) -> dict[str, int]:
    """How many values each field of the filter-option summary has."""
    rows = deps.db.session.execute(
        text(
            f"""
            SELECT field_name, COUNT(*)
            FROM {deps._schema_prefix()}agreement_filter_option_summary
            WHERE field_name IN :field_names
            GROUP BY field_name
            """
        ).bindparams(bindparam("field_names", expanding=True)),
        {"field_names": list(fields)},
    ).all()
    counts = {cast(str, field_name): to_int(count) for field_name, count in rows}
    return {field: counts.get(field, 0) for field in fields}


def filter_option_values(
    deps: AgreementsDeps, *, field_name: str, query: str, limit: int
) -> list[str]:
    """Prefix-matched option values for the ``target``/``acquirer`` typeahead."""
    params: dict[str, object] = {
        "field_name": "targets" if field_name == "target" else "acquirers",
        "limit_value": limit,
    }
    where_sql = "field_name = :field_name"
    if query:
        where_sql += " AND option_value LIKE :query_like ESCAPE '!'"
        params["query_like"] = f"{escape_like_literal(query)}%"
    rows = deps.db.session.execute(
        text(
            f"""
            SELECT option_value
            FROM {deps._schema_prefix()}agreement_filter_option_summary
            WHERE {where_sql}
            ORDER BY option_value ASC
            LIMIT :limit_value
            """
        ),
        params,
    ).all()
    return [cast(str, row[0]) for row in rows if isinstance(row[0], str) and row[0].strip()]


# ---------------------------------------------------------------------------
# Live option values (MCP list_filter_options)
# ---------------------------------------------------------------------------

# Option fields read from an agreements column, keyed by option field name.
LIVE_CATEGORY_COLUMNS: dict[str, str] = {
    "transaction_considerations": "transaction_consideration",
    "target_types": "target_type",
    "acquirer_types": "acquirer_type",
    "target_industries": "target_industry",
    "acquirer_industries": "acquirer_industry",
    "deal_statuses": "deal_status",
    "attitudes": "attitude",
    "deal_types": "deal_type",
    "purposes": "purpose",
}
LIVE_AGREEMENT_OPTION_COLUMNS = {"targets": "target", "acquirers": "acquirer", **LIVE_CATEGORY_COLUMNS}

LIVE_COUNSEL_OPTION_SIDES: dict[str, str] = {
    "target_counsels": "target",
    "acquirer_counsels": "acquirer",
}


def _option_filters(deps: AgreementsDeps) -> tuple[Any, ...]:
    """Only public agreements with sections and a latest verified XML contribute options."""
    db = deps.db
    agreements = deps.Agreements
    sections = deps.Sections
    xml = deps.XML
    has_sections = (
        db.session.query(sections.section_uuid)
        .filter(sections.agreement_uuid == agreements.agreement_uuid)
        .exists()
    )
    has_served_xml = (
        db.session.query(xml.agreement_uuid)
        .filter(xml.agreement_uuid == agreements.agreement_uuid, xml_latest_ok_filter())
        .exists()
    )
    return agreement_is_public_eligible_expr(agreements), has_sections, has_served_xml


def _category_aggregate(column: Any, *, sqlite: bool) -> Any:
    if sqlite:
        # Older SQLite versions cannot sort inside an aggregate. Their codes are plain text.
        return func.json_group_array(column.distinct())
    # MariaDB ENUM ordering differs from alphabetical order.
    return func.json_arrayagg(column.distinct()).aggregate_order_by(column)


def _category_scope(deps: AgreementsDeps) -> tuple[object, str]:
    return deps.db.engine, current_dump_version_token()


@ttl_cached(60, key=_category_scope, max_keys=8, require_dump=True)
def _category_options(deps: AgreementsDeps) -> dict[str, tuple[str, ...]]:
    # Eligibility dominates the cost, so share one scan across different field selections.
    session = deps.db.session
    sqlite = session.get_bind(mapper=deps.Agreements).dialect.name == "sqlite"
    aggregates = [
        _category_aggregate(getattr(deps.Agreements, column), sqlite=sqlite)
        for column in LIVE_CATEGORY_COLUMNS.values()
    ]
    row = session.query(*aggregates).filter(*_option_filters(deps)).one()
    result: dict[str, tuple[str, ...]] = {}
    for field, encoded in zip(LIVE_CATEGORY_COLUMNS, row, strict=True):
        values = [value for value in json.loads(encoded) if value] if encoded is not None else []
        result[field] = tuple(sorted(values) if sqlite else values)
    return result


def live_filter_options(deps: AgreementsDeps, fields: tuple[str, ...]) -> dict[str, list[str]]:
    """Scan eligibility once for the bounded enum and industry catalogs.

    Keep party and firm names as individual rows. Their lists can exceed
    MariaDB's group_concat_max_len limit for JSON_ARRAYAGG.
    """
    categories = _category_options(deps) if LIVE_CATEGORY_COLUMNS.keys() & fields else {}
    return {
        field: list(categories[field]) if field in categories else _name_options(deps, field)
        for field in fields
    }


def _name_options(deps: AgreementsDeps, field_name: str) -> list[str]:
    db = deps.db
    agreements = deps.Agreements
    side = LIVE_COUNSEL_OPTION_SIDES.get(field_name)
    if side is not None:
        agreement_counsel = deps.AgreementCounsel
        counsel = deps.Counsel
        value_column = counsel.canonical_name
        query = (
            db.session.query(value_column)
            .select_from(agreement_counsel)
            .join(counsel, counsel.counsel_id == agreement_counsel.counsel_id)
            .join(agreements, agreements.agreement_uuid == agreement_counsel.agreement_uuid)
            .filter(agreement_counsel.side == side)
        )
    else:
        value_column = getattr(agreements, LIVE_AGREEMENT_OPTION_COLUMNS[field_name])
        query = db.session.query(value_column)
    rows = (
        query.filter(
            value_column.isnot(None),
            value_column != "",
            *_option_filters(deps),
        )
        .distinct()
        .order_by(value_column)
        .all()
    )
    return [cast(str, row[0]) for row in rows]
