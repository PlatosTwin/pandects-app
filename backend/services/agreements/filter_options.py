"""Filter option payloads for the web client and MCP."""

from __future__ import annotations

from typing import cast

from sqlalchemy import bindparam, text

from backend.core.deps import AgreementsDeps
from backend.services import taxonomy_service
from backend.services.reference_labels import industry_labels_for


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
            row_dict = deps._row_mapping_as_dict(cast(object, row))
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
        where_sql += " AND option_value LIKE :query_like"
        params["query_like"] = f"{query}%"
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
