"""Filter option payloads for the web client and MCP."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, cast

from sqlalchemy import Enum, bindparam, func, or_, text
from sqlalchemy.exc import SQLAlchemyError

from backend.core.caching import current_dump_version_token, ttl_cached
from backend.core.deps import AgreementsDeps
from backend.core.text_search import searchable_form
from backend.services.agreements.listing import served_agreements_query, served_counsel_ids
from backend.services.company_names import matching_company_names
from backend.services.filtering import (
    INDUSTRY_FILTER_FIELDS,
    agreement_is_public_eligible_expr,
    industry_code_filter,
    is_sector_code,
)
from backend.models.main_db import xml_latest_ok_filter
from backend.services import taxonomy_service
from backend.services.reference_labels import industry_labels_for, with_sector_codes
from backend.core.runtime_utils import row_mapping_as_dict, to_int

logger = logging.getLogger(__name__)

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
    for field in industry_fields:
        payload[field] = with_sector_codes(cast(list[str], payload[field]))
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
    """The ``target`` or ``acquirer`` names for the typeahead: those that start with the query first."""
    return matching_company_names(deps, "targets" if field_name == "target" else "acquirers", query)[:limit]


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


# ---------------------------------------------------------------------------
# Filter values that match nothing (MCP search notes)
# ---------------------------------------------------------------------------

COUNSEL_FILTER_FIELDS: tuple[str, ...] = ("target_counsel", "acquirer_counsel", "any_counsel")
# The summary's name for each agreement column that is not an ENUM.
_SUMMARY_FIELDS = {
    "target": "targets",
    "acquirer": "acquirers",
    "target_industry": "target_industries",
    "acquirer_industry": "acquirer_industries",
}
MAX_CHECKED_FILTER_VALUES = 100
_FILTER_VALUE_CHECK_SECONDS = 2.0


def _enum_form(value: str) -> str:
    """Equal for two values that MariaDB finds equal: it ignores case, accents and trailing spaces."""
    return searchable_form(value).rstrip(" ")


def unknown_filter_values(deps: AgreementsDeps, values_by_field: dict[str, list[str]]) -> dict[str, list[str]]:
    """The values of each filter field that no served agreement or law firm has.

    Only the first ``MAX_CHECKED_FILTER_VALUES`` values of a field are checked. The answer
    explains a search that is already done, so a check that fails or takes too long leaves
    its fields out and does not raise.
    """
    agreements = deps.Agreements
    unknown: dict[str, list[str]] = {}
    lookups: list[tuple[str, str]] = []
    for field, field_values in values_by_field.items():
        values = field_values[:MAX_CHECKED_FILTER_VALUES]
        column_type = None if field in COUNSEL_FILTER_FIELDS else getattr(agreements, field).type
        if isinstance(column_type, Enum):
            allowed = {_enum_form(value) for value in column_type.enums}
            unknown[field] = [value for value in values if _enum_form(value) not in allowed]
        else:
            lookups.extend((field, value) for value in values)
    if lookups:
        try:
            unknown.update(_unknown_lookup_values(deps, lookups))
        except SQLAlchemyError:
            # The failed statement leaves the session unusable, and the search still needs it.
            deps.db.session.rollback()
            logger.warning("unknown_filter_value_check_failed", exc_info=True)
    return {field: unknown[field] for field in values_by_field if unknown.get(field)}


def _unknown_lookup_values(deps: AgreementsDeps, lookups: list[tuple[str, str]]) -> dict[str, list[str]]:
    deadline = time.monotonic() + _FILTER_VALUE_CHECK_SECONDS
    unknown: dict[str, list[str]] = {}
    for field, value in _values_without_an_index_entry(deps, lookups, deadline):
        unknown.setdefault(field, []).append(value)
    return {
        field: (
            _firms_without_an_agreement(deps, values, deadline)
            if field in COUNSEL_FILTER_FIELDS
            else _values_without_an_agreement(deps, field, values, deadline)
        )
        for field, values in unknown.items()
    }


def _time_left(deadline: float) -> dict[str, float]:
    # MariaDB reads a limit of 0 as no limit.
    return {"max_statement_time": max(0.05, round(deadline - time.monotonic(), 2))}


def _values_without_an_index_entry(
    deps: AgreementsDeps, lookups: list[tuple[str, str]], deadline: float
) -> list[tuple[str, str]]:
    """The values that the filter-option summary does not hold. A firm can be on either side.

    One EXISTS per value lets the database compare as the search does.
    """
    prefix = deps._schema_prefix()
    checks: list[str] = []
    params: dict[str, object] = {}
    for index, (field, value) in enumerate(lookups):
        params[f"value_{index}"] = value
        if field in COUNSEL_FILTER_FIELDS:
            source = (
                f"{prefix}agreement_filter_option_summary "
                f"WHERE field_name IN ('target_counsels', 'acquirer_counsels') AND option_value = :value_{index}"
            )
        else:
            # A field that the summary does not have finds no row here.
            comparison = "="
            if field in INDUSTRY_FILTER_FIELDS and is_sector_code(value):
                # As in industry_code_filter, a sector code matches its subsectors.
                comparison, params[f"value_{index}"] = "LIKE", f"{value}%"
            source = (
                f"{prefix}agreement_filter_option_summary "
                f"WHERE field_name = '{_SUMMARY_FIELDS.get(field, field)}' "
                f"AND option_value {comparison} :value_{index}"
            )
        checks.append(f"EXISTS (SELECT 1 FROM {source})")
    found = deps.db.session.execute(
        text(f"SELECT {', '.join(checks)}"),
        params,
        execution_options=_time_left(deadline),
    ).one()
    return [lookup for lookup, is_found in zip(lookups, found, strict=True) if not is_found]


def _firms_without_an_agreement(deps: AgreementsDeps, values: list[str], deadline: float) -> list[str]:
    """The firm names that no served agreement has, as ``_values_without_an_agreement``."""
    firms = deps.Counsel
    found = (
        served_counsel_ids(deps)
        .join(firms, firms.counsel_id == deps.AgreementCounsel.counsel_id)
        .filter(firms.canonical_name.in_(values))
        .with_entities(*(func.max(firms.canonical_name == value) for value in values))
        .execution_options(**_time_left(deadline))
        .one()
    )
    return [value for value, is_found in zip(values, found, strict=True) if not is_found]


def _values_without_an_agreement(
    deps: AgreementsDeps, field: str, values: list[str], deadline: float
) -> list[str]:
    """The values that no served agreement has. The summary lacks new values until its next refresh.

    ``acquirer_industry`` has no index, so all the values share one read of the agreements.
    """
    column = getattr(deps.Agreements, field)
    matches = [
        industry_code_filter(column, [value]) if field in INDUSTRY_FILTER_FIELDS else column == value
        for value in values
    ]
    found = (
        served_agreements_query(deps, *(func.max(match) for match in matches))
        .filter(or_(*matches))
        .execution_options(**_time_left(deadline))
        .one()
    )
    return [value for value, is_found in zip(values, found, strict=True) if not is_found]
