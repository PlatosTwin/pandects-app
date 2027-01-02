from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any, cast

from flask import abort
from sqlalchemy import asc, desc, func, or_

from backend.auth.mcp_runtime import McpPrincipal
from backend.extensions import db
from backend.services.filtering import (
    AGREEMENT_LIST_FILTER_FIELDS,
    INDUSTRY_FILTER_FIELDS,
    agreement_filter_predicates,
    agreement_is_public_eligible_expr,
    is_filing_year_query,
)
from backend.mcp.tools.args_schemas import (
    McpAgreementArgsSchema,
    McpAgreementTaxClausesArgsSchema,
    McpAgreementTrendsArgsSchema,
    McpBatchAgreementSectionsArgsSchema,
    McpBatchAgreementsArgsSchema,
    McpBatchSectionSnippetsArgsSchema,
    McpBatchSectionsArgsSchema,
    McpCounselCatalogArgsSchema,
    McpFilterOptionsArgsSchema,
    McpListAgreementSectionsArgsSchema,
    McpSectionArgsSchema,
    McpSectionSnippetArgsSchema,
    McpSectionsArgsSchema,
    McpSectionTaxClausesArgsSchema,
    McpSubmitFeedbackArgsSchema,
    McpSuggestClauseFamiliesArgsSchema,
    list_agreements_args_schema,
    search_agreements_args_schema,
)
from backend.mcp.tools.constants import (
    _FILTER_OPTION_PARAMETERS,
    _FILTER_OPTIONS_FIELDS,
    _FILTER_OPTIONS_NAME_FIELDS,
    _TRANSACTION_PRICE_BUCKET_OPTIONS,
    _TRENDS_SECTIONS_ALL,
    _TRENDS_SECTIONS_DEFAULT,
)
from backend.mcp.tools.dispatch import McpMissingScopeError, McpToolResult, _require_scope, _validate_payload
from backend.mcp.tools.schema_utils import (
    _filter_option_metadata,
)
from backend.mcp.tools.shared import (
    _BROADER_LABEL_NOTE,
    _abort_invalid_argument,
    _agreement_filter_interpretation,
    _agreement_trends_payload,
    _agreements_summary_payload,
    _build_taxonomy_tree,
    _count_metadata_payload,
    _attach_counsel,
    _attach_pandects_urls,
    _counsel_payload,
    _decode_list_agreements_cursor,
    _decorate_industry_labels,
    _encode_list_agreements_cursor,
    _extract_monetary_values_with_truncation,
    _extract_text_from_xml,
    _focused_snippet,
    _json_compatible_value,
    _keyset_order_by,
    _keyset_pagination_filter,
    _normalized_page,
    _normalized_page_size,
    _pandects_url,
    _project_result_fields,
    _ranked_taxonomy_matches,
    _taxonomy_coverage,
    company_query_note,
    cursor_filters_digest,
    empty_range_notes,
    replaced_taxonomy_id_note,
    unrecognized_standard_ids_note,
)
from backend.core.deps import AgreementsDeps, ReferenceDataDeps, SectionsServiceDeps
from backend.models import McpFeedback
from backend.schemas.public_api import (
    AgreementReadArgsPayload,
    AgreementsBulkArgsPayload,
)
from backend.schemas.sections import SectionsArgsPayload
from backend.schemas.tax_clauses import TaxClausesArgsPayload, TaxClausesArgsSchema
from backend.services.agreements.listing import section_exists_filter, served_agreements_query
from backend.services.agreements.filter_options import (
    COUNSEL_FILTER_FIELDS,
    MAX_CHECKED_FILTER_VALUES,
    filter_option_counts,
    live_filter_options,
    unknown_filter_values,
)
from backend.services.agreements.metadata import (
    agreement_metadata_columns,
    row_to_agreement_metadata,
    to_float_or_none,
)
from backend.services.agreements.reads import get_agreement_row, get_section
from backend.services.agreements.search import order_agreements
from backend.services.agreements.sources import agreement_sources
from backend.services.company_names import matching_company_names
from backend.services.dumps import with_dump_version
from backend.services.reference_data_service import naics_payload_cached
from backend.services.reference_labels import (
    industry_labels_for,
    naics_label_by_code,
    split_sector_codes,
    with_sector_codes,
)
from backend.services.redaction import redact_agreement_xml
from backend.services.sections_service import SectionIndexUnavailable, run_sections
from backend.services.snippets import quoted_snippet, text_match_patterns, text_match_snippet
from backend.services.taxonomy_service import (
    TAXONOMY_COVERAGE_NOTE,
    label_quotes,
    labeled_agreement_uuids,
    names_tax_representation,
    taxonomy_total_note,
)
from backend.services.tax_clauses_service import (
    TaxClausesServiceDeps,
    record_has_clause_labels,
    run_tax_clauses,
    tax_clause_count,
    tax_clause_rows,
    tax_record_is_served,
)
from backend.models.main_db import (
    agreement_year_expr,
    coalesced_section_standard_ids,
    expand_taxonomy_standard_ids_cached,
    parse_section_standard_ids,
    section_latest_xml_join_condition,
    standard_id_agreement_filter_expr,
    year_from_filing_date_value,
)
from backend.core.runtime_utils import (
    STORABLE_TEXT_RE,
    pagination_metadata,
    row_mapping_as_dict,
    to_int,
    utc_isoformat,
)
from backend.core.ids import SECTION_ID_RE, UUID_RE


def _partition_known_ids(db: Any, models: tuple[Any, ...], ids: list[str]) -> tuple[list[str], list[str]]:
    """Split ids into (recognized, unrecognized) lists, in input order without repeats.

    An id is recognized only if it is a ``standard_id`` in one of the taxonomy
    ``models``. Taxonomy expansion echoes the raw input back, so membership is
    checked against the taxonomy tables to detect ids that match nothing.
    """
    unique_ids = {value for value in ids if value}
    if not unique_ids:
        return [], []
    known: set[str] = set()
    for model in models:
        rows = cast(
            list[tuple[object]],
            db.session.query(model.standard_id).filter(model.standard_id.in_(unique_ids)).all(),
        )
        known.update(value for (value,) in rows if isinstance(value, str))
    recognized: list[str] = []
    unrecognized: list[str] = []
    seen: set[str] = set()
    for sid in ids:
        if not sid or sid in seen:
            continue
        seen.add(sid)
        (recognized if sid in known else unrecognized).append(sid)
    return recognized, unrecognized


def _partition_known_standard_ids(
    agreements_deps: AgreementsDeps, standard_ids: list[str]
) -> tuple[list[str], list[str]]:
    """``_partition_known_ids`` over the L1/L2/L3 clause taxonomy."""
    return _partition_known_ids(
        agreements_deps.db,
        (agreements_deps.TaxonomyL1, agreements_deps.TaxonomyL2, agreements_deps.TaxonomyL3),
        standard_ids,
    )


def _partition_known_tax_standard_ids(
    deps: AgreementsDeps | TaxClausesServiceDeps, tax_standard_ids: list[str]
) -> tuple[list[str], list[str]]:
    """``_partition_known_ids`` over the L1/L2/L3 tax-clause taxonomy.

    The two taxonomies use different id prefixes (clause-family ``ma.*`` vs
    ``tax.*``), so an id from the wrong namespace matches nothing. This check
    reports such an id instead of dropping the filter without a word.
    """
    return _partition_known_ids(
        deps.db,
        (deps.TaxClauseTaxonomyL1, deps.TaxClauseTaxonomyL2, deps.TaxClauseTaxonomyL3),
        tax_standard_ids,
    )


def _tax_interpretation(unrecognized: list[str]) -> dict[str, object] | None:
    """Explain why a filter with no recognized tax IDs yields an empty result."""
    if not unrecognized:
        return None
    clause_family_ids = [sid for sid in unrecognized if sid.startswith("ma.")]
    note = (
        f"Unrecognized tax_standard_id values match no clauses. Check {', '.join(unrecognized)}. "
        + "Use get_tax_clause_taxonomy or suggest_clause_families(taxonomy='tax_clauses') to obtain tax.* IDs."
        + replaced_taxonomy_id_note(unrecognized)
    )
    notes = [note]
    if clause_family_ids:
        notes.append(
            f"Use clause-family IDs ({', '.join(clause_family_ids)}) with search_sections or search_agreements."
        )
    return {"unrecognized_tax_standard_ids": unrecognized, "notes": notes}


def _tax_search_interpretation(
    *, tax_standard_ids: list[str], unrecognized: list[str]
) -> dict[str, object] | None:
    """The interpretation block of a corpus-wide search filtered by tax_standard_id."""
    if not tax_standard_ids:
        return None
    interpretation = _tax_interpretation(unrecognized) or {"notes": []}
    cast(list[str], interpretation["notes"]).append(taxonomy_total_note("tax_clauses"))
    return interpretation


def _standard_id_interpretation(deps: AgreementsDeps, standard_ids: list[str]) -> dict[str, object]:
    """The unrecognized ids and the limits of the labels, so an empty page is not read as an absence."""
    _, unrecognized = _partition_known_standard_ids(deps, standard_ids)
    if not unrecognized:
        return {"notes": [TAXONOMY_COVERAGE_NOTE]}
    return {
        "notes": [unrecognized_standard_ids_note(unrecognized), TAXONOMY_COVERAGE_NOTE],
        "unrecognized_standard_ids": unrecognized,
    }


def _split_sector_notes(field: str, codes: list[str]) -> list[str]:
    """Say that a code such as 33 is only a part of Manufacturing (31, 32, and 33)."""
    notes: dict[str, str] = {}
    for code in codes:
        sector_codes = split_sector_codes(code)
        missing = [other for other in sector_codes if other not in codes]
        if missing:
            notes[sector_codes[0]] = (
                f"{field} {code} is one part of the NAICS sector {naics_label_by_code()[code]}, which has the "
                f"codes {', '.join(sector_codes)}. Add {', '.join(missing)} for the whole sector."
            )
    return list(notes.values())


def _unknown_id_notes(deps: AgreementsDeps, parsed_args: dict[str, object]) -> list[str]:
    """Name an agreement or a section ID that no search can return."""
    notes: list[str] = []
    for field, record, source in (
        ("agreement_uuid", "agreement", "search_agreements or list_agreements"),
        ("section_uuid", "section", "search_sections or list_agreement_sections"),
    ):
        value = cast("str | None", parsed_args.get(field))
        if value and not tax_record_is_served(deps, **{field: value}):
            notes.append(
                f"Unknown {field}, so it matches nothing: {json.dumps(value, ensure_ascii=False)}. "
                f"No searchable {record} has this ID. Find it with {source}."
            )
    return notes


def _filter_value_notes(deps: AgreementsDeps, parsed_args: dict[str, object]) -> list[str]:
    """Name each filter value that finds less than the caller may expect.

    That is a value or an ID that no record has, with the tool that lists valid ones,
    or one code of an industry sector that has several.
    """
    values_by_field = {
        field: list(dict.fromkeys(cast(list[str], parsed_args.get(field) or [])))
        for field in (*AGREEMENT_LIST_FILTER_FIELDS, *COUNSEL_FILTER_FIELDS)
    }
    unknown = unknown_filter_values(deps, values_by_field)

    notes = empty_range_notes(parsed_args)
    for field, missing in unknown.items():
        names = ", ".join(json.dumps(value, ensure_ascii=False) for value in missing)
        if field in COUNSEL_FILTER_FIELDS:
            source = "Find the exact firm name with get_counsel_catalog(query=...)."
        elif field in ("target", "acquirer"):
            source = "The filter needs the full name. Find it with search_agreements(query=...), which matches the start of any word in a name."
        else:
            option_field = next(key for key, parameter in _FILTER_OPTION_PARAMETERS.items() if parameter == field)
            source = f'See the valid values with list_filter_options(fields=["{option_field}"]).'
        notes.append(f"Unknown {field} value, so it matches nothing: {names}. {source}")
    notes.extend(
        f"Only the first {MAX_CHECKED_FILTER_VALUES} {field} values were checked."
        for field, values in values_by_field.items()
        if len(values) > MAX_CHECKED_FILTER_VALUES
    )
    notes.extend(_unknown_id_notes(deps, parsed_args))
    for field in INDUSTRY_FILTER_FIELDS:
        notes.extend(_split_sector_notes(field, values_by_field[field]))
    return notes


def _section_count_column(deps: AgreementsDeps) -> Any:
    """The agreement's latest section count, as a labeled column for an agreements query."""
    sections = deps.Sections
    return (
        deps.db.session.query(func.count(sections.section_uuid))
        .filter(
            sections.agreement_uuid == deps.Agreements.agreement_uuid,
            sections.xml_version == deps.XML.version,
        )
        .correlate(deps.Agreements, deps.XML)
        .scalar_subquery()
    ).label("section_count")


def _needs_counsel(requested_fields: list[str]) -> bool:
    return not requested_fields or "target_counsel" in requested_fields or "acquirer_counsel" in requested_fields


def _agreement_label_query(
    deps: AgreementsDeps, query: Any, expanded: list[str], section_uuid: str | None
) -> Any:
    # As in REST, check the served XML only for page rows. A stale hit
    # makes that page retryable and leaves the index-only count intact.
    indexed = standard_id_agreement_filter_expr(
        deps.Agreements.agreement_uuid, expanded, section_uuid=section_uuid
    )
    current = standard_id_agreement_filter_expr(
        deps.Agreements.agreement_uuid, expanded, section_uuid=section_uuid, xml_version_column=deps.XML.version
    )
    return query.filter(indexed).add_columns(current.label("current_match"))


def _list_agreements(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:search")
    parsed_args = cast(
        AgreementsBulkArgsPayload,
        cast(object, _validate_payload(list_agreements_args_schema(), payload)),
    )
    parsed_args_raw = cast(dict[str, object], cast(object, parsed_args))
    include_xml = parsed_args["include_xml"]
    if include_xml:
        _require_scope(principal, "agreements:read_fulltext")

    sort_by = cast(str, parsed_args_raw["sort_by"])
    sort_dir = cast(str, parsed_args_raw["sort_dir"])
    requested_fields = cast(list[str], parsed_args_raw.get("fields", []))
    # XML has its own opt-in and scope check. Only metadata goes in fields.
    if include_xml and requested_fields:
        requested_fields = [*requested_fields, "xml"]
    filters = cursor_filters_digest(parsed_args_raw)
    cursor_position = _decode_list_agreements_cursor(
        cast(str | None, parsed_args["cursor"]), sort_by=sort_by, sort_dir=sort_dir, filters=filters
    )

    page_size = _normalized_page_size(parsed_args["page_size"], include_xml=include_xml)
    agreements = deps.Agreements
    year_expr = agreement_year_expr().label("year")
    q = served_agreements_query(deps, *agreement_metadata_columns(deps), _section_count_column(deps))

    if include_xml:
        q = q.add_columns(deps.XML.xml.label("xml"))

    for predicate in agreement_filter_predicates(
        agreements,
        parsed_args_raw,
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    ):
        q = q.filter(predicate)

    section_uuid = parsed_args["section_uuid"]
    standard_ids = [v for v in cast(list[str], parsed_args["standard_id"]) if v]
    if standard_ids:
        standard_ids_key = tuple(sorted(set(standard_ids)))
        expanded = list(expand_taxonomy_standard_ids_cached(standard_ids_key))
        q = _agreement_label_query(deps, q, expanded, section_uuid)
    elif section_uuid:
        q = q.filter(section_exists_filter(deps, section_uuid.strip()))

    sort_column_map = {
        "agreement_uuid": agreements.agreement_uuid,
        "year": year_expr,
        "target": agreements.target,
        "acquirer": agreements.acquirer,
        "filing_date": agreements.filing_date,
    }
    sort_column = sort_column_map[sort_by]
    if cursor_position is not None:
        last_sort_value, last_agreement_uuid = cursor_position
        q = q.filter(
            _keyset_pagination_filter(
                sort_column=sort_column,
                uuid_column=agreements.agreement_uuid,
                sort_dir=sort_dir,
                last_sort_value=last_sort_value,
                last_agreement_uuid=last_agreement_uuid,
            )
        )
    order_by_clauses = _keyset_order_by(sort_column=sort_column, uuid_column=agreements.agreement_uuid, sort_dir=sort_dir)

    rows = cast(list[object], q.order_by(*order_by_clauses).limit(page_size + 1).all())
    has_next = len(rows) > page_size
    page_rows = rows[:page_size]
    label_by_code = naics_label_by_code()

    items: list[dict[str, object]] = []
    for row in page_rows:
        row_map = row_mapping_as_dict(row)
        if standard_ids and not row_map["current_match"]:
            raise SectionIndexUnavailable()
        item = row_to_agreement_metadata(row_map, convert=_json_compatible_value)
        item["section_count"] = _json_compatible_value(row_map.get("section_count"))
        _decorate_industry_labels(item, label_by_code=label_by_code)
        if include_xml:
            item["xml"] = _json_compatible_value(row_map.get("xml"))
        items.append(item)
    _attach_pandects_urls(items)
    if _needs_counsel(requested_fields):
        _attach_counsel(items, deps=deps)
    results = [_project_result_fields(item, requested_fields=requested_fields) for item in items]

    next_cursor: str | None = None
    if has_next:
        last_row = row_mapping_as_dict(page_rows[-1])
        last_agreement_uuid = last_row.get("agreement_uuid")
        if not isinstance(last_agreement_uuid, str) or not last_agreement_uuid:
            raise RuntimeError("Agreements list query returned a row without agreement_uuid.")
        next_cursor = _encode_list_agreements_cursor(
            sort_by=sort_by,
            sort_dir=sort_dir,
            filters=filters,
            last_sort_value=last_row.get(sort_by),
            last_agreement_uuid=last_agreement_uuid,
        )

    response: dict[str, object] = {
        "results": results,
        "access": {"tier": principal.access_context.tier, "message": None},
        "page_size": page_size,
        "returned_count": len(results),
        "has_next": has_next,
        "next_cursor": next_cursor,
    }
    value_notes = _filter_value_notes(deps, parsed_args_raw)
    if standard_ids or value_notes:
        interpretation = _standard_id_interpretation(deps, standard_ids) if standard_ids else {"notes": []}
        if standard_ids:
            cast(list[str], interpretation["notes"]).append(
                "To say how often a clause appears, use search_agreements. It counts the matches and the labeled agreements."
            )
        cast(list[str], interpretation["notes"]).extend(value_notes)
        response["interpretation"] = interpretation
    return McpToolResult(
        text=f"Returned {len(results)} agreement(s).",
        structured_content=with_dump_version(response, parsed_args_raw),
    )


_SEARCH_RATE_LIMIT_WINDOW_SECONDS = 60.0
_SEARCH_RATE_LIMIT_PER_MINUTE = 120
_TEXT_QUERY_RATE_LIMIT_PER_MINUTE = 30
_SEARCH_RATE_LIMIT_MAX_KEYS = 10000
_search_rate_limit_lock = Lock()
_search_rate_limit_state: dict[str, dict[str, float | int]] = {}


def _search_rate_limit_now() -> float:
    return time.monotonic()


def _prune_search_rate_limit_state(now: float) -> None:
    if len(_search_rate_limit_state) < _SEARCH_RATE_LIMIT_MAX_KEYS:
        return
    cutoff = now - _SEARCH_RATE_LIMIT_WINDOW_SECONDS
    expired = [key for key, state in _search_rate_limit_state.items() if float(state["ts"]) < cutoff]
    for key in expired:
        del _search_rate_limit_state[key]


def _check_search_rate_limit(principal: McpPrincipal, *, text_query: bool = False) -> None:
    # The counters live in this process's memory, so each gunicorn worker (and each
    # machine) keeps its own count: an account can reach the limit once per worker.
    buckets: list[tuple[str, int, str]] = []
    if text_query:
        buckets.append(("text_query", _TEXT_QUERY_RATE_LIMIT_PER_MINUTE, "search_sections calls with text_query"))
    buckets.append(("search", _SEARCH_RATE_LIMIT_PER_MINUTE, "search_* calls"))
    now = _search_rate_limit_now()
    window = _SEARCH_RATE_LIMIT_WINDOW_SECONDS
    with _search_rate_limit_lock:
        _prune_search_rate_limit_state(now)
        for bucket, per_minute, label in buckets:
            key = f"{bucket}:{principal.user_id}"
            state = _search_rate_limit_state.get(key)
            if state is None or (now - float(state["ts"])) >= window:
                _search_rate_limit_state[key] = {"ts": now, "count": 1}
                continue
            count = int(state["count"]) + 1
            state["count"] = count
            if count <= per_minute:
                continue
            retry_after = max(1, math.ceil(window - (now - float(state["ts"]))))
            _abort_invalid_argument(
                f"Search rate limit reached ({per_minute} {label} per minute per account). "
                f"Retry in {retry_after} seconds.",
                data={
                    "category": "rate_limited",
                    "limit": bucket,
                    "limit_per_minute": per_minute,
                    "window_seconds": int(window),
                    "retry_after_seconds": retry_after,
                    "retryable": True,
                },
            )


def _search_agreements(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:search")
    parsed_args = _validate_payload(search_agreements_args_schema(), payload)
    _check_search_rate_limit(principal)
    page = _normalized_page(cast(int, parsed_args["page"]))
    page_size = _normalized_page_size(cast(int, parsed_args["page_size"]))
    sort_by = cast(str, parsed_args["sort_by"])
    sort_dir = cast(str, parsed_args["sort_dir"])
    query = cast(str, parsed_args["query"]).strip()
    requested_fields = cast(list[str], parsed_args.get("fields", []))

    agreements = deps.Agreements
    year_expr = agreement_year_expr()

    q = served_agreements_query(
        deps,
        agreements.agreement_uuid,
        year_expr.label("year"),
        agreements.target,
        agreements.acquirer,
        agreements.filing_date,
        agreements.url,
        agreements.verified,
        agreements.transaction_price_total,
        agreements.deal_status,
        _section_count_column(deps),
    )

    for predicate in agreement_filter_predicates(
        agreements,
        parsed_args,
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    ):
        q = q.filter(predicate)

    company_names: set[str] | None = None
    if query:
        if is_filing_year_query(query):
            q = q.filter(year_expr == int(query))
        else:
            targets = matching_company_names(deps, "targets", query)
            acquirers = matching_company_names(deps, "acquirers", query)
            company_names = {*targets, *acquirers}
            q = q.filter(or_(agreements.target.in_(targets), agreements.acquirer.in_(acquirers)))

    section_uuid = cast(str | None, parsed_args["section_uuid"])
    standard_ids = [v for v in cast(list[str], parsed_args["standard_id"]) if v]
    standard_ids_expanded = False
    taxonomy_filters: list[dict[str, str]] = []
    unrecognized_standard_ids: list[str] = []
    labeled_agreement_count = 0
    if standard_ids:
        # The matching IDs and a cached set cost less than a second query over the labels.
        labeled = labeled_agreement_uuids("clauses")
        unlabeled_q = q.filter(section_exists_filter(deps, section_uuid.strip())) if section_uuid else q
        matching = cast(list[tuple[str]], unlabeled_q.with_entities(agreements.agreement_uuid).all())
        labeled_agreement_count = sum(agreement_uuid in labeled for (agreement_uuid,) in matching)
        _, unrecognized_standard_ids = _partition_known_standard_ids(deps, standard_ids)
        standard_ids_key = tuple(sorted(set(standard_ids)))
        expanded = list(expand_taxonomy_standard_ids_cached(standard_ids_key))
        standard_ids_expanded = set(expanded) != set(standard_ids_key)
        q = _agreement_label_query(deps, q, expanded, section_uuid)
        seen_taxonomy: set[str] = set()
        for sid in standard_ids:
            if sid in seen_taxonomy:
                continue
            seen_taxonomy.add(sid)
            taxonomy_filters.append(
                {
                    "standard_id": sid,
                    "match_mode": "expanded_descendants" if standard_ids_expanded else "exact_node",
                }
            )
    elif section_uuid:
        q = q.filter(section_exists_filter(deps, section_uuid.strip()))

    total_count = to_int(cast(object, q.with_entities(func.count(agreements.agreement_uuid)).scalar()))
    q = order_agreements(q, agreements=agreements, sort_by=sort_by, sort_direction=sort_dir)
    offset = (page - 1) * page_size
    items = cast(list[object], q.offset(offset).limit(page_size).all())
    meta = pagination_metadata(total_count=total_count, page=page, page_size=page_size)

    page_items: list[dict[str, object]] = []
    for row in items:
        row_map = row_mapping_as_dict(cast(object, row))
        if standard_ids and not row_map["current_match"]:
            raise SectionIndexUnavailable()
        verified_value = row_map.get("verified")
        item: dict[str, object] = {
            "agreement_uuid": _json_compatible_value(row_map.get("agreement_uuid")),
            "year": _json_compatible_value(row_map.get("year")),
            "target": _json_compatible_value(row_map.get("target")),
            "acquirer": _json_compatible_value(row_map.get("acquirer")),
            "filing_date": _json_compatible_value(row_map.get("filing_date")),
            "url": _json_compatible_value(row_map.get("url")),
            "verified": bool(verified_value) if verified_value is not None else False,
            "section_count": _json_compatible_value(row_map.get("section_count")),
        }
        if sort_by == "value" or "transaction_price_total" in requested_fields:
            item["transaction_price_total"] = to_float_or_none(row_map.get("transaction_price_total"))
        if sort_by == "value" or "deal_status" in requested_fields:
            item["deal_status"] = _json_compatible_value(row_map.get("deal_status"))
        page_items.append(item)
    _attach_pandects_urls(page_items)
    if _needs_counsel(requested_fields):
        _attach_counsel(page_items, deps=deps)
    results = [_project_result_fields(item, requested_fields=requested_fields) for item in page_items]

    interpretation = _agreement_filter_interpretation(
        parsed_args,
        query=query,
        query_note=(
            None
            if company_names is None
            else company_query_note(query, name_count=len(company_names), total_count=total_count)
        ),
        taxonomy_filters=taxonomy_filters,
        unrecognized_standard_ids=unrecognized_standard_ids,
    )
    if sort_by == "value" and not parsed_args["deal_status"]:
        cast(list[str], interpretation["notes"]).append(
            "Pending and cancelled deals are included. Filter with deal_status, or "
            + ("see it in each row." if not requested_fields or "deal_status" in requested_fields else "add it to fields.")
        )
    cast(list[str], interpretation["notes"]).extend(_filter_value_notes(deps, parsed_args))
    response = {
        "results": results,
        "returned_count": len(results),
        "count_metadata": _count_metadata_payload(
            mode="exact",
            method="query_count",
            planning_reliability="high",
            exact_count_requested=False,
        ),
        "interpretation": interpretation,
        **meta,
    }
    if standard_ids:
        response["labeled_agreement_count"] = labeled_agreement_count
    return McpToolResult(
        text=f"Found {len(results)} agreement(s) on page {page}.",
        structured_content=with_dump_version(response, parsed_args),
    )


def _get_agreement(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    validated_args = _validate_payload(McpAgreementArgsSchema(), payload)
    parsed_args = cast(AgreementReadArgsPayload, cast(object, validated_args))
    include_xml = bool(validated_args.get("include_xml", False))
    agreement_uuid = cast(str, validated_args["agreement_uuid"]).strip()
    focus_section_uuid = parsed_args.get("focus_section_uuid")
    if focus_section_uuid is not None:
        focus_section_uuid = focus_section_uuid.strip()
        if not SECTION_ID_RE.match(focus_section_uuid):
            _abort_invalid_argument("Invalid focus_section_uuid.")
    neighbor_sections_int = parsed_args["neighbor_sections"]
    allow_fulltext = "agreements:read_fulltext" in principal.scopes

    # Same eligibility gate as the REST getAgreement: a gated, unverified agreement 404s.
    include_sources = parsed_args["include_sources"]
    row_map = get_agreement_row(
        deps, agreement_uuid, include_xml=include_xml, include_sources=include_sources
    )
    if row_map is None:
        abort(404)

    response = row_to_agreement_metadata(row_map, convert=_json_compatible_value)
    response["xml_included"] = include_xml
    _decorate_industry_labels(response, label_by_code=naics_label_by_code())
    _attach_pandects_urls([response])
    _attach_counsel([response], deps=deps)
    if include_sources:
        response.update(agreement_sources(row_map.get("metadata_sources"), response))
    if include_xml:
        xml_content_obj = row_map.get("xml")
        xml_content = xml_content_obj if isinstance(xml_content_obj, str) else ""
        if allow_fulltext:
            response["xml"] = xml_content
            response["is_redacted"] = False
        else:
            try:
                response["xml"] = redact_agreement_xml(
                    xml_content,
                    focus_section_uuid=focus_section_uuid,
                    neighbor_sections=neighbor_sections_int,
                )
            except ValueError as exc:
                # A plain BadRequest keeps the generic invalid-params message.
                abort(400, description=str(exc))
            response["is_redacted"] = True
    return McpToolResult(
        text=f"Fetched agreement {agreement_uuid}.",
        structured_content=response,
    )


def _agreement_key(value: str) -> str:
    return value.lower() if UUID_RE.fullmatch(value) else value


def _batch_agreement_ids(values: list[str]) -> list[str]:
    # Match the database keys before deduplicating in first-request order.
    ids = list(dict.fromkeys(_agreement_key(value.strip()) for value in values if value.strip()))
    if not ids:
        _abort_invalid_argument("No valid agreement_uuids provided.")
    return ids


def _batch_section_ids(values: list[str]) -> list[str]:
    ids: dict[str, None] = {}
    for value in values:
        section_id = value.strip()
        if not section_id:
            continue
        if not SECTION_ID_RE.fullmatch(section_id):
            _abort_invalid_argument(f"Invalid section_uuid: {section_id}")
        ids[section_id.lower()] = None
    if not ids:
        _abort_invalid_argument("No valid section_uuids provided.")
    return list(ids)


def _get_agreements_batch(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = _validate_payload(McpBatchAgreementsArgsSchema(), payload)
    agreement_uuids = _batch_agreement_ids(cast(list[str], parsed_args["agreement_uuids"]))

    rows = cast(
        list[object],
        served_agreements_query(deps, *agreement_metadata_columns(deps))
        .filter(deps.Agreements.agreement_uuid.in_(agreement_uuids))
        .all(),
    )
    row_by_uuid: dict[str, dict[str, object]] = {}
    for row in rows:
        row_map = row_mapping_as_dict(cast(object, row))
        uuid = row_map.get("agreement_uuid")
        if isinstance(uuid, str):
            row_by_uuid[_agreement_key(uuid)] = row_map

    resolved_uuids = [uuid for uuid in agreement_uuids if uuid in row_by_uuid]
    unresolved_uuids = [uuid for uuid in agreement_uuids if uuid not in row_by_uuid]
    label_by_code = naics_label_by_code()

    results: list[dict[str, object]] = []
    for uuid in resolved_uuids:
        item = row_to_agreement_metadata(row_by_uuid[uuid], convert=_json_compatible_value)
        _decorate_industry_labels(item, label_by_code=label_by_code)
        results.append(item)
    _attach_pandects_urls(results)
    _attach_counsel(results, deps=deps)

    response: dict[str, object] = {
        "results": results,
        "returned_count": len(results),
    }
    # Mirrors get_sections_batch / list_agreement_sections_batch: a uuid that matches no
    # retrievable agreement is omitted from results rather than returned as a hollow
    # entry, so a shorter result list must not be read as an absence -- check this block.
    if unresolved_uuids:
        response["unresolved_agreement_uuids"] = unresolved_uuids
        response["interpretation"] = {
            "notes": [
                "No retrievable agreement was found for agreement_uuid(s): "
                + ", ".join(unresolved_uuids)
                + ". These are omitted from results entirely; they are not agreements "
                "with empty metadata. Verify the UUID with search_agreements or "
                "list_agreements."
            ],
            "unresolved_agreement_uuids": unresolved_uuids,
        }
    return McpToolResult(
        text=f"Returned metadata for {len(results)} agreement(s).",
        structured_content=response,
    )


def _get_section(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpSectionArgsSchema(), payload)
    section_uuid = cast(str, parsed_args["section_uuid"]).strip()
    if not SECTION_ID_RE.match(section_uuid):
        _abort_invalid_argument("Invalid section_uuid.")

    # Same lookup (and eligibility gate) as the REST getSection.
    section = get_section(deps, section_uuid)
    if section is None:
        abort(404)
    response = {key: value for key, value in section.items() if key != "section_standard_id"}
    _attach_pandects_urls([response])
    return McpToolResult(
        text=f"Fetched section {section_uuid}.",
        structured_content=response,
    )


def _suggest_clause_families(
    deps: ReferenceDataDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpSuggestClauseFamiliesArgsSchema(), payload)
    concept = cast(str, parsed_args["concept"]).strip()
    taxonomy = cast(str, parsed_args["taxonomy"])
    top_k = cast(int, parsed_args["top_k"])
    matches = _ranked_taxonomy_matches(deps=deps, concept=concept, taxonomy=taxonomy, top_k=top_k)
    coverage, coverage_note = _taxonomy_coverage(matches)
    if coverage != "canonical":
        # Tax concepts and deal concepts are separate trees; a caller who asked the
        # wrong one would otherwise read a tax topic as missing from the corpus.
        other = "clauses" if taxonomy == "tax_clauses" else "tax_clauses"
        elsewhere = _ranked_taxonomy_matches(deps=deps, concept=concept, taxonomy=other, top_k=1)
        if elsewhere and (
            elsewhere[0]["fit"] == "canonical" or elsewhere[0]["scope_note"] == _BROADER_LABEL_NOTE
        ):
            coverage_note += (
                f" The other taxonomy names this concept: call again with taxonomy='{other}' "
                f"({elsewhere[0]['label']}, {elsewhere[0]['standard_id']})."
            )
    response = {
        "concept": concept,
        "taxonomy": taxonomy,
        "matches": matches,
        "returned_count": len(matches),
        "coverage": coverage,
        "coverage_note": coverage_note,
    }
    return McpToolResult(
        text=f"Suggested {len(matches)} clause family match(es) for '{concept}'.",
        structured_content=response,
    )


def _get_section_snippet(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpSectionSnippetArgsSchema(), payload)
    section_uuid = cast(str, parsed_args["section_uuid"]).strip().lower()
    if not SECTION_ID_RE.match(section_uuid):
        _abort_invalid_argument("Invalid section_uuid.")
    row = (
        deps.db.session.query(
            deps.Sections.agreement_uuid.label("agreement_uuid"),
            deps.Sections.section_uuid.label("section_uuid"),
            deps.Sections.article_title.label("article_title"),
            deps.Sections.section_title.label("section_title"),
            coalesced_section_standard_ids().label("section_standard_ids"),
            deps.Sections.xml_content.label("xml_content"),
        )
        .join(deps.XML, section_latest_xml_join_condition())
        .join(deps.Agreements, deps.Agreements.agreement_uuid == deps.Sections.agreement_uuid)
        .filter(
            deps.Sections.section_uuid == section_uuid,
            agreement_is_public_eligible_expr(deps.Agreements),
        )
        .first()
    )
    if row is None:
        abort(404)

    row_map = row_mapping_as_dict(cast(object, row))
    xml_text = _extract_text_from_xml(row_map.get("xml_content"))
    monetary_values, monetary_values_truncated = _extract_monetary_values_with_truncation(xml_text)
    focus_terms = [term for term in cast(list[str], parsed_args["focus_terms"]) if term.strip()]
    snippet, matched_terms = _focused_snippet(
        xml_text,
        focus_terms=focus_terms,
        max_chars=cast(int, parsed_args["max_chars"]),
    )
    response = {
        "agreement_uuid": row_map.get("agreement_uuid"),
        "section_uuid": section_uuid,
        "standard_id": parse_section_standard_ids(row_map.get("section_standard_ids")),
        "article_title": row_map.get("article_title"),
        "section_title": row_map.get("section_title"),
        "snippet": snippet,
        "matched_terms": matched_terms,
        "source_length": len(xml_text),
        "monetary_values": monetary_values,
        "monetary_values_truncated": monetary_values_truncated,
    }
    _attach_pandects_urls([response])
    return McpToolResult(
        text=f"Returned a focused snippet for section {section_uuid}.",
        structured_content=response,
    )


def _get_section_snippets_batch(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpBatchSectionSnippetsArgsSchema(), payload)
    section_uuids = _batch_section_ids(cast(list[str], parsed_args["section_uuids"]))
    focus_terms = [t for t in cast(list[str], parsed_args["focus_terms"]) if t.strip()]
    max_chars = cast(int, parsed_args["max_chars"])

    rows = cast(
        list[object],
        deps.db.session.query(
            deps.Sections.agreement_uuid.label("agreement_uuid"),
            deps.Sections.section_uuid.label("section_uuid"),
            deps.Sections.article_title.label("article_title"),
            deps.Sections.section_title.label("section_title"),
            coalesced_section_standard_ids().label("section_standard_ids"),
            deps.Sections.xml_content.label("xml_content"),
        )
        .join(deps.XML, section_latest_xml_join_condition())
        .join(deps.Agreements, deps.Agreements.agreement_uuid == deps.Sections.agreement_uuid)
        .filter(
            deps.Sections.section_uuid.in_(section_uuids),
            agreement_is_public_eligible_expr(deps.Agreements),
        )
        .all(),
    )
    row_by_uuid: dict[str, dict[str, object]] = {}
    for row in rows:
        row_map = row_mapping_as_dict(cast(object, row))
        suuid = row_map.get("section_uuid")
        if isinstance(suuid, str):
            row_by_uuid[suuid.lower()] = row_map

    results: list[dict[str, object]] = []
    unresolved_section_uuids: list[str] = []
    for suuid in section_uuids:
        row_map = row_by_uuid.get(suuid)
        if row_map is None:
            unresolved_section_uuids.append(suuid)
            continue
        xml_text = _extract_text_from_xml(row_map.get("xml_content"))
        monetary_values, monetary_values_truncated = _extract_monetary_values_with_truncation(xml_text)
        snippet, matched_terms = _focused_snippet(xml_text, focus_terms=focus_terms, max_chars=max_chars)
        results.append(
            {
                "agreement_uuid": row_map.get("agreement_uuid"),
                "section_uuid": suuid,
                "standard_id": parse_section_standard_ids(row_map.get("section_standard_ids")),
                "article_title": row_map.get("article_title"),
                "section_title": row_map.get("section_title"),
                "snippet": snippet,
                "matched_terms": matched_terms,
                "source_length": len(xml_text),
                "monetary_values": monetary_values,
                "monetary_values_truncated": monetary_values_truncated,
            }
        )
    _attach_pandects_urls(results)

    response: dict[str, object] = {
        "results": results,
        "returned_count": len(results),
    }
    if unresolved_section_uuids:
        response["unresolved_section_uuids"] = unresolved_section_uuids
        response["interpretation"] = {
            "notes": [
                "No section was found for section_uuid(s): "
                + ", ".join(unresolved_section_uuids)
                + ". These are absent from the response entirely; they are not sections "
                "with empty content."
            ],
            "unresolved_section_uuids": unresolved_section_uuids,
        }
    return McpToolResult(
        text=f"Returned snippets for {len(results)} section(s).",
        structured_content=response,
    )


def _get_sections_batch(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpBatchSectionsArgsSchema(), payload)
    section_uuids = _batch_section_ids(cast(list[str], parsed_args["section_uuids"]))

    sections = deps.Sections
    xml = deps.XML
    agreements = deps.Agreements
    db = deps.db
    year_expr = agreement_year_expr().label("year")

    rows = cast(
        list[object],
        db.session.query(
            sections.agreement_uuid.label("agreement_uuid"),
            sections.section_uuid.label("section_uuid"),
            coalesced_section_standard_ids().label("section_standard_ids"),
            sections.article_title.label("article_title"),
            sections.section_title.label("section_title"),
            sections.xml_content.label("xml_content"),
            year_expr,
            agreements.target.label("target"),
            agreements.acquirer.label("acquirer"),
            agreements.filing_date.label("filing_date"),
            agreements.transaction_price_total.label("transaction_price_total"),
        )
        .join(xml, section_latest_xml_join_condition())
        .join(agreements, agreements.agreement_uuid == sections.agreement_uuid)
        .filter(
            sections.section_uuid.in_(section_uuids),
            agreement_is_public_eligible_expr(agreements),
        )
        .all(),
    )

    max_xml_chars = cast(int | None, parsed_args["max_xml_chars"])

    row_by_uuid: dict[str, dict[str, object]] = {}
    for row in rows:
        row_map = row_mapping_as_dict(cast(object, row))
        suuid = row_map.get("section_uuid")
        if isinstance(suuid, str):
            row_by_uuid[suuid.lower()] = row_map

    results: list[dict[str, object]] = []
    unresolved_section_uuids: list[str] = []
    for suuid in section_uuids:
        row_map = row_by_uuid.get(suuid)
        if row_map is None:
            unresolved_section_uuids.append(suuid)
            continue
        xml_content = row_map.get("xml_content")
        xml_text = _extract_text_from_xml(xml_content)
        monetary_values, monetary_values_truncated = _extract_monetary_values_with_truncation(xml_text)
        xml_truncated = False
        if max_xml_chars is not None and isinstance(xml_content, str) and len(xml_content) > max_xml_chars:
            xml_content = xml_content[:max_xml_chars]
            xml_truncated = True
        results.append(
            {
                "agreement_uuid": row_map.get("agreement_uuid"),
                "section_uuid": suuid,
                "standard_id": parse_section_standard_ids(row_map.get("section_standard_ids")),
                "article_title": row_map.get("article_title"),
                "section_title": row_map.get("section_title"),
                "xml": xml_content,
                "xml_truncated": xml_truncated,
                "target": row_map.get("target"),
                "acquirer": row_map.get("acquirer"),
                "year": _json_compatible_value(row_map.get("year")),
                "filing_date": _json_compatible_value(row_map.get("filing_date")),
                "transaction_price_total": _json_compatible_value(row_map.get("transaction_price_total")),
                "monetary_values": monetary_values,
                "monetary_values_truncated": monetary_values_truncated,
            }
        )
    _attach_pandects_urls(results)

    response: dict[str, object] = {
        "results": results,
        "returned_count": len(results),
    }
    # Name each uuid that resolves to no row, so a shorter result list is not read as
    # a real absence.
    if unresolved_section_uuids:
        response["unresolved_section_uuids"] = unresolved_section_uuids
        response["interpretation"] = {
            "notes": [
                "No section was found for section_uuid(s): "
                + ", ".join(unresolved_section_uuids)
                + ". These are absent from the response entirely; they are not sections "
                "with empty content."
            ],
            "unresolved_section_uuids": unresolved_section_uuids,
        }
    return McpToolResult(
        text=f"Returned {len(results)} full section(s).",
        structured_content=response,
    )


def _section_listing_query(
    deps: AgreementsDeps, agreement_uuids: list[str], parsed_args: dict[str, object]
) -> tuple[Any, dict[str, int]]:
    """Ordered headings and unfiltered counts for the same XML served by get_section."""
    sections, agreements = deps.Sections, deps.Agreements
    query = (
        deps.db.session.query(
            sections.section_uuid,
            sections.agreement_uuid,
            coalesced_section_standard_ids().label("section_standard_ids"),
            sections.article_title,
            sections.section_title,
            agreements.target,
            agreements.acquirer,
            agreements.filing_date,
            agreements.verified,
        )
        .join(deps.XML, section_latest_xml_join_condition())
        .join(agreements, agreements.agreement_uuid == sections.agreement_uuid)
        .filter(
            sections.agreement_uuid.in_(agreement_uuids),
            agreement_is_public_eligible_expr(agreements),
        )
    )
    # Count from the served agreements so an empty outline still resolves its UUID.
    counts = (
        served_agreements_query(deps, agreements.agreement_uuid, _section_count_column(deps))
        .filter(agreements.agreement_uuid.in_(agreement_uuids))
        .all()
    )

    keys = {
        "document_order": (sections.article_order, sections.section_order),
        "article_title": (sections.article_title,),
        "section_title": (sections.section_title,),
        "section_uuid": (),
    }[cast(str, parsed_args["sort_by"])]
    direction = desc if parsed_args["sort_direction"] == "desc" else asc
    order = [direction(column) for column in (*keys, sections.section_uuid)]
    return query.order_by(sections.agreement_uuid, *order), dict(counts)


def _filtered_headings(query: Any, standard_ids: list[str]) -> list[object]:
    rows = cast(list[object], query.all())
    if not standard_ids:
        return rows
    # Only the requested agreements' headings are in scope. Their displayed
    # labels can change before the separate search index is rebuilt.
    labels = set(expand_taxonomy_standard_ids_cached(tuple(sorted(set(standard_ids)))))
    return [
        row for row in rows
        if not labels.isdisjoint(parse_section_standard_ids(row_mapping_as_dict(row)["section_standard_ids"]))
    ]


def _section_listing_entry(row: object, *, include_standard_ids: bool) -> dict[str, object]:
    data = row_mapping_as_dict(row)
    entry = {
        "agreement_uuid": data.get("agreement_uuid"),
        "section_uuid": data.get("section_uuid"),
        "article_title": data.get("article_title"),
        "section_title": data.get("section_title"),
        "target": data.get("target"),
        "acquirer": data.get("acquirer"),
        "year": year_from_filing_date_value(data.get("filing_date")),
        "verified": bool(data.get("verified")),
    }
    if include_standard_ids:
        entry["standard_id"] = parse_section_standard_ids(data.get("section_standard_ids"))
    return entry


def _list_agreement_sections(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpListAgreementSectionsArgsSchema(), payload)
    agreement_uuid = _agreement_key(cast(str, parsed_args["agreement_uuid"]).strip())
    if agreement_uuid == "":
        _abort_invalid_argument("Invalid agreement_uuid.")

    page = _normalized_page(cast(int, parsed_args["page"]))
    page_size = _normalized_page_size(cast(int, parsed_args["page_size"]))
    include_standard_ids = cast(bool, parsed_args["include_standard_ids"])
    q, counts = _section_listing_query(deps, [agreement_uuid], parsed_args)
    if not counts:
        abort(404)
    served_agreement_uuid, total_agreement_sections = next(iter(counts.items()))
    offset = (page - 1) * page_size
    standard_ids = cast(list[str], parsed_args["standard_id"])
    if standard_ids:
        matched = _filtered_headings(q, standard_ids)
        total_count = len(matched)
        rows = matched[offset:offset + page_size]
    else:
        total_count = total_agreement_sections
        rows = cast(list[object], q.offset(offset).limit(page_size).all())
    meta = pagination_metadata(total_count=total_count, page=page, page_size=page_size)

    results = [
        _section_listing_entry(row, include_standard_ids=include_standard_ids)
        for row in rows
    ]

    response: dict[str, object] = {
        "agreement_uuid": agreement_uuid,
        # One link for the outline. A copy on every heading would repeat the agreement's
        # URL up to several hundred times.
        "pandects_url": _pandects_url(served_agreement_uuid),
        "total_agreement_sections": total_agreement_sections,
        "results": results,
        "returned_count": len(results),
        **meta,
    }
    if any(standard_ids):
        response["interpretation"] = _standard_id_interpretation(deps, standard_ids)
    return McpToolResult(
        text=f"Returned {len(results)} section(s) for agreement {agreement_uuid}.",
        structured_content=response,
    )


def _list_agreement_sections_batch(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpBatchAgreementSectionsArgsSchema(), payload)
    agreement_uuids = _batch_agreement_ids(cast(list[str], parsed_args["agreement_uuids"]))

    include_standard_ids = cast(bool, parsed_args["include_standard_ids"])
    max_sections_per_agreement = cast(int, parsed_args["max_sections_per_agreement"])
    q, counts = _section_listing_query(deps, agreement_uuids, parsed_args)
    unfiltered_counts = {_agreement_key(uuid): count for uuid, count in counts.items()}
    standard_ids = cast(list[str], parsed_args["standard_id"])
    rows = _filtered_headings(q, standard_ids)
    resolved_uuids = [uuid for uuid in agreement_uuids if uuid in unfiltered_counts]
    unresolved_uuids = [uuid for uuid in agreement_uuids if uuid not in unfiltered_counts]

    grouped: dict[str, list[dict[str, object]]] = {uuid: [] for uuid in resolved_uuids}
    for row in rows:
        entry = _section_listing_entry(row, include_standard_ids=include_standard_ids)
        uuid = entry["agreement_uuid"]
        if isinstance(uuid, str):
            key = _agreement_key(uuid)
            if key in grouped:
                grouped[key].append(entry)

    per_agreement: list[dict[str, object]] = []
    for uuid in resolved_uuids:
        entries = grouped[uuid]
        truncated = len(entries) > max_sections_per_agreement
        per_agreement.append(
            {
                "agreement_uuid": uuid,
                "pandects_url": _pandects_url(uuid),
                "total_agreement_sections": unfiltered_counts[uuid],
                "sections": entries[:max_sections_per_agreement],
                "section_count": min(len(entries), max_sections_per_agreement),
                "matched_section_count": len(entries),
                "sections_truncated": truncated,
            }
        )
    total_sections = sum(cast(int, item["section_count"]) for item in per_agreement)
    response: dict[str, object] = {
        "results": per_agreement,
        "returned_agreement_count": len(per_agreement),
        "total_section_count": total_sections,
    }
    interpretation = _standard_id_interpretation(deps, standard_ids) if any(standard_ids) else {"notes": []}
    if unresolved_uuids:
        response["unresolved_agreement_uuids"] = unresolved_uuids
        interpretation["unresolved_agreement_uuids"] = unresolved_uuids
        cast(list[str], interpretation["notes"]).insert(
            0,
            "No retrievable agreement was found for agreement_uuid(s): "
            + ", ".join(unresolved_uuids)
            + ". These are omitted from results; they are not agreements with zero "
            "sections. Verify the UUID with search_agreements or list_agreements.",
        )
    if interpretation["notes"]:
        response["interpretation"] = interpretation
    return McpToolResult(
        text=f"Returned sections for {len(per_agreement)} agreement(s), {total_sections} section(s) total.",
        structured_content=response,
    )


def _search_sections(
    deps: SectionsServiceDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
    agreements_deps: AgreementsDeps,
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    validated = cast(
        "dict[str, object]", cast(object, _validate_payload(McpSectionsArgsSchema(), payload))
    )
    parsed_args = cast(SectionsArgsPayload, cast(object, validated))
    text_query = cast("str | None", validated.get("text_query"))
    _check_search_rate_limit(principal, text_query=bool(text_query and text_query.strip()))
    include_xml = parsed_args["include_xml"]
    # These three always load: the schema declares a load_default for each.
    include_snippet = cast(bool, validated["include_snippet"])
    snippet_focus_terms = [
        term for term in cast("list[str]", validated["snippet_focus_terms"]) if term.strip()
    ]
    snippet_max_chars = cast(int, validated["snippet_max_chars"])
    response = run_sections(
        deps,
        ctx=principal.access_context,
        parsed_args=parsed_args,
        hydrate_xml=include_xml or include_snippet,
    )
    results = cast(list[dict[str, object]], response.get("results", []))

    interpretation = cast(dict[str, object], response["interpretation"])
    notes = cast(list[str], interpretation["notes"])
    requested_standard_ids = [v for v in cast(list[str], parsed_args["standard_id"]) if v]

    # Snippets require source XML; derive them before optional XML is dropped.
    if include_snippet:
        patterns = (
            text_match_patterns(text_query, parsed_args["text_match_mode"])
            if text_query and not snippet_focus_terms else None
        )
        quotes: dict[str, list[str]] | None = None
        if requested_standard_ids and patterns is None and not snippet_focus_terms:
            found = {sid for item in results for sid in cast(list[str], item["standard_id"])}
            quotes = label_quotes(
                [cast(str, item["section_uuid"]) for item in results],
                found.intersection(expand_taxonomy_standard_ids_cached(tuple(sorted(set(requested_standard_ids))))),
            )
        for item in results:
            xml_text = _extract_text_from_xml(item.get("xml"))
            if patterns is not None:
                snippet, matched_terms = text_match_snippet(
                    xml_text, patterns=patterns, max_chars=snippet_max_chars
                )
            elif quotes is not None:
                snippet, matched_terms = quoted_snippet(
                    xml_text, quotes=quotes.get(cast(str, item["section_uuid"]), []), max_chars=snippet_max_chars
                )
            else:
                snippet, matched_terms = _focused_snippet(
                    xml_text, focus_terms=snippet_focus_terms, max_chars=snippet_max_chars
                )
            item["snippet"] = snippet
            item["matched_terms"] = matched_terms
            item["source_length"] = len(xml_text)
            monetary_values, monetary_values_truncated = _extract_monetary_values_with_truncation(xml_text)
            item["monetary_values"] = monetary_values
            item["monetary_values_truncated"] = monetary_values_truncated
        if quotes is not None and any(not item["matched_terms"] for item in results):
            notes.append(
                "A snippet with empty matched_terms is the start of its section: the words that the label rests "
                "on were not found there. Pass snippet_focus_terms to see another part."
            )

    if not include_xml:
        for item in results:
            item.pop("xml", None)

    _attach_pandects_urls(results)
    # `id` copies `section_uuid` for the web client's list keys; MCP results omit it.
    for item in results:
        item.pop("id", None)
        # transaction_price_total is always emitted top-level, so echoing it inside the
        # requested metadata block repeats the same value under two keys in every result.
        metadata = item.get("metadata")
        if isinstance(metadata, dict):
            _ = metadata.pop("transaction_price_total", None)
            if not metadata:
                _ = item.pop("metadata", None)

    # The service counts distinct agreements within the current page only. Beside a
    # corpus-wide `total_count`, the unqualified name reads as "241 sections across 3
    # agreements", so name the scope explicitly.
    if "unique_agreement_count" in response:
        response["page_unique_agreement_count"] = response.pop("unique_agreement_count")

    if requested_standard_ids:
        _, unrecognized_standard_ids = _partition_known_standard_ids(
            agreements_deps, requested_standard_ids
        )
        if unrecognized_standard_ids:
            interpretation["unrecognized_standard_ids"] = unrecognized_standard_ids
            notes.append(unrecognized_standard_ids_note(unrecognized_standard_ids))
    notes.extend(_filter_value_notes(agreements_deps, validated))
    if text_query:
        notes.append(
            "text_query searched section bodies, not headings, so a section with these words only in its "
            "heading does not match."
            + (
                ""
                if requested_standard_ids
                else " To find a clause by its subject, call suggest_clause_families and filter by "
                "standard_id. Only part of the agreements have labels, so neither search proves "
                "that a clause is absent."
            )
        )

    all_standard_ids: set[str] = set()
    for item in results:
        for sid in cast(list[str], item.get("standard_id", [])):
            if isinstance(sid, str):
                all_standard_ids.add(sid)
    if all_standard_ids:
        db = deps.db
        label_rows = cast(
            list[tuple[object, object]],
            [
                row
                for model in (agreements_deps.TaxonomyL1, agreements_deps.TaxonomyL2, agreements_deps.TaxonomyL3)
                for row in db.session.query(model.standard_id, model.label)
                .filter(model.standard_id.in_(all_standard_ids))
                .all()
            ],
        )
        standard_id_labels: dict[str, str] = {
            sid: label
            for sid, label in label_rows
            if isinstance(sid, str) and isinstance(label, str)
        }
        response["standard_id_labels"] = standard_id_labels

    metadata_dicts = [
        metadata
        for item in results
        for metadata in [item.get("metadata")]
        if isinstance(metadata, dict) and ("target_industry" in metadata or "acquirer_industry" in metadata)
    ]
    if metadata_dicts:
        label_by_code = naics_label_by_code()
        for metadata in metadata_dicts:
            _decorate_industry_labels(cast(dict[str, object], metadata), label_by_code=label_by_code)

    count = len(results)
    return McpToolResult(
        text=f"Returned {count} section(s).",
        structured_content=with_dump_version(response, validated),
    )


def _search_tax_clauses(
    deps: TaxClausesServiceDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
    agreements_deps: AgreementsDeps,
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = cast(
        TaxClausesArgsPayload,
        cast(object, _validate_payload(TaxClausesArgsSchema(), payload)),
    )
    _check_search_rate_limit(principal)
    response = run_tax_clauses(deps, ctx=principal.access_context, parsed_args=parsed_args)
    results = cast(list[dict[str, object]], response.get("results", []))
    tax_standard_ids = [v for v in parsed_args["tax_standard_id"] if v]
    _, unrecognized_tax_standard_ids = _partition_known_tax_standard_ids(deps, tax_standard_ids)
    interpretation = _tax_search_interpretation(
        tax_standard_ids=tax_standard_ids,
        unrecognized=unrecognized_tax_standard_ids,
    )
    value_notes = _filter_value_notes(
        agreements_deps, cast(dict[str, object], cast(object, parsed_args))
    )
    if parsed_args["include_rep_warranty"] is None and not names_tax_representation(tax_standard_ids):
        value_notes.append(
            "Clauses inside representations and warranties are left out. "
            "Set include_rep_warranty to true to include them."
        )
    if value_notes:
        interpretation = interpretation or {"notes": []}
        cast(list[str], interpretation["notes"]).extend(value_notes)
    if interpretation is not None:
        response["interpretation"] = interpretation
    # clause_uuid identifies the row; `id` is a verbatim copy of it, so MCP results
    # omit it, as search_sections omits its copy of section_uuid.
    for result in results:
        _ = result.pop("id", None)
    _attach_pandects_urls(results)
    return McpToolResult(
        text=f"Returned {len(results)} tax clause(s).",
        structured_content=response,
    )


_TAX_EXTRACTION_NOTES = {
    "found": "Tax-module clauses were extracted here.",
    "no_tax_clauses": (
        "This record was labeled, and no tax clauses were found; treat the empty result as "
        "a genuine absence of extracted tax provisions."
    ),
    "not_extracted": (
        "No extracted clauses of any module exist here, so clause extraction has likely "
        "not run for this record — the empty result is uninformative and does not confirm "
        "that the document lacks tax provisions."
    ),
}


def _tax_extraction_status(
    deps: AgreementsDeps,
    *,
    agreement_uuid: str | None = None,
    section_uuid: str | None = None,
    has_tax_clauses: bool,
) -> tuple[str, str]:
    """Classify an empty tax-clause result so callers can tell absence from non-coverage.

    An empty ``clauses`` list is ambiguous: the record may genuinely have no tax
    provisions, or clause extraction may simply never have run for it. One labeling
    pass assigns both the clause-family (``ma.*``) and the tax labels, so a
    clause-family label, or a non-tax clause, proves that it ran.
    """
    if has_tax_clauses:
        return "found", _TAX_EXTRACTION_NOTES["found"]
    was_labeled = record_has_clause_labels(
        deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid
    )
    status = "no_tax_clauses" if was_labeled else "not_extracted"
    return status, _TAX_EXTRACTION_NOTES[status]


def _get_agreement_tax_clauses(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = _validate_payload(McpAgreementTaxClausesArgsSchema(), payload)
    agreement_uuid = _agreement_key(cast(str, parsed_args["agreement_uuid"]).strip())
    if agreement_uuid == "":
        _abort_invalid_argument("Invalid agreement_uuid.")
    return _tax_clause_page(deps, parsed_args, agreement_uuid=agreement_uuid)


def _get_section_tax_clauses(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = _validate_payload(McpSectionTaxClausesArgsSchema(), payload)
    section_uuid = cast(str, parsed_args["section_uuid"]).strip().lower()
    if not SECTION_ID_RE.match(section_uuid):
        _abort_invalid_argument("Invalid section_uuid.")
    return _tax_clause_page(deps, parsed_args, section_uuid=section_uuid)


def _tax_clause_page(
    deps: AgreementsDeps,
    parsed_args: dict[str, object],
    *,
    agreement_uuid: str | None = None,
    section_uuid: str | None = None,
) -> McpToolResult:
    tax_standard_id = cast(list[str], parsed_args["tax_standard_id"])
    _, unrecognized = _partition_known_tax_standard_ids(deps, tax_standard_id)
    page = cast(int, parsed_args["page"])
    page_size = cast(int, parsed_args["page_size"])
    record = {"agreement_uuid": agreement_uuid} if agreement_uuid else {"section_uuid": section_uuid}
    clauses = tax_clause_rows(
        deps, **record, tax_standard_id=tax_standard_id, limit=page_size, offset=(page - 1) * page_size
    )
    _attach_pandects_urls(clauses)
    total = tax_clause_count(deps, **record, tax_standard_id=tax_standard_id)
    if total == 0 and not tax_record_is_served(deps, **record):
        abort(404)
    # Extraction describes the entire record, even for a filter that matches nothing.
    has_tax_clauses = total > 0
    if tax_standard_id and not has_tax_clauses:
        has_tax_clauses = tax_clause_count(
            deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid
        ) > 0
    extraction_status, extraction_note = _tax_extraction_status(
        deps, **record, has_tax_clauses=has_tax_clauses
    )
    response = {
        **record,
        "clauses": clauses,
        "returned_count": len(clauses),
        "extraction_status": extraction_status,
        "extraction_note": extraction_note,
        **pagination_metadata(total_count=total, page=page, page_size=page_size),
    }
    interpretation = _tax_interpretation(unrecognized)
    if interpretation is not None:
        response["interpretation"] = interpretation
    label = f"agreement {agreement_uuid}" if agreement_uuid else f"section {section_uuid}"
    return McpToolResult(
        text=f"Returned {len(clauses)} of {total} tax clause(s) for {label}.",
        structured_content=response,
    )


_TRANSACTION_PRICE_BUCKET_FIELDS = frozenset(
    {
        "transaction_price_totals",
        "transaction_price_stocks",
        "transaction_price_cashes",
        "transaction_price_assets",
        "transaction_price_rollovers",
        "transaction_price_buyer_owned",
    }
)


def _list_filter_options(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    requested_fields = cast(list[str], _validate_payload(McpFilterOptionsArgsSchema(), payload)["fields"])
    selected_fields = tuple(requested_fields) or tuple(
        field for field in _FILTER_OPTIONS_FIELDS if field not in _FILTER_OPTIONS_NAME_FIELDS
    )
    payload_out: dict[str, object] = {}
    if not requested_fields:
        payload_out["omitted_fields"] = filter_option_counts(deps, _FILTER_OPTIONS_NAME_FIELDS)
    live_fields: list[str] = []
    for field_name in _FILTER_OPTIONS_FIELDS:
        if field_name not in selected_fields:
            continue
        if field_name in _TRANSACTION_PRICE_BUCKET_FIELDS:
            payload_out[field_name] = list(_TRANSACTION_PRICE_BUCKET_OPTIONS)
        elif field_name in ("target_pes", "acquirer_pes"):
            payload_out[field_name] = ["true", "false"]
        else:
            live_fields.append(field_name)
    payload_out.update(live_filter_options(deps, tuple(live_fields)))

    industry_fields = [field for field in ("target_industries", "acquirer_industries") if field in payload_out]
    # Same sector codes and labels as REST /v1/filter-options.
    for field in industry_fields:
        payload_out[field] = with_sector_codes(cast(list[str], payload_out[field]))
    industry_codes = {code for field in industry_fields for code in cast(list[str], payload_out[field])}
    if industry_codes:
        payload_out["industry_labels"] = industry_labels_for(sorted(industry_codes))

    filter_metadata = _filter_option_metadata()
    response = {
        "fields": list(selected_fields),
        "retrieval_parameter_map": dict(_FILTER_OPTION_PARAMETERS),
        "field_metadata": {
            field_name: filter_metadata[field_name]
            for field_name in selected_fields
            if field_name in filter_metadata
        },
        **payload_out,
    }
    return McpToolResult(
        text=f"Returned {len(selected_fields)} filter option group(s).",
        structured_content=response,
    )


def _get_clause_taxonomy(
    deps: ReferenceDataDeps,
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    response = _build_taxonomy_tree(
        l1_model=deps.TaxonomyL1,
        l2_model=deps.TaxonomyL2,
        l3_model=deps.TaxonomyL3,
        deps=deps,
    )
    return McpToolResult(
        text=f"Returned {len(response)} top-level clause taxonomy node(s).",
        structured_content=response,
    )


def _get_tax_clause_taxonomy(
    deps: ReferenceDataDeps,
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    response = _build_taxonomy_tree(
        l1_model=deps.TaxClauseTaxonomyL1,
        l2_model=deps.TaxClauseTaxonomyL2,
        l3_model=deps.TaxClauseTaxonomyL3,
        deps=deps,
    )
    return McpToolResult(
        text=f"Returned {len(response)} top-level tax clause taxonomy node(s).",
        structured_content=response,
    )


def _get_counsel_catalog(
    deps: ReferenceDataDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpCounselCatalogArgsSchema(), payload)
    response = _counsel_payload(
        deps,
        query=cast("str | None", parsed_args["query"]),
        limit=cast("int | None", parsed_args["limit"]),
    )
    counsel_rows = cast(list[object], response.get("counsel", []))
    return McpToolResult(
        text=f"Returned {len(counsel_rows)} counsel entr{'y' if len(counsel_rows) == 1 else 'ies'}.",
        structured_content=response,
    )


def _get_naics_catalog(
    deps: ReferenceDataDeps,
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    response = naics_payload_cached(deps)
    sector_rows = cast(list[object], response.get("sectors", []))
    return McpToolResult(
        text=f"Returned {len(sector_rows)} NAICS sector(s).",
        structured_content=response,
    )


def _get_agreements_summary(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "agreements:search")
    response = _agreements_summary_payload(deps)
    return McpToolResult(
        text="Returned corpus summary metrics.",
        structured_content=response,
    )


def _get_agreement_trends(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
    reference_data_deps: ReferenceDataDeps,
) -> McpToolResult:
    _require_scope(principal, "agreements:search")
    parsed_args = _validate_payload(McpAgreementTrendsArgsSchema(), payload)
    sections: list[str] = [s for s in cast(list[str], parsed_args["sections"]) if s]
    omitted_sections: tuple[str, ...] = ()
    if not payload.get("sections"):
        sections = list(_TRENDS_SECTIONS_DEFAULT)
        omitted_sections = tuple(name for name in _TRENDS_SECTIONS_ALL if name not in sections)
    response = _agreement_trends_payload(
        deps,
        reference_data_deps=reference_data_deps,
        sections=sections,
        omitted_sections=omitted_sections,
        year_min=cast("int | None", parsed_args.get("year_min")),
        year_max=cast("int | None", parsed_args.get("year_max")),
    )
    return McpToolResult(
        text="Returned agreement trend analytics.",
        structured_content=response,
    )


_FEEDBACK_RATE_LIMIT_PER_HOUR = 20
_FEEDBACK_CONTEXT_MAX_CHARS = 2000
_FEEDBACK_XML_RE = re.compile(r"<\s*/?\s*(document|article|section)\b", re.IGNORECASE)


def _feedback_contains_document_text(value: object) -> bool:
    """Return whether a feedback payload appears to embed agreement XML/document bodies."""
    if isinstance(value, str):
        return bool(_FEEDBACK_XML_RE.search(value))
    if isinstance(value, dict):
        return any(_feedback_contains_document_text(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_feedback_contains_document_text(item) for item in value)
    return False


def _submit_feedback(
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
    known_tool_names: frozenset[str],
) -> McpToolResult:
    # Any authenticated scope suffices (same policy as get_server_capabilities):
    # the channel must be open to every existing token or it collects nothing.
    if not principal.scopes:
        raise McpMissingScopeError("agreements:search")
    parsed_args = _validate_payload(McpSubmitFeedbackArgsSchema(), payload)
    summary = cast(str, parsed_args["summary"]).strip()
    detail = cast(str, parsed_args["detail"]).strip()
    if not summary:
        _abort_invalid_argument("summary must contain non-whitespace text.")
    if not detail:
        _abort_invalid_argument("detail must contain non-whitespace text.")
    suggestions = cast("str | None", parsed_args.get("suggestions"))
    for field, value in (("summary", summary), ("detail", detail), ("suggestions", suggestions)):
        if value is not None and STORABLE_TEXT_RE.match(value) is None:
            _abort_invalid_argument(f"{field} has an invalid character.")

    tool_name = cast("str | None", parsed_args.get("tool_name"))
    if tool_name is not None and tool_name not in known_tool_names:
        _abort_invalid_argument(
            f"Unknown tool_name: {tool_name}. Pass a tool name from this server's tools/list, or omit tool_name."
        )

    context = cast("dict[str, object] | None", parsed_args.get("context"))
    if context is not None:
        try:
            serialized_context = json.dumps(context, separators=(",", ":"), default=str, allow_nan=False)
        except ValueError:
            # JSON allows 1e999, but it reads as infinity, which JSON cannot store.
            _abort_invalid_argument("context has a number that is too large.")
        if len(serialized_context) > _FEEDBACK_CONTEXT_MAX_CHARS:
            _abort_invalid_argument(
                f"context exceeds {_FEEDBACK_CONTEXT_MAX_CHARS} characters when serialized; trim it to the arguments that reproduce the issue."
            )
    for candidate in (summary, detail, suggestions, context):
        if _feedback_contains_document_text(candidate):
            _abort_invalid_argument(
                "Feedback must not include agreement XML or document body text. "
                "Describe the issue briefly and reference the tool, arguments, and UUIDs instead."
            )

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    recent_count = cast(
        int,
        db.session.query(func.count(McpFeedback.id))
        .filter(
            McpFeedback.user_id == principal.user_id,
            McpFeedback.created_at >= now - timedelta(hours=1),
        )
        .scalar(),
    )
    if recent_count >= _FEEDBACK_RATE_LIMIT_PER_HOUR:
        _abort_invalid_argument(
            f"Feedback rate limit reached ({_FEEDBACK_RATE_LIMIT_PER_HOUR} submissions per hour). "
            "Consolidate remaining observations into one submission later in the session."
        )

    row = McpFeedback()
    row.user_id = principal.user_id
    row.client_id = principal.client_id or ""
    row.scopes = " ".join(sorted(principal.scopes))
    row.category = cast(str, parsed_args["category"])
    row.severity = cast("str | None", parsed_args.get("severity"))
    row.tool_name = tool_name
    row.summary = summary
    row.detail = detail
    row.suggestions = suggestions
    row.context = context
    row.created_at = now
    db.session.add(row)
    db.session.commit()

    return McpToolResult(
        text=f"Feedback recorded ({row.id}).",
        structured_content={
            "feedback_id": row.id,
            "recorded_at": utc_isoformat(row.created_at),
            "category": row.category,
            "message": (
                "Feedback recorded — thank you. Keep filing observations as you hit "
                "them; a short wrap-up submission at the end of a session is also welcome."
            ),
        },
    )
