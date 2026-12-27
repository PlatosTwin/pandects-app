from __future__ import annotations

import json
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
    agreement_filter_predicates,
    agreement_is_public_eligible_expr,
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
    _FILTER_OPTIONS_FIELDS,
    _TRANSACTION_PRICE_BUCKET_OPTIONS,
    _TRENDS_SECTIONS_DEFAULT,
)
from backend.mcp.tools.dispatch import McpToolResult, _require_scope, _validate_payload
from backend.mcp.tools.schema_utils import (
    _filter_option_metadata,
)
from backend.mcp.tools.shared import (
    _abort_invalid_argument,
    _agreement_filter_interpretation,
    _agreement_trends_payload,
    _agreements_summary_payload,
    _build_taxonomy_tree,
    _count_metadata_payload,
    _attach_counsel,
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
    _naics_payload,
    _normalized_page,
    _normalized_page_size,
    _project_result_fields,
    _ranked_taxonomy_matches,
    _taxonomy_coverage,
    replaced_taxonomy_id_note,
    unrecognized_standard_ids_note,
)
from backend.models import McpFeedback
from backend.routes.deps import AgreementsDeps, ReferenceDataDeps, SectionsServiceDeps
from backend.schemas.public_api import (
    AgreementArgsPayload,
    AgreementsBulkArgsPayload,
)
from backend.schemas.sections import SectionsArgsPayload
from backend.schemas.tax_clauses import TaxClausesArgsPayload, TaxClausesArgsSchema
from backend.services.agreements.listing import section_exists_filter, served_agreements_query
from backend.services.agreements_service import (
    agreement_metadata_columns,
    get_agreement_row,
    get_section,
    row_to_agreement_metadata,
    tax_clause_count,
    tax_clause_rows,
)
from backend.services.agreements.filter_options import live_filter_option_values
from backend.services.reference_labels import industry_labels_from, naics_label_by_code
from backend.services.redaction import redact_agreement_xml
from backend.services.sections_service import run_sections
from backend.services.taxonomy_service import TAXONOMY_COVERAGE_NOTE
from backend.core.text_search import text_query_focus_terms
from backend.services.tax_clauses_service import TaxClausesServiceDeps, run_tax_clauses
from backend.models.main_db import (
    agreement_year_expr,
    coalesced_section_standard_ids,
    expand_taxonomy_standard_ids_cached,
    parse_section_standard_ids,
    section_latest_xml_join_condition,
    standard_id_agreement_filter_expr,
    standard_id_filter_expr,
    year_from_filing_date_value,
)
from backend.core.runtime_utils import pagination_metadata, row_mapping_as_dict, to_int
from backend.core.ids import SECTION_ID_RE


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


_CLAUSE_FAMILY_ID_RE = re.compile(r"^ma\.")
_TAX_REP_ID_RE = re.compile(r"^tax\.(nav\.reps|rep)(\.|$)")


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
    """Build the interpretation block warning that tax_standard_id values were dropped."""
    if not unrecognized:
        return None
    looks_like_clause_family = [sid for sid in unrecognized if _CLAUSE_FAMILY_ID_RE.match(sid)]
    note = (
        "Ignored unrecognized tax_standard_id(s): "
        + ", ".join(unrecognized)
        + ". Use get_tax_clause_taxonomy or suggest_clause_families(taxonomy='tax_clauses') "
        "to obtain valid tax.* IDs."
        + replaced_taxonomy_id_note(unrecognized)
    )
    notes = [note]
    if looks_like_clause_family:
        notes.append(
            "The ignored id(s) "
            + ", ".join(looks_like_clause_family)
            + " look like clause-family standard_id values (ma.*). Those belong to "
            "the section taxonomy used by search_sections/search_agreements, not the tax "
            "taxonomy. Results below are NOT filtered by the intended concept."
        )
    return {"unrecognized_tax_standard_ids": unrecognized, "notes": notes}


def _tax_search_interpretation(
    *, tax_standard_ids: list[str], unrecognized: list[str], include_rep_warranty: bool
) -> dict[str, object] | None:
    """The interpretation block of a corpus-wide search filtered by tax_standard_id."""
    if not tax_standard_ids:
        return None
    interpretation = _tax_interpretation(unrecognized) or {"notes": []}
    notes = cast(list[str], interpretation["notes"])
    notes.append(TAXONOMY_COVERAGE_NOTE)
    if not include_rep_warranty and any(_TAX_REP_ID_RE.match(sid) for sid in tax_standard_ids):
        notes.append(
            "The filter names a tax representation, and this search leaves out clauses inside "
            "representations and warranties by default. Pass include_rep_warranty=true to "
            "include them."
        )
    return interpretation


def _section_count_column(deps: AgreementsDeps) -> Any:
    """The agreement's latest section count, as a labeled column for an agreements query."""
    latest_sections = deps.LatestSectionsSearch
    agreements = deps.Agreements
    return (
        deps.db.session.query(func.count(latest_sections.section_uuid))
        .filter(latest_sections.agreement_uuid == agreements.agreement_uuid)
        .correlate(agreements)
        .scalar_subquery()
    ).label("section_count")


def _needs_counsel(requested_fields: list[str]) -> bool:
    return not requested_fields or "target_counsel" in requested_fields or "acquirer_counsel" in requested_fields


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
    cursor_position = _decode_list_agreements_cursor(
        cast(str | None, parsed_args["cursor"]), sort_by=sort_by, sort_dir=sort_dir
    )

    page_size = _normalized_page_size(parsed_args["page_size"])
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
    if section_uuid and section_uuid.strip():
        q = q.filter(section_exists_filter(deps, section_uuid.strip()))

    standard_ids = [v for v in cast(list[str], parsed_args["standard_id"]) if v]
    unrecognized_standard_ids: list[str] = []
    if standard_ids:
        _, unrecognized_standard_ids = _partition_known_standard_ids(deps, standard_ids)
        standard_ids_key = tuple(sorted(set(standard_ids)))
        expanded = list(expand_taxonomy_standard_ids_cached(standard_ids_key))
        if expanded:
            q = q.filter(standard_id_agreement_filter_expr(agreements.agreement_uuid, expanded))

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
        item = row_to_agreement_metadata(row_map, convert=_json_compatible_value)
        item["section_count"] = _json_compatible_value(row_map.get("section_count"))
        _decorate_industry_labels(item, label_by_code=label_by_code)
        if include_xml:
            item["xml"] = _json_compatible_value(row_map.get("xml"))
        items.append(item)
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
    # Unrecognized standard_ids and the limits of the labels are named here, so an
    # empty page is not read as a real absence in the corpus.
    if standard_ids:
        notes = [TAXONOMY_COVERAGE_NOTE]
        response["interpretation"] = {"notes": notes}
        if unrecognized_standard_ids:
            response["interpretation"]["unrecognized_standard_ids"] = unrecognized_standard_ids
            notes.insert(0, unrecognized_standard_ids_note(unrecognized_standard_ids))
    return McpToolResult(
        text=f"Returned {len(results)} agreement(s).",
        structured_content=response,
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
            retry_after = max(1, int(window - (now - float(state["ts"]))))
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
    sort_map = {"year": year_expr, "target": agreements.target, "acquirer": agreements.acquirer}
    sort_column = sort_map.get(sort_by, year_expr)
    order_by = sort_column.desc() if sort_dir == "desc" else sort_column.asc()

    q = served_agreements_query(
        deps,
        agreements.agreement_uuid,
        year_expr.label("year"),
        agreements.target,
        agreements.acquirer,
        agreements.filing_date,
        agreements.url,
        agreements.verified,
        _section_count_column(deps),
    )
    count_q = served_agreements_query(deps, func.count(agreements.agreement_uuid))

    for predicate in agreement_filter_predicates(
        agreements,
        parsed_args,
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    ):
        q = q.filter(predicate)
        count_q = count_q.filter(predicate)

    section_uuid = cast(str | None, parsed_args["section_uuid"])
    if section_uuid and section_uuid.strip():
        section_exists = section_exists_filter(deps, section_uuid.strip())
        q = q.filter(section_exists)
        count_q = count_q.filter(section_exists)

    standard_ids = [v for v in cast(list[str], parsed_args["standard_id"]) if v]
    standard_ids_expanded = False
    taxonomy_filters: list[dict[str, str]] = []
    unrecognized_standard_ids: list[str] = []
    if standard_ids:
        _, unrecognized_standard_ids = _partition_known_standard_ids(deps, standard_ids)
        standard_ids_key = tuple(sorted(set(standard_ids)))
        expanded = list(expand_taxonomy_standard_ids_cached(standard_ids_key))
        standard_ids_expanded = set(expanded) != set(standard_ids_key)
        if expanded:
            std_id_clause = standard_id_agreement_filter_expr(agreements.agreement_uuid, expanded)
            q = q.filter(std_id_clause)
            count_q = count_q.filter(std_id_clause)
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

    if query:
        if query.isdigit():
            year_value = int(query)
            q = q.filter(year_expr == year_value)
            count_q = count_q.filter(year_expr == year_value)
        else:
            like = f"{query}%"
            filters = or_(agreements.target.ilike(like), agreements.acquirer.ilike(like))
            q = q.filter(filters)
            count_q = count_q.filter(filters)

    q = q.order_by(order_by, agreements.agreement_uuid)
    total_count = to_int(cast(object, count_q.scalar()))
    offset = (page - 1) * page_size
    items = cast(list[object], q.offset(offset).limit(page_size).all())
    meta = pagination_metadata(total_count=total_count, page=page, page_size=page_size)

    page_items: list[dict[str, object]] = []
    for row in items:
        row_map = row_mapping_as_dict(cast(object, row))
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
        page_items.append(item)
    if _needs_counsel(requested_fields):
        _attach_counsel(page_items, deps=deps)
    results = [_project_result_fields(item, requested_fields=requested_fields) for item in page_items]

    response = {
        "results": results,
        "returned_count": len(results),
        "count_metadata": _count_metadata_payload(
            mode="exact",
            method="query_count",
            planning_reliability="high",
            exact_count_requested=False,
        ),
        "interpretation": _agreement_filter_interpretation(
            cast(AgreementsBulkArgsPayload, cast(object, parsed_args)),
            query=query,
            taxonomy_filters=taxonomy_filters,
            unrecognized_standard_ids=unrecognized_standard_ids,
        ),
        **meta,
    }
    return McpToolResult(
        text=f"Found {len(results)} agreement(s) on page {page}.",
        structured_content=response,
    )


def _get_agreement(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    validated_args = _validate_payload(McpAgreementArgsSchema(), payload)
    parsed_args = cast(AgreementArgsPayload, cast(object, validated_args))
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
    row_map = get_agreement_row(deps, agreement_uuid, include_xml=include_xml)
    if row_map is None:
        abort(404)

    response = row_to_agreement_metadata(row_map, convert=_json_compatible_value)
    response["xml_included"] = include_xml
    _decorate_industry_labels(response, label_by_code=naics_label_by_code())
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


def _get_agreements_batch(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = _validate_payload(McpBatchAgreementsArgsSchema(), payload)
    # Deduplicated in request order, as in the other batch tools: each uuid gives one
    # result entry and counts once in returned_count.
    agreement_uuids = list(
        dict.fromkeys(u.strip() for u in cast(list[str], parsed_args["agreement_uuids"]) if u.strip())
    )
    if not agreement_uuids:
        _abort_invalid_argument("No valid agreement_uuids provided.")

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
            row_by_uuid[uuid] = row_map

    resolved_uuids = [uuid for uuid in agreement_uuids if uuid in row_by_uuid]
    unresolved_uuids = [uuid for uuid in agreement_uuids if uuid not in row_by_uuid]
    label_by_code = naics_label_by_code()

    results: list[dict[str, object]] = []
    for uuid in resolved_uuids:
        item = row_to_agreement_metadata(row_by_uuid[uuid], convert=_json_compatible_value)
        _decorate_industry_labels(item, label_by_code=label_by_code)
        results.append(item)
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
        if elsewhere and elsewhere[0]["fit"] == "canonical":
            coverage_note += (
                f" The other taxonomy has a direct match: call again with taxonomy='{other}' "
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
    section_uuid = cast(str, parsed_args["section_uuid"]).strip()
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
    # Deduplicated in request order: each uuid gives one result entry and counts once
    # in returned_count.
    section_uuids = list(dict.fromkeys(s.strip() for s in cast(list[str], parsed_args["section_uuids"]) if s.strip()))
    if not section_uuids:
        _abort_invalid_argument("No valid section_uuids provided.")
    for suuid in section_uuids:
        if not SECTION_ID_RE.match(suuid):
            _abort_invalid_argument(f"Invalid section_uuid: {suuid}")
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
            row_by_uuid[suuid] = row_map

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
    # Deduplicated in request order: each uuid gives one result entry and counts once
    # in returned_count.
    section_uuids = list(dict.fromkeys(s.strip() for s in cast(list[str], parsed_args["section_uuids"]) if s.strip()))
    if not section_uuids:
        _abort_invalid_argument("No valid section_uuids provided.")
    for suuid in section_uuids:
        if not SECTION_ID_RE.match(suuid):
            _abort_invalid_argument(f"Invalid section_uuid: {suuid}")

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
            row_by_uuid[suuid] = row_map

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


def _list_agreement_sections(
    deps: SectionsServiceDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpListAgreementSectionsArgsSchema(), payload)
    agreement_uuid = cast(str, parsed_args["agreement_uuid"]).strip()
    if agreement_uuid == "":
        _abort_invalid_argument("Invalid agreement_uuid.")

    page = _normalized_page(cast(int, parsed_args["page"]))
    page_size = _normalized_page_size(cast(int, parsed_args["page_size"]))
    standard_ids = [value for value in cast(list[str], parsed_args["standard_id"]) if value]
    include_standard_ids = cast(bool, parsed_args["include_standard_ids"])
    sort_by = cast(str, parsed_args["sort_by"])
    sort_direction = cast(str, parsed_args["sort_direction"])

    latest = deps.LatestSectionsSearch
    db = deps.db
    q = db.session.query(
        latest.section_uuid.label("section_uuid"),
        latest.agreement_uuid.label("agreement_uuid"),
        latest.section_standard_ids.label("section_standard_ids"),
        latest.article_title.label("article_title"),
        latest.section_title.label("section_title"),
        latest.target.label("target"),
        latest.acquirer.label("acquirer"),
        latest.filing_date.label("filing_date"),
        latest.verified.label("verified"),
    ).filter(latest.agreement_uuid == agreement_uuid)

    if standard_ids:
        standard_ids_key = tuple(sorted(set(standard_ids)))
        expanded_standard_ids = list(expand_taxonomy_standard_ids_cached(standard_ids_key))
        if expanded_standard_ids:
            q = q.filter(standard_id_filter_expr(expanded_standard_ids))

    if sort_by == "document_order":
        sections_model = deps.Sections
        q = q.join(sections_model, sections_model.section_uuid == latest.section_uuid)
        if sort_direction == "desc":
            q = q.order_by(desc(sections_model.article_order), desc(sections_model.section_order), desc(latest.section_uuid))
        else:
            q = q.order_by(asc(sections_model.article_order), asc(sections_model.section_order), asc(latest.section_uuid))
    else:
        sort_column_map = {
            "article_title": latest.article_title,
            "section_title": latest.section_title,
            "section_uuid": latest.section_uuid,
        }
        primary_sort = sort_column_map[sort_by]
        if sort_direction == "desc":
            q = q.order_by(desc(primary_sort), desc(latest.section_uuid))
        else:
            q = q.order_by(asc(primary_sort), asc(latest.section_uuid))

    total_agreement_sections = to_int(
        cast(
            object,
            deps.db.session.query(func.count(latest.section_uuid))
            .filter(latest.agreement_uuid == agreement_uuid)
            .scalar(),
        )
    )
    # Every retrievable agreement has at least one section, so an unfiltered count of zero
    # means the uuid is unknown or not retrievable. Returning an empty page for it claims
    # the agreement exists and has no sections; 404 matches get_agreement, which is what a
    # caller gets for the same uuid. The standard_id filter is applied to `q` only, so a
    # legitimately empty filtered page still returns 200.
    if total_agreement_sections == 0:
        abort(404)
    total_count = to_int(cast(object, q.order_by(None).count()))
    offset = (page - 1) * page_size
    rows = cast(list[object], q.offset(offset).limit(page_size).all())
    meta = pagination_metadata(total_count=total_count, page=page, page_size=page_size)

    results: list[dict[str, object]] = []
    for row in rows:
        row_map = row_mapping_as_dict(cast(object, row))
        entry: dict[str, object] = {
            "agreement_uuid": row_map.get("agreement_uuid"),
            "section_uuid": row_map.get("section_uuid"),
            "article_title": row_map.get("article_title"),
            "section_title": row_map.get("section_title"),
            "target": row_map.get("target"),
            "acquirer": row_map.get("acquirer"),
            "year": year_from_filing_date_value(row_map.get("filing_date")),
            "verified": bool(row_map.get("verified")) if row_map.get("verified") is not None else False,
        }
        if include_standard_ids:
            entry["standard_id"] = parse_section_standard_ids(row_map.get("section_standard_ids"))
        results.append(entry)

    response = {
        "agreement_uuid": agreement_uuid,
        "total_agreement_sections": total_agreement_sections,
        "results": results,
        "returned_count": len(results),
        **meta,
    }
    return McpToolResult(
        text=f"Returned {len(results)} section(s) for agreement {agreement_uuid}.",
        structured_content=response,
    )


def _list_agreement_sections_batch(
    deps: SectionsServiceDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpBatchAgreementSectionsArgsSchema(), payload)
    # Deduplicated in request order: each uuid gives one result entry and counts once
    # in total_section_count.
    agreement_uuids = list(dict.fromkeys(u.strip() for u in cast(list[str], parsed_args["agreement_uuids"]) if u.strip()))
    if not agreement_uuids:
        _abort_invalid_argument("No valid agreement_uuids provided.")

    standard_ids = [value for value in cast(list[str], parsed_args["standard_id"]) if value]
    include_standard_ids = cast(bool, parsed_args["include_standard_ids"])
    sort_by = cast(str, parsed_args["sort_by"])
    sort_direction = cast(str, parsed_args["sort_direction"])
    max_sections_per_agreement = cast(int, parsed_args["max_sections_per_agreement"])

    latest = deps.LatestSectionsSearch
    db = deps.db
    q = db.session.query(
        latest.section_uuid.label("section_uuid"),
        latest.agreement_uuid.label("agreement_uuid"),
        latest.section_standard_ids.label("section_standard_ids"),
        latest.article_title.label("article_title"),
        latest.section_title.label("section_title"),
        latest.target.label("target"),
        latest.acquirer.label("acquirer"),
        latest.filing_date.label("filing_date"),
        latest.verified.label("verified"),
    ).filter(latest.agreement_uuid.in_(agreement_uuids))

    if standard_ids:
        standard_ids_key = tuple(sorted(set(standard_ids)))
        expanded_standard_ids = list(expand_taxonomy_standard_ids_cached(standard_ids_key))
        if expanded_standard_ids:
            q = q.filter(standard_id_filter_expr(expanded_standard_ids))

    if sort_by == "document_order":
        sections_model = deps.Sections
        q = q.join(sections_model, sections_model.section_uuid == latest.section_uuid)
        if sort_direction == "desc":
            q = q.order_by(desc(latest.agreement_uuid), desc(sections_model.article_order), desc(sections_model.section_order))
        else:
            q = q.order_by(asc(latest.agreement_uuid), asc(sections_model.article_order), asc(sections_model.section_order))
    else:
        sort_column_map = {
            "article_title": latest.article_title,
            "section_title": latest.section_title,
            "section_uuid": latest.section_uuid,
        }
        primary_sort = sort_column_map[sort_by]
        if sort_direction == "desc":
            q = q.order_by(desc(latest.agreement_uuid), desc(primary_sort), desc(latest.section_uuid))
        else:
            q = q.order_by(asc(latest.agreement_uuid), asc(primary_sort), asc(latest.section_uuid))

    rows = cast(list[object], q.all())

    # unfiltered total sections per agreement (independent of standard_id filter)
    unfiltered_rows = cast(
        list[object],
        deps.db.session.query(
            latest.agreement_uuid.label("agreement_uuid"),
            func.count(latest.section_uuid).label("total_count"),
        )
        .filter(latest.agreement_uuid.in_(agreement_uuids))
        .group_by(latest.agreement_uuid)
        .all(),
    )
    unfiltered_counts: dict[str, int] = {
        cast(str, row_mapping_as_dict(cast(object, r)).get("agreement_uuid")): to_int(
            cast(object, row_mapping_as_dict(cast(object, r)).get("total_count"))
        )
        for r in unfiltered_rows
    }

    # latest_sections_search holds exactly the agreements the retrieval tools serve, and
    # each has at least one section. Absence from the unfiltered count therefore means the
    # uuid is unknown or not retrievable, and such a uuid is reported as unresolved, never
    # as an agreement with zero sections.
    resolved_uuids = [uuid for uuid in agreement_uuids if uuid in unfiltered_counts]
    unresolved_uuids = [uuid for uuid in agreement_uuids if uuid not in unfiltered_counts]

    grouped: dict[str, list[dict[str, object]]] = {uuid: [] for uuid in resolved_uuids}
    for row in rows:
        row_map = row_mapping_as_dict(cast(object, row))
        uuid = row_map.get("agreement_uuid")
        if isinstance(uuid, str) and uuid in grouped:
            entry: dict[str, object] = {
                "section_uuid": row_map.get("section_uuid"),
                "agreement_uuid": uuid,
                "article_title": row_map.get("article_title"),
                "section_title": row_map.get("section_title"),
                "target": row_map.get("target"),
                "acquirer": row_map.get("acquirer"),
                "year": year_from_filing_date_value(row_map.get("filing_date")),
                "verified": bool(row_map.get("verified")) if row_map.get("verified") is not None else False,
            }
            if include_standard_ids:
                entry["standard_id"] = parse_section_standard_ids(row_map.get("section_standard_ids"))
            grouped[uuid].append(entry)

    # 20 agreements x up to 530 sections each is about 6,400 rows uncapped, so sections
    # are capped per agreement, as every batch tool bounds its payload.
    # sections_truncated says when the cap applied.
    per_agreement: list[dict[str, object]] = []
    for uuid in resolved_uuids:
        entries = grouped[uuid]
        truncated = len(entries) > max_sections_per_agreement
        per_agreement.append(
            {
                "agreement_uuid": uuid,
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
    if unresolved_uuids:
        response["unresolved_agreement_uuids"] = unresolved_uuids
        response["interpretation"] = {
            "notes": [
                "No retrievable agreement was found for agreement_uuid(s): "
                + ", ".join(unresolved_uuids)
                + ". These are omitted from results; they are not agreements with zero "
                "sections. Verify the UUID with search_agreements or list_agreements."
            ],
            "unresolved_agreement_uuids": unresolved_uuids,
        }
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
    if include_snippet and not snippet_focus_terms and text_query:
        text_match_mode = cast(str, validated.get("text_match_mode", "phrase"))
        snippet_focus_terms = text_query_focus_terms(text_query, text_match_mode)
    snippet_max_chars = cast(int, validated["snippet_max_chars"])
    response = run_sections(
        deps,
        ctx=principal.access_context,
        parsed_args=parsed_args,
        hydrate_xml=include_xml or include_snippet,
    )
    results = cast(list[dict[str, object]], response.get("results", []))

    # Snippets require source XML; derive them before optional XML is dropped.
    if include_snippet:
        for item in results:
            xml_text = _extract_text_from_xml(item.get("xml"))
            snippet, matched_terms = _focused_snippet(
                xml_text,
                focus_terms=snippet_focus_terms,
                max_chars=snippet_max_chars,
            )
            item["snippet"] = snippet
            item["matched_terms"] = matched_terms
            item["source_length"] = len(xml_text)
            monetary_values, monetary_values_truncated = _extract_monetary_values_with_truncation(xml_text)
            item["monetary_values"] = monetary_values
            item["monetary_values_truncated"] = monetary_values_truncated

    if not include_xml:
        for item in results:
            item.pop("xml", None)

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

    requested_standard_ids = [v for v in cast(list[str], parsed_args["standard_id"]) if v]
    if requested_standard_ids:
        _, unrecognized_standard_ids = _partition_known_standard_ids(
            agreements_deps, requested_standard_ids
        )
        interpretation = response.get("interpretation")
        if unrecognized_standard_ids and isinstance(interpretation, dict):
            interpretation["unrecognized_standard_ids"] = unrecognized_standard_ids
            notes = interpretation.get("notes")
            if isinstance(notes, list):
                notes.append(unrecognized_standard_ids_note(unrecognized_standard_ids))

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
        structured_content=response,
    )


def _search_tax_clauses(
    deps: TaxClausesServiceDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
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
        include_rep_warranty=parsed_args["include_rep_warranty"],
    )
    if interpretation is not None:
        response["interpretation"] = interpretation
    # clause_uuid identifies the row; `id` is a verbatim copy of it, so MCP results
    # omit it, as search_sections omits its copy of section_uuid.
    for result in results:
        _ = result.pop("id", None)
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
    labels = deps.LatestSectionsSearchStandardId
    clause_query = deps.db.session.query(deps.Clauses.clause_uuid)
    label_query = deps.db.session.query(labels.section_uuid).filter(labels.standard_id.like("ma.%"))
    if agreement_uuid is not None:
        clause_query = clause_query.filter(deps.Clauses.agreement_uuid == agreement_uuid)
        label_query = label_query.filter(labels.agreement_uuid == agreement_uuid)
    if section_uuid is not None:
        clause_query = clause_query.filter(deps.Clauses.section_uuid == section_uuid)
        label_query = label_query.filter(labels.section_uuid == section_uuid)
    was_labeled = clause_query.first() is not None or label_query.first() is not None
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
    agreement_uuid = cast(str, parsed_args["agreement_uuid"]).strip()
    if agreement_uuid == "":
        _abort_invalid_argument("Invalid agreement_uuid.")
    tax_standard_id = cast(list[str], parsed_args["tax_standard_id"])
    _, unrecognized_tax_standard_ids = _partition_known_tax_standard_ids(deps, tax_standard_id)
    page = cast(int, parsed_args["page"])
    page_size = cast(int, parsed_args["page_size"])
    clauses = tax_clause_rows(
        deps,
        agreement_uuid=agreement_uuid,
        tax_standard_id=tax_standard_id,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    total = tax_clause_count(
        deps, agreement_uuid=agreement_uuid, tax_standard_id=tax_standard_id
    )
    # extraction_status describes the record, not the filter, so an empty filtered page
    # must not be reported as "extraction never ran".
    unfiltered_total = (
        tax_clause_count(deps, agreement_uuid=agreement_uuid) if tax_standard_id else total
    )
    extraction_status, extraction_note = _tax_extraction_status(
        deps, agreement_uuid=agreement_uuid, has_tax_clauses=unfiltered_total > 0
    )
    response = {
        "agreement_uuid": agreement_uuid,
        "clauses": clauses,
        "returned_count": len(clauses),
        "extraction_status": extraction_status,
        "extraction_note": extraction_note,
        **pagination_metadata(total_count=total, page=page, page_size=page_size),
    }
    interpretation = _tax_interpretation(unrecognized_tax_standard_ids)
    if interpretation is not None:
        response["interpretation"] = interpretation
    return McpToolResult(
        text=f"Returned {len(clauses)} of {total} tax clause(s) for agreement {agreement_uuid}.",
        structured_content=response,
    )


def _get_section_tax_clauses(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = _validate_payload(McpSectionTaxClausesArgsSchema(), payload)
    section_uuid = cast(str, parsed_args["section_uuid"]).strip()
    if not SECTION_ID_RE.match(section_uuid):
        _abort_invalid_argument("Invalid section_uuid.")
    tax_standard_id = cast(list[str], parsed_args["tax_standard_id"])
    _, unrecognized_tax_standard_ids = _partition_known_tax_standard_ids(deps, tax_standard_id)
    page = cast(int, parsed_args["page"])
    page_size = cast(int, parsed_args["page_size"])
    clauses = tax_clause_rows(
        deps,
        section_uuid=section_uuid,
        tax_standard_id=tax_standard_id,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    total = tax_clause_count(
        deps, section_uuid=section_uuid, tax_standard_id=tax_standard_id
    )
    unfiltered_total = (
        tax_clause_count(deps, section_uuid=section_uuid) if tax_standard_id else total
    )
    extraction_status, extraction_note = _tax_extraction_status(
        deps, section_uuid=section_uuid, has_tax_clauses=unfiltered_total > 0
    )
    response = {
        "section_uuid": section_uuid,
        "clauses": clauses,
        "returned_count": len(clauses),
        "extraction_status": extraction_status,
        "extraction_note": extraction_note,
        **pagination_metadata(total_count=total, page=page, page_size=page_size),
    }
    interpretation = _tax_interpretation(unrecognized_tax_standard_ids)
    if interpretation is not None:
        response["interpretation"] = interpretation
    return McpToolResult(
        text=f"Returned {len(clauses)} of {total} tax clause(s) for section {section_uuid}.",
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
    selected_fields = tuple(requested_fields) if requested_fields else _FILTER_OPTIONS_FIELDS
    payload_out: dict[str, object] = {}
    for field_name in _FILTER_OPTIONS_FIELDS:
        if field_name not in selected_fields:
            continue
        if field_name in _TRANSACTION_PRICE_BUCKET_FIELDS:
            payload_out[field_name] = list(_TRANSACTION_PRICE_BUCKET_OPTIONS)
        elif field_name in ("target_pes", "acquirer_pes"):
            payload_out[field_name] = ["true", "false"]
        else:
            payload_out[field_name] = live_filter_option_values(deps, field_name)

    industry_fields_present = {"target_industries", "acquirer_industries"} & set(selected_fields)
    if industry_fields_present:
        all_industry_codes: set[str] = set()
        for _field_key in industry_fields_present:
            all_industry_codes.update(cast(list[str], payload_out.get(_field_key, [])))
        if all_industry_codes:
            # Same rollup as REST /v1/filter-options: an unlisted code gets its sector's label.
            payload_out["industry_labels"] = industry_labels_from(
                sorted(all_industry_codes), naics_label_by_code()
            )

    filter_metadata = _filter_option_metadata()
    response = {
        "fields": list(selected_fields),
        "retrieval_parameter_map": {
            "targets": "target",
            "acquirers": "acquirer",
            "transaction_price_totals": "transaction_price_total",
            "transaction_price_stocks": "transaction_price_stock",
            "transaction_price_cashes": "transaction_price_cash",
            "transaction_price_assets": "transaction_price_assets",
            "transaction_price_rollovers": "transaction_price_rollover",
            "transaction_price_buyer_owned": "transaction_price_buyer_owned",
            "transaction_considerations": "transaction_consideration",
            "target_types": "target_type",
            "acquirer_types": "acquirer_type",
            "target_counsels": "target_counsel",
            "acquirer_counsels": "acquirer_counsel",
            "target_industries": "target_industry",
            "acquirer_industries": "acquirer_industry",
            "deal_statuses": "deal_status",
            "attitudes": "attitude",
            "deal_types": "deal_type",
            "purposes": "purpose",
            "target_pes": "target_pe",
            "acquirer_pes": "acquirer_pe",
        },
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
        text=f"Returned {len(counsel_rows)} counsel entr{'' if len(counsel_rows) == 1 else 'ies'}.",
        structured_content=response,
    )


def _get_naics_catalog(
    deps: ReferenceDataDeps,
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    response = _naics_payload(deps)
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
    if not sections:
        sections = list(_TRENDS_SECTIONS_DEFAULT)
    response = _agreement_trends_payload(
        deps,
        reference_data_deps=reference_data_deps,
        sections=sections,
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
        raise PermissionError("Missing required scope: agreements:search")
    parsed_args = _validate_payload(McpSubmitFeedbackArgsSchema(), payload)
    summary = cast(str, parsed_args["summary"]).strip()
    detail = cast(str, parsed_args["detail"]).strip()
    if not summary:
        _abort_invalid_argument("summary must contain non-whitespace text.")
    if not detail:
        _abort_invalid_argument("detail must contain non-whitespace text.")

    tool_name = cast("str | None", parsed_args.get("tool_name"))
    if tool_name is not None and tool_name not in known_tool_names:
        _abort_invalid_argument(
            f"Unknown tool_name: {tool_name}. Pass a tool name from this server's tools/list, or omit tool_name."
        )

    context = cast("dict[str, object] | None", parsed_args.get("context"))
    if context is not None:
        serialized_context = json.dumps(context, separators=(",", ":"), default=str)
        if len(serialized_context) > _FEEDBACK_CONTEXT_MAX_CHARS:
            _abort_invalid_argument(
                f"context exceeds {_FEEDBACK_CONTEXT_MAX_CHARS} characters when serialized; trim it to the arguments that reproduce the issue."
            )
    for candidate in (summary, detail, parsed_args.get("suggestions"), context):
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
    row.suggestions = cast("str | None", parsed_args.get("suggestions"))
    row.context = context
    row.created_at = now
    db.session.add(row)
    db.session.commit()

    return McpToolResult(
        text=f"Feedback recorded ({row.id}).",
        structured_content={
            "feedback_id": row.id,
            "recorded_at": row.created_at.isoformat(),
            "category": row.category,
            "message": (
                "Feedback recorded — thank you. Keep filing observations as you hit "
                "them; a short wrap-up submission at the end of a session is also welcome."
            ),
        },
    )
