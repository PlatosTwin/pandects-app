"""The agreement tools: list, search, and fetch."""

from __future__ import annotations

from typing import (
    Any,
    cast,
)

from flask import abort
from sqlalchemy import (
    func,
    or_,
)

from backend.auth.mcp_runtime import McpPrincipal
from backend.services.filtering import (
    agreement_filter_predicates,
    is_filing_year_query,
)
from backend.mcp.tools.args_schemas import (
    McpAgreementArgsSchema,
    McpBatchAgreementsArgsSchema,
    list_agreements_args_schema,
    search_agreements_args_schema,
)
from backend.mcp.tools.dispatch import (
    McpToolResult,
    _require_scope,
    _validate_payload,
)
from backend.mcp.tools.shared import (
    _abort_invalid_argument,
    _agreement_filter_interpretation,
    _count_metadata_payload,
    _attach_pandects_urls,
    _json_compatible_value,
    _normalized_page,
    _normalized_page_size,
    _project_result_fields,
)
from backend.mcp.tools.cursor import (
    _decode_list_agreements_cursor,
    _encode_list_agreements_cursor,
    _keyset_order_by,
    _keyset_pagination_filter,
    cursor_filters_digest,
)
from backend.mcp.tools.payloads import (
    _attach_counsel,
    _decorate_industry_labels,
    company_query_note,
)
from backend.core.deps import AgreementsDeps
from backend.schemas.public_api import (
    AgreementReadArgsPayload,
    AgreementsBulkArgsPayload,
)
from backend.services.agreements.listing import (
    section_exists_filter,
    served_agreements_query,
)
from backend.services.agreements.metadata import (
    agreement_metadata_columns,
    row_to_agreement_metadata,
    to_float_or_none,
)
from backend.services.agreements.reads import get_agreement_row
from backend.services.agreements.search import order_agreements
from backend.services.agreements.sources import agreement_sources
from backend.services.company_names import matching_company_names
from backend.services.dumps import with_dump_version
from backend.services.reference_labels import naics_label_by_code
from backend.services.redaction import (
    is_open_agreement,
    redact_agreement_xml,
)
from backend.services.sections_service import SectionIndexUnavailable
from backend.services.taxonomy_service import labeled_agreement_uuids
from backend.models.main_db import (
    agreement_year_expr,
    expand_taxonomy_standard_ids_cached,
    standard_id_agreement_filter_expr,
)
from backend.core.runtime_utils import (
    pagination_metadata,
    row_mapping_as_dict,
    to_int,
)
from backend.core.ids import SECTION_ID_RE
from backend.mcp.tools.handlers.common import (
    _agreement_key,
    _batch_agreement_ids,
    _check_search_rate_limit,
    _filter_value_notes,
    _partition_known_standard_ids,
    _section_count_column,
    _standard_id_interpretation,
)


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
        if allow_fulltext or is_open_agreement(agreement_uuid):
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
