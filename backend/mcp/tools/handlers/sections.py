"""The section tools: fetch, snippets, outlines, and search."""

from __future__ import annotations

from typing import (
    Any,
    cast,
)

from flask import abort
from sqlalchemy import (
    asc,
    desc,
)

from backend.auth.mcp_runtime import McpPrincipal
from backend.mcp.tools.args_schemas import (
    McpBatchAgreementSectionsArgsSchema,
    McpBatchSectionSnippetsArgsSchema,
    McpBatchSectionsArgsSchema,
    McpListAgreementSectionsArgsSchema,
    McpSectionArgsSchema,
    McpSectionSnippetArgsSchema,
    McpSectionsArgsSchema,
)
from backend.mcp.tools.dispatch import (
    McpToolResult,
    _require_scope,
    _validate_payload,
)
from backend.mcp.tools.shared import (
    _abort_invalid_argument,
    _attach_pandects_urls,
    _json_compatible_value,
    _normalized_page,
    _normalized_page_size,
    _pandects_url,
    unrecognized_standard_ids_note,
)
from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation
from backend.mcp.tools.payloads import _decorate_industry_labels
from backend.core.deps import (
    AgreementsDeps,
    SectionsServiceDeps,
)
from backend.schemas.sections import SectionsArgsPayload
from backend.services.agreements.listing import (
    served_agreements_query,
    served_sections_query,
)
from backend.services.agreements.reads import get_section
from backend.services.dumps import with_dump_version
from backend.services.reference_labels import naics_label_by_code
from backend.services.sections_service import run_sections
from backend.services.snippets import (
    extract_text_from_xml,
    focused_snippet,
    quoted_snippet,
    text_match_patterns,
    text_match_snippet,
)
from backend.services.taxonomy_service import (
    label_quotes,
    standard_id_labels,
)
from backend.models.main_db import (
    agreement_year_expr,
    coalesced_section_standard_ids,
    expand_taxonomy_standard_ids_cached,
    parse_section_standard_ids,
    year_from_filing_date_value,
)
from backend.core.runtime_utils import (
    pagination_metadata,
    row_mapping_as_dict,
)
from backend.core.ids import SECTION_ID_RE
from backend.mcp.tools.handlers.common import (
    _agreement_key,
    _batch_agreement_ids,
    _batch_section_ids,
    _check_search_rate_limit,
    _filter_value_notes,
    _partition_known_standard_ids,
    _section_count_column,
    _standard_id_interpretation,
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


def _snippet_result(
    row_map: dict[str, object], *, section_uuid: str, focus_terms: list[str], max_chars: int
) -> dict[str, object]:
    xml_text = extract_text_from_xml(row_map.get("xml_content"))
    monetary_values, monetary_values_truncated = _extract_monetary_values_with_truncation(xml_text)
    snippet, matched_terms = focused_snippet(xml_text, focus_terms=focus_terms, max_chars=max_chars)
    return {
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


def _unresolved_sections_note(section_uuids: list[str]) -> str:
    return (
        "No section was found for section_uuid(s): "
        + ", ".join(section_uuids)
        + ". These are absent from the response entirely; they are not sections "
        "with empty content."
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
        served_sections_query(
            deps,
            deps.Sections.agreement_uuid.label("agreement_uuid"),
            deps.Sections.section_uuid.label("section_uuid"),
            deps.Sections.article_title.label("article_title"),
            deps.Sections.section_title.label("section_title"),
            coalesced_section_standard_ids().label("section_standard_ids"),
            deps.Sections.xml_content.label("xml_content"),
        )
        .filter(deps.Sections.section_uuid == section_uuid)
        .first()
    )
    if row is None:
        abort(404)

    focus_terms = [term for term in cast(list[str], parsed_args["focus_terms"]) if term.strip()]
    response = _snippet_result(
        row_mapping_as_dict(cast(object, row)),
        section_uuid=section_uuid,
        focus_terms=focus_terms,
        max_chars=cast(int, parsed_args["max_chars"]),
    )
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
        served_sections_query(
            deps,
            deps.Sections.agreement_uuid.label("agreement_uuid"),
            deps.Sections.section_uuid.label("section_uuid"),
            deps.Sections.article_title.label("article_title"),
            deps.Sections.section_title.label("section_title"),
            coalesced_section_standard_ids().label("section_standard_ids"),
            deps.Sections.xml_content.label("xml_content"),
        )
        .filter(deps.Sections.section_uuid.in_(section_uuids))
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
        results.append(
            _snippet_result(row_map, section_uuid=suuid, focus_terms=focus_terms, max_chars=max_chars)
        )
    _attach_pandects_urls(results)

    response: dict[str, object] = {
        "results": results,
        "returned_count": len(results),
    }
    if unresolved_section_uuids:
        response["unresolved_section_uuids"] = unresolved_section_uuids
        response["interpretation"] = {
            "notes": [_unresolved_sections_note(unresolved_section_uuids)],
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
    agreements = deps.Agreements
    year_expr = agreement_year_expr().label("year")

    rows = cast(
        list[object],
        served_sections_query(
            deps,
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
        .filter(sections.section_uuid.in_(section_uuids))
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
        xml_text = extract_text_from_xml(xml_content)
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
            "notes": [_unresolved_sections_note(unresolved_section_uuids)],
            "unresolved_section_uuids": unresolved_section_uuids,
        }
    cut_count = sum(bool(item["xml_truncated"]) for item in results)
    cut_note = f" The XML of {cut_count} is cut at max_xml_chars." if cut_count else ""
    return McpToolResult(
        text=f"Returned {len(results)} section(s).{cut_note}",
        structured_content=response,
    )


def _section_listing_query(
    deps: AgreementsDeps, agreement_uuids: list[str], parsed_args: dict[str, object]
) -> tuple[Any, dict[str, int]]:
    """Ordered headings and unfiltered counts for the same XML served by get_section."""
    sections, agreements = deps.Sections, deps.Agreements
    query = (
        served_sections_query(
            deps,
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
        .filter(sections.agreement_uuid.in_(agreement_uuids))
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
            xml_text = extract_text_from_xml(item.get("xml"))
            if patterns is not None:
                snippet, matched_terms = text_match_snippet(
                    xml_text, patterns=patterns, max_chars=snippet_max_chars
                )
            elif quotes is not None:
                snippet, matched_terms = quoted_snippet(
                    xml_text, quotes=quotes.get(cast(str, item["section_uuid"]), []), max_chars=snippet_max_chars
                )
            else:
                snippet, matched_terms = focused_snippet(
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
        response["standard_id_labels"] = standard_id_labels(sorted(all_standard_ids))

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
