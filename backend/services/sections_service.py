from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, cast

from marshmallow import ValidationError
from sqlalchemy import asc, desc
from sqlalchemy.exc import DatabaseError

from backend.core.caching import ttl_cached
from backend.core.fulltext_slots import fulltext_slot
from backend.core.pagination import clamp_page_size, search_max_page_size
from backend.services.filtering import (
    apply_agreement_filters,
    has_agreement_filters,
    ineligible_agreement_uuids_query,
)
from backend.core.deps import AccessContextProtocol, SectionsServiceDeps
from backend.services.search_counts import build_search_count_cache_key
from backend.services.dumps import current_dump_version_token
from backend.services.search_count_policy import (
    estimated_query_row_count,
    sections_total_count_metadata,
)
from backend.services.text_search_plans import (
    SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE,
    TEXT_QUERY_TOO_EXPENSIVE_MESSAGE,
    apply_section_text_join,
    budgeted_exact_count,
    build_section_text_candidate_expression,
    fetch_with_text_plan_race,
    is_text_plan_exhausted_error,
)
from backend.schemas.sections import SectionsArgsPayload
from backend.core.text_search import compile_phrase_text_pattern
from backend.models.main_db import (
    expand_taxonomy_standard_ids_cached,
    parse_section_standard_ids,
    standard_id_filter_expr,
    year_from_filing_date_value,
)
from backend.services.taxonomy_service import TAXONOMY_FILTER_NOTES
from backend.core.runtime_utils import (
    dedupe_preserve_order,
    pagination_metadata,
    row_mapping_as_dict,
)


# The gated-and-unverified agreements that still have latest_sections_search rows
# change only when the data is rebuilt, so the probe (a full scan of the wide
# agreements table: no index covers COALESCE(gated)) is cached per database and
# data dump instead of running on every /v1/sections request. The dump hash tracks
# the published dump, not the live tables, so a direct data fix is picked up
# within the TTL; latest_sections_search is built from eligible agreements, so
# this exclusion is defense in depth.
_INELIGIBLE_UUIDS_TTL_SECONDS = 60


def _ineligible_cache_scope(db: Any) -> tuple[str, str]:
    return str(db.engine.url), current_dump_version_token()


@ttl_cached(
    _INELIGIBLE_UUIDS_TTL_SECONDS,
    key=lambda scope, db, agreements, latest: scope,
    max_keys=8,
)
def _ineligible_section_agreement_uuids(
    scope: tuple[str, str], db: Any, agreements: Any, latest: Any
) -> tuple[str, ...]:
    ineligible_query = ineligible_agreement_uuids_query(latest.agreement_uuid, agreements)
    if ineligible_query is None:
        return ()
    return tuple(row[0] for row in db.session.execute(ineligible_query))


def _clause_only_count_query(
    deps: SectionsServiceDeps,
    expanded_standard_ids: list[str],
    *,
    ineligible_uuids: tuple[str, ...],
    column: str = "section_uuid",
) -> Any:
    """Distinct sections (or ``column="agreement_uuid"``: their agreements) tagged with
    any of the ids, read from the mapping alone.

    When a clause type is the only filter, the matching sections are exactly the
    mapping's rows for those ids (the mapping is built from latest_sections_search,
    as /v1/taxonomy/counts also relies on). Counting through latest_sections_search
    instead visits all 1.1M of its rows: a correlated EXISTS probe per row read
    3.3M InnoDB pages, and a materialized IN took 8s for a broad clause type, where
    this reads a few thousand index pages.
    """
    mapping = deps.LatestSectionsSearchStandardId
    query = deps.db.session.query(getattr(mapping, column)).filter(
        mapping.standard_id.in_(expanded_standard_ids)
    )
    if ineligible_uuids:
        query = query.filter(mapping.agreement_uuid.notin_(list(ineligible_uuids)))
    return query.distinct()


def _sections_count_metadata_payload(
    *,
    total_count_is_approximate: bool,
    count_method: str,
    exact_count_requested: bool,
) -> dict[str, object]:
    planning_reliability = "high"
    if total_count_is_approximate:
        planning_reliability = (
            "medium"
            if count_method in {"table_estimate", "fulltext_candidate_count"}
            else "low"
        )
    return {
        "mode": "estimated" if total_count_is_approximate else "exact",
        "method": count_method,
        "planning_reliability": planning_reliability,
        "exact_count_requested": exact_count_requested,
    }


def _sections_interpretation_payload(
    *,
    parsed_args: SectionsArgsPayload,
    standard_ids_expanded: bool,
    total_count_is_approximate: bool,
    count_method: str,
) -> dict[str, object]:
    applied_filters: list[dict[str, str]] = []
    for field_name in (
        "year",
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
        "deal_status",
        "attitude",
        "deal_type",
        "purpose",
        "target_pe",
        "acquirer_pe",
        "agreement_uuid",
        "section_uuid",
    ):
        raw_value = parsed_args[field_name]
        if isinstance(raw_value, list):
            if not raw_value:
                continue
        elif raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
            continue
        representation = "first_class_section_field" if field_name == "section_uuid" else "first_class_agreement_field"
        applied_filters.append(
            {
                "field": field_name,
                "representation": representation,
                "match_kind": "exact_metadata_filter",
            }
        )

    for range_field in ("year_min", "year_max", "filed_after", "filed_before"):
        if parsed_args[range_field] is not None:
            applied_filters.append(
                {
                    "field": range_field,
                    "representation": "first_class_agreement_field",
                    "match_kind": "range_metadata_filter",
                }
            )

    taxonomy_filters = [
        {
            "standard_id": standard_id,
            "match_mode": "expanded_descendants" if standard_ids_expanded else "exact_node",
        }
        for standard_id in parsed_args["standard_id"]
        if standard_id
    ]

    notes: list[str] = []
    text_query = parsed_args["text_query"]
    if text_query is not None and text_query.strip():
        applied_filters.append(
            {
                "field": "text_query",
                "representation": "derived_from_text",
                "match_kind": f'{parsed_args["text_match_mode"]}_full_text',
            }
        )
        notes.append(
            "Text search is case-insensitive and literal; a trailing `*` performs word-prefix matching."
        )
    if taxonomy_filters:
        notes.extend(TAXONOMY_FILTER_NOTES)
    if total_count_is_approximate:
        if count_method == "filtered_lower_bound":
            notes.append("The count timed out. The total is a lower bound. Follow has_next to page through matches.")
        elif count_method == "fulltext_candidate_count":
            notes.append(
                "The text count is a stable upper bound from indexed all-term candidates; "
                "use count_mode=exact when phrase-filtered pagination certainty matters."
            )
        else:
            notes.append("Counts are approximate under the current mode; use count_mode=exact when pagination certainty matters.")
    elif count_method == "query_count":
        notes.append("Counts were computed exactly from the current filtered query.")

    return {
        "applied_filters": applied_filters,
        "taxonomy_filters": taxonomy_filters,
        "heuristics_used": [],
        "notes": notes,
    }


def _count_with_timeout_fallback(
    deps: SectionsServiceDeps,
    *,
    query: Any,
    cache_key: str | None,
) -> tuple[int | None, bool]:
    """Exact COUNT(*) when it fits the budget, otherwise an optimizer estimate.

    A common phrase can match a sixth of the corpus, where an exact count costs
    far more than the page it accompanies. Returns (count, is_exact); the count
    is None only when the estimate is also unavailable.
    """
    counted = budgeted_exact_count(
        deps.db,
        cached_exact_query_count=deps._cached_exact_query_count,
        query=query,
        cache_key=cache_key,
    )
    if counted is not None:
        return counted, True
    # EXPLAIN reports rows=1 for a FULLTEXT plan, so this is None for exactly the
    # phrases that need it most; callers fall back to a page-derived lower bound.
    return estimated_query_row_count(deps, query), False


def _fetch_phrase_page(
    deps: SectionsServiceDeps,
    *,
    fulltext_query: Any,
    date_scan_query: Any,
    cache_key: str | None,
    offset: int,
    limit: int,
) -> tuple[list[object], Any]:
    return fetch_with_text_plan_race(
        deps.db,
        fulltext_query=fulltext_query,
        date_scan_query=date_scan_query,
        cache_key=cache_key,
        offset=offset,
        limit=limit,
    )


def run_sections(
    deps: SectionsServiceDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SectionsArgsPayload,
    hydrate_xml: bool = True,
) -> dict[str, object]:
    text_query = parsed_args["text_query"]
    text_active = bool(text_query and text_query.strip())
    try:
        if not text_active:
            return _run_sections(deps, ctx=ctx, parsed_args=parsed_args, hydrate_xml=hydrate_xml)
        with fulltext_slot(deps.db.engine):
            return _run_sections(deps, ctx=ctx, parsed_args=parsed_args, hydrate_xml=hydrate_xml)
    except DatabaseError as exc:
        if not (text_active and is_text_plan_exhausted_error(exc)):
            raise
        deps.db.session.rollback()
        raise ValidationError({"text_query": [TEXT_QUERY_TOO_EXPENSIVE_MESSAGE]}) from exc


class _SectionQueries(NamedTuple):
    """The ID-only queries of one /v1/sections request, sharing one filter set."""

    page_query: Any
    date_scan_query: Any
    text_count_query: Any
    count_query: Any
    agreement_count_query: Any
    standard_ids_expanded: bool
    text_active: bool
    phrase_mode: bool


def _section_sort(latest: Any, sort_by: str, *, descending: bool) -> Callable[[Any], Any]:
    if sort_by == "year":
        primary_sort = latest.filing_date
    elif sort_by == "target":
        primary_sort = latest.target
    else:
        primary_sort = latest.acquirer

    def apply_sort(query: Any) -> Any:
        if descending:
            return query.order_by(desc(primary_sort), desc(latest.section_uuid))
        return query.order_by(asc(primary_sort), asc(latest.section_uuid))

    return apply_sort


def _section_id_query(
    deps: SectionsServiceDeps, *, parsed_args: SectionsArgsPayload
) -> _SectionQueries:
    """The filtered, sorted ID-only page query and the queries that count it.

    Filters, sort order and count estimation all share this search surface
    before the selected rows are hydrated.
    """
    db = deps.db
    latest = deps.LatestSectionsSearch
    section_text_search = deps.SectionTextSearch
    standard_ids = parsed_args["standard_id"]
    section_uuid = parsed_args["section_uuid"]
    text_query = parsed_args["text_query"]
    text_match_mode = parsed_args["text_match_mode"]

    q = db.session.query(latest.section_uuid.label("section_uuid"))
    q = apply_section_text_join(
        q,
        latest=latest,
        section_text_search=section_text_search,
        text_query=text_query,
    )
    # Defense in depth: latest_sections_search is built from eligible agreements, but
    # the public gate is enforced here too, as every agreement-level surface does.
    # The ineligible uuids are resolved first so the common case (none present) adds
    # no per-row predicate; see ineligible_agreement_uuids_query.
    ineligible_uuids = _ineligible_section_agreement_uuids(
        _ineligible_cache_scope(db), db, deps.Agreements, latest
    )
    if ineligible_uuids:
        q = q.filter(latest.agreement_uuid.notin_(list(ineligible_uuids)))
    q = apply_agreement_filters(
        q,
        latest,
        cast(dict[str, object], cast(object, parsed_args)),
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    )

    standard_ids_expanded = False
    expanded_standard_ids: list[str] = []
    if standard_ids:
        standard_ids_key = tuple(sorted({value for value in standard_ids if value}))
        expanded_standard_ids = list(expand_taxonomy_standard_ids_cached(standard_ids_key))
        if expanded_standard_ids:
            standard_ids_expanded = set(expanded_standard_ids) != set(standard_ids_key)
            q = q.filter(standard_id_filter_expr(expanded_standard_ids))

    if section_uuid and section_uuid.strip():
        q = q.filter(latest.section_uuid == section_uuid.strip())

    text_active = bool(text_query is not None and text_query.strip())
    phrase_mode = text_active and text_match_mode == "phrase"

    # Filters are applied; branch the two phrase plans off this shared base.
    base_query = q
    if text_active:
        candidate_query = base_query.filter(
            build_section_text_candidate_expression(
                section_text_search.normalized_text,
                text_query=cast(str, text_query),
                match_mode=text_match_mode,
            )
        )
    else:
        candidate_query = base_query
    text_count_query = candidate_query

    apply_sort = _section_sort(
        latest, parsed_args["sort_by"], descending=parsed_args["sort_direction"] == "desc"
    )
    date_scan_query: Any = None
    if phrase_mode:
        phrase_expression = cast(Any, section_text_search.normalized_text).op("REGEXP")(
            compile_phrase_text_pattern(cast(str, text_query))
        )
        # Both plans select the same rows: the REGEXP is the authoritative phrase
        # filter, and the FULLTEXT predicate only narrows candidates ahead of it.
        # Dropping it lets the optimizer drive from the sort index instead.
        q = candidate_query.filter(phrase_expression)
        date_scan_query = apply_sort(base_query.filter(phrase_expression))
    else:
        q = candidate_query

    q = apply_sort(q)

    # Counting always uses the FULLTEXT-narrowed shape, whichever plan served the
    # page. The two select the same rows, but the date-ordered one carries no
    # candidate predicate: counting it means running the phrase REGEXP across the
    # whole corpus instead of across the phrase's candidates.
    count_query = q
    agreement_count_query = q.order_by(None).with_entities(latest.agreement_uuid).distinct()
    if (
        expanded_standard_ids
        and not text_active
        and not (section_uuid and section_uuid.strip())
        and not has_agreement_filters(cast(dict[str, object], cast(object, parsed_args)))
    ):
        count_query = _clause_only_count_query(
            deps, expanded_standard_ids, ineligible_uuids=ineligible_uuids
        )
        agreement_count_query = _clause_only_count_query(
            deps,
            expanded_standard_ids,
            ineligible_uuids=ineligible_uuids,
            column="agreement_uuid",
        )
    return _SectionQueries(
        page_query=q,
        date_scan_query=date_scan_query,
        text_count_query=text_count_query,
        count_query=count_query,
        agreement_count_query=agreement_count_query,
        standard_ids_expanded=standard_ids_expanded,
        text_active=text_active,
        phrase_mode=phrase_mode,
    )


def _section_total_count(
    deps: SectionsServiceDeps,
    *,
    queries: _SectionQueries,
    parsed_args: SectionsArgsPayload,
    page: int,
    page_size: int,
    item_count: int,
    has_next: bool,
    count_cache_key: str,
) -> tuple[int, bool, str, int | None]:
    """(total_count, is_approximate, count_method, total_agreement_count).

    The total is exact or an honest estimate (see the "Search counts" rule in
    backend/ARCHITECTURE.md); total_agreement_count is set only for an exact
    count_mode=exact total.
    """
    standard_ids = parsed_args["standard_id"]
    section_uuid = parsed_args["section_uuid"]
    text_query = parsed_args["text_query"]
    text_match_mode = parsed_args["text_match_mode"]
    count_mode = parsed_args["count_mode"]

    has_filters = bool(
        has_agreement_filters(cast(dict[str, object], cast(object, parsed_args)))
        or standard_ids
        or (section_uuid and section_uuid.strip())
        or (text_query and text_query.strip())
    )
    total_agreement_count: int | None = None
    page_lower_bound = ((page - 1) * page_size) + item_count
    # With only a lower bound, still report more rows than this page when another
    # page exists, so total_pages cannot contradict has_next.
    unknown_total_floor = page_lower_bound + 1 if has_next else page_lower_bound
    if count_mode == "exact":
        counted, counted_exactly = _count_with_timeout_fallback(
            deps, query=queries.count_query, cache_key=count_cache_key
        )
        if counted_exactly:
            total_count = cast(int, counted)
            total_agreement_count = deps._cached_exact_query_count(
                queries.agreement_count_query,
                cache_key=f"{count_cache_key}:agreements",
            )
            total_count_is_approximate = False
            count_method = "query_count"
        else:
            # An exact total was requested but is not affordable for this phrase.
            # EXPLAIN can report a single row for a FULLTEXT plan despite a full page.
            if counted is not None and counted < unknown_total_floor:
                counted = None
            total_count = counted if counted is not None else unknown_total_floor
            total_count_is_approximate = True
            count_method = "table_estimate" if counted is not None else "filtered_lower_bound"
    elif text_query is not None and text_query.strip():
        if not has_next and (page == 1 or item_count > 0):
            total_count = page_lower_bound
            total_count_is_approximate = False
            count_method = "query_count"
        else:
            counted, counted_exactly = _count_with_timeout_fallback(
                deps,
                query=queries.text_count_query,
                cache_key=f"{count_cache_key}:fulltext-candidates",
            )
            if counted is None or (not counted_exactly and counted < unknown_total_floor):
                total_count = unknown_total_floor
                total_count_is_approximate = True
                count_method = "filtered_lower_bound"
            else:
                total_count = counted
                total_count_is_approximate = (
                    text_match_mode == "phrase" or not counted_exactly
                )
                if not counted_exactly:
                    count_method = "table_estimate"
                elif total_count_is_approximate:
                    count_method = "fulltext_candidate_count"
                else:
                    count_method = "query_count"
    else:
        total_count, total_count_is_approximate, count_method = sections_total_count_metadata(
            deps,
            query=queries.count_query,
            page=page,
            page_size=page_size,
            item_count=item_count,
            has_next=has_next,
            has_filters=has_filters,
            count_mode=count_mode,
            count_cache_key=count_cache_key,
        )
    return total_count, total_count_is_approximate, count_method, total_agreement_count


def _hydrate_section_rows(
    deps: SectionsServiceDeps,
    *,
    section_uuids: list[str],
    requested_metadata_fields: list[str],
    include_xml: bool,
) -> list[dict[str, object]]:
    """The result payloads for the page's section ids, in page order."""
    db = deps.db
    latest = deps.LatestSectionsSearch
    sections = deps.Sections

    details_by_uuid: dict[str, dict[str, object]] = {}
    if section_uuids:
        detail_columns = [
            latest.section_uuid.label("section_uuid"),
            latest.agreement_uuid.label("agreement_uuid"),
            latest.section_standard_ids.label("section_standard_ids"),
            latest.article_title.label("article_title"),
            latest.section_title.label("section_title"),
            latest.acquirer.label("acquirer"),
            latest.target.label("target"),
            latest.filing_date.label("filing_date"),
            latest.transaction_price_total.label("transaction_price_total"),
            latest.verified.label("verified"),
        ]
        if include_xml:
            detail_columns.append(sections.xml_content.label("xml_content"))
        # The schema accepts only SECTIONS_RESULT_METADATA_FIELDS, each a
        # latest_sections_search column of the same name.
        for field_name in requested_metadata_fields:
            detail_columns.append(getattr(latest, field_name).label(field_name))
        section_rows = cast(
            list[object],
            db.session.query(*detail_columns)
            .select_from(sections)
            .join(
                latest,
                sections.section_uuid == latest.section_uuid,
            )
            .filter(sections.section_uuid.in_(section_uuids))
            .all(),
        )
        for row in section_rows:
            row_map = row_mapping_as_dict(row)
            row_section_uuid = row_map.get("section_uuid")
            if isinstance(row_section_uuid, str):
                details_by_uuid[row_section_uuid] = row_map

    results: list[dict[str, object]] = []
    for section_uuid_value in section_uuids:
        detail_row = details_by_uuid.get(section_uuid_value)
        if detail_row is None:
            raise RuntimeError(
                f"Section UUID {section_uuid_value} missing from detail lookup."
            )
        result_payload = {
            "id": section_uuid_value,
            "agreement_uuid": detail_row.get("agreement_uuid"),
            "section_uuid": section_uuid_value,
            "standard_id": parse_section_standard_ids(
                detail_row.get("section_standard_ids")
            ),
            "article_title": detail_row.get("article_title"),
            "section_title": detail_row.get("section_title"),
            "acquirer": detail_row.get("acquirer"),
            "target": detail_row.get("target"),
            "filing_date": detail_row.get("filing_date"),
            "transaction_price_total": detail_row.get("transaction_price_total"),
            "year": year_from_filing_date_value(detail_row.get("filing_date")),
            "verified": (
                bool(detail_row.get("verified"))
                if detail_row.get("verified") is not None
                else False
            ),
        }
        if include_xml:
            result_payload["xml"] = detail_row.get("xml_content")
        if requested_metadata_fields:
            result_payload["metadata"] = {
                field_name: detail_row.get(field_name)
                for field_name in requested_metadata_fields
            }
        results.append(result_payload)
    return results


def _run_sections(
    deps: SectionsServiceDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SectionsArgsPayload,
    hydrate_xml: bool,
) -> dict[str, object]:
    count_mode = parsed_args["count_mode"]
    page = parsed_args["page"]
    page_size = parsed_args["page_size"]

    if page < 1:
        page = 1
    page_size = clamp_page_size(
        page_size,
        max_page_size=search_max_page_size(is_authenticated=ctx.is_authenticated),
    )

    queries = _section_id_query(deps, parsed_args=parsed_args)
    count_cache_key = build_search_count_cache_key("sections", parsed_args)
    offset = (page - 1) * page_size
    if queries.phrase_mode and queries.date_scan_query is not None:
        page_rows, _page_query = _fetch_phrase_page(
            deps,
            fulltext_query=queries.page_query,
            date_scan_query=queries.date_scan_query,
            cache_key=count_cache_key,
            offset=offset,
            limit=page_size + 1,
        )
    else:
        page_rows = cast(
            list[object], queries.page_query.offset(offset).limit(page_size + 1).all()
        )
    has_next = len(page_rows) > page_size
    item_rows = page_rows[:page_size]
    item_count = len(item_rows)
    total_count, total_count_is_approximate, count_method, total_agreement_count = (
        _section_total_count(
            deps,
            queries=queries,
            parsed_args=parsed_args,
            page=page,
            page_size=page_size,
            item_count=item_count,
            has_next=has_next,
            count_cache_key=count_cache_key,
        )
    )

    section_uuids = [
        section_id
        for item_row in item_rows
        for section_id in [row_mapping_as_dict(item_row).get("section_uuid")]
        if isinstance(section_id, str)
    ]
    results = _hydrate_section_rows(
        deps,
        section_uuids=section_uuids,
        requested_metadata_fields=dedupe_preserve_order(parsed_args["metadata"]),
        include_xml=hydrate_xml,
    )

    meta = pagination_metadata(
        total_count=total_count,
        page=page,
        page_size=page_size,
        has_next_override=has_next,
        total_count_is_approximate=total_count_is_approximate,
    )

    unique_agreement_count = len({
        str(r["agreement_uuid"])
        for r in results
        if r.get("agreement_uuid") is not None
    })
    response: dict[str, object] = {
        "results": results,
        "unique_agreement_count": unique_agreement_count,
        "access": {
            "tier": ctx.tier,
            "message": None
            if ctx.is_authenticated
            else "Limited mode: sign in to unlock full pagination and use the MCP server.",
        },
        "count_metadata": _sections_count_metadata_payload(
            total_count_is_approximate=total_count_is_approximate,
            count_method=count_method,
            exact_count_requested=count_mode == "exact",
        ),
        "interpretation": _sections_interpretation_payload(
            parsed_args=parsed_args,
            standard_ids_expanded=queries.standard_ids_expanded,
            total_count_is_approximate=total_count_is_approximate,
            count_method=count_method,
        ),
        **meta,
    }
    if total_agreement_count is not None:
        response["total_agreement_count"] = total_agreement_count
    return response


__all__ = [
    # The two messages stay only for the frozen MCP tests; drop them when the freeze ends.
    "SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE",
    "TEXT_QUERY_TOO_EXPENSIVE_MESSAGE",
    "run_sections",
]
