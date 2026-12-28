"""Agreement search: GET /v1/search/agreements and its three query plans."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any, cast

from marshmallow import ValidationError
from sqlalchemy import asc, desc, distinct, func, text
from sqlalchemy.exc import DatabaseError

from backend.core.deps import AccessContextProtocol, AgreementsDeps
from backend.core.fulltext_slots import fulltext_slot
from backend.core.pagination import clamp_page_size, search_max_page_size
from backend.services.filtering import (
    agreement_is_public_eligible_expr,
    apply_agreement_filters,
    has_agreement_filters,
    numeric_transaction_price,
)
from backend.schemas.sections import SectionsArgsPayload
from backend.services.search_counts import build_search_count_cache_key
from backend.services.sections_service import SectionIndexUnavailable, section_text_matches_source
from backend.services.agreements.listing import args_mapping
from backend.services.agreements.metadata import (
    agreement_metadata_columns,
    row_to_agreement_metadata,
)
from backend.services.text_search_plans import (
    SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE,
    TEXT_QUERY_TOO_EXPENSIVE_MESSAGE,
    budgeted_exact_count,
    build_section_text_candidate_expression,
    fetch_with_text_plan_race,
    is_text_plan_exhausted_error,
)
from backend.services.snippets import (
    extract_text_from_xml,
    strip_xml_snippet,
    text_match_patterns,
    text_match_snippet,
)
from backend.core.text_search import TEXT_SEARCH_MAX_STATEMENT_SECONDS, compile_phrase_text_pattern
from backend.models.main_db import (
    agreement_latest_xml_join_condition,
    expand_taxonomy_standard_ids_cached,
    parse_section_standard_ids,
    section_latest_xml_join_condition,
    standard_id_filter_expr,
)
from backend.core.runtime_utils import pagination_metadata, row_mapping_as_dict, to_int


# Budget for the text plan when no sort-ordered fallback exists (all_terms/any_terms).
_UNORDERED_TEXT_PLAN_SECONDS = 8


# How many matched sections an agreement search result previews.
MATCHED_SECTION_PREVIEW_LIMIT = 3
_MATCHED_SECTION_SNIPPET_CHARS = 220


def _search_access(ctx: AccessContextProtocol) -> dict[str, object]:
    return {
        "tier": ctx.tier,
        "message": None
        if ctx.is_authenticated
        else "Sign in to view full agreement text and unlock higher page sizes.",
    }


def _count_metadata(*, approximate: bool, method: str, exact_requested: bool) -> dict[str, object]:
    return {
        "mode": "estimated" if approximate else "exact",
        "method": method,
        "planning_reliability": "low" if method == "filtered_lower_bound" else ("medium" if approximate else "high"),
        "exact_count_requested": exact_requested,
    }


# ---------------------------------------------------------------------------
# GET /v1/search/agreements
# ---------------------------------------------------------------------------

METADATA_NOT_SUPPORTED_MESSAGE = (
    "metadata is not supported on /v1/search/agreements: every result already carries "
    "the full agreement metadata row."
)


def search_agreements(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SectionsArgsPayload,
) -> dict[str, object]:
    """One row per agreement, optionally scoped by section-level criteria.

    Three plans, chosen by which section-level criteria are present:

    - none: agreement metadata filters only, read from ``agreements``;
    - ``standard_id`` / ``section_uuid``: agreements with at least one latest section
      matching them, with up to three matched-section previews;
    - ``text_query`` (alone or combined with the above): agreements with at least one
      latest section whose text matches, with previews focused on the match.
    """
    if parsed_args["metadata"]:
        raise ValidationError({"metadata": [METADATA_NOT_SUPPORTED_MESSAGE]})

    page = max(parsed_args["page"], 1)
    page_size = clamp_page_size(
        parsed_args["page_size"],
        max_page_size=search_max_page_size(is_authenticated=ctx.is_authenticated),
    )
    text_query = parsed_args["text_query"]
    if text_query is not None and text_query.strip():
        try:
            with fulltext_slot(deps.db.engine):
                return _search_agreements_by_text(
                    deps, ctx=ctx, parsed_args=parsed_args, page=page, page_size=page_size
                )
        except DatabaseError as exc:
            if not is_text_plan_exhausted_error(exc):
                raise
            deps.db.session.rollback()
            raise ValidationError({"text_query": [TEXT_QUERY_TOO_EXPENSIVE_MESSAGE]}) from exc

    section_uuid = parsed_args["section_uuid"]
    if parsed_args["standard_id"] or (section_uuid and section_uuid.strip()):
        return _search_agreements_by_clause(
            deps, ctx=ctx, parsed_args=parsed_args, page=page, page_size=page_size
        )
    return _search_agreements_direct(
        deps, ctx=ctx, parsed_args=parsed_args, page=page, page_size=page_size
    )


def _agreement_sort_column(agreements: Any, sort_by: str) -> Any:
    if sort_by == "year":
        return agreements.filing_date
    if sort_by == "target":
        return agreements.target
    if sort_by == "value":
        return numeric_transaction_price(agreements.transaction_price_total)
    return agreements.acquirer


def _ordered(
    query: Any, *, primary: Any, tiebreak: Any, parsed_args: SectionsArgsPayload
) -> Any:
    if parsed_args["sort_by"] == "value":
        query = query.order_by(primary.is_(None))
    order = desc if parsed_args["sort_direction"] == "desc" else asc
    return query.order_by(order(primary), order(tiebreak))


def _search_agreements_direct(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SectionsArgsPayload,
    page: int,
    page_size: int,
) -> dict[str, object]:
    agreements = deps.Agreements
    direct_query = (
        deps.db.session.query(*agreement_metadata_columns(deps))
        .join(deps.XML, agreement_latest_xml_join_condition())
        .filter(agreement_is_public_eligible_expr(agreements))
    )
    direct_query = apply_agreement_filters(
        direct_query,
        agreements,
        args_mapping(parsed_args),
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    )
    direct_query = _ordered(
        direct_query,
        primary=_agreement_sort_column(agreements, parsed_args["sort_by"]),
        tiebreak=agreements.agreement_uuid,
        parsed_args=parsed_args,
    )

    page_rows_raw = cast(
        list[object],
        direct_query.offset((page - 1) * page_size).limit(page_size + 1).all(),
    )
    has_next = len(page_rows_raw) > page_size
    page_rows = page_rows_raw[:page_size]
    count_mode = parsed_args["count_mode"]
    count_cache_key = (
        None
        if count_mode == "exact"
        else build_search_count_cache_key("agreements_search:direct", parsed_args)
    )
    total_count = deps._cached_exact_query_count(direct_query, cache_key=count_cache_key)
    meta = pagination_metadata(
        total_count=total_count,
        page=page,
        page_size=page_size,
        has_next_override=has_next,
        total_count_is_approximate=False,
    )
    results: list[dict[str, object]] = []
    for row in page_rows:
        payload = row_to_agreement_metadata(row_mapping_as_dict(row))
        payload["match_count"] = 0
        payload["matched_sections"] = []
        results.append(payload)
    return {
        "results": results,
        "access": _search_access(ctx),
        "count_metadata": _count_metadata(
            approximate=False, method="query_count", exact_requested=count_mode == "exact"
        ),
        **meta,
    }


def _expanded_standard_ids(standard_ids: list[str]) -> list[str]:
    if not standard_ids:
        return []
    standard_ids_key = tuple(sorted({value for value in standard_ids if value}))
    return list(expand_taxonomy_standard_ids_cached(standard_ids_key))


def _build_agreement_search_match_query(
    deps: AgreementsDeps,
    *,
    parsed_args: SectionsArgsPayload,
) -> Any:
    """Latest sections that satisfy the section-level and agreement-level filters."""
    latest = deps.LatestSectionsSearch
    agreements = deps.Agreements
    q = (
        deps.db.session.query(
            latest.section_uuid.label("section_uuid"),
            latest.agreement_uuid.label("agreement_uuid"),
        )
        .join(agreements, agreements.agreement_uuid == latest.agreement_uuid)
        .filter(agreement_is_public_eligible_expr(agreements))
    )
    q = apply_agreement_filters(
        q,
        latest,
        args_mapping(parsed_args),
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    )
    expanded = _expanded_standard_ids(parsed_args["standard_id"])
    if expanded:
        q = q.filter(standard_id_filter_expr(expanded))
    section_uuid = parsed_args["section_uuid"]
    if section_uuid and section_uuid.strip():
        q = q.filter(latest.section_uuid == section_uuid.strip())
    return q


def _taxonomy_only_aggregated_query(
    deps: AgreementsDeps, *, parsed_args: SectionsArgsPayload
) -> Any | None:
    """Per-agreement matches read from the standard-id mapping alone, when it suffices.

    A clause-type search sorted by filing date or value with no other filter
    needs only the matching section count and one agreement field. The mapping
    holds (standard_id, section_uuid, agreement_uuid) behind a
    ``(standard_id, section_uuid)`` primary key. Reading the sort field
    from ``agreements`` means this plan never reads the
    2.5GB ``latest_sections_search`` rows. The general plan reads one of those
    rows per matching section (126k random reads for the broadest clause type);
    on the production database that ran past the 55s statement cap. Returns None
    when another filter or sort needs ``latest_sections_search``.
    """
    if parsed_args["sort_by"] not in ("year", "value"):
        return None
    section_uuid = parsed_args["section_uuid"]
    if section_uuid and section_uuid.strip():
        return None
    if has_agreement_filters(args_mapping(parsed_args)):
        return None
    expanded = _expanded_standard_ids(parsed_args["standard_id"])
    if not expanded:
        return None
    mapping = deps.LatestSectionsSearchStandardId
    agreements = deps.Agreements
    return (
        deps.db.session.query(
            mapping.agreement_uuid.label("agreement_uuid"),
            func.count(distinct(mapping.section_uuid)).label("match_count"),
        )
        .join(agreements, agreements.agreement_uuid == mapping.agreement_uuid)
        .filter(
            agreement_is_public_eligible_expr(agreements),
            mapping.standard_id.in_(expanded),
        )
        .group_by(mapping.agreement_uuid)
    )


def _search_agreements_by_clause(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SectionsArgsPayload,
    page: int,
    page_size: int,
) -> dict[str, object]:
    latest = deps.LatestSectionsSearch
    sections = deps.Sections
    db = deps.db
    match_query = _build_agreement_search_match_query(deps, parsed_args=parsed_args)
    sort_by = parsed_args["sort_by"]
    aggregated_query = _taxonomy_only_aggregated_query(deps, parsed_args=parsed_args)
    sort_source = deps.Agreements
    if aggregated_query is None:
        if sort_by != "value":
            sort_source = latest
        aggregated_query = match_query.with_entities(
            latest.agreement_uuid.label("agreement_uuid"),
            func.count().label("match_count"),
        ).group_by(latest.agreement_uuid)

    aggregated_query = _ordered(
        aggregated_query,
        primary=func.min(_agreement_sort_column(sort_source, sort_by)),
        tiebreak=text("agreement_uuid"),
        parsed_args=parsed_args,
    )

    page_rows_raw = cast(
        list[object],
        aggregated_query.offset((page - 1) * page_size).limit(page_size + 1).all(),
    )
    has_next = len(page_rows_raw) > page_size
    page_rows = page_rows_raw[:page_size]
    count_mode = parsed_args["count_mode"]
    count_cache_key = (
        None
        if count_mode == "exact"
        else build_search_count_cache_key("agreements_search:clause", parsed_args)
    )
    total_count = deps._cached_exact_query_count(aggregated_query, cache_key=count_cache_key)
    meta = pagination_metadata(
        total_count=total_count,
        page=page,
        page_size=page_size,
        has_next_override=has_next,
        total_count_is_approximate=False,
    )

    agreement_ids: list[str] = []
    match_count_by_agreement: dict[str, int] = {}
    for row in page_rows:
        row_map = row_mapping_as_dict(row)
        agreement_id = row_map.get("agreement_uuid")
        if not isinstance(agreement_id, str):
            continue
        agreement_ids.append(agreement_id)
        match_count_by_agreement[agreement_id] = to_int(row_map.get("match_count"))

    matched_sections_by_agreement: dict[str, list[dict[str, object]]] = defaultdict(list)
    if agreement_ids:
        preview_rank = func.row_number().over(
            partition_by=latest.agreement_uuid,
            order_by=[
                sections.article_order.asc(),
                sections.section_order.asc(),
                latest.section_uuid.asc(),
            ],
        ).label("preview_rank")
        preview_subquery = (
            match_query.join(sections, sections.section_uuid == latest.section_uuid)
            .with_entities(
                latest.agreement_uuid.label("agreement_uuid"),
                latest.section_uuid.label("section_uuid"),
                latest.article_title.label("article_title"),
                latest.section_title.label("section_title"),
                latest.section_standard_ids.label("section_standard_ids"),
                sections.xml_content.label("xml_content"),
                sections.article_order.label("article_order"),
                sections.section_order.label("section_order"),
                preview_rank,
            )
            .filter(latest.agreement_uuid.in_(agreement_ids))
            .subquery()
        )
        preview_rows = cast(
            list[object],
            db.session.query(preview_subquery)
            .filter(preview_subquery.c.preview_rank <= MATCHED_SECTION_PREVIEW_LIMIT)
            .order_by(
                asc(preview_subquery.c.agreement_uuid),
                asc(preview_subquery.c.article_order),
                asc(preview_subquery.c.section_order),
                asc(preview_subquery.c.section_uuid),
            )
            .all(),
        )
        for row in preview_rows:
            row_map = row_mapping_as_dict(row)
            agreement_id = row_map.get("agreement_uuid")
            if not isinstance(agreement_id, str):
                continue
            matched_sections_by_agreement[agreement_id].append(
                {
                    "section_uuid": row_map.get("section_uuid"),
                    "article_title": row_map.get("article_title"),
                    "section_title": row_map.get("section_title"),
                    "standard_id": parse_section_standard_ids(
                        row_map.get("section_standard_ids")
                    ),
                    "snippet": strip_xml_snippet(row_map.get("xml_content")),
                }
            )

    results = _agreement_results_for_ids(
        deps,
        agreement_ids=agreement_ids,
        match_count_by_agreement=match_count_by_agreement,
        matched_sections_by_agreement=matched_sections_by_agreement,
    )
    return {
        "results": results,
        "access": _search_access(ctx),
        "count_metadata": _count_metadata(
            approximate=False, method="query_count", exact_requested=count_mode == "exact"
        ),
        **meta,
    }


def _agreement_results_for_ids(
    deps: AgreementsDeps,
    *,
    agreement_ids: list[str],
    match_count_by_agreement: Mapping[str, int],
    matched_sections_by_agreement: Mapping[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    """Hydrate a page of agreement ids into result rows, preserving page order."""
    if not agreement_ids:
        return []

    # Both match plans use the search index. Check only the previews on this
    # page against the reader's XML, keeping the join out of the count plans.
    sections = deps.Sections
    previews = {
        (agreement_id, preview["section_uuid"])
        for agreement_id in agreement_ids
        for preview in matched_sections_by_agreement.get(agreement_id, [])
    }
    served = (
        deps.db.session.query(sections.agreement_uuid, sections.section_uuid)
        .join(deps.XML, section_latest_xml_join_condition())
        .filter(sections.section_uuid.in_([section_id for _, section_id in previews]))
        .all()
    )
    if set(served) != previews:
        raise SectionIndexUnavailable()

    agreements = deps.Agreements
    detail_rows = cast(
        list[object],
        deps.db.session.query(*agreement_metadata_columns(deps))
        .filter(agreements.agreement_uuid.in_(agreement_ids))
        .all(),
    )
    details_by_id: dict[str, dict[str, object]] = {}
    for row in detail_rows:
        row_map = row_mapping_as_dict(row)
        agreement_id = row_map.get("agreement_uuid")
        if isinstance(agreement_id, str):
            details_by_id[agreement_id] = row_map

    results: list[dict[str, object]] = []
    for agreement_id in agreement_ids:
        detail_row = details_by_id.get(agreement_id)
        if detail_row is None:
            continue
        payload = row_to_agreement_metadata(detail_row)
        count = match_count_by_agreement.get(agreement_id, 0)
        matches = matched_sections_by_agreement.get(agreement_id, [])
        if not count or len(matches) != min(count, MATCHED_SECTION_PREVIEW_LIMIT):
            raise SectionIndexUnavailable()
        payload["match_count"] = count
        payload["matched_sections"] = matches
        results.append(payload)
    return results


# --- text_query plan --------------------------------------------------------
#
# An agreement matches when at least one of its latest sections matches the text
# (and the standard_id / section_uuid criteria, when given). Section text is
# matched exactly as /v1/sections matches it.
#
# Like phrase search on sections, two plans select the same agreements:
#
# - FULLTEXT candidates: the indexed MATCH narrows sections first, matching
#   sections are grouped per agreement, and agreements are sorted. Fast for rare
#   text, unusable when the words are common (the index intersection alone can run
#   for a minute on "material adverse effect").
# - sort-ordered scan (phrase only): walk agreements in sort order and probe each
#   one's sections with the phrase REGEXP, stopping at the first hit. Fast exactly
#   when the phrase is common, a full scan when it is rare.
#
# The first request for a filter signature races them under a short budget and
# remembers the winner (see text_search_plans.fetch_with_text_plan_race).


def _section_level_predicates(
    deps: AgreementsDeps, *, parsed_args: SectionsArgsPayload
) -> list[Any]:
    latest = deps.LatestSectionsSearch
    predicates: list[Any] = []
    expanded = _expanded_standard_ids(parsed_args["standard_id"])
    if expanded:
        predicates.append(standard_id_filter_expr(expanded))
    section_uuid = parsed_args["section_uuid"]
    if section_uuid and section_uuid.strip():
        predicates.append(latest.section_uuid == section_uuid.strip())
    return predicates


def _text_section_query(
    deps: AgreementsDeps,
    *,
    columns: list[Any],
    section_predicates: list[Any],
    text_predicates: list[Any],
) -> Any:
    """Latest sections joined to their text index, filtered to the matching ones."""
    section_text_search = deps.SectionTextSearch
    latest = deps.LatestSectionsSearch
    query = (
        deps.db.session.query(*columns)
        .select_from(section_text_search)
        .join(latest, latest.section_uuid == section_text_search.section_uuid)
    )
    for predicate in (*section_predicates, *text_predicates):
        query = query.filter(predicate)
    return query


def _agreement_level_query(
    deps: AgreementsDeps, *, columns: list[Any], parsed_args: SectionsArgsPayload
) -> Any:
    agreements = deps.Agreements
    query = deps.db.session.query(*columns).filter(agreement_is_public_eligible_expr(agreements))
    return apply_agreement_filters(
        query,
        agreements,
        args_mapping(parsed_args),
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    )


def _search_agreements_by_text(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SectionsArgsPayload,
    page: int,
    page_size: int,
) -> dict[str, object]:
    section_text_search = deps.SectionTextSearch
    if section_text_search is None:
        raise ValidationError({"text_query": [SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE]})
    agreements = deps.Agreements
    text_query = cast(str, parsed_args["text_query"]).strip()
    match_mode = parsed_args["text_match_mode"]
    phrase_mode = match_mode == "phrase"

    candidate_predicate = build_section_text_candidate_expression(
        section_text_search.normalized_text,
        text_query=text_query,
        match_mode=match_mode,
    )
    phrase_predicate: Any = None
    if phrase_mode:
        phrase_predicate = section_text_search.normalized_text.op("REGEXP")(
            compile_phrase_text_pattern(text_query)
        )
    section_predicates = _section_level_predicates(deps, parsed_args=parsed_args)
    fulltext_text_predicates = [candidate_predicate] + (
        [phrase_predicate] if phrase_predicate is not None else []
    )

    sort_column = _agreement_sort_column(agreements, parsed_args["sort_by"])

    # FULLTEXT plan: matching sections grouped per agreement, then agreement filters.
    matches = (
        _text_section_query(
            deps,
            columns=[section_text_search.agreement_uuid.label("agreement_uuid")],
            section_predicates=section_predicates,
            text_predicates=fulltext_text_predicates,
        )
        .group_by(section_text_search.agreement_uuid)
        .subquery()
    )
    fulltext_query = _ordered(
        _agreement_level_query(
            deps, columns=[agreements.agreement_uuid.label("agreement_uuid")], parsed_args=parsed_args
        ).join(matches, matches.c.agreement_uuid == agreements.agreement_uuid),
        primary=sort_column,
        tiebreak=agreements.agreement_uuid,
        parsed_args=parsed_args,
    ).execution_options(max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS)

    plan_cache_key = build_search_count_cache_key("agreements_search:text", parsed_args)
    offset = (page - 1) * page_size
    if phrase_mode:
        # Sort-ordered plan: a scalar `(SELECT ... LIMIT 1) IS NOT NULL` probe. An
        # EXISTS here is rewritten into a semi-join that materializes every matching
        # section before the first agreement is read, which is the full scan this plan
        # exists to avoid.
        first_match = (
            _text_section_query(
                deps,
                columns=[section_text_search.section_uuid],
                section_predicates=section_predicates,
                text_predicates=[phrase_predicate],
            )
            .filter(section_text_search.agreement_uuid == agreements.agreement_uuid)
            .limit(1)
            .correlate(agreements)
            .scalar_subquery()
        )
        scan_query = _ordered(
            _agreement_level_query(
                deps, columns=[agreements.agreement_uuid.label("agreement_uuid")], parsed_args=parsed_args
            ).filter(first_match.isnot(None)),
            primary=sort_column,
            tiebreak=agreements.agreement_uuid,
            parsed_args=parsed_args,
        ).execution_options(max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS)
        page_rows_raw, _ = fetch_with_text_plan_race(
            deps.db,
            fulltext_query=fulltext_query,
            date_scan_query=scan_query,
            cache_key=plan_cache_key,
            offset=offset,
            limit=page_size + 1,
        )
    else:
        # all_terms/any_terms have no sort-ordered fallback plan, so a very common term
        # would hold a worker for the full text budget before failing. Give up sooner.
        page_rows_raw = cast(
            list[object],
            fulltext_query.execution_options(max_statement_time=_UNORDERED_TEXT_PLAN_SECONDS)
            .offset(offset)
            .limit(page_size + 1)
            .all(),
        )

    has_next = len(page_rows_raw) > page_size
    page_rows = page_rows_raw[:page_size]
    agreement_ids = [
        agreement_id
        for row in page_rows
        for agreement_id in [row_mapping_as_dict(row).get("agreement_uuid")]
        if isinstance(agreement_id, str)
    ]

    count_mode = parsed_args["count_mode"]
    item_count = len(agreement_ids)
    page_lower_bound = offset + item_count
    if not has_next and (page == 1 or item_count > 0):
        # The whole result set ends on this page, so its size is known exactly.
        total_count = page_lower_bound
        approximate = False
        count_method = "query_count"
    else:
        # Counting always uses the FULLTEXT shape (see sections_service._run_sections:
        # the scan plan has no candidate predicate, so counting it would REGEXP the corpus).
        counted = budgeted_exact_count(
            deps.db,
            cached_exact_query_count=deps._cached_exact_query_count,
            query=fulltext_query,
            cache_key=None if count_mode == "exact" else f"{plan_cache_key}:count",
        )
        if counted is not None:
            total_count = counted
            approximate = False
            count_method = "query_count"
        else:
            # An empty page past the end proves nothing about earlier matches.
            total_count = page_lower_bound + 1 if has_next else 0
            approximate = True
            count_method = "filtered_lower_bound"

    match_patterns = text_match_patterns(text_query, match_mode)
    match_count_by_agreement, matched_sections_by_agreement = _text_matched_sections(
        deps,
        agreement_ids=agreement_ids,
        section_predicates=section_predicates,
        # Previews and counts run per page of agreements. For a phrase, the REGEXP
        # alone is exact and avoids re-running the FULLTEXT intersection.
        text_predicates=[phrase_predicate] if phrase_mode else [candidate_predicate],
        match_patterns=match_patterns,
    )
    results = _agreement_results_for_ids(
        deps,
        agreement_ids=agreement_ids,
        match_count_by_agreement=match_count_by_agreement,
        matched_sections_by_agreement=matched_sections_by_agreement,
    )
    meta = pagination_metadata(
        total_count=total_count,
        page=page,
        page_size=page_size,
        has_next_override=has_next,
        total_count_is_approximate=approximate,
    )
    return {
        "results": results,
        "access": _search_access(ctx),
        "count_metadata": _count_metadata(
            approximate=approximate,
            method=count_method,
            exact_requested=count_mode == "exact",
        ),
        **meta,
    }


def _text_matched_sections(
    deps: AgreementsDeps,
    *,
    agreement_ids: list[str],
    section_predicates: list[Any],
    text_predicates: list[Any],
    match_patterns: list[Any],
) -> tuple[dict[str, int], dict[str, list[dict[str, object]]]]:
    """Per-agreement match counts and the first matches in document order."""
    match_counts: dict[str, int] = {}
    previews: dict[str, list[dict[str, object]]] = defaultdict(list)
    if not agreement_ids:
        return match_counts, previews
    latest = deps.LatestSectionsSearch
    sections = deps.Sections
    section_text_search = deps.SectionTextSearch
    rows = cast(
        list[object],
        _text_section_query(
            deps,
            columns=[
                latest.agreement_uuid.label("agreement_uuid"),
                latest.section_uuid.label("section_uuid"),
                section_text_matches_source(sections, section_text_search).label("source_current"),
                sections.article_order.label("article_order"),
                sections.section_order.label("section_order"),
            ],
            section_predicates=section_predicates,
            text_predicates=text_predicates,
        )
        .join(sections, sections.section_uuid == latest.section_uuid)
        .filter(section_text_search.agreement_uuid.in_(agreement_ids))
        .execution_options(max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS)
        .all(),
    )
    ordered_by_agreement: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for row in rows:
        row_map = row_mapping_as_dict(row)
        if not row_map["source_current"]:
            raise SectionIndexUnavailable()
        agreement_id = row_map.get("agreement_uuid")
        section_uuid = row_map.get("section_uuid")
        if not isinstance(agreement_id, str) or not isinstance(section_uuid, str):
            continue
        ordered_by_agreement[agreement_id].append(
            (
                to_int(row_map.get("article_order")),
                to_int(row_map.get("section_order")),
                section_uuid,
            )
        )
    preview_uuids: list[str] = []
    for agreement_id, entries in ordered_by_agreement.items():
        match_counts[agreement_id] = len(entries)
        preview_uuids.extend(
            section_uuid for _a, _s, section_uuid in sorted(entries)[:MATCHED_SECTION_PREVIEW_LIMIT]
        )
    if not preview_uuids:
        return match_counts, previews

    detail_rows = cast(
        list[object],
        deps.db.session.query(
            latest.agreement_uuid.label("agreement_uuid"),
            latest.section_uuid.label("section_uuid"),
            latest.article_title.label("article_title"),
            latest.section_title.label("section_title"),
            latest.section_standard_ids.label("section_standard_ids"),
            sections.xml_content.label("xml_content"),
        )
        .join(sections, sections.section_uuid == latest.section_uuid)
        .filter(latest.section_uuid.in_(preview_uuids))
        .all(),
    )
    details_by_section: dict[str, dict[str, object]] = {}
    for row in detail_rows:
        row_map = row_mapping_as_dict(row)
        section_uuid = row_map.get("section_uuid")
        if isinstance(section_uuid, str):
            details_by_section[section_uuid] = row_map
    for section_uuid in preview_uuids:
        detail = details_by_section.get(section_uuid)
        if detail is None:
            continue
        agreement_id = cast(str, detail.get("agreement_uuid"))
        snippet, matched_terms = text_match_snippet(
            extract_text_from_xml(detail.get("xml_content")),
            patterns=match_patterns,
            max_chars=_MATCHED_SECTION_SNIPPET_CHARS,
        )
        previews[agreement_id].append(
            {
                "section_uuid": section_uuid,
                "article_title": detail.get("article_title"),
                "section_title": detail.get("section_title"),
                "standard_id": parse_section_standard_ids(detail.get("section_standard_ids")),
                "snippet": snippet or None,
                "matched_terms": matched_terms,
            }
        )
    return match_counts, previews
