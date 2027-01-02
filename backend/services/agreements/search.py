"""Agreement search: GET /v1/search/agreements and its three query plans."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any, cast

from marshmallow import ValidationError
from sqlalchemy import asc, desc, func
from sqlalchemy.exc import DatabaseError

from backend.core.deps import AccessContextProtocol, AgreementsDeps
from backend.core.fulltext_slots import fulltext_slot
from backend.core.pagination import clamp_page_size, search_max_page_size
from backend.services.filtering import (
    apply_agreement_filters,
    has_agreement_filters,
    numeric_transaction_price,
)
from backend.schemas.sections import SearchArgsPayload
from backend.services.search_counts import build_search_count_cache_key
from backend.services.sections_service import (
    SectionIndexUnavailable,
    excluded_agreement_uuids,
    section_text_matches_source,
)
from backend.services.agreements.listing import args_mapping, served_agreements_query
from backend.services.agreements.metadata import (
    agreement_metadata_columns,
    row_to_agreement_metadata,
)
from backend.services.text_search_plans import (
    FEW_CANDIDATES,
    SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE,
    budgeted_page_total,
    build_section_text_candidate_expression,
    build_section_text_phrase_expression,
    fetch_with_text_plan_race,
    has_date_filter,
    is_text_plan_exhausted_error,
    remembered_text_failure,
    text_plan_cache_key,
    text_query_too_expensive_message,
    word_frequency,
)
from backend.services.snippets import (
    extract_text_from_xml,
    strip_xml_snippet,
    text_match_patterns,
    text_match_snippet,
)
from backend.core.text_search import TEXT_SEARCH_MAX_STATEMENT_SECONDS
from backend.models.main_db import (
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

def search_agreements(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SearchArgsPayload,
) -> dict[str, object]:
    """One row per agreement, optionally scoped by section-level criteria.

    Three plans, chosen by which section-level criteria are present:

    - none: agreement metadata filters only, read from ``agreements``;
    - ``standard_id`` / ``section_uuid``: agreements with at least one latest section
      matching them, with up to three matched-section previews;
    - ``text_query`` (alone or combined with the above): agreements with at least one
      latest section whose text matches, with previews focused on the match.
    """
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
            raise ValidationError({"text_query": [text_query_too_expensive_message(parsed_args["text_match_mode"])]}) from exc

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


def order_agreements(query: Any, *, agreements: Any, sort_by: str, sort_direction: str) -> Any:
    """Sort as the REST and MCP agreement searches do, with a missing value last in both directions."""
    primary = _agreement_sort_column(agreements, sort_by)
    if sort_by == "value":
        query = query.order_by(primary.is_(None))
    order = desc if sort_direction == "desc" else asc
    return query.order_by(order(primary), order(agreements.agreement_uuid))


def _search_agreements_direct(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SearchArgsPayload,
    page: int,
    page_size: int,
) -> dict[str, object]:
    agreements = deps.Agreements
    direct_query = _agreement_level_query(
        deps, columns=agreement_metadata_columns(deps), parsed_args=parsed_args
    )
    direct_query = order_agreements(
        direct_query,
        agreements=agreements,
        sort_by=parsed_args["sort_by"],
        sort_direction=parsed_args["sort_direction"],
    )

    page_rows_raw = cast(
        list[object],
        direct_query.offset((page - 1) * page_size).limit(page_size + 1).all(),
    )
    has_next = len(page_rows_raw) > page_size
    page_rows = page_rows_raw[:page_size]
    count_mode = parsed_args["count_mode"]
    total_count, approximate, count_method = budgeted_page_total(
        deps.db,
        cached_exact_query_count=deps._cached_exact_query_count,
        query=direct_query,
        cache_key=build_search_count_cache_key("agreements_search:direct", parsed_args, excluded_agreement_uuids(deps)),
        fresh=count_mode == "exact",
        page=page,
        page_size=page_size,
        item_count=len(page_rows),
        has_next=has_next,
    )
    meta = pagination_metadata(
        total_count=total_count,
        page=page,
        page_size=page_size,
        has_next_override=has_next,
        total_count_is_approximate=approximate,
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
            approximate=approximate, method=count_method, exact_requested=count_mode == "exact"
        ),
        **meta,
    }


def _expanded_standard_ids(standard_ids: list[str]) -> list[str]:
    if not standard_ids:
        return []
    standard_ids_key = tuple(sorted({value for value in standard_ids if value}))
    return list(expand_taxonomy_standard_ids_cached(standard_ids_key))


def _agreement_level_query(
    deps: AgreementsDeps, *, columns: list[Any], parsed_args: SearchArgsPayload
) -> Any:
    return apply_agreement_filters(
        served_agreements_query(deps, *columns),
        deps.Agreements,
        args_mapping(parsed_args),
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    )


def _search_agreements_by_clause(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SearchArgsPayload,
    page: int,
    page_size: int,
) -> dict[str, object]:
    latest = deps.LatestSectionsSearch
    sections = deps.Sections
    db = deps.db
    agreements = deps.Agreements
    expanded = _expanded_standard_ids(parsed_args["standard_id"])
    source = deps.LatestSectionsSearchStandardId if expanded else latest
    matches = db.session.query(source.agreement_uuid, source.section_uuid)
    if expanded:
        matches = matches.filter(source.standard_id.in_(expanded))
    section_uuid = parsed_args["section_uuid"]
    if section_uuid and section_uuid.strip():
        matches = matches.filter(source.section_uuid == section_uuid.strip())

    # Only membership matters until we have a page. For broad label sets
    # MariaDB materializes a full list of matches for an IN/EXISTS query.
    # A scalar lookup can stop at the first indexed match per agreement.
    matching_ids = matches.with_entities(source.agreement_uuid)
    eligible = _agreement_level_query(
        deps, columns=[agreements.agreement_uuid], parsed_args=parsed_args
    )
    if section_uuid and section_uuid.strip():
        eligible = eligible.filter(agreements.agreement_uuid.in_(matching_ids))
        count_query = eligible
    else:
        first_match = (
            matching_ids.filter(source.agreement_uuid == agreements.agreement_uuid)
            .correlate(agreements)
            .limit(1)
            .scalar_subquery()
        )
        # The count needs every match, so it reads the labels once from their index. With
        # several labels and a deal filter, a lookup in each of the fewer agreements is cheaper.
        labeled = matching_ids.distinct().subquery()
        by_label = eligible.join(labeled, labeled.c.agreement_uuid == agreements.agreement_uuid)
        filtered = has_agreement_filters(cast(dict[str, object], cast(object, parsed_args)))
        eligible = eligible.filter(first_match.is_not(None))
        count_query = eligible if filtered and len(expanded) > 1 else by_label
    ordered = order_agreements(
        eligible,
        agreements=agreements,
        sort_by=parsed_args["sort_by"],
        sort_direction=parsed_args["sort_direction"],
    )

    page_rows_raw = cast(
        list[object],
        ordered.offset((page - 1) * page_size).limit(page_size + 1).all(),
    )
    has_next = len(page_rows_raw) > page_size
    page_rows = page_rows_raw[:page_size]
    count_mode = parsed_args["count_mode"]
    total_count, approximate, count_method = budgeted_page_total(
        deps.db,
        cached_exact_query_count=deps._cached_exact_query_count,
        query=count_query,
        cache_key=build_search_count_cache_key("agreements_search:clause", parsed_args, excluded_agreement_uuids(deps)),
        fresh=count_mode == "exact",
        page=page,
        page_size=page_size,
        item_count=len(page_rows),
        has_next=has_next,
    )
    meta = pagination_metadata(
        total_count=total_count,
        page=page,
        page_size=page_size,
        has_next_override=has_next,
        total_count_is_approximate=approximate,
    )

    agreement_ids: list[str] = []
    match_count_by_agreement: dict[str, int] = {}
    for row in page_rows:
        row_map = row_mapping_as_dict(row)
        agreement_id = row_map.get("agreement_uuid")
        if not isinstance(agreement_id, str):
            continue
        agreement_ids.append(agreement_id)

    matched_sections_by_agreement: dict[str, list[dict[str, object]]] = defaultdict(list)
    if agreement_ids:
        # A section can match multiple labels. Rank each section once, and
        # fetch titles and XML only for the first three in document order.
        page_matches = (
            matches.filter(source.agreement_uuid.in_(agreement_ids)).distinct().subquery()
        )
        matched = page_matches.c
        # Separate DISTINCT projections let MariaDB use the document order
        # and agreement/version indexes without reading every section's XML.
        positions = (
            db.session.query(
                sections.agreement_uuid,
                sections.section_uuid,
                sections.article_order,
                sections.section_order,
            )
            .filter(sections.agreement_uuid.in_(agreement_ids))
            .distinct()
            .subquery()
        )
        served_sections = (
            db.session.query(sections.agreement_uuid, sections.section_uuid)
            .join(deps.XML, section_latest_xml_join_condition())
            .filter(sections.agreement_uuid.in_(agreement_ids))
        )
        if expanded:
            # A label can outlive its search row. Check all matches on this
            # page, including sections beyond the three previews.
            served_sections = served_sections.join(
                latest,
                (latest.agreement_uuid == sections.agreement_uuid)
                & (latest.section_uuid == sections.section_uuid),
            )
        served = served_sections.distinct().subquery()
        ranked = (
            db.session.query(
                matched.agreement_uuid,
                matched.section_uuid,
                func.count().over(partition_by=matched.agreement_uuid).label("match_count"),
                func.count(served.c.section_uuid).over(partition_by=matched.agreement_uuid).label("served_count"),
                func.row_number().over(
                    partition_by=matched.agreement_uuid,
                    order_by=[positions.c.article_order, positions.c.section_order, matched.section_uuid],
                ).label("preview_rank"),
            )
            .outerjoin(
                positions,
                (positions.c.agreement_uuid == matched.agreement_uuid)
                & (positions.c.section_uuid == matched.section_uuid),
            )
            .outerjoin(
                served,
                (served.c.agreement_uuid == matched.agreement_uuid)
                & (served.c.section_uuid == matched.section_uuid),
            )
            .subquery()
        )
        preview_rows = cast(
            list[object],
            db.session.query(
                ranked.c.agreement_uuid,
                ranked.c.section_uuid,
                ranked.c.match_count,
                ranked.c.served_count,
                latest.article_title,
                latest.section_title,
                latest.section_standard_ids,
                sections.xml_content,
            )
            .select_from(ranked)
            .join(
                latest,
                (latest.agreement_uuid == ranked.c.agreement_uuid)
                & (latest.section_uuid == ranked.c.section_uuid),
            )
            .join(sections, sections.section_uuid == ranked.c.section_uuid)
            .filter(ranked.c.preview_rank <= MATCHED_SECTION_PREVIEW_LIMIT)
            .order_by(ranked.c.agreement_uuid, ranked.c.preview_rank)
            .all(),
        )
        for row in preview_rows:
            row_map = row_mapping_as_dict(row)
            if row_map["served_count"] != row_map["match_count"]:
                raise SectionIndexUnavailable()
            agreement_id = row_map.get("agreement_uuid")
            if not isinstance(agreement_id, str):
                continue
            match_count_by_agreement[agreement_id] = to_int(row_map.get("match_count"))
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
            approximate=approximate, method=count_method, exact_requested=count_mode == "exact"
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
# The first request for a filter signature counts the candidates up to a limit. It
# starts with the FULLTEXT plan for a few and races the plans for more, and then
# remembers the winner (see text_search_plans.fetch_with_text_plan_race).


def _section_level_predicates(
    deps: AgreementsDeps, *, parsed_args: SearchArgsPayload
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


def _search_agreements_by_text(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SearchArgsPayload,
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
        phrase_predicate = build_section_text_phrase_expression(
            section_text_search.normalized_text, text_query=text_query
        )
    section_predicates = _section_level_predicates(deps, parsed_args=parsed_args)
    fulltext_text_predicates = [candidate_predicate] + (
        [phrase_predicate] if phrase_predicate is not None else []
    )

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
    fulltext_query = order_agreements(
        _agreement_level_query(
            deps, columns=[agreements.agreement_uuid.label("agreement_uuid")], parsed_args=parsed_args
        ).join(matches, matches.c.agreement_uuid == agreements.agreement_uuid),
        agreements=agreements,
        sort_by=parsed_args["sort_by"],
        sort_direction=parsed_args["sort_direction"],
    ).execution_options(max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS)

    def frequency() -> str:
        return word_frequency(
            deps.db,
            section_text_search=section_text_search,
            text_query=text_query,
            match_mode=match_mode,
        )

    count_mode = parsed_args["count_mode"]
    known_total_only = False
    search_key = build_search_count_cache_key("agreements_search:text", parsed_args, excluded_agreement_uuids(deps))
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
        scan_query = order_agreements(
            _agreement_level_query(
                deps, columns=[agreements.agreement_uuid.label("agreement_uuid")], parsed_args=parsed_args
            ).filter(first_match.isnot(None)),
            agreements=agreements,
            sort_by=parsed_args["sort_by"],
            sort_direction=parsed_args["sort_direction"],
        ).execution_options(max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS)
        plan_cache_key = text_plan_cache_key(
            search_key, sort_by=parsed_args["sort_by"], sort_direction=parsed_args["sort_direction"]
        )
        with remembered_text_failure(
            plan_cache_key,
            offset=offset,
            limit=page_size + 1,
            message=text_query_too_expensive_message(match_mode),
        ):
            page_rows_raw, served_by = fetch_with_text_plan_race(
                deps.db,
                fulltext_query=fulltext_query,
                date_scan_query=scan_query,
                cache_key=plan_cache_key,
                offset=offset,
                limit=page_size + 1,
                frequency=frequency,
                bounded_scan=parsed_args["sort_by"] == "year" and has_date_filter(parsed_args),
            )
        known_total_only = (
            served_by is scan_query and count_mode == "auto" and frequency() != FEW_CANDIDATES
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

    # Counting always uses the FULLTEXT shape (see sections_service._section_id_query:
    # the scan plan has no candidate predicate, so counting it would REGEXP the corpus).
    total_count, approximate, count_method = budgeted_page_total(
        deps.db,
        cached_exact_query_count=deps._cached_exact_query_count,
        query=fulltext_query,
        cache_key=f"{search_key}:count",
        fresh=count_mode == "exact",
        page=page,
        page_size=page_size,
        item_count=len(agreement_ids),
        has_next=has_next,
        known_only=known_total_only,
    )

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
                (
                    section_text_matches_source(sections, section_text_search)
                    & deps.XML.version.is_not(None)
                ).label("source_current"),
                sections.article_order.label("article_order"),
                sections.section_order.label("section_order"),
            ],
            section_predicates=section_predicates,
            text_predicates=text_predicates,
        )
        # Preserve missing or superseded matches so they fail the page
        # instead of silently disappearing from the agreement's count.
        .outerjoin(
            sections,
            (sections.section_uuid == latest.section_uuid)
            & (sections.agreement_uuid == latest.agreement_uuid),
        )
        .outerjoin(deps.XML, section_latest_xml_join_condition())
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
