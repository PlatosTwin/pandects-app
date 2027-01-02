from __future__ import annotations

import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from contextlib import nullcontext
from itertools import accumulate
from typing import Any, NamedTuple, cast

from marshmallow import ValidationError
from sqlalchemy import asc, desc, distinct, func, or_
from sqlalchemy.exc import DatabaseError
from werkzeug.exceptions import ServiceUnavailable

from backend.core.caching import ttl_cached
from backend.core.fulltext_slots import deep_page_slot, fulltext_slot, sort_slot
from backend.core.pagination import clamp_page_size, search_max_page_size
from backend.services.filtering import (
    apply_agreement_filters,
    has_agreement_filters,
    ineligible_agreement_uuids_query,
    join_indexed_label_sections,
)
from backend.core.deps import AccessContextProtocol, AgreementsDeps, SectionsServiceDeps
from backend.extensions import db
from backend.services.search_counts import (
    DistinctCount,
    build_search_count_cache_key,
    estimated_latest_sections_search_table_rows,
    known_exact_count,
    remember_exact_count,
)
from backend.services.dumps import current_dump_version_token
from backend.services.text_search_plans import (
    FEW_CANDIDATES,
    is_statement_timeout_error,
    apply_section_text_join,
    budgeted_exact_count,
    build_section_text_candidate_expression,
    build_section_text_phrase_expression,
    fetch_with_text_plan_race,
    has_short_date_range,
    page_too_slow_message,
    is_text_plan_exhausted_error,
    text_plan_cache_key,
    text_query_too_expensive_message,
    word_frequency,
)
from backend.schemas.sections import SectionsArgsPayload
from backend.models.main_db import (
    XML,
    LatestSectionsSearch,
    expand_taxonomy_standard_ids_cached,
    parse_section_standard_ids,
    section_latest_xml_join_condition,
    standard_id_filter_expr,
    year_from_filing_date_value,
)
from backend.services.release_counts import known_release_counts, release_counts
from backend.services.taxonomy_service import (
    TAXONOMY_PROXY_NOTE,
    known_node_total,
    known_taxonomy_section_counts,
    taxonomy_total_note,
)
from backend.core.text_search import TEXT_SEARCH_MAX_STATEMENT_SECONDS
from backend.core.runtime_utils import (
    dedupe_preserve_order,
    pagination_metadata,
    row_mapping_as_dict,
)


# Cache the exclusion probe by database and release. It reads the agreements, and can
# find rows invalidated since the last section index rebuild. A change made by hand in
# the live database (``status`` or ``gated``) reaches searches after this time.
_INELIGIBLE_UUIDS_TTL_SECONDS = 600
_SECTIONS_PER_AGREEMENT = "sections_per_agreement"
# A type with 134 sections read fewer pages sorted, and one with 870 read four times more.
_FEW_SECTIONS = 300
# A page this far back reads the section counts of thousands of agreements.
_DEEP_PAGE_OFFSET = 1000


class SectionIndexUnavailable(ServiceUnavailable):
    description = "The section index is out of sync. Please try again later."
    retryable = True


def _ineligible_cache_scope(db: Any) -> tuple[str, str]:
    return str(db.engine.url), current_dump_version_token()


@ttl_cached(
    _INELIGIBLE_UUIDS_TTL_SECONDS,
    key=lambda scope, db, agreements, latest: scope,
    max_keys=8,
    require_dump=True,
)
def _ineligible_section_agreement_uuids(
    scope: tuple[str, str], db: Any, agreements: Any, latest: Any
) -> tuple[str, ...]:
    ineligible_query = ineligible_agreement_uuids_query(latest.agreement_uuid, agreements)
    return tuple(row[0] for row in db.session.execute(ineligible_query))


def excluded_agreement_uuids(deps: Any) -> tuple[str, ...]:
    """The agreements that the section index still holds and no search may return."""
    return _ineligible_section_agreement_uuids(
        _ineligible_cache_scope(deps.db), deps.db, deps.Agreements, deps.LatestSectionsSearch
    )


def apply_section_visibility(
    query: Any, deps: SectionsServiceDeps | AgreementsDeps
) -> tuple[Any, tuple[str, ...]]:
    """Keep search and summary counts aligned even before the index is rebuilt."""
    excluded = excluded_agreement_uuids(deps)
    if excluded:
        query = query.filter(deps.LatestSectionsSearch.agreement_uuid.notin_(excluded))
    # The clause count also needs these exclusions on the mapping table.
    return query, excluded


def _filtered_agreements_query(
    deps: SectionsServiceDeps,
    parsed_args: SectionsArgsPayload,
    ineligible_uuids: tuple[str, ...],
    *columns: Any,
) -> Any:
    """The agreements that match the deal filters, from the small table of agreements.

    The ETL copies the deal data of each agreement to all its search rows, so this
    selects the same sections as the same filters on the wide search table.
    """
    agreements = deps.Agreements
    query = apply_agreement_filters(
        deps.db.session.query(*columns),
        agreements,
        cast(dict[str, object], cast(object, parsed_args)),
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    )
    if ineligible_uuids:
        query = query.filter(agreements.agreement_uuid.notin_(ineligible_uuids))
    return query


def _indexed_sections_query(deps: SectionsServiceDeps, standard_ids: list[str]) -> tuple[Any, Any]:
    """The indexed sections, or those with one of the labels, and their agreement column.

    With the agreements known, this reads only narrow indexes.
    """
    latest = deps.LatestSectionsSearch
    query = deps.db.session.query(latest.section_uuid.label("section_uuid"))
    if not standard_ids:
        return query, latest.agreement_uuid
    mapping = deps.LatestSectionsSearchStandardId
    query = join_indexed_label_sections(query.select_from(mapping), mapping, latest)
    return query.filter(mapping.standard_id.in_(standard_ids)), mapping.agreement_uuid


def _is_rare_clause_type(standard_ids: list[str]) -> bool:
    """Whether the counts of the release show only a few sections with these labels.

    Reading and sorting those few is cheaper than a lookup in every agreement.
    """
    by_node = known_taxonomy_section_counts() if standard_ids else None
    return by_node is not None and sum(by_node.get(value, 0) for value in standard_ids) <= _FEW_SECTIONS


def _agreement_first_page(
    deps: SectionsServiceDeps,
    *,
    parsed_args: SectionsArgsPayload,
    standard_ids: list[str],
    ineligible_uuids: tuple[str, ...],
    offset: int,
    limit: int,
) -> list[object]:
    """One page of section IDs, in the order of ``_section_sort``.

    All sections of an agreement have the same filing date, target and acquirer. So the
    first ``offset + limit`` agreements with a match hold every row up to the end of the
    page, and only their sections need a sort. Sorting all matches of a common clause
    type or law firm takes one random read of a wide search row for each of them.
    """
    agreements = deps.Agreements
    sort_by = parsed_args["sort_by"]
    sort_column = agreements.filing_date if sort_by == "year" else getattr(agreements, sort_by)
    order = desc if parsed_args["sort_direction"] == "desc" else asc
    deadline = time.monotonic() + TEXT_SEARCH_MAX_STATEMENT_SECONDS

    def run(query: Any) -> list[Any]:
        # The statements share one time limit. MariaDB takes 0 as no limit.
        seconds = max(0.1, round(deadline - time.monotonic(), 1))
        return cast(list[Any], query.execution_options(max_statement_time=seconds).all())

    sections, owner = _indexed_sections_query(deps, standard_ids)
    # MariaDB turns an EXISTS into a join that starts from every match. A single-row
    # lookup stops at the first match of each agreement.
    first_match = (
        sections.filter(owner == agreements.agreement_uuid).correlate(agreements).limit(1).scalar_subquery()
    )
    matching = _filtered_agreements_query(
        deps, parsed_args, ineligible_uuids, agreements.agreement_uuid, sort_column
    ).filter(first_match.is_not(None))
    leading = run(matching.order_by(order(sort_column), order(agreements.agreement_uuid)).limit(offset + limit))
    if not leading:
        return []
    section_uuid = deps.LatestSectionsSearch.section_uuid
    uuids = [row[0] for row in leading]
    start, end = 0, len(leading) - 1
    sizes: dict[str, int] = {}
    if offset:
        # Without the agreements before the page, a later page costs little more than the first.
        # One section can have several of the labels. DISTINCT is slow, so use it only then.
        size = func.count(distinct(section_uuid)) if standard_ids else func.count()
        sizes = dict(
            map(tuple, run(
                sections.with_entities(owner, size)
                .filter(owner.in_(uuids))
                .group_by(owner)
            ))
        )
        ends = list(accumulate(sizes.get(uuid, 0) for uuid in uuids))
        if ends[-1] <= offset:
            return []
        start = bisect_right(ends, offset)
        end = min(bisect_left(ends, offset + limit), end)
    # Inside one date or name, sections of different agreements sort by their own ID. So
    # every agreement that shares the first or the last one belongs to the page.
    tied = run(
        matching.filter(
            or_(*(
                sort_column.is_(None) if value is None else sort_column == value
                for value in {leading[start][1], leading[end][1]}
            ))
        )
    )
    ties = {row[0] for row in tied}
    skipped = sum(sizes.get(uuid, 0) for uuid in uuids[:start] if uuid not in ties)
    return run(
        sections.join(agreements, agreements.agreement_uuid == owner)
        .filter(owner.in_(sorted(ties.union(uuids[start : end + 1]))))
        .group_by(section_uuid, sort_column)
        .order_by(order(sort_column), order(section_uuid))
        .offset(offset - skipped)
        .limit(limit)
    )


def _clause_count_query(
    deps: SectionsServiceDeps,
    expanded_standard_ids: list[str],
    *,
    parsed_args: SectionsArgsPayload,
    ineligible_uuids: tuple[str, ...],
    column: str = "section_uuid",
) -> DistinctCount:
    """Count distinct sections or agreements whose labels match the page query.

    Do not count the page query itself. Inside COUNT(*), MariaDB cannot turn its
    EXISTS into a join, so it reads every section that matches the deal filters.
    """
    mapping = deps.LatestSectionsSearchStandardId
    counted = getattr(mapping, column)
    query = deps.db.session.query(counted)
    if has_agreement_filters(cast(dict[str, object], cast(object, parsed_args))):
        matching = _filtered_agreements_query(
            deps, parsed_args, (), deps.Agreements.agreement_uuid
        ).subquery()
        # Start from the matching agreements. With a long list of labels, MariaDB
        # would otherwise read the whole label table and join the agreements last.
        query = (
            query.select_from(matching)
            .join(mapping, mapping.agreement_uuid == matching.c.agreement_uuid)
            .prefix_with("STRAIGHT_JOIN", dialect="mysql")
        )
    query = join_indexed_label_sections(query, mapping, deps.LatestSectionsSearch).filter(
        mapping.standard_id.in_(expanded_standard_ids)
    )
    if ineligible_uuids:
        query = query.filter(mapping.agreement_uuid.notin_(list(ineligible_uuids)))
    return DistinctCount(query, counted)


def sections_per_agreement() -> dict[str, int]:
    """The number of indexed sections of each agreement, from one index."""

    def _build() -> dict[str, int]:
        owner = LatestSectionsSearch.agreement_uuid
        rows = db.session.query(owner, func.count()).group_by(owner)
        return {cast(str, agreement_uuid): count for agreement_uuid, count in rows}

    return release_counts(_SECTIONS_PER_AGREEMENT, _build)


def _totals_from_release_counts(
    deps: SectionsServiceDeps, queries: _SectionQueries, parsed_args: SectionsArgsPayload
) -> tuple[int | None, int | None]:
    """The exact numbers of matching sections and agreements that the counts of the release give.

    A number is None if they cannot answer it or are not ready.
    """
    section_uuid = parsed_args["section_uuid"]
    if queries.text_active or (section_uuid and section_uuid.strip()):
        return None, None
    filtered = has_agreement_filters(cast(dict[str, object], cast(object, parsed_args)))
    if queries.standard_ids:
        if filtered or len(parsed_args["standard_id"]) != 1:
            return None, None
        return known_node_total("clauses", parsed_args["standard_id"][0], queries.ineligible_uuids), None
    per_agreement = cast("dict[str, int] | None", known_release_counts(_SECTIONS_PER_AGREEMENT))
    if per_agreement is None:
        return None, None
    if filtered:
        matching = _filtered_agreements_query(
            deps, parsed_args, queries.ineligible_uuids, deps.Agreements.agreement_uuid
        )
        found = [per_agreement[uuid] for (uuid,) in matching if uuid in per_agreement]
    else:
        found = [count for uuid, count in per_agreement.items() if uuid not in queries.ineligible_uuids]
    return sum(found), len(found)


def _sections_count_metadata_payload(
    *,
    total_count_is_approximate: bool,
    count_method: str,
    exact_count_requested: bool,
) -> dict[str, object]:
    planning_reliability = "high"
    if total_count_is_approximate:
        planning_reliability = (
            # The other methods are bounds, and the exact total can be far away.
            "medium" if count_method == "table_estimate" else "low"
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
    agreement_count_timed_out: bool,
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
            "Text search ignores case, accents, and the kind of quote or apostrophe, and is otherwise literal; a trailing `*` performs word-prefix matching."
        )
    if taxonomy_filters:
        notes.extend((TAXONOMY_PROXY_NOTE, taxonomy_total_note()))
    if total_count_is_approximate:
        if count_method == "filtered_lower_bound":
            notes.append(
                "There are too many matches to count in the time limit. The total is a lower bound. "
                "Follow has_next to page through matches."
            )
        elif count_method == "fulltext_candidate_count":
            notes.append(
                "The total is an upper bound. It counts the sections that contain the phrase's indexed "
                "words in any order, so it can be far above the number of phrase matches. "
                "Use count_mode=exact to count the phrase itself. That count can time out for a very common phrase."
            )
        else:
            notes.append("Counts are approximate under the current mode; use count_mode=exact when pagination certainty matters.")
    elif count_method == "query_count":
        notes.append(
            "The section total is exact. The count of agreements timed out, so total_agreement_count is missing."
            if agreement_count_timed_out
            else "Counts were computed exactly from the current filtered query."
        )

    return {
        "applied_filters": applied_filters,
        "taxonomy_filters": taxonomy_filters,
        "heuristics_used": [],
        "notes": notes,
    }


class _SectionQueries(NamedTuple):
    """The ID-only queries of one /v1/sections request, sharing one filter set."""

    page_query: Any
    alternate_query: Any
    text_count_query: Any
    count_query: Any
    agreement_count_query: Any
    ineligible_uuids: tuple[str, ...]
    standard_ids: list[str]
    standard_ids_expanded: bool
    agreement_first: bool
    text_active: bool
    phrase_mode: bool
    filtered_terms: bool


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
    q, ineligible_uuids = apply_section_visibility(q, deps)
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

    only_date_filters = not has_agreement_filters(
        {
            key: value
            for key, value in parsed_args.items()
            if key not in {"year", "year_min", "year_max", "filed_after", "filed_before"}
        }
    )
    one_record = bool((section_uuid or "").strip() or (parsed_args["agreement_uuid"] or "").strip())
    # Without a clause or a deal filter, the page query reads the date index in order
    # and stops at a full page.
    date_index_page = parsed_args["sort_by"] == "year" and only_date_filters and not expanded_standard_ids
    agreement_first = not (
        text_active or one_record or date_index_page or _is_rare_clause_type(parsed_args["standard_id"])
    )

    # Both query plans must use exactly the same visibility and metadata filters.
    base_query = q
    apply_sort = _section_sort(
        latest, parsed_args["sort_by"], descending=parsed_args["sort_direction"] == "desc"
    )
    alternate_query: Any = None
    filtered_terms = bool(expanded_standard_ids) and text_active and not phrase_mode
    if text_active:
        match = build_section_text_candidate_expression(
            section_text_search.normalized_text,
            text_query=cast(str, text_query),
            match_mode=text_match_mode,
        )
        candidate_query = base_query.filter(match)
        if filtered_terms:
            # A bare MATCH makes MariaDB visit every text hit before it checks
            # the clause and filing filters. COALESCE keeps the same Boolean
            # test but lets the optimizer probe the text index by section ID.
            # Count the filtered rows before LIMIT to avoid a second text scan.
            scoped = base_query.filter(func.coalesce(match, 0))
            # The covering index avoids a random read of a wide search row
            # per clause when only the filing date and ID are needed.
            if (
                parsed_args["sort_by"] == "year"
                and not ineligible_uuids
                and only_date_filters
                and any(idx.name == "idx_lss_section_filing" for idx in latest.__table__.indexes)
            ):
                scoped = scoped.with_hint(latest, "FORCE INDEX (idx_lss_section_filing)", dialect_name="mysql")
            # Only this plan computes the total. Keep the original LIMIT-only
            # page available if counting every match would time out.
            alternate_query = apply_sort(scoped).add_columns(func.count().over().label("matched_total"))
        elif not phrase_mode and parsed_args["sort_by"] == "year" and parsed_args["count_mode"] == "auto":
            # COALESCE keeps MATCH from driving the query here too, so MariaDB walks the
            # sections by date and stops at a full page. A bare MATCH reads every match
            # before it can sort them. That is the work of an exact count, so a request
            # for one keeps that plan. No index of sections serves the other sort orders.
            alternate_query = apply_sort(base_query.filter(func.coalesce(match, 0)))
    else:
        candidate_query = base_query
    text_count_query = candidate_query

    if phrase_mode:
        phrase_expression = build_section_text_phrase_expression(
            section_text_search.normalized_text, text_query=cast(str, text_query)
        )
        # Both plans select the same rows: the REGEXP is the authoritative phrase
        # filter, and the FULLTEXT predicate only narrows candidates ahead of it.
        # Dropping it lets the optimizer drive from the sort index instead.
        q = candidate_query.filter(phrase_expression)
        alternate_query = apply_sort(base_query.filter(phrase_expression))
    else:
        q = candidate_query

    q = apply_sort(q)
    # Counting always uses the FULLTEXT-narrowed shape, whichever plan served the
    # page. The two select the same rows, but the date-ordered one carries no
    # candidate predicate: counting it means running the phrase REGEXP across the
    # whole corpus instead of across the phrase's candidates.
    count_query = q
    page_query = q
    if text_active and not filtered_terms:
        # This plan reads the text of every candidate and collects all matches before
        # it can sort them, so the page can carry the exact total at no extra read.
        page_query = q.add_columns(func.count().over().label("matched_total"))
    agreement_count_query = q.order_by(None).with_entities(latest.agreement_uuid).distinct()
    if expanded_standard_ids and not text_active and not (section_uuid and section_uuid.strip()):
        count_query = _clause_count_query(
            deps, expanded_standard_ids, parsed_args=parsed_args, ineligible_uuids=ineligible_uuids
        )
        agreement_count_query = _clause_count_query(
            deps,
            expanded_standard_ids,
            parsed_args=parsed_args,
            ineligible_uuids=ineligible_uuids,
            column="agreement_uuid",
        )
    return _SectionQueries(
        page_query=page_query,
        alternate_query=alternate_query,
        text_count_query=text_count_query,
        count_query=count_query,
        agreement_count_query=agreement_count_query,
        ineligible_uuids=ineligible_uuids,
        standard_ids=expanded_standard_ids,
        standard_ids_expanded=standard_ids_expanded,
        agreement_first=agreement_first,
        text_active=text_active,
        phrase_mode=phrase_mode,
        filtered_terms=filtered_terms,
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
    countable: bool,
    release_total: int | None,
) -> tuple[int, bool, str]:
    """Return the section total, whether it is approximate, and its source.

    ``countable`` is false if an automatic count would read too many sections.
    """
    count_mode = parsed_args["count_mode"]
    page_end = ((page - 1) * page_size) + item_count
    if not has_next and (page == 1 or item_count > 0):
        return page_end, False, "query_count"

    if release_total is not None:
        return release_total, False, "query_count"
    if count_mode == "auto":
        cached_total = known_exact_count(count_cache_key)
        if cached_total is not None:
            return cached_total, False, "query_count"
        section_uuid = parsed_args["section_uuid"]
        unfiltered = not (
            queries.text_active
            or has_agreement_filters(cast(dict[str, object], cast(object, parsed_args)))
            or parsed_args["standard_id"]
            or (section_uuid and section_uuid.strip())
        )
        if unfiltered and has_next:
            estimate = estimated_latest_sections_search_table_rows(deps.db)
            # A true total cannot be smaller than the matches this page shows.
            if estimate is not None and estimate > page_end:
                return estimate, True, "table_estimate"
        if has_next and not countable:
            # Without this, the count would use all its time for almost every common
            # word and then give this same bound.
            return page_end + 1, True, "filtered_lower_bound"

    # For an empty page beyond the end, the offset is an upper bound. A count
    # of broader phrase candidates can exceed it, so count actual matches.
    use_candidates = queries.text_active and count_mode == "auto" and has_next
    counted = budgeted_exact_count(
        deps.db,
        cached_exact_query_count=deps._cached_exact_query_count,
        query=queries.text_count_query if use_candidates else queries.count_query,
        cache_key=f"{count_cache_key}:fulltext-candidates" if use_candidates else count_cache_key,
    )
    if counted is not None:
        if use_candidates and queries.phrase_mode:
            # Only a few candidates get here. This reads the same pages again, which are
            # now in memory.
            phrase_total = budgeted_exact_count(
                deps.db,
                cached_exact_query_count=deps._cached_exact_query_count,
                query=queries.count_query,
                cache_key=count_cache_key,
                failure_key=f"{count_cache_key}:phrase-recount",
            )
            if phrase_total is not None:
                return phrase_total, False, "query_count"
            return counted, True, "fulltext_candidate_count"
        return counted, False, "query_count"

    return (page_end + 1 if has_next else 0), True, "filtered_lower_bound"


def section_text_matches_source(sections: Any, text_index: Any) -> Any:
    """Match the version that supplied a keyword hit to the section being returned."""
    return (
        (text_index.section_uuid == sections.section_uuid)
        & (text_index.agreement_uuid == sections.agreement_uuid)
        & (text_index.xml_version == sections.xml_version)
    )


def _hydrate_section_rows(
    deps: SectionsServiceDeps,
    *,
    section_uuids: list[str],
    requested_metadata_fields: list[str],
    include_xml: bool,
    text_active: bool,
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
        # Check only this page against the reader's source of truth. Joining
        # XML during the count would defeat the covering indexes.
        query = (
            db.session.query(*detail_columns)
            .select_from(sections)
            .join(
                latest,
                (sections.section_uuid == latest.section_uuid)
                & (sections.agreement_uuid == latest.agreement_uuid),
            )
            .join(XML, section_latest_xml_join_condition())
            .filter(sections.section_uuid.in_(section_uuids))
        )
        if text_active:
            query = query.join(deps.SectionTextSearch, section_text_matches_source(sections, deps.SectionTextSearch))
        section_rows = cast(list[object], query.all())
        for row in section_rows:
            row_map = row_mapping_as_dict(row)
            row_section_uuid = row_map.get("section_uuid")
            if isinstance(row_section_uuid, str):
                details_by_uuid[row_section_uuid] = row_map

    results: list[dict[str, object]] = []
    for section_uuid_value in section_uuids:
        detail_row = details_by_uuid.get(section_uuid_value)
        if detail_row is None:
            raise SectionIndexUnavailable()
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


class _SectionPage(NamedTuple):
    rows: list[object]
    has_next: bool
    total_count: int
    approximate: bool
    method: str
    agreement_count: int | None


def _select_section_page(
    deps: SectionsServiceDeps,
    *,
    queries: _SectionQueries,
    parsed_args: SectionsArgsPayload,
    page: int,
    page_size: int,
) -> _SectionPage:
    count_cache_key = build_search_count_cache_key("sections", parsed_args, queries.ineligible_uuids)
    offset = (page - 1) * page_size

    def frequency() -> str:
        return word_frequency(
            deps.db,
            section_text_search=deps.SectionTextSearch,
            text_query=cast(str, parsed_args["text_query"]),
            match_mode=parsed_args["text_match_mode"],
        )

    def short_date_range() -> bool:
        return (
            queries.phrase_mode
            and parsed_args["sort_by"] == "year"
            and has_short_date_range(deps.db, latest=deps.LatestSectionsSearch, parsed_args=parsed_args)
        )

    countable = True
    if queries.alternate_query is not None:
        page_rows, served_by = fetch_with_text_plan_race(
            deps.db,
            fulltext_query=queries.page_query,
            date_scan_query=queries.alternate_query,
            filtered_terms=queries.filtered_terms,
            frequency=None if queries.filtered_terms else frequency,
            short_scan=parsed_args["text_match_mode"] != "phrase",
            bounded_scan=short_date_range,
            # The filtered term plan reads every match for its total in any order.
            cache_key=text_plan_cache_key(
                count_cache_key, sort_by=parsed_args["sort_by"], sort_direction=parsed_args["sort_direction"]
            ) if not queries.filtered_terms else count_cache_key,
            offset=offset,
            limit=page_size + 1,
        )
        if served_by is queries.alternate_query and parsed_args["count_mode"] == "auto":
            countable = frequency() == FEW_CANDIDATES
    elif queries.agreement_first:
        page_rows = _agreement_first_page(
            deps,
            parsed_args=parsed_args,
            standard_ids=queries.standard_ids,
            ineligible_uuids=queries.ineligible_uuids,
            offset=offset,
            limit=page_size + 1,
        )
    else:
        page_query = queries.page_query.execution_options(max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS)
        page_rows = cast(list[object], page_query.offset(offset).limit(page_size + 1).all())
    has_next = len(page_rows) > page_size
    release_total = release_agreements = None
    if has_next or page > 1:
        release_total, release_agreements = _totals_from_release_counts(deps, queries, parsed_args)
    item_rows = page_rows[:page_size]
    # A true total cannot be smaller than the matches this page shows. The counts are then
    # from another release, and so is their number of agreements.
    if release_total is not None and item_rows and release_total < offset + len(item_rows):
        release_total = release_agreements = None
    matched_total = row_mapping_as_dict(item_rows[0]).get("matched_total") if item_rows else None
    if isinstance(matched_total, int):
        # Another sort order, or a page past the end, can come from a plan without it.
        remember_exact_count(count_cache_key, matched_total)
        total_count, total_count_is_approximate, count_method = matched_total, False, "query_count"
    else:
        total_count, total_count_is_approximate, count_method = _section_total_count(
            deps,
            queries=queries,
            parsed_args=parsed_args,
            page=page,
            page_size=page_size,
            item_count=len(item_rows),
            has_next=has_next,
            count_cache_key=count_cache_key,
            countable=countable,
            release_total=release_total,
        )
    total_agreement_count = None
    if parsed_args["count_mode"] == "exact" and not total_count_is_approximate and (page > 1 or has_next):
        total_agreement_count = release_agreements if release_agreements is not None else budgeted_exact_count(
            deps.db,
            cached_exact_query_count=deps._cached_exact_query_count,
            query=queries.agreement_count_query,
            cache_key=f"{count_cache_key}:agreements",
        )
    return _SectionPage(item_rows, has_next, total_count, total_count_is_approximate, count_method, total_agreement_count)


def run_sections(
    deps: SectionsServiceDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: SectionsArgsPayload,
    hydrate_xml: bool = True,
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

    text_active = bool((parsed_args["text_query"] or "").strip())
    try:
        queries = None
        if text_active:
            slot = fulltext_slot(deps.db.engine)
        elif parsed_args["sort_by"] != "year":
            slot = sort_slot(deps.db.engine)
        else:
            queries = _section_id_query(deps, parsed_args=parsed_args)
            deep = queries.agreement_first and (page - 1) * page_size >= _DEEP_PAGE_OFFSET
            slot = deep_page_slot(deps.db.engine) if deep else nullcontext()
        # Release the shared slot before loading XML, which does not run MATCH.
        with slot:
            # This can look up the hidden agreements, which is slow after a restart.
            queries = queries or _section_id_query(deps, parsed_args=parsed_args)
            selected = _select_section_page(
                deps, queries=queries, parsed_args=parsed_args, page=page, page_size=page_size
            )
    except DatabaseError as exc:
        if not text_active and is_statement_timeout_error(exc):
            deps.db.session.rollback()
            raise ValidationError({"page": [page_too_slow_message(parsed_args["sort_by"], page)]}) from exc
        if not (text_active and is_text_plan_exhausted_error(exc)):
            raise
        deps.db.session.rollback()
        message = text_query_too_expensive_message(parsed_args["text_match_mode"], for_sections=True)
        raise ValidationError({"text_query": [message]}) from exc

    section_uuids = [
        section_id
        for item_row in selected.rows
        for section_id in [row_mapping_as_dict(item_row).get("section_uuid")]
        if isinstance(section_id, str)
    ]
    results = _hydrate_section_rows(
        deps,
        section_uuids=section_uuids,
        requested_metadata_fields=dedupe_preserve_order(parsed_args["metadata"]),
        include_xml=hydrate_xml,
        text_active=queries.text_active,
    )

    meta = pagination_metadata(
        total_count=selected.total_count,
        page=page,
        page_size=page_size,
        has_next_override=selected.has_next,
        total_count_is_approximate=selected.approximate,
    )

    unique_agreement_count = len({
        str(r["agreement_uuid"])
        for r in results
        if r.get("agreement_uuid") is not None
    })
    total_agreement_count = selected.agreement_count
    if count_mode == "exact" and page == 1 and not selected.has_next:
        total_agreement_count = unique_agreement_count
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
            total_count_is_approximate=selected.approximate,
            count_method=selected.method,
            exact_count_requested=count_mode == "exact",
        ),
        "interpretation": _sections_interpretation_payload(
            parsed_args=parsed_args,
            standard_ids_expanded=queries.standard_ids_expanded,
            total_count_is_approximate=selected.approximate,
            count_method=selected.method,
            agreement_count_timed_out=count_mode == "exact" and total_agreement_count is None,
        ),
        **meta,
    }
    if total_agreement_count is not None:
        response["total_agreement_count"] = total_agreement_count
    return response


__all__ = [
    "apply_section_visibility",
    "excluded_agreement_uuids",
    "section_text_matches_source",
    "run_sections",
    "sections_per_agreement",
]
