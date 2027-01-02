"""Text-search plan engine shared by section and agreement text search.

The FULLTEXT predicates and the private text-index join, the plan race and its
remembered winners, the budgeted exact count, and the error classifiers that
decide when a plan is exhausted.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, cast

from marshmallow import ValidationError
from sqlalchemy import and_, func, literal_column
from sqlalchemy.dialects.mysql import match as mysql_match
from sqlalchemy.exc import DatabaseError, SQLAlchemyError
from sqlalchemy.sql.elements import ColumnElement

from backend.core.caching import TtlStore
from backend.core.config import STATEMENT_TIMEOUT_OPTION
from backend.core.text_search import (
    TEXT_SEARCH_MAX_STATEMENT_SECONDS,
    compile_boolean_text_query,
    compile_phrase_text_pattern,
    compile_term_text_patterns,
)
from backend.services.search_counts import known_exact_count


SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE = "Section text search is not available on this server yet."
_TEXT_QUERY_TOO_EXPENSIVE = "text_query matched too many sections to rank within the time limit. "
# Only a phrase search has the date-ordered plan, which a shorter date range makes
# cheaper. The full-text plan of a word search reads every match before any filter.
_PHRASE_TOO_EXPENSIVE_MESSAGE = _TEXT_QUERY_TOO_EXPENSIVE + (
    "Use a longer or more distinctive phrase, or narrow the search to a filing date range "
    "with filed_after and filed_before."
)
_TERMS_TOO_EXPENSIVE_MESSAGE = _TEXT_QUERY_TOO_EXPENSIVE + (
    "Use rarer words, or search for a phrase with text_match_mode=phrase."
)
_STATEMENT_TIMEOUT_ERROR_CODE = 1969
# HA_ERR_ABORTED_BY_USER. A FULLTEXT query runs to the end inside InnoDB before
# the first row. If the time limit ends it there, ft_init_ext reports this raw
# engine code instead of 1969: "Operation was interrupted by end user". A real
# KILL at the same point gives the same code, so it counts as the limit only on a
# statement that carried its own. All other paths report the limit as 1969 and a
# KILL as 1317 (MariaDB 11.8.2, THD::killed_errno), so 1317 stays an outage.
_FTS_INTERRUPTED_ERROR_CODE = 188
# HA_ERR_OUT_OF_MEM. InnoDB raises it when a FULLTEXT query's result cache
# exceeds innodb_ft_result_cache_limit -- the bound that stops a dense phrase
# from exhausting the server's memory. Verified against MariaDB 11.8.2:
# "ERROR 128 (HY000): Table handler out of memory".
# The driver reports it as pymysql InternalError, which SQLAlchemy maps to
# InternalError -- a sibling of OperationalError, not a subclass. Catch the
# shared DatabaseError parent and discriminate on the code, or a bounded query
# escapes as a 500 on exactly the phrases the bound exists to protect.
_FTS_RESULT_CACHE_ERROR_CODE = 128

# Phrase search has two viable plans with opposite failure modes. The FULLTEXT
# plan narrows by the candidate index first, so its cost scales with how many
# sections contain the phrase's words -- fast for rare phrases, unusable for
# common ones ("material adverse effect" matches ~16% of the corpus). The
# date-ordered plan walks latest_sections_search in sort order and applies the
# phrase REGEXP per row, so it stops early exactly when the phrase is common and
# degrades when it is rare. Neither wins everywhere, so the two take turns. A count of
# the candidates up to a limit decides how the turns go on after a first short scan
# (see fetch_with_text_plan_race). A search remembers the plan that won.
TEXT_PLAN_FULLTEXT = "fulltext_candidates"
TEXT_PLAN_DATE_SCAN = "date_ordered_scan"
# Most of the time of both plans is random reads from disk, a few for each row. The rows
# that a cut try read stay in memory, so the next try of the same plan continues from
# there, and short turns cost little. These times fit the speed of the production disk.
#
# The first turn is enough for common words if the newest sections are in memory.
_FIRST_SCAN = (TEXT_PLAN_DATE_SCAN, 0.7)
# Up to _CANDIDATE_LIMIT matches, the FULLTEXT plan is the better one. It uses the rows
# that the count read.
_FEW_CANDIDATES_TRIES = (
    (TEXT_PLAN_FULLTEXT, TEXT_SEARCH_MAX_STATEMENT_SECONDS),
    (TEXT_PLAN_DATE_SCAN, 2),
)
# With more, the better plan depends on how far the scan must read. For a short first
# page of common words that is a few seconds from disk, so the scan gets more time. The
# FULLTEXT plan then gets the time for about 3,000 matches.
_SHORT_PAGE_ROWS = 11
_SHORT_PAGE_TRIES = (
    (TEXT_PLAN_DATE_SCAN, 2.5),
    (TEXT_PLAN_FULLTEXT, 10.8),
    (TEXT_PLAN_DATE_SCAN, 5),
)
# A larger page, or a later one without a remembered plan, makes the scan read further,
# but costs the FULLTEXT plan about the same. It can need almost all the time, up to
# about 4,500 matches.
_LONG_PAGE_TRIES = (
    (TEXT_PLAN_DATE_SCAN, 1.3),
    (TEXT_PLAN_FULLTEXT, TEXT_SEARCH_MAX_STATEMENT_SECONDS),
)
# When the scan served an earlier page, it starts again and needs no count. A common
# phrase can have too many candidates for the FULLTEXT plan on every page, so the scan
# gets almost all the time.
_REMEMBERED_SCAN_TRIES = (
    (TEXT_PLAN_DATE_SCAN, TEXT_SEARCH_MAX_STATEMENT_SECONDS),
    (TEXT_PLAN_FULLTEXT, 2),
)
# A search for terms has no such extra candidates. Each later page makes the scan read
# further, but costs the FULLTEXT plan about the same.
_REMEMBERED_SHORT_SCAN_TRIES = (
    (TEXT_PLAN_DATE_SCAN, 2),
    (TEXT_PLAN_FULLTEXT, TEXT_SEARCH_MAX_STATEMENT_SECONDS),
)
# In an order without an index, the scan reads every filtered section before its first
# row. It can win only behind a narrow filter.
_UNINDEXED_TRIES = (
    (TEXT_PLAN_DATE_SCAN, 0.5),
    (TEXT_PLAN_FULLTEXT, TEXT_SEARCH_MAX_STATEMENT_SECONDS),
    (TEXT_PLAN_DATE_SCAN, 1.5),
)
# When the words overflow the FULLTEXT result cache, only the date order is left. It
# gets one longer try. Kept well under the full text budget: the request still holds a
# FULLTEXT slot. For the same reason, all tries for one page end in time.
_TEXT_PLAN_COLD_RETRY_SECONDS = 8
_TEXT_PLAN_RACE_SECONDS = TEXT_SEARCH_MAX_STATEMENT_SECONDS + 2
# What this budget really buys is latency, not safety: innodb_ft_result_cache_limit
# already stops the phrases that threaten the server. Production measured 16.5s
# average on search_sections at 15s -- the count spending the whole budget only to
# fall back to a bound, on a shared vCPU too slow to finish it. A caller is far
# better served by a fast page with an approximate total than by a precise one it
# waits 17s for, so fail over quickly; phrases the host can still count in time
# keep their exact total, and the count cache means it is paid once.
_COUNT_BUDGET_SECONDS = 4
# A count with a limit in a derived table stops the reads at the limit. 2,000 rows take
# about 3 seconds from the production disk.
_CANDIDATE_LIMIT = 2000
_CANDIDATE_COUNT_SECONDS = 3
FEW_CANDIDATES = "few"
MANY_CANDIDATES = "many"
# The words outgrow innodb_ft_result_cache_limit, so no query with MATCH can serve them.
TOO_MANY_CANDIDATES = "too_many"
# A term search within a clause family probes the filtered sections first, and counts them.
_FILTERED_TERMS_TRIES = (
    (TEXT_PLAN_DATE_SCAN, _COUNT_BUDGET_SECONDS),
    (TEXT_PLAN_FULLTEXT, TEXT_SEARCH_MAX_STATEMENT_SECONDS),
)
_TEXT_PLAN_CACHE_TTL_SECONDS = 900.0
_TEXT_PLAN_CACHE_MAX_KEYS = 512
# Long enough to page through one search, short enough that one slow moment does
# not hide a total that the server can count a little later.
_COUNT_FAILURE_TTL_SECONDS = 120.0
_text_plan_cache: TtlStore[str, str] = TtlStore(
    ttl_seconds=_TEXT_PLAN_CACHE_TTL_SECONDS, max_keys=_TEXT_PLAN_CACHE_MAX_KEYS
)
# How common the words of a search are. Filters, sort order and page do not change it.
_word_frequencies: TtlStore[str, str] = TtlStore(
    ttl_seconds=_TEXT_PLAN_CACHE_TTL_SECONDS, max_keys=_TEXT_PLAN_CACHE_MAX_KEYS
)
# Counts that already blew the budget once. Re-running them on every page of the
# same search burns the budget again to reach the same verdict.
_count_unaffordable: TtlStore[str, bool] = TtlStore(
    ttl_seconds=_COUNT_FAILURE_TTL_SECONDS, max_keys=_TEXT_PLAN_CACHE_MAX_KEYS
)


def text_query_too_expensive_message(match_mode: str) -> str:
    """The advice for a text search that no plan could answer in time."""
    return _PHRASE_TOO_EXPENSIVE_MESSAGE if match_mode == "phrase" else _TERMS_TOO_EXPENSIVE_MESSAGE


# The advice for a page of a search without text that took the whole time limit.
PAGE_TOO_SLOW_MESSAGE = (
    "This search took too long. Add a filter, sort by year, or ask for an earlier page."
)


def text_plan_cache_key(count_cache_key: str, *, sort_by: str, sort_direction: str) -> str:
    """The key that remembers which plan served this phrase in this sort order.

    The count key leaves the sort out, because it does not change a total. It does
    change the cost of the scan. By date the scan stops at the first full page. No
    index can sort by target, acquirer, or value, so in those orders the scan sorts
    all the filtered rows first, whatever the column or the direction.
    """
    order = sort_direction if sort_by == "year" else "unindexed"
    return f"{count_cache_key}:plan:{order}"


def _remembered_text_plan(cache_key: str | None) -> str | None:
    if cache_key is None:
        return None
    return _text_plan_cache.get(cache_key)


def _remember_text_plan(cache_key: str | None, plan: str) -> None:
    if cache_key is None:
        return
    _text_plan_cache.set(cache_key, plan)


def reset_text_plan_cache() -> None:
    """Drop every remembered plan choice. Test seam; not used at runtime."""
    _text_plan_cache.clear()
    _word_frequencies.clear()
    _count_unaffordable.clear()


def _count_known_unaffordable(cache_key: str | None) -> bool:
    if cache_key is None:
        return False
    return _count_unaffordable.get(cache_key) is not None


def _remember_count_unaffordable(cache_key: str | None) -> None:
    if cache_key is None:
        return
    _count_unaffordable.set(cache_key, True)


def _error_code(exc: SQLAlchemyError) -> object | None:
    orig_args = cast(tuple[object, ...], getattr(getattr(exc, "orig", None), "args", ()))
    return orig_args[0] if orig_args else None


def is_statement_timeout_error(exc: SQLAlchemyError) -> bool:
    """True when MariaDB aborted the statement for exceeding max_statement_time."""
    code = _error_code(exc)
    if code == _FTS_INTERRUPTED_ERROR_CODE:
        # core/config.bounded_statement writes this prefix from the execution option.
        statement = cast(object, getattr(exc, "statement", None))
        return isinstance(statement, str) and statement.startswith(
            f"SET STATEMENT {STATEMENT_TIMEOUT_OPTION}="
        )
    return code == _STATEMENT_TIMEOUT_ERROR_CODE


def is_fts_result_cache_error(exc: SQLAlchemyError) -> bool:
    """True when a FULLTEXT query outgrew innodb_ft_result_cache_limit."""
    return _error_code(exc) == _FTS_RESULT_CACHE_ERROR_CODE


def is_text_plan_exhausted_error(exc: SQLAlchemyError) -> bool:
    """True when a text query failed in a way another plan or a bound can absorb.

    Both outcomes mean "this plan cannot serve this phrase here": one ran out of
    time, the other out of memory. Neither is a fault the caller can act on, so
    both fall through to the other plan and then to a degraded count.
    """
    return is_statement_timeout_error(exc) or is_fts_result_cache_error(exc)


def _join_section_text_search(
    query: Any,
    *,
    latest: Any,
    section_text_search: Any,
    text_query: str,
) -> Any:
    if not text_query.strip():
        raise ValueError("text_query must contain searchable text.")
    if section_text_search is None:
        raise ValidationError({"text_query": [SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE]})
    return query.execution_options(
        max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS
    ).join(
        section_text_search,
        section_text_search.section_uuid == latest.section_uuid,
    )


def build_section_text_phrase_expression(
    normalized_text_column: object, *, text_query: str
) -> ColumnElement[bool]:
    """The check that decides whether a section contains the phrase."""
    return cast(
        ColumnElement[bool],
        cast(Any, normalized_text_column).op("REGEXP")(compile_phrase_text_pattern(text_query)),
    )


def build_section_text_match_expression(
    normalized_text_column: object,
    *,
    text_query: str,
    match_mode: str,
) -> ColumnElement[bool]:
    """Build a parameterized MariaDB FULLTEXT predicate for normalized section text."""
    candidate_match = build_section_text_candidate_expression(
        normalized_text_column, text_query=text_query, match_mode=match_mode
    )
    if match_mode != "phrase":
        return candidate_match
    return and_(
        candidate_match,
        build_section_text_phrase_expression(normalized_text_column, text_query=text_query),
    )


def _build_section_text_index_expression(
    normalized_text_column: object, *, text_query: str, match_mode: str
) -> ColumnElement[bool]:
    return cast(
        ColumnElement[bool],
        mysql_match(
            cast(Any, normalized_text_column),
            against=compile_boolean_text_query(text_query, match_mode),
            in_boolean_mode=True,
        ),
    )


def build_section_text_candidate_expression(
    normalized_text_column: object,
    *,
    text_query: str,
    match_mode: str,
) -> ColumnElement[bool]:
    """Build the shared result and count predicate. Only phrases need a further filter."""
    candidate = _build_section_text_index_expression(
        normalized_text_column, text_query=text_query, match_mode=match_mode
    )
    if match_mode == "phrase":
        return candidate
    patterns = compile_term_text_patterns(text_query, match_mode)
    if not patterns:
        return candidate
    regexp = cast(Any, normalized_text_column).op("REGEXP")
    return and_(candidate, *(regexp(pattern) for pattern in patterns))


def apply_section_text_join(
    query: Any,
    *,
    latest: Any,
    section_text_search: Any,
    text_query: str | None,
) -> Any:
    """Join the private text index without applying any text predicate.

    Both phrase plans need the join (the REGEXP reads normalized_text); they
    differ only in whether the FULLTEXT candidate predicate is also applied.
    """
    if text_query is None:
        return query
    return _join_section_text_search(
        query,
        latest=latest,
        section_text_search=section_text_search,
        text_query=text_query,
    )


def word_frequency(
    db: Any, *, section_text_search: Any, text_query: str, match_mode: str
) -> str:
    """How many sections hold the words: few, many, or too many for the index.

    It reads the text table alone, without the filters of the search. Behind a
    selective filter the limit would not stop the reads.
    """
    cache_key = compile_boolean_text_query(text_query, match_mode)
    known = _word_frequencies.get(cache_key)
    if known is not None:
        return known
    candidates = (
        db.session.query(literal_column("1").label("found"))
        .select_from(section_text_search)
        .filter(
            _build_section_text_index_expression(
                section_text_search.normalized_text, text_query=text_query, match_mode=match_mode
            )
        )
        .limit(_CANDIDATE_LIMIT + 1)
        .subquery("candidate_sample")
    )
    try:
        counted = cast(
            int,
            db.session.query(func.count())
            .select_from(candidates)
            .execution_options(max_statement_time=_CANDIDATE_COUNT_SECONDS)
            .scalar(),
        )
        frequency = FEW_CANDIDATES if counted <= _CANDIDATE_LIMIT else MANY_CANDIDATES
    except DatabaseError as exc:
        if not is_text_plan_exhausted_error(exc):
            raise
        db.session.rollback()
        frequency = TOO_MANY_CANDIDATES if is_fts_result_cache_error(exc) else MANY_CANDIDATES
    _word_frequencies.set(cache_key, frequency)
    return frequency


def budgeted_exact_count(
    db: Any,
    *,
    cached_exact_query_count: Any,
    query: Any,
    cache_key: str | None,
    failure_key: str | None = None,
) -> int | None:
    """Exact COUNT(*) under the count time budget, or None when it cannot fit.

    A count that blew the budget once is remembered and not retried on later pages
    of the same search. ``failure_key`` remembers that apart from ``cache_key``, for
    a count that nobody asked for: its timeout must not refuse a requested count.
    A total that another request stored under the key still answers.
    """
    failure_key = failure_key or cache_key
    if not _count_known_unaffordable(failure_key):
        try:
            budgeted = query.execution_options(max_statement_time=_COUNT_BUDGET_SECONDS)
            return cast(int, cached_exact_query_count(budgeted, cache_key=cache_key))
        except DatabaseError as exc:
            if not is_text_plan_exhausted_error(exc):
                raise
            db.session.rollback()
        _remember_count_unaffordable(failure_key)
    known_key = cache_key or failure_key
    return known_exact_count(known_key) if known_key is not None else None


def budgeted_page_total(
    db: Any,
    *,
    cached_exact_query_count: Any,
    query: Any,
    cache_key: str,
    fresh: bool,
    page: int,
    page_size: int,
    item_count: int,
    has_next: bool,
    known_only: bool = False,
) -> tuple[int, bool, str]:
    """Return a search's total, whether it is approximate, and its count method.

    ``fresh`` counts again even if the total is cached. A count that does not fit
    the budget gives a lower bound, so that it never fails the page it belongs to.
    With ``known_only``, a page with more after it uses a cached total or the bound.
    """
    page_end = (page - 1) * page_size + item_count
    if not has_next and (page == 1 or item_count > 0):
        # The result set ends on this page, so its size is known exactly.
        return page_end, False, "query_count"
    counted = (
        known_exact_count(cache_key)
        if known_only and has_next
        else budgeted_exact_count(
            db,
            cached_exact_query_count=cached_exact_query_count,
            query=query,
            cache_key=None if fresh else cache_key,
            failure_key=cache_key,
        )
    )
    if counted is not None:
        return counted, False, "query_count"
    # An empty page past the end proves nothing about earlier matches.
    return (page_end + 1 if has_next else 0), True, "filtered_lower_bound"


def fetch_with_text_plan_race(
    db: Any,
    *,
    fulltext_query: Any,
    date_scan_query: Any,
    cache_key: str | None,
    offset: int,
    limit: int,
    filtered_terms: bool = False,
    frequency: Callable[[], str] | None = None,
    short_scan: bool = False,
) -> tuple[list[object], Any]:
    """Serve a text page under whichever plan can actually run it.

    The alternate plan scans in sort order. For a term search within a clause
    family, it probes the text of filtered sections instead. Both plans select
    the same IDs in the same order.

    ``frequency`` (see ``word_frequency``) divides the time between the plans after
    a first short scan. Leave it out for a sort that no index serves: there the scan
    cannot stop at the first full page.

    ``short_scan`` keeps the scan short on later pages even if it served the first.
    """
    remembered = _remembered_text_plan(cache_key)
    undecided = False
    tries: Sequence[tuple[str, float]]
    if filtered_terms:
        tries = _FILTERED_TERMS_TRIES[:: -1 if remembered == TEXT_PLAN_FULLTEXT else 1]
    elif remembered == TEXT_PLAN_FULLTEXT:
        # This plan costs about the same for each page, so as a winner it stays first.
        tries = _FEW_CANDIDATES_TRIES
    elif frequency is None:
        tries = _UNINDEXED_TRIES
    elif remembered == TEXT_PLAN_DATE_SCAN:
        tries = _REMEMBERED_SHORT_SCAN_TRIES if short_scan else _REMEMBERED_SCAN_TRIES
    else:
        tries, undecided = (_FIRST_SCAN,), True
    queries = {TEXT_PLAN_DATE_SCAN: date_scan_query, TEXT_PLAN_FULLTEXT: fulltext_query}
    started = time.monotonic()

    def seconds_left() -> float:
        return round(started + _TEXT_PLAN_RACE_SECONDS - time.monotonic(), 1)

    while True:
        (plan, seconds), *tries = tries
        query = queries[plan].execution_options(
            max_statement_time=seconds if filtered_terms else min(seconds, seconds_left())
        )
        try:
            rows = cast(list[object], query.offset(offset).limit(limit).all())
            break
        except DatabaseError as exc:
            overflowed = is_fts_result_cache_error(exc)
            # A scan for words uses the index too, so the other plan would also overflow.
            if not is_text_plan_exhausted_error(exc) or (
                overflowed and plan == TEXT_PLAN_DATE_SCAN and not filtered_terms
            ):
                raise
            # The abort leaves the session unusable; the next try needs a clean one.
            db.session.rollback()
            if undecided and frequency is not None:
                undecided = False
                known = frequency()
                overflowed = known == TOO_MANY_CANDIDATES
                if known == FEW_CANDIDATES:
                    tries = _FEW_CANDIDATES_TRIES
                elif offset + limit <= _SHORT_PAGE_ROWS:
                    tries = _SHORT_PAGE_TRIES
                else:
                    tries = _LONG_PAGE_TRIES
            if overflowed and not filtered_terms:
                # The words are common, so their date-ordered page is only slow from disk.
                tries = ((TEXT_PLAN_DATE_SCAN, _TEXT_PLAN_COLD_RETRY_SECONDS),)
            if not tries or seconds_left() < 0.1:
                raise
    if plan != remembered:
        _remember_text_plan(cache_key, plan)
    return rows, queries[plan]
