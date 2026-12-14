"""Text-search plan engine shared by section and agreement text search.

The FULLTEXT predicates and the private text-index join, the plan race and its
remembered winners, the budgeted exact count, and the error classifiers that
decide when a plan is exhausted.
"""

from __future__ import annotations

import threading
import time
from typing import Any, cast

from marshmallow import ValidationError
from sqlalchemy import and_
from sqlalchemy.dialects.mysql import match as mysql_match
from sqlalchemy.exc import DatabaseError, SQLAlchemyError
from sqlalchemy.sql.elements import ColumnElement

from backend.text_search import (
    TEXT_SEARCH_MAX_STATEMENT_SECONDS,
    compile_boolean_text_query,
    compile_phrase_text_pattern,
)


SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE = "Section text search is not available on this server yet."
TEXT_QUERY_TOO_EXPENSIVE_MESSAGE = (
    "text_query matched too many sections to rank within the time limit. "
    "Use a longer or more distinctive phrase; extra words shrink the candidate set. "
    "Metadata filters do not help here — the full-text scan runs before them."
)
_STATEMENT_TIMEOUT_ERROR_CODE = 1969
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
# degrades when it is rare. Neither wins everywhere and the candidate count that
# would let us choose up front costs more than the query it optimizes, so the
# first request for a filter signature races them: try one under a short budget,
# fall back to the other, then remember the winner for subsequent pages.
TEXT_PLAN_FULLTEXT = "fulltext_candidates"
TEXT_PLAN_DATE_SCAN = "date_ordered_scan"
# The date-ordered plan wins fast and loses slowly: when it suits the phrase it
# answers in well under a second, and when it does not it grinds. A tight first
# budget therefore cuts a wrong guess short, while the FULLTEXT fallback still
# gets the room it needs for the rare phrases it is good at.
_TEXT_PLAN_FIRST_ATTEMPT_SECONDS = 2
# A cold buffer pool (just after a database restart) can make the date-ordered
# page of a common phrase miss that first budget while still being cheap in page
# reads. When the FULLTEXT plan then overflows its result cache -- the sign of a
# common phrase -- the date-ordered plan gets one more, longer try. Kept well
# under the full text budget: the request still holds a FULLTEXT slot.
_TEXT_PLAN_COLD_RETRY_SECONDS = 8
# What this budget really buys is latency, not safety: innodb_ft_result_cache_limit
# already stops the phrases that threaten the server. Production measured 16.5s
# average on search_sections at 15s -- the count spending the whole budget only to
# fall back to a bound, on a shared vCPU too slow to finish it. A caller is far
# better served by a fast page with an approximate total than by a precise one it
# waits 17s for, so fail over quickly; phrases the host can still count in time
# keep their exact total, and the count cache means it is paid once.
_TEXT_COUNT_BUDGET_SECONDS = 4
_TEXT_PLAN_CACHE_TTL_SECONDS = 900.0
_TEXT_PLAN_CACHE_MAX_KEYS = 512
_text_plan_cache: dict[str, tuple[float, str]] = {}
_text_plan_cache_lock = threading.Lock()
# Counts that already blew the budget once. Re-running them on every page of the
# same search burns the budget again to reach the same verdict.
_text_count_unaffordable: dict[str, float] = {}


def _remembered_text_plan(cache_key: str | None) -> str | None:
    if cache_key is None:
        return None
    now = time.time()
    with _text_plan_cache_lock:
        entry = _text_plan_cache.get(cache_key)
        if entry is None or (now - entry[0]) >= _TEXT_PLAN_CACHE_TTL_SECONDS:
            return None
        return entry[1]


def _remember_text_plan(cache_key: str | None, plan: str) -> None:
    if cache_key is None:
        return
    now = time.time()
    with _text_plan_cache_lock:
        expired = [
            key
            for key, (stamp, _plan) in _text_plan_cache.items()
            if (now - stamp) >= _TEXT_PLAN_CACHE_TTL_SECONDS
        ]
        for key in expired:
            del _text_plan_cache[key]
        overflow = len(_text_plan_cache) - _TEXT_PLAN_CACHE_MAX_KEYS
        if overflow > 0:
            oldest = sorted(_text_plan_cache.items(), key=lambda item: item[1][0])
            for key, _entry in oldest[:overflow]:
                del _text_plan_cache[key]
        _text_plan_cache[cache_key] = (now, plan)


def reset_text_plan_cache() -> None:
    """Drop every remembered plan choice. Test seam; not used at runtime."""
    with _text_plan_cache_lock:
        _text_plan_cache.clear()
        _text_count_unaffordable.clear()


def _count_known_unaffordable(cache_key: str | None) -> bool:
    if cache_key is None:
        return False
    now = time.time()
    with _text_plan_cache_lock:
        stamp = _text_count_unaffordable.get(cache_key)
        if stamp is None or (now - stamp) >= _TEXT_PLAN_CACHE_TTL_SECONDS:
            return False
        return True


def _remember_count_unaffordable(cache_key: str | None) -> None:
    if cache_key is None:
        return
    now = time.time()
    with _text_plan_cache_lock:
        expired = [
            key
            for key, stamp in _text_count_unaffordable.items()
            if (now - stamp) >= _TEXT_PLAN_CACHE_TTL_SECONDS
        ]
        for key in expired:
            del _text_count_unaffordable[key]
        overflow = len(_text_count_unaffordable) - _TEXT_PLAN_CACHE_MAX_KEYS
        if overflow > 0:
            oldest = sorted(_text_count_unaffordable.items(), key=lambda item: item[1])
            for key, _stamp in oldest[:overflow]:
                del _text_count_unaffordable[key]
        _text_count_unaffordable[cache_key] = now


def _error_code(exc: SQLAlchemyError) -> object | None:
    orig_args = cast(tuple[object, ...], getattr(getattr(exc, "orig", None), "args", ()))
    return orig_args[0] if orig_args else None


def is_statement_timeout_error(exc: SQLAlchemyError) -> bool:
    """True when MariaDB aborted the statement for exceeding max_statement_time."""
    return _error_code(exc) == _STATEMENT_TIMEOUT_ERROR_CODE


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


def build_section_text_match_expression(
    normalized_text_column: object,
    *,
    text_query: str,
    match_mode: str,
) -> ColumnElement[bool]:
    """Build a parameterized MariaDB FULLTEXT predicate for normalized section text."""
    compiled_query = compile_boolean_text_query(text_query, match_mode)
    candidate_match = cast(
        ColumnElement[bool],
        mysql_match(
            cast(Any, normalized_text_column),
            against=compiled_query,
            in_boolean_mode=True,
        ),
    )
    if match_mode != "phrase":
        return candidate_match
    phrase_pattern = compile_phrase_text_pattern(text_query)
    phrase_match = cast(
        ColumnElement[bool],
        cast(Any, normalized_text_column).op("REGEXP")(phrase_pattern),
    )
    return and_(candidate_match, phrase_match)


def build_section_text_candidate_expression(
    normalized_text_column: object,
    *,
    text_query: str,
    match_mode: str,
) -> ColumnElement[bool]:
    """Build the indexed candidate predicate used for result and count planning."""
    return cast(
        ColumnElement[bool],
        mysql_match(
            cast(Any, normalized_text_column),
            against=compile_boolean_text_query(text_query, match_mode),
            in_boolean_mode=True,
        ),
    )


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


def budgeted_exact_count(
    db: Any,
    *,
    cached_exact_query_count: Any,
    query: Any,
    cache_key: str | None,
) -> int | None:
    """Exact COUNT(*) under the text-count time budget, or None when it cannot fit.

    A count that blew the budget once is remembered per ``cache_key`` and not
    retried on later pages of the same search.
    """
    if _count_known_unaffordable(cache_key):
        return None
    try:
        budgeted = query.execution_options(
            max_statement_time=_TEXT_COUNT_BUDGET_SECONDS
        )
        return cast(int, cached_exact_query_count(budgeted, cache_key=cache_key))
    except DatabaseError as exc:
        if not is_text_plan_exhausted_error(exc):
            raise
        db.session.rollback()
    _remember_count_unaffordable(cache_key)
    return None


def fetch_with_text_plan_race(
    db: Any,
    *,
    fulltext_query: Any,
    date_scan_query: Any,
    cache_key: str | None,
    offset: int,
    limit: int,
) -> tuple[list[object], Any]:
    """Serve a phrase page under whichever plan can actually run it.

    Shared by section and agreement text search: both have a FULLTEXT-candidate
    plan and a sort-ordered scan plan selecting the same rows. Returns the rows
    and the query that produced them, so the count path runs against the same
    shape the page came from.
    """
    remembered = _remembered_text_plan(cache_key)
    ordered_plans: list[tuple[str, Any]] = [
        (TEXT_PLAN_DATE_SCAN, date_scan_query),
        (TEXT_PLAN_FULLTEXT, fulltext_query),
    ]
    if remembered == TEXT_PLAN_FULLTEXT:
        ordered_plans.reverse()
    (first_plan, first_query), (second_plan, second_query) = ordered_plans

    if remembered is not None:
        rows = cast(list[object], first_query.offset(offset).limit(limit).all())
        return rows, first_query

    try:
        budgeted = first_query.execution_options(
            max_statement_time=_TEXT_PLAN_FIRST_ATTEMPT_SECONDS
        )
        rows = cast(list[object], budgeted.offset(offset).limit(limit).all())
    except DatabaseError as exc:
        if not is_text_plan_exhausted_error(exc):
            raise
        # The abort leaves the session unusable; the fallback needs a clean one.
        db.session.rollback()
        first_cut_short = is_statement_timeout_error(exc)
    else:
        _remember_text_plan(cache_key, first_plan)
        return rows, first_query

    try:
        rows = cast(list[object], second_query.offset(offset).limit(limit).all())
    except DatabaseError as exc:
        # Only a cut-short date scan followed by a FULLTEXT result-cache
        # overflow earns a retry: the overflow says the phrase is common, so
        # its date-ordered page is cheap and was only slow from disk. A FULLTEXT
        # timeout says nothing of the kind, and a retry would grind the table.
        if not (first_cut_short and is_fts_result_cache_error(exc)):
            raise
        db.session.rollback()
    else:
        _remember_text_plan(cache_key, second_plan)
        return rows, second_query

    # The pages this reads stay cached for the requests after it.
    patient = first_query.execution_options(
        max_statement_time=_TEXT_PLAN_COLD_RETRY_SECONDS
    )
    rows = cast(list[object], patient.offset(offset).limit(limit).all())
    _remember_text_plan(cache_key, first_plan)
    return rows, first_query
