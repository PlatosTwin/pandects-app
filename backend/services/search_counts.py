"""Shared helpers for paginated-search result counts.

The number of rows a search matches depends only on its filter signature, never
on which page or sort order is being viewed. These helpers memoize the exact
`COUNT(*)` per filter signature so paging through one search runs a single count
instead of one per page, while every page reports the identical exact total.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection, Mapping
from typing import Any, Protocol, cast

from sqlalchemy import func, text
from sqlalchemy.exc import SQLAlchemyError

from backend.core.caching import TtlStore, unverified_dump_request
from backend.core.deps import ToIntProtocol
from backend.core.runtime_utils import to_int
from backend.services.dumps import current_dump_version_token

SEARCH_COUNT_CACHE_TTL_SECONDS = float(os.environ.get("SEARCH_COUNT_CACHE_TTL_SECONDS", "86400"))
SEARCH_COUNT_CACHE_MAX_KEYS = int(os.environ.get("SEARCH_COUNT_CACHE_MAX_KEYS", "10000"))
# Exact counts per dump-scoped filter signature (see cached_exact_query_count). The
# key holds the release, and a request without a verified release stores nothing.
search_count_store: TtlStore[str, int] = TtlStore(
    ttl_seconds=SEARCH_COUNT_CACHE_TTL_SECONDS,
    max_keys=SEARCH_COUNT_CACHE_MAX_KEYS,
)


class _StatementQuery(Protocol):
    def order_by(self, *clauses: object) -> "_StatementQuery": ...

    def count(self) -> object: ...


# Argument keys that never change which rows match a search. They must be kept
# out of the cache key so that paging/sorting reuses one cached count. This is
# an exclude-list on purpose: every other parsed arg participates in the key, so
# a filter added later is captured automatically. Dropping a real filter from
# the key is the only mistake that can return a wrong count; excluding a true
# non-filter can at worst cost a redundant cache miss.
_NON_FILTER_ARG_KEYS = frozenset(
    {
        "page",
        "page_size",
        "sort_by",
        "sort_direction",
        "count_mode",
        "include_dump",
        "include_xml",
        "include_snippet",
        "snippet_focus_terms",
        "snippet_max_chars",
        "metadata",
    }
)


def exact_query_count(query: object, to_int: ToIntProtocol) -> int:
    """Run an exact `COUNT(*)` for a query, dropping any ORDER BY first."""
    return to_int(cast(_StatementQuery, query).order_by(None).count())


class DistinctCount:
    """Counts the distinct values of one column, in the form the count helpers take.

    MariaDB runs ``COUNT(DISTINCT column)`` in memory. ``COUNT(*)`` over a
    ``SELECT DISTINCT`` first writes every value to a temporary table, which took
    more than twice as long for a few hundred thousand IDs.
    """

    def __init__(self, query: Any, column: Any) -> None:
        self._query = query
        self._column = column

    def execution_options(self, **options: object) -> DistinctCount:
        return DistinctCount(self._query.execution_options(**options), self._column)

    def order_by(self, *_clauses: object) -> DistinctCount:
        return self

    def count(self) -> object:
        return self._query.with_entities(func.count(self._column.distinct())).scalar()


def build_search_count_cache_key(
    scope: str, parsed_args: Mapping[str, object], excluded: Collection[str] = ()
) -> str:
    """Derive a stable cache key from a search's filter signature.

    `scope` distinguishes endpoints (and query shapes within an endpoint). List
    values are sorted because `IN (...)` filters are order-independent, which
    lifts the cache hit rate without affecting which rows match. ``excluded`` is
    ``excluded_agreement_uuids()``: a count can outlive that list within one release.
    """
    filter_items: list[tuple[str, object]] = []
    for key in sorted(parsed_args):
        if key in _NON_FILTER_ARG_KEYS:
            continue
        value = parsed_args[key]
        if isinstance(value, (list, tuple)):
            value = sorted(str(item) for item in value)
        filter_items.append((key, value))
    raw = json.dumps([scope, filter_items, sorted(excluded)], sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def known_exact_count(cache_key: str) -> int | None:
    """Read an exact total for this dump before asking the planner to estimate it."""
    if unverified_dump_request():
        return None
    return search_count_store.get(f"{current_dump_version_token()}|{cache_key}")


def remember_exact_count(cache_key: str, total: int) -> None:
    """Keep an exact total that a page query already returned."""
    if not unverified_dump_request():
        search_count_store.set(f"{current_dump_version_token()}|{cache_key}", total)


def cached_exact_query_count(query: object, *, cache_key: str | None) -> int:
    """Exact `COUNT(*)` for a search query, memoized per filter signature and dump.

    `cache_key=None` bypasses the cache and always runs a fresh count (used when
    a caller explicitly requests an authoritative, uncached total).
    """
    if cache_key is None or unverified_dump_request():
        return exact_query_count(query, to_int)
    scoped_key = f"{current_dump_version_token()}|{cache_key}"
    cached = search_count_store.get(scoped_key)
    if cached is not None:
        return cached
    # Run the COUNT outside the store's lock: it can hit the database and must
    # not serialize unrelated count requests behind one slow query. A concurrent
    # miss only costs a redundant COUNT, never a wrong value.
    value = exact_query_count(query, to_int)
    search_count_store.set(scoped_key, value)
    return value


def estimated_latest_sections_search_table_rows(db: Any) -> int | None:
    """Read MariaDB's table estimate for the unfiltered search corpus."""
    if db.session.get_bind().dialect.name == "sqlite":
        return None
    try:
        row = (
            db.session.execute(
                text(
                    """
                    SELECT TABLE_ROWS
                    FROM information_schema.TABLES
                    WHERE TABLE_SCHEMA = DATABASE()
                      AND TABLE_NAME = 'latest_sections_search'
                    """
                )
            )
            .mappings()
            .first()
        )
    except SQLAlchemyError:
        return None
    return None if row is None else to_int(row.get("TABLE_ROWS"))


__all__ = [
    "SEARCH_COUNT_CACHE_MAX_KEYS",
    "SEARCH_COUNT_CACHE_TTL_SECONDS",
    "exact_query_count",
    "build_search_count_cache_key",
    "cached_exact_query_count",
    "estimated_latest_sections_search_table_rows",
    "known_exact_count",
    "remember_exact_count",
    "search_count_store",
]
