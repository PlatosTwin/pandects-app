"""Count policy for section search: planner estimates and when to count exactly."""

from __future__ import annotations

from typing import Protocol, cast

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.core.deps import SectionsServiceDeps
from backend.core.runtime_utils import to_int


class _CompilableStatement(Protocol):
    def compile(
        self,
        *,
        dialect: object,
        compile_kwargs: dict[str, object],
    ) -> object:
        ...


class _StatementQuery(Protocol):
    def order_by(self, *clauses: object) -> "_StatementQuery":
        ...

    def count(self) -> object:
        ...

    @property
    def statement(self) -> _CompilableStatement:
        ...


def estimated_query_row_count(deps: SectionsServiceDeps, query: object) -> int | None:
    """Ask the database for an approximate row count when exact counts are too expensive."""
    if not deps._SEARCH_EXPLAIN_ESTIMATE_ENABLED:
        return None
    db = deps.db
    bind = db.session.get_bind()
    if bind.dialect.name == "sqlite":
        return None
    try:
        typed_query = cast(_StatementQuery, query)
        selectable = typed_query.order_by(None).statement
        compiled = selectable.compile(
            dialect=bind.dialect,
            compile_kwargs={"literal_binds": True},
        )
        explain_rows = (
            db.session.execute(text(f"EXPLAIN {compiled}"))
            .mappings()
            .all()
        )
    except SQLAlchemyError:
        return None

    max_rows = 0
    for explain_row in explain_rows:
        row_estimate = to_int(explain_row.get("rows"))
        if row_estimate > max_rows:
            max_rows = row_estimate
    return max_rows if max_rows > 0 else None


def estimated_latest_sections_search_table_rows(deps: SectionsServiceDeps) -> int | None:
    """Read MariaDB's table estimate for the unfiltered search corpus."""
    db = deps.db
    bind = db.session.get_bind()
    if bind.dialect.name == "sqlite":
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
    if row is None:
        return None
    return to_int(row.get("TABLE_ROWS"))


def sections_total_count_metadata(
    deps: SectionsServiceDeps,
    *,
    query: object,
    page: int,
    page_size: int,
    item_count: int,
    has_next: bool,
    has_filters: bool,
    count_mode: str,
    count_cache_key: str | None = None,
    prefer_estimate: bool = False,
) -> tuple[int, bool, str]:
    """Return `(total_count, is_approximate, method)` without forcing exact counts unless requested.

    Filtered searches may use a database-planner estimate when it remains consistent
    with the rows already observed. Unfiltered searches can fall back to the table-level
    estimate because the endpoint already reads from a denormalized latest-sections table.

    Exact counts (explicit `count_mode=exact`, ordinary filtered first pages, and
    estimate fallbacks) are memoized per filter signature via `count_cache_key` so
    paging one search re-counts once instead of once per page. Text search can set
    `prefer_estimate` to avoid a first-page count scan. `count_cache_key=None`
    always counts fresh.
    """
    estimated_query_row_count_fn = deps._estimated_query_row_count
    estimated_table_rows_fn = deps._estimated_latest_sections_search_table_rows
    if count_mode == "exact":
        exact_total = deps._cached_exact_query_count(query, cache_key=count_cache_key)
        return exact_total, False, "query_count"

    if has_filters:
        if page <= 1 and not prefer_estimate:
            exact_total = deps._cached_exact_query_count(query, cache_key=count_cache_key)
            return exact_total, False, "query_count"

        observed_total = ((page - 1) * page_size) + item_count
        minimum_total = observed_total + (1 if has_next else 0)
        estimate = estimated_query_row_count_fn(query)
        if estimate is not None and estimate >= minimum_total:
            return estimate, True, "table_estimate"

        # Never present a page-derived lower bound as an approximate corpus total.
        # If the optimizer cannot supply a credible estimate, use the memoized exact
        # count instead.
        exact_total = deps._cached_exact_query_count(query, cache_key=count_cache_key)
        return exact_total, False, "query_count"

    table_rows = estimated_table_rows_fn()
    if table_rows is None:
        table_rows = deps._cached_exact_query_count(query, cache_key=count_cache_key)
        total_count = max(item_count, table_rows)
        return total_count, False, "query_count"
    total_count = max(item_count, table_rows)
    return total_count, True, "table_estimate"
