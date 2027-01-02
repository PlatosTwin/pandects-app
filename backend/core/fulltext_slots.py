"""A server-wide cap on concurrent FULLTEXT searches.

A FULLTEXT query on common words ("material adverse effect") fills the InnoDB
result cache up to ``innodb_ft_result_cache_limit`` and then fails with error
128, or runs close to the limit until its time budget ends. Either way the
server grows: by up to 152MB for searches run one at a time at the production
64M limit (105MB in the largest single step) and by 251MB for two at the same
time (measured on MariaDB 11.8.2). The stock glibc allocator keeps the memory
after the query ends. Production MariaDB has a 1GB machine with a 448MB buffer
pool: the growth of one search at a time fits and that of two at once does not.
Every API machine, worker and thread can start one, and the server keeps
running a search after the browser gives up on it, so an in-process limit
cannot bound them.

Apart from that, each process lets only ``FULLTEXT_SEARCHES_PER_PROCESS`` of its
threads search or wait for a slot, and one more wait for their place. More searches
answer busy at once, so that a burst of them leaves a thread for every other request.

``sort_slot()`` does the same for the other slow search. An order by target or acquirer
has no index that serves it, so MariaDB sorts the names of all matching agreements on its
one CPU, and a page far from the start also sorts the sections of many of them. It takes
its own named lock and shares every limit inside the process. ``deep_page_slot()`` is for a
page far from the start of an order by year that no index serves. A script that reads a long
result takes one after another for hours, so these pages have a lock of their own.

``count_slot()`` lets one worker at a time build the counts that every page shares
(``services/release_counts.py``). It has its own named lock and no other limit.

One caller must not keep the slot from everyone else. ``_SlowSearches`` adds up the
slow searches of each caller (an account, or an address for signed-out people). After
several of them, the caller has one search at a time in each process, with a shorter
time limit (except for a page of ``deep_page_slot()``).

``fulltext_slot()`` takes one of ``FULLTEXT_SEARCH_SLOTS`` MariaDB named locks
(``GET_LOCK``) on a dedicated connection and holds it through the last text query.
A named lock belongs to its connection, so it is released when the block exits
or, if the process dies, when the server drops the connection. Other databases
(SQLite in tests) have no named locks and are not limited.

The slots bound how many of the API's FULLTEXT queries run at the same time
(a query sent to the database some other way does not take a slot). They do not
bound how much memory the server keeps afterwards: that needs the single malloc
arena set in ``db/fly.toml`` (``MALLOC_ARENA_MAX=1``). Without it glibc gives
the server's threads up to 8 arenas per CPU and each arena keeps its own copy of
the growth, which is how one user's searches stalled production on 2026-12-21.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from threading import BoundedSemaphore, Lock
from typing import Any

from flask import current_app, g, has_app_context, has_request_context
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import ServiceUnavailable

from backend.core.config import statement_seconds_cap
from backend.core.rate_limit import rate_limit_key

# db/fly.toml sizes the production database's memory for this many FULLTEXT
# queries at once; backend/tests/test_db_memory_budget.py checks the sum. It was
# 2 until the 2026-12-21 stall: two at once need a 32M result cache, which
# refuses searches that 64M serves, or a larger machine.
DEFAULT_FULLTEXT_SEARCH_SLOTS = 1
FULLTEXT_SEARCH_SLOTS = max(
    1, int(os.environ.get("FULLTEXT_SEARCH_SLOTS", str(DEFAULT_FULLTEXT_SEARCH_SLOTS)))
)
# How long a search waits for a slot before answering 503. A slot is held for the
# text queries; the statements are each capped (2s, 4s, 8s and 20s budgets, so
# up to about 46s for an agreement search whose tries, count and preview all run
# out of time), so this bounds the queue, not the search.
FULLTEXT_SLOT_WAIT_SECONDS = max(0, int(os.environ.get("FULLTEXT_SLOT_WAIT_SECONDS", "8")))
_SLOT_POLL_SECONDS = 0.25
# Longer than any build of the counts. No statement runs on the connection that holds the slot.
_COUNT_LOCK_IDLE_SECONDS = 180
# backend/Dockerfile starts 4 threads in each process.
FULLTEXT_SEARCHES_PER_PROCESS = 2
_process_searches = BoundedSemaphore(FULLTEXT_SEARCHES_PER_PROCESS)
# The one thread that waits for a place.
_turn_waits = BoundedSemaphore(1)
FULLTEXT_BUSY_MESSAGE = (
    "Keyword search is busy right now. Please try again in a few seconds."
)
SORT_BUSY_MESSAGE = (
    "Sorting by target or acquirer is busy right now. Please try again in a few "
    "seconds, or sort by year."
)
DEEP_PAGE_BUSY_MESSAGE = (
    "Pages this far back are busy right now. Please try again in a few seconds, "
    "or narrow the search."
)
COUNTS_BUSY_MESSAGE = "These counts are not ready yet. Please try again in a few seconds."


class FulltextSearchBusy(ServiceUnavailable):
    """503: every FULLTEXT slot stayed taken for the whole wait, or too many searches wait."""

    description = FULLTEXT_BUSY_MESSAGE
    # MCP passes the message through and tells the agent to retry.
    retryable = True

    def get_headers(self, environ: Any = None, scope: Any = None) -> list[tuple[str, str]]:
        return [*super().get_headers(environ, scope), ("Retry-After", "5")]


class _SlowSearches:
    """The time that each caller's searches held the slot beyond ``QUICK_SECONDS``.

    Past ``ALLOWED_SECONDS`` in ``WINDOW_SECONDS``, the caller has one search at a time
    and each of its statements stops after ``QUICK_SECONDS``. Common words then get the
    usual advice to narrow the search, ordinary searches still work, and the slot comes
    free within the time that other callers wait for it. People who share an address
    share the time, so a limit for every caller would stop a whole class.
    """

    QUICK_SECONDS = 5.0
    ALLOWED_SECONDS = 45.0
    WINDOW_SECONDS = 300.0

    def __init__(self) -> None:
        self._lock = Lock()
        self._searching: set[str] = set()
        # caller -> (start of the window, seconds)
        self._used: dict[str, tuple[float, float]] = {}

    def start(self, caller: str) -> bool:
        with self._lock:
            if caller in self._searching:
                return False
            self._searching.add(caller)
            return True

    def finish(self, caller: str) -> None:
        with self._lock:
            self._searching.discard(caller)

    def is_slow_caller(self, caller: str) -> bool:
        now = time.monotonic()
        with self._lock:
            since, seconds = self._used.get(caller, (now, 0.0))
        return seconds >= self.ALLOWED_SECONDS and now - since < self.WINDOW_SECONDS

    def record(self, caller: str, held_seconds: float) -> None:
        slow = held_seconds - self.QUICK_SECONDS
        if slow <= 0:
            return
        now = time.monotonic()
        with self._lock:
            # Each entry took more than QUICK_SECONDS in the one slot, so few are live.
            self._used = {
                key: entry for key, entry in self._used.items() if now - entry[0] < self.WINDOW_SECONDS
            }
            since, seconds = self._used.get(caller, (now, 0.0))
            self._used[caller] = (since, seconds + slow)

    def reset(self) -> None:
        with self._lock:
            self._searching.clear()
            self._used.clear()


slow_searches = _SlowSearches()


def _current_caller() -> str | None:
    """The account or the address of this request, or None outside a request."""
    if not has_request_context():
        return None
    # MCP apps of many people share an address, so mcp_runtime names the account.
    account = g.get("mcp_caller")
    if isinstance(account, str):
        return account
    ctx = g.get("access_ctx")
    return None if ctx is None else rate_limit_key(ctx)[0]


def _slot_names(schema: str, kind: str, slots: int) -> list[str]:
    # Named locks are server-wide; the schema keeps two databases on one server apart.
    return [f"pandects:{schema}:{kind}:{index}" for index in range(slots)]


def _try_any_slot(conn: Any, names: list[str]) -> str | None:
    # CASE evaluates its branches in order and stops at the first lock it gets,
    # so this is one round trip that takes at most one slot.
    branches = " ".join(
        f"WHEN GET_LOCK(:n{index}, 0) = 1 THEN :n{index}" for index in range(len(names))
    )
    params = {f"n{index}": name for index, name in enumerate(names)}
    acquired = conn.execute(text(f"SELECT CASE {branches} END"), params).scalar()
    return acquired if isinstance(acquired, str) else None


def fulltext_slot(engine: Any) -> AbstractContextManager[None]:
    """Hold one server-wide FULLTEXT slot for the duration of the block."""
    return _search_slot(engine, "fulltext", FULLTEXT_SEARCH_SLOTS, FULLTEXT_BUSY_MESSAGE)


def sort_slot(engine: Any) -> AbstractContextManager[None]:
    """Hold the one server-wide slot for an order by target or acquirer."""
    return _search_slot(engine, "sort", 1, SORT_BUSY_MESSAGE)


def deep_page_slot(engine: Any) -> AbstractContextManager[None]:
    """Hold the one server-wide slot for a page by year that is far from the start.

    A caller that reads a long result one page at a time has many slow pages. It keeps the
    full time for each, so that it can reach the end.
    """
    return _search_slot(engine, "deep_page", 1, DEEP_PAGE_BUSY_MESSAGE, limit_time=False)


@contextmanager
def count_slot(engine: Any, wait_seconds: float) -> Iterator[None]:
    """Hold the one server-wide slot for a count over the whole corpus.

    The thread that builds runs without an open request, so Fly can suspend the machine
    in the middle of it. MariaDB then sees no end of the connection and would keep the
    lock for hours. The idle limit frees it, and the other machines can build.
    """
    if engine.dialect.name not in {"mysql", "mariadb"}:
        yield
        return
    deadline = time.monotonic() + wait_seconds
    with _server_slot(engine, "counts", 1, COUNTS_BUSY_MESSAGE, deadline, _COUNT_LOCK_IDLE_SECONDS):
        yield


@contextmanager
def _search_slot(
    engine: Any, kind: str, slots: int, busy_message: str, *, limit_time: bool = True
) -> Iterator[None]:
    if engine.dialect.name not in {"mysql", "mariadb"}:
        yield
        return
    deadline = time.monotonic() + FULLTEXT_SLOT_WAIT_SECONDS
    caller = _current_caller()
    slow_caller = caller if caller is not None and slow_searches.is_slow_caller(caller) else None
    if slow_caller is not None and not slow_searches.start(slow_caller):
        raise FulltextSearchBusy(busy_message)
    try:
        if not _take_place(deadline):
            raise FulltextSearchBusy(busy_message)
        try:
            with _server_slot(engine, kind, slots, busy_message, deadline):
                if caller is None:
                    yield
                else:
                    with _counted_search(caller, limit_time=limit_time):
                        yield
        finally:
            _process_searches.release()
    finally:
        if slow_caller is not None:
            slow_searches.finish(slow_caller)


def _take_place(deadline: float) -> bool:
    """One of the process's places for a search. One thread at a time waits for it."""
    if _process_searches.acquire(blocking=False):
        return True
    if not _turn_waits.acquire(blocking=False):
        return False
    try:
        return _process_searches.acquire(timeout=max(0.0, deadline - time.monotonic()))
    finally:
        _turn_waits.release()


@contextmanager
def _counted_search(caller: str, *, limit_time: bool) -> Iterator[None]:
    """Time a search that holds the slot, with short statements for a slow caller."""
    cap = slow_searches.QUICK_SECONDS if limit_time and slow_searches.is_slow_caller(caller) else None
    token = statement_seconds_cap.set(cap)
    started = time.monotonic()
    try:
        yield
    finally:
        statement_seconds_cap.reset(token)
        slow_searches.record(caller, time.monotonic() - started)


@contextmanager
def _server_slot(
    engine: Any, kind: str, slots: int, busy_message: str, deadline: float, idle_seconds: int | None = None
) -> Iterator[None]:
    schema = current_app.config.get("MAIN_DB_SCHEMA") if has_app_context() else None
    schema = schema.strip() if isinstance(schema, str) and schema.strip() else "default"
    names = _slot_names(schema, kind, slots)
    with engine.connect() as conn:
        # Poll every slot rather than block on one: a blocking GET_LOCK on a single
        # name would sit out its whole wait while another slot was already free.
        acquired = _try_any_slot(conn, names)
        while acquired is None and time.monotonic() < deadline:
            time.sleep(_SLOT_POLL_SECONDS)
            acquired = _try_any_slot(conn, names)
        if acquired is None:
            raise FulltextSearchBusy(busy_message)
        try:
            if idle_seconds is not None:
                _ = conn.execute(text(f"SET SESSION wait_timeout = {idle_seconds}"))
            yield
        finally:
            try:
                _ = conn.execute(text("SELECT RELEASE_LOCK(:n)"), {"n": acquired})
                if idle_seconds is not None:
                    _ = conn.execute(text("SET SESSION wait_timeout = @@GLOBAL.wait_timeout"))
            except SQLAlchemyError:
                # The lock may still be held on this connection; never hand it back
                # to the pool, or the slot stays taken until the connection recycles.
                conn.invalidate()


__all__ = [
    "COUNTS_BUSY_MESSAGE",
    "DEEP_PAGE_BUSY_MESSAGE",
    "DEFAULT_FULLTEXT_SEARCH_SLOTS",
    "FULLTEXT_BUSY_MESSAGE",
    "FULLTEXT_SEARCH_SLOTS",
    "FulltextSearchBusy",
    "count_slot",
    "deep_page_slot",
    "fulltext_slot",
    "sort_slot",
    "slow_searches",
]
