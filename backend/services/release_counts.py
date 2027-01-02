"""Counts over the whole corpus, built once per worker and release.

Such a count reads a large part of an index, which takes up to a minute on the
production database when its memory is cold. The data changes only with a release, so a
value stays as long as the worker serves that release. A thread builds the values after
the worker's first request (``warm_release_counts``). A request that comes earlier waits
a short time and then answers 503, because a few waiting requests would hold every thread
of the worker, and the health check needs one. While the release is unknown, the data can
change at any time, so each request builds its own value, still one at a time.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from typing import TypeVar, cast

from flask import Flask, g, request
from sqlalchemy.exc import SQLAlchemyError

from backend.core.caching import (
    TtlStore,
    current_dump_version_token,
    request_cached,
    unverified_dump_request,
)
from backend.core.fulltext_slots import COUNTS_BUSY_MESSAGE, FulltextSearchBusy, count_slot
from backend.extensions import db
from backend.models.main_db import database_cache_scope

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
_Key = tuple[str, str, str, str]

# A build can take up to the limit of a statement, and a visitor does not wait that long.
_REQUEST_WAIT_SECONDS = 2.0
# The thread waits for a request that builds, and for the other workers.
_WARM_WAIT_SECONDS = 600.0
# The next request would only repeat a slow statement that has just failed.
_FAILURE_SECONDS = 60.0

_values: TtlStore[_Key, object] = TtlStore(ttl_seconds=float("inf"), max_keys=8)
_failures: TtlStore[_Key, bool] = TtlStore(ttl_seconds=_FAILURE_SECONDS, max_keys=8)
_locks_guard = threading.Lock()
_build_locks: dict[str, threading.Lock] = {}
_warming = threading.local()


def _key(name: str) -> _Key:
    return (*database_cache_scope(), name)


def release_counts(name: str, build: Callable[[], _T]) -> _T:
    """Return ``build()``, kept per database for the life of the release.

    One caller in the process builds. The others answer 503 after a short wait, and so
    does everyone for a minute after a build failed.
    """
    key = _key(name)
    if unverified_dump_request():
        return request_cached(key, lambda: _build_alone(name, key, build, keep=False))
    value = _values.get(key)
    if value is not None:
        return cast(_T, value)
    return _build_alone(name, key, build, keep=True)


def _build_alone(name: str, key: _Key, build: Callable[[], _T], *, keep: bool) -> _T:
    if _failures.get(key):
        raise FulltextSearchBusy(COUNTS_BUSY_MESSAGE)
    with _locks_guard:
        build_lock = _build_locks.setdefault(name, threading.Lock())
    wait = _WARM_WAIT_SECONDS if getattr(_warming, "active", False) else _REQUEST_WAIT_SECONDS
    if not build_lock.acquire(timeout=wait):
        raise FulltextSearchBusy(COUNTS_BUSY_MESSAGE)
    try:
        value = _values.get(key) if keep else None
        if value is not None:
            return cast(_T, value)
        if _failures.get(key):
            raise FulltextSearchBusy(COUNTS_BUSY_MESSAGE)
        with count_slot(db.engine, wait):
            try:
                built = build()
            except SQLAlchemyError:
                _failures.set(key, True)
                raise
        if keep:
            _values.set(key, built)
        return built
    finally:
        build_lock.release()


def known_release_counts(name: str) -> object | None:
    """The value under ``name`` if this worker has already built it."""
    return None if unverified_dump_request() else _values.get(_key(name))


def clear_release_counts() -> None:
    _values.clear()
    _failures.clear()


class _Warmer:
    """Runs one thread per release in each worker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._release: str | None = None

    def start(self, app: Flask, builders: Iterable[Callable[[], object]]) -> None:
        release = current_dump_version_token()
        # Only a server has visitors who would wait. A script or a test builds what it needs.
        if release == "none" or "gunicorn.socket" not in request.environ:
            return
        with self._lock:
            if self._release == release:
                return
            self._release = release
        threading.Thread(
            target=self._run, args=(app, tuple(builders), g.dump_version), name="release-counts", daemon=True
        ).start()

    def _run(self, app: Flask, builders: tuple[Callable[[], object], ...], dump_version: object) -> None:
        _warming.active = True
        failed = False
        for build in builders:
            with app.app_context():
                # The cache key holds the release.
                g.dump_version = dump_version
                try:
                    _ = build()
                except Exception:
                    failed = True
                    logger.warning("release_counts_warm_failed build=%r", build, exc_info=True)
        if failed:
            time.sleep(_FAILURE_SECONDS)
            with self._lock:
                # The next request starts another thread.
                self._release = None


_warmer = _Warmer()


def warm_release_counts(app: Flask, builders: Iterable[Callable[[], object]]) -> None:
    """Build the counts in a thread when a worker serves its first request of a release."""
    _warmer.start(app, builders)


__all__ = [
    "clear_release_counts",
    "known_release_counts",
    "release_counts",
    "warm_release_counts",
]
