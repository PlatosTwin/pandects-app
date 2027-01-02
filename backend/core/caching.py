"""In-process TTL memoization for read-mostly payloads.

``ttl_cached`` replaces the hand-rolled ``{"ts": ..., "payload": ...}`` dict +
``Lock`` pattern. One decorated function owns its store, its lock, and its
expiry rule::

    @ttl_cached(21600)
    def taxonomy_payload() -> dict[str, object]: ...

    @ttl_cached(60, key=lambda field, *, limit: (field, limit), max_keys=512)
    def filter_option_values(field: str, *, limit: int) -> list[str]: ...

Rules:

- Thread-safe. The lock guards the store only; the wrapped function runs
  outside it, so a slow rebuild never serializes unrelated readers. Two
  concurrent misses may both compute; the later write wins. Callers must be
  idempotent (every payload builder here is a read).
- Bypassed under ``TESTING``: when the current Flask app has
  ``testing = True`` the function runs on every call and nothing is stored, so
  tests never see a payload cached by an earlier test. A test that exercises
  caching itself sets ``app.config["TTL_CACHE_IN_TESTS"] = True``.
- ``.cache_clear()`` drops every entry; ``clear_all_ttl_caches()`` clears every
  cache this module has created.
- ``retry_none_after`` handles flaky upstreams: a ``None`` result counts as a
  failure, keeps serving the last good value (or ``None``), and suppresses
  retries for that many seconds instead of re-blocking every call on the
  upstream timeout.
- ``wait_for_refresh`` is for a function that reads another server and can return
  ``None``. One caller at a time runs it. The others wait that many seconds at
  most, then go on with the last good value (only with ``retry_none_after``) or
  ``None``, so a server that hangs cannot take every thread. While a process has no
  value at all yet, they wait up to ``FIRST_VALUE_WAIT_SECONDS`` for the first one.

``TtlStore`` is the same expiry rule for callers that build their own key and
compute the value themselves (search counts, text-plan choices). It stays
active under ``TESTING``; ``clear_all_ttl_caches()`` clears it too.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import update_wrapper
from threading import Event, Lock
from typing import Any, Generic, ParamSpec, TypeVar, cast
from weakref import WeakSet

from flask import current_app, g, has_app_context, has_request_context, request

P = ParamSpec("P")
R = TypeVar("R")
K = TypeVar("K", bound=Hashable)
V = TypeVar("V")

FIRST_VALUE_WAIT_SECONDS = 6.0
TESTING_OPT_IN_CONFIG_KEY = "TTL_CACHE_IN_TESTS"


def current_dump_version_token() -> str:
    """Share database results across requests only for a verified release."""
    if has_app_context():
        dump = cast(object, getattr(g, "dump_version", None))
        if isinstance(dump, dict):
            version = cast(dict[str, object], dump).get("hash")
            if isinstance(version, str) and version:
                return version
    return "none"


def unverified_dump_request() -> bool:
    return has_request_context() and current_dump_version_token() == "none"


def request_cached(key: Hashable, build: Callable[[], R]) -> R:
    """Reuse a database lookup within a request while the serving release is unknown."""
    entries = cast(dict[Hashable, object], request.environ.setdefault("pandects.request_cache", {}))
    if key not in entries:
        entries[key] = build()
    return cast(R, entries[key])


def ttl_caching_active() -> bool:
    """False inside a testing app unless the test opted in."""
    if not has_app_context():
        return True
    if not current_app.testing:
        return True
    return bool(current_app.config.get(TESTING_OPT_IN_CONFIG_KEY, False))


@dataclass
class _Entry(Generic[R]):
    value: R
    stored_at: float
    failed_at: float | None = None


def _default_key(*args: object, **kwargs: object) -> Hashable:
    if not kwargs:
        return args
    return (args, tuple(sorted(kwargs.items())))


class TtlCachedFunction(Generic[P, R]):
    """A function memoized per key for ``ttl_seconds``. See module docstring."""

    def __init__(
        self,
        func: Callable[P, R],
        *,
        ttl_seconds: float,
        key: Callable[P, Hashable] | None,
        max_keys: int | None,
        retry_none_after: float | None,
        require_dump: bool,
        wait_for_refresh: float | None,
    ) -> None:
        self.__wrapped__: Callable[P, R] = func
        self.ttl_seconds: float = float(ttl_seconds)
        self.max_keys: int | None = max_keys
        self.retry_none_after: float | None = retry_none_after
        self.require_dump = require_dump
        self._key: Callable[..., Hashable] = (
            cast(Callable[..., Hashable], key) if key is not None else _default_key
        )
        self.wait_for_refresh = wait_for_refresh
        self._refreshing: dict[Hashable, Event] = {}
        self._entries: dict[Hashable, _Entry[R]] = {}
        self._lock: Lock = Lock()
        _ = update_wrapper(self, func)
        _REGISTRY.add(self)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        if not ttl_caching_active():
            return self.__wrapped__(*args, **kwargs)
        cache_key = self._key(*args, **kwargs)
        if self.require_dump and unverified_dump_request():
            return request_cached((self, cache_key), lambda: self.__wrapped__(*args, **kwargs))
        now = time.time()
        with self._lock:
            entry = self._entries.get(cache_key)
            if entry is not None and self._is_usable(entry, now):
                return entry.value
            refresh = self._refreshing.get(cache_key)
            if self.wait_for_refresh is not None and refresh is None:
                self._refreshing[cache_key] = Event()
        if self.wait_for_refresh is None:
            return self._refresh(cache_key, now, *args, **kwargs)
        if refresh is not None:
            first = entry is None and self.retry_none_after is not None
            _ = refresh.wait(FIRST_VALUE_WAIT_SECONDS if first else self.wait_for_refresh)
            return self._value_after_wait(cache_key)
        try:
            return self._refresh(cache_key, now, *args, **kwargs)
        finally:
            with self._lock:
                self._refreshing.pop(cache_key).set()

    def _is_usable(self, entry: _Entry[R], now: float) -> bool:
        if entry.failed_at is None:
            return now - entry.stored_at < self.ttl_seconds
        return self.retry_none_after is not None and now - entry.failed_at < self.retry_none_after

    def _value_after_wait(self, cache_key: Hashable) -> R:
        with self._lock:
            entry = self._entries.get(cache_key)
        if entry is not None and (self.retry_none_after is not None or self._is_usable(entry, time.time())):
            return entry.value
        return cast(R, None)

    def _refresh(self, cache_key: Hashable, now: float, /, *args: P.args, **kwargs: P.kwargs) -> R:
        value = self.__wrapped__(*args, **kwargs)

        with self._lock:
            if value is None and self.retry_none_after is not None:
                previous = self._entries.get(cache_key)
                stale = previous.value if previous is not None else cast(R, None)
                stored_at = previous.stored_at if previous is not None else 0.0
                self._entries[cache_key] = _Entry(
                    # The call can outlast retry_none_after, so count from its end.
                    stale, stored_at, failed_at=time.time()
                )
                return stale
            self._prune_locked(now)
            self._entries[cache_key] = _Entry(value, now)
        return value

    def _prune_locked(self, now: float) -> None:
        if self.max_keys is None or len(self._entries) < self.max_keys:
            return
        expired = [
            key
            for key, entry in self._entries.items()
            if entry.failed_at is None and now - entry.stored_at >= self.ttl_seconds
        ]
        for key in expired:
            del self._entries[key]
        overflow = len(self._entries) - self.max_keys + 1
        if overflow > 0:
            oldest = sorted(self._entries.items(), key=lambda item: item[1].stored_at)
            for key, _entry in oldest[:overflow]:
                del self._entries[key]

    def cache_clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def cache_set(self, value: R, *args: P.args, **kwargs: P.kwargs) -> None:
        """Seed the entry for these arguments as fresh (tests, warmups)."""
        cache_key = self._key(*args, **kwargs)
        with self._lock:
            self._entries[cache_key] = _Entry(value, time.time())

    def cache_len(self) -> int:
        with self._lock:
            return len(self._entries)


_REGISTRY: WeakSet[TtlCachedFunction[Any, Any]] = WeakSet()


class TtlStore(Generic[K, V]):
    """Values per key, each fresh for ``ttl_seconds``. Thread-safe.

    The caller computes a value outside the store and ``set``s it, so a slow
    computation never holds the lock. ``set`` first drops expired entries, then
    the oldest ones until at most ``max_keys`` remain.
    """

    def __init__(self, *, ttl_seconds: float, max_keys: int) -> None:
        self.ttl_seconds: float = float(ttl_seconds)
        self.max_keys: int = max_keys
        self._entries: dict[K, tuple[float, V]] = {}
        self._lock: Lock = Lock()
        _STORES.add(self)

    def get(self, key: K) -> V | None:
        """The fresh value for ``key``, else None."""
        now = time.time()
        with self._lock:
            entry = self._entries.get(key)
        if entry is None or now - entry[0] >= self.ttl_seconds:
            return None
        return entry[1]

    def set(self, key: K, value: V) -> None:
        now = time.time()
        with self._lock:
            expired = [k for k, (stamp, _v) in self._entries.items() if now - stamp >= self.ttl_seconds]
            for k in expired:
                del self._entries[k]
            _ = self._entries.pop(key, None)
            overflow = len(self._entries) + 1 - self.max_keys
            if overflow > 0:
                oldest = sorted(self._entries.items(), key=lambda item: item[1][0])
                for k, _entry in oldest[:overflow]:
                    del self._entries[k]
            self._entries[key] = (now, value)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


_STORES: WeakSet[TtlStore[Any, Any]] = WeakSet()


def ttl_cached(
    seconds: float,
    *,
    key: Callable[P, Hashable] | None = None,
    max_keys: int | None = None,
    retry_none_after: float | None = None,
    require_dump: bool = False,
    wait_for_refresh: float | None = None,
) -> Callable[[Callable[P, R]], TtlCachedFunction[P, R]]:
    """Memoize a function's result per ``key(*args, **kwargs)`` for ``seconds``.

    ``key`` defaults to the positional and keyword arguments themselves (which
    must then be hashable); a zero-argument function has a single slot.
    ``max_keys`` bounds a keyed cache: expired entries go first, then the
    oldest. See the module docstring for ``retry_none_after``, ``wait_for_refresh``
    and the testing bypass. With ``require_dump``, requests without a verified release use
    only the request's local cache.
    """

    def decorator(func: Callable[P, R]) -> TtlCachedFunction[P, R]:
        return TtlCachedFunction(
            func,
            ttl_seconds=seconds,
            key=key,
            max_keys=max_keys,
            retry_none_after=retry_none_after,
            require_dump=require_dump,
            wait_for_refresh=wait_for_refresh,
        )

    return decorator


def clear_all_ttl_caches() -> None:
    for cached in list(_REGISTRY):
        cached.cache_clear()
    for store in list(_STORES):
        store.clear()


__all__ = [
    "TESTING_OPT_IN_CONFIG_KEY",
    "TtlCachedFunction",
    "TtlStore",
    "clear_all_ttl_caches",
    "current_dump_version_token",
    "request_cached",
    "unverified_dump_request",
    "ttl_cached",
    "ttl_caching_active",
]
