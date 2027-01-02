"""Hourly usage rollups for MCP tool calls and web-session traffic."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from threading import Event, Lock, Thread
from collections.abc import Callable
from typing import Any, cast

from flask import Flask, Response, current_app, request, g
from sqlalchemy import tuple_
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from backend.services.usage_events import (
    LATENCY_BUCKET_BOUNDS_MS,
    MAX_HELD_EVENTS,
    _api_method,
    _api_route_template,
    _init_latency_buckets,
    _latency_bucket_index,
    _utc_now_naive,
    AccessContextLike,
)

__all__ = [
    "HourlyRollupAggregate",
    "_flush_rollup_rows",
    "_commit_rollup_pending",
    "HourlyRollupBuffer",
    "_rollup_buffer_config",
    "_get_rollup_buffer",
    "_record_hourly_rollup",
    "record_mcp_tool_usage",
    "record_web_session_usage",
]


# ── Generic hourly rollups (MCP tool calls, web-session traffic) ──────────
# Failures log under backend.services.usage, the module this code moved from.


@dataclass
class HourlyRollupAggregate:
    count: int
    total_ms: int
    max_ms: int
    buckets: list[int]
    request_bytes: int
    response_bytes: int


def _flush_rollup_rows(
    *,
    db: Any,
    model: Any,
    key_columns: tuple[str, ...],
    latency_bucket_bounds: tuple[int, ...],
    pending: dict[tuple[object, ...], HourlyRollupAggregate],
) -> None:
    """Upsert aggregated rollup rows for a model whose natural key is
    ``key_columns`` and whose metric columns match ApiUsageHourly's. Caller
    owns the session (commit/rollback).

    Existing rows are selected FOR UPDATE so concurrent workers merging into
    the same natural key serialize instead of losing increments (no-op on
    SQLite, which is single-writer anyway). A concurrent INSERT of the same
    key still raises IntegrityError at commit — callers retry once, at which
    point the row exists and this merges into it.
    """
    if not pending:
        return
    key_attrs = [getattr(model, name) for name in key_columns]
    existing_rows = (
        model.query.filter(tuple_(*key_attrs).in_(list(pending.keys())))
        .with_for_update()
        .all()
    )
    existing = {
        tuple(getattr(row, name) for name in key_columns): row for row in existing_rows
    }
    for key, agg in pending.items():
        row = existing.get(key)
        if row is None:
            row = model(**dict(zip(key_columns, key)))
            row.count = agg.count
            row.total_ms = agg.total_ms
            row.max_ms = agg.max_ms
            row.latency_buckets = agg.buckets
            row.request_bytes = agg.request_bytes
            row.response_bytes = agg.response_bytes
            db.session.add(row)
        else:
            row.count = int(row.count) + agg.count
            row.total_ms = int(row.total_ms) + agg.total_ms
            row.max_ms = max(int(row.max_ms), agg.max_ms)
            buckets = row.latency_buckets
            if not isinstance(buckets, list) or len(buckets) != len(agg.buckets):
                buckets = _init_latency_buckets(latency_bucket_bounds)
            else:
                # Copy before mutating: reassigning the same list object to a
                # JSON column is not detected as a change by SQLAlchemy.
                buckets = list(buckets)
            for idx, value in enumerate(agg.buckets):
                buckets[idx] = int(buckets[idx]) + int(value)
            row.latency_buckets = buckets
            row.request_bytes = int(row.request_bytes) + agg.request_bytes
            row.response_bytes = int(row.response_bytes) + agg.response_bytes


def _commit_rollup_pending(
    *,
    db: Any,
    model: Any,
    key_columns: tuple[str, ...],
    latency_bucket_bounds: tuple[int, ...],
    pending: dict[tuple[object, ...], HourlyRollupAggregate],
) -> None:
    """Flush + commit pending rollups, retrying once on IntegrityError.

    Two workers can race to INSERT the same natural key; the loser's whole
    commit fails, so without a retry an entire snapshot of aggregates would
    be dropped. On retry the SELECT finds the winner's row and merges.
    """
    for attempt in (0, 1):
        try:
            _flush_rollup_rows(
                db=db,
                model=model,
                key_columns=key_columns,
                latency_bucket_bounds=latency_bucket_bounds,
                pending=pending,
            )
            db.session.commit()
            return
        except IntegrityError:
            db.session.rollback()
            if attempt == 1:
                raise
        except SQLAlchemyError:
            db.session.rollback()
            raise


class HourlyRollupBuffer:
    """Buffered writer for hourly usage rollups keyed by an arbitrary
    natural-key tuple. Same lifecycle as UsageBuffer: a daemon thread drains
    pending aggregates every flush interval (or when the pending count hits
    the cap)."""

    def __init__(
        self,
        *,
        app: Flask,
        db: Any,
        model: Any,
        key_columns: tuple[str, ...],
        latency_bucket_bounds: tuple[int, ...],
        flush_interval_seconds: float,
        max_pending_events: int,
        thread_name: str,
    ) -> None:
        self._app = app
        self._db = db
        self._model = model
        self._key_columns = key_columns
        self._latency_bucket_bounds = latency_bucket_bounds
        self._flush_interval_seconds = max(0.1, float(flush_interval_seconds))
        self._max_pending_events = max(1, int(max_pending_events))
        self._lock = Lock()
        self._flush_event = Event()
        self._stop_event = Event()
        self._last_flush = time.time()
        self._pending: dict[tuple[object, ...], HourlyRollupAggregate] = {}
        self._pending_count = 0
        self._force_flush = False
        self._thread = Thread(target=self._run, name=thread_name, daemon=True)
        self._thread.start()

    def record(
        self,
        *,
        key: tuple[object, ...],
        latency_ms: int,
        request_bytes: int = 0,
        response_bytes: int = 0,
    ) -> None:
        bucket_index = _latency_bucket_index(self._latency_bucket_bounds, latency_ms)
        with self._lock:
            if self._pending_count >= MAX_HELD_EVENTS:
                return
            agg = self._pending.get(key)
            if agg is None:
                buckets = _init_latency_buckets(self._latency_bucket_bounds)
                buckets[bucket_index] = 1
                self._pending[key] = HourlyRollupAggregate(
                    count=1,
                    total_ms=latency_ms,
                    max_ms=latency_ms,
                    buckets=buckets,
                    request_bytes=request_bytes,
                    response_bytes=response_bytes,
                )
            else:
                agg.count += 1
                agg.total_ms += latency_ms
                agg.max_ms = max(agg.max_ms, latency_ms)
                agg.buckets[bucket_index] += 1
                agg.request_bytes += request_bytes
                agg.response_bytes += response_bytes
            self._pending_count += 1
            self._flush_event.set()
            if self._pending_count >= self._max_pending_events:
                self._force_flush = True
                self._flush_event.set()

    def flush(self) -> None:
        with self._lock:
            if self._pending_count == 0:
                return
            pending = dict(self._pending)
            self._pending.clear()
            self._pending_count = 0
            self._force_flush = False
            self._last_flush = time.time()
        with self._app.app_context():
            try:
                _commit_rollup_pending(
                    db=self._db,
                    model=self._model,
                    key_columns=self._key_columns,
                    latency_bucket_bounds=self._latency_bucket_bounds,
                    pending=pending,
                )
            except Exception:
                # Nothing may end this thread: the counts would then stay in memory.
                self._db.session.rollback()
                logging.getLogger("backend.services.usage").warning("usage_rollup_flush_failed", exc_info=True)

    def stop(self) -> None:
        self._stop_event.set()
        self._flush_event.set()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            signaled = self._flush_event.wait(timeout=self._flush_interval_seconds)
            self._flush_event.clear()
            if self._stop_event.is_set():
                break
            if not signaled:
                self.flush()
                continue
            with self._lock:
                force_flush = self._force_flush
            now = time.time()
            if force_flush or (now - self._last_flush) >= self._flush_interval_seconds:
                self.flush()
        self.flush()


def _rollup_buffer_config() -> tuple[bool, float, int]:
    enabled = os.environ.get("USAGE_LOG_BUFFER_ENABLED", "1").strip() != "0"
    try:
        flush_seconds = float(os.environ.get("USAGE_LOG_BUFFER_FLUSH_SECONDS", "1"))
    except ValueError:
        flush_seconds = 1.0
    try:
        max_events = int(os.environ.get("USAGE_LOG_BUFFER_MAX_EVENTS", "200"))
    except ValueError:
        max_events = 200
    return enabled, flush_seconds, max_events


def _get_rollup_buffer(
    *,
    extension_key: str,
    model: Any,
    key_columns: tuple[str, ...],
    thread_name: str,
) -> HourlyRollupBuffer | None:
    enabled, flush_seconds, max_events = _rollup_buffer_config()
    if not enabled:
        return None
    buffer = current_app.extensions.get(extension_key)
    if buffer is None:
        from backend.core.runtime_utils import current_app_object
        from backend.extensions import db as _db

        buffer = HourlyRollupBuffer(
            app=current_app_object(),
            db=_db,
            model=model,
            key_columns=key_columns,
            latency_bucket_bounds=LATENCY_BUCKET_BOUNDS_MS,
            flush_interval_seconds=flush_seconds,
            max_pending_events=max_events,
            thread_name=thread_name,
        )
        current_app.extensions[extension_key] = buffer
    return cast(HourlyRollupBuffer, buffer)


def _record_hourly_rollup(
    *,
    extension_key: str,
    model: Any,
    key_columns: tuple[str, ...],
    thread_name: str,
    key: tuple[object, ...],
    latency_ms: int,
    request_bytes: int = 0,
    response_bytes: int = 0,
) -> None:
    buffer = _get_rollup_buffer(
        extension_key=extension_key,
        model=model,
        key_columns=key_columns,
        thread_name=thread_name,
    )
    if buffer is not None:
        buffer.record(
            key=key,
            latency_ms=latency_ms,
            request_bytes=request_bytes,
            response_bytes=response_bytes,
        )
        return
    from backend.extensions import db as _db

    bucket_index = _latency_bucket_index(LATENCY_BUCKET_BOUNDS_MS, latency_ms)
    buckets = _init_latency_buckets(LATENCY_BUCKET_BOUNDS_MS)
    buckets[bucket_index] = 1
    try:
        _commit_rollup_pending(
            db=_db,
            model=model,
            key_columns=key_columns,
            latency_bucket_bounds=LATENCY_BUCKET_BOUNDS_MS,
            pending={
                key: HourlyRollupAggregate(
                    count=1,
                    total_ms=latency_ms,
                    max_ms=latency_ms,
                    buckets=buckets,
                    request_bytes=request_bytes,
                    response_bytes=response_bytes,
                )
            },
        )
    except SQLAlchemyError:
        _db.session.rollback()


def record_mcp_tool_usage(
    *,
    user_id: str,
    client_id: str | None,
    tool_name: str,
    outcome: str,
    error_category: str | None,
    latency_ms: int,
    request_bytes: int = 0,
) -> None:
    """Roll an MCP tool call into mcp_usage_hourly. Never raises: usage
    accounting must not break tool responses."""
    from backend.models import McpUsageHourly

    status = "ok" if outcome == "ok" else (error_category or "error")
    now = _utc_now_naive()
    key = (
        user_id,
        (client_id or "").strip()[:128],
        now.replace(minute=0, second=0, microsecond=0),
        tool_name[:128],
        status[:32],
    )
    try:
        _record_hourly_rollup(
            extension_key="mcp_usage_buffer",
            model=McpUsageHourly,
            key_columns=("user_id", "client_id", "hour", "tool_name", "status"),
            thread_name="mcp-usage-buffer",
            key=key,
            latency_ms=max(0, int(latency_ms)),
            request_bytes=max(0, int(request_bytes)),
        )
    except Exception:
        logging.getLogger("backend.services.usage").exception("mcp_usage_rollup_failed")


def record_web_session_usage(
    *,
    ctx: AccessContextLike,
    response: Response,
    auth_is_mocked: Callable[[], bool],
) -> None:
    """Roll a session-authenticated (browser) API request into
    web_usage_hourly. Mirrors build_usage_event's route filters. Never
    raises."""
    user_id = getattr(ctx, "user_id", None)
    if ctx.tier != "user" or not isinstance(user_id, str) or not user_id:
        return
    if auth_is_mocked():
        return
    path = request.path
    if not path.startswith("/v1/"):
        return
    if path.startswith("/v1/auth/") or path.startswith("/v1/page-views"):
        return
    now = _utc_now_naive()
    elapsed_ms = 0
    start = getattr(g, "request_start", None)
    if isinstance(start, (int, float)):
        elapsed_ms = max(0, int((time.perf_counter() - start) * 1000))
    from backend.models import WebUsageHourly

    key = (
        user_id,
        now.replace(minute=0, second=0, microsecond=0),
        _api_route_template(),
        _api_method(),
        int(response.status_code) // 100,
    )
    try:
        _record_hourly_rollup(
            extension_key="web_usage_buffer",
            model=WebUsageHourly,
            key_columns=("user_id", "hour", "route", "method", "status_class"),
            thread_name="web-usage-buffer",
            key=key,
            latency_ms=elapsed_ms,
            request_bytes=int(request.content_length or 0),
            response_bytes=int(response.content_length or 0),
        )
    except Exception:
        logging.getLogger("backend.services.usage").exception("web_usage_rollup_failed")
