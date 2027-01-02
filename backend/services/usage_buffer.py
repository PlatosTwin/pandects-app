"""The buffered writer for API-key usage events and its entry point."""

from __future__ import annotations

import logging
import time
from datetime import datetime, date, timedelta
from threading import Event, Lock, Thread
from collections.abc import Callable
from typing import Any

from flask import Flask, Response
from sqlalchemy import tuple_
from sqlalchemy.exc import SQLAlchemyError

from backend.services.usage_events import (
    MAX_HELD_EVENTS,
    _increment_daily_usage,
    _init_latency_buckets,
    _merge_hourly_row,
    _utc_now_naive,
    HourlyAggregate,
    UsageEvent,
    AccessContextLike,
    build_usage_event,
    _persist_usage_event,
)

logger = logging.getLogger(__name__)

__all__ = [
    "FlushSnapshot",
    "UsageBuffer",
    "record_api_key_usage",
]


_HOURLY_KEY = ("api_key_id", "hour", "route", "method", "status_class")

FlushSnapshot = tuple[
    dict[tuple[str, date], int],
    dict[tuple[str, datetime, str, str, int], HourlyAggregate],
    dict[tuple[str, date], dict[str, str | None]],
    list[UsageEvent],
]


class UsageBuffer:
    def __init__(
        self,
        *,
        app: Flask,
        db: Any,
        ApiUsageDaily: Any,
        ApiUsageHourly: Any,
        ApiUsageDailyIp: Any,
        ApiRequestEvent: Any,
        latency_bucket_bounds: tuple[int, ...],
        flush_interval_seconds: float,
        max_pending_events: int,
        request_event_retention_days: int = 0,
    ) -> None:
        self._app = app
        self._db = db
        self._ApiUsageDaily = ApiUsageDaily
        self._ApiUsageHourly = ApiUsageHourly
        self._ApiUsageDailyIp = ApiUsageDailyIp
        self._ApiRequestEvent = ApiRequestEvent
        self._latency_bucket_bounds = latency_bucket_bounds
        self._flush_interval_seconds = max(0.1, float(flush_interval_seconds))
        self._max_pending_events = max(1, int(max_pending_events))
        self._request_event_retention_days = max(0, int(request_event_retention_days))
        # Start the prune clock at boot so N workers don't all fire a
        # retention DELETE on their first flush after every deploy. With a
        # 180-day window, drifting one prune interval is immaterial.
        self._last_prune = time.time()
        self._lock = Lock()
        self._flush_event = Event()
        self._stop_event = Event()
        self._last_flush = time.time()
        self._pending_daily: dict[tuple[str, date], int] = {}
        self._pending_hourly: dict[tuple[str, datetime, str, str, int], HourlyAggregate] = {}
        self._pending_ips: dict[tuple[str, date], dict[str, str | None]] = {}
        self._pending_events: list[UsageEvent] = []
        self._pending_count = 0
        self._force_flush = False
        self._thread = Thread(target=self._run, name="usage-buffer", daemon=True)
        self._thread.start()

    def enqueue(self, event: UsageEvent) -> None:
        with self._lock:
            if self._pending_count >= MAX_HELD_EVENTS:
                return
            daily_key = (event.api_key_id, event.day)
            self._pending_daily[daily_key] = self._pending_daily.get(daily_key, 0) + 1

            hourly_key = (
                event.api_key_id,
                event.hour,
                event.route,
                event.method,
                event.status_class,
            )
            hourly = self._pending_hourly.get(hourly_key)
            if hourly is None:
                hourly = HourlyAggregate(_init_latency_buckets(self._latency_bucket_bounds))
                self._pending_hourly[hourly_key] = hourly
            hourly.add(
                bounds=self._latency_bucket_bounds,
                latency_ms=event.latency_ms,
                request_bytes=event.request_bytes,
                response_bytes=event.response_bytes,
            )

            if event.ip_hash:
                ip_key = (event.api_key_id, event.day)
                ip_map = self._pending_ips.setdefault(ip_key, {})
                if event.ip_hash not in ip_map:
                    ip_map[event.ip_hash] = event.country

            if event.include_request_event:
                self._pending_events.append(event)

            self._pending_count += 1
            self._flush_event.set()
            if self._pending_count >= self._max_pending_events:
                self._force_flush = True
                self._flush_event.set()

    def flush(self) -> None:
        snapshot = self._drain()
        if snapshot is None:
            return
        self._flush_snapshot(snapshot)

    def stop(self) -> None:
        self._stop_event.set()
        self._flush_event.set()

    def _drain(self):
        with self._lock:
            if self._pending_count == 0:
                return None
            snapshot = (
                dict(self._pending_daily),
                dict(self._pending_hourly),
                {key: dict(values) for key, values in self._pending_ips.items()},
                list(self._pending_events),
            )
            self._pending_daily.clear()
            self._pending_hourly.clear()
            self._pending_ips.clear()
            self._pending_events.clear()
            self._pending_count = 0
            self._force_flush = False
            self._last_flush = time.time()
            return snapshot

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

    def _flush_snapshot(self, snapshot: FlushSnapshot) -> None:
        daily, hourly, ips, events = snapshot
        if not daily and not hourly and not ips and not events:
            return
        with self._app.app_context():
            try:
                _increment_daily_usage(self._db, self._ApiUsageDaily, daily)

                hourly_existing: dict[tuple[object, ...], Any] = {}
                if hourly:
                    key_attrs = [getattr(self._ApiUsageHourly, name) for name in _HOURLY_KEY]
                    hourly_existing = {
                        tuple(getattr(row, name) for name in _HOURLY_KEY): row
                        for row in self._ApiUsageHourly.query.populate_existing()
                        .filter(tuple_(*key_attrs).in_(list(hourly)))
                        .all()
                    }
                for key, agg in hourly.items():
                    _merge_hourly_row(
                        self._db,
                        self._ApiUsageHourly,
                        key=dict(zip(_HOURLY_KEY, key)),
                        row=hourly_existing.get(key),
                        agg=agg,
                    )

                pending_ip_entries = [
                    (api_key_id, day, ip_hash, country)
                    for (api_key_id, day), ip_hashes in ips.items()
                    for ip_hash, country in ip_hashes.items()
                ]
                existing_ip_keys: set[tuple[str, date, str]] = set()
                if pending_ip_entries:
                    existing_ip_rows = (
                        self._ApiUsageDailyIp.query.filter(
                            tuple_(
                                self._ApiUsageDailyIp.api_key_id,
                                self._ApiUsageDailyIp.day,
                                self._ApiUsageDailyIp.ip_hash,
                            ).in_(
                                [(a, d, i) for a, d, i, _ in pending_ip_entries]
                            )
                        ).all()
                    )
                    existing_ip_keys = {
                        (row.api_key_id, row.day, row.ip_hash)
                        for row in existing_ip_rows
                    }
                for api_key_id, day, ip_hash, country in pending_ip_entries:
                    if (api_key_id, day, ip_hash) in existing_ip_keys:
                        continue
                    self._db.session.add(
                        self._ApiUsageDailyIp(
                            api_key_id=api_key_id,
                            day=day,
                            ip_hash=ip_hash,
                            first_seen_at=_utc_now_naive(),
                            country=country,
                        )
                    )
                    existing_ip_keys.add((api_key_id, day, ip_hash))

                for event in events:
                    if not event.include_request_event:
                        continue
                    self._db.session.add(
                        self._ApiRequestEvent(
                            api_key_id=event.api_key_id,
                            occurred_at=event.occurred_at,
                            route=event.route,
                            method=event.method,
                            status_code=event.status_code,
                            status_class=event.status_class,
                            latency_ms=event.latency_ms,
                            request_bytes=event.request_bytes,
                            response_bytes=event.response_bytes,
                            ip_hash=event.ip_hash,
                            user_agent=event.user_agent,
                            country=event.country,
                        )
                    )

                self._db.session.commit()
                self._prune_request_events_if_due()
            except Exception:
                # Nothing may end this thread: the events would then stay in memory.
                self._db.session.rollback()
                logger.warning("usage_flush_failed", exc_info=True)

    _PRUNE_INTERVAL_SECONDS = 6 * 3600

    def _prune_request_events_if_due(self) -> None:
        """Bounded retention for the raw event table (runs inside the flush
        app context). Disabled when retention_days is 0."""
        if self._request_event_retention_days <= 0:
            return
        now = time.time()
        if now - self._last_prune < self._PRUNE_INTERVAL_SECONDS:
            return
        self._last_prune = now
        cutoff = _utc_now_naive() - timedelta(days=self._request_event_retention_days)
        try:
            _ = self._ApiRequestEvent.query.filter(
                self._ApiRequestEvent.occurred_at < cutoff
            ).delete(synchronize_session=False)
            self._db.session.commit()
        except SQLAlchemyError:
            self._db.session.rollback()


def record_api_key_usage(
    *,
    ctx: AccessContextLike,
    response: Response,
    db: Any,
    ApiUsageDaily: Any,
    ApiUsageHourly: Any,
    ApiUsageDailyIp: Any,
    ApiRequestEvent: Any,
    request_ip_address: Callable[[], str | None],
    request_user_agent: Callable[[], str | None],
    sample_rate_2xx: float,
    sample_rate_3xx: float,
    latency_bucket_bounds: tuple[int, ...],
    usage_buffer: UsageBuffer | None = None,
) -> Response:
    event = build_usage_event(
        ctx=ctx,
        response=response,
        request_ip_address=request_ip_address,
        request_user_agent=request_user_agent,
        sample_rate_2xx=sample_rate_2xx,
        sample_rate_3xx=sample_rate_3xx,
    )
    if event is None:
        return response
    if usage_buffer is None:
        _persist_usage_event(
            event=event,
            db=db,
            ApiUsageDaily=ApiUsageDaily,
            ApiUsageHourly=ApiUsageHourly,
            ApiUsageDailyIp=ApiUsageDailyIp,
            ApiRequestEvent=ApiRequestEvent,
            latency_bucket_bounds=latency_bucket_bounds,
        )
        return response

    usage_buffer.enqueue(event)
    return response
