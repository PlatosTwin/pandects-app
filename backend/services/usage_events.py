"""Usage events: the per-request API-key event, its request helpers and its direct write."""

from __future__ import annotations

import hmac
import hashlib
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, date, timezone
from collections.abc import Callable
from typing import Any, Protocol

from flask import Response, request, g
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import SQLAlchemyError

__all__ = [
    "LATENCY_BUCKET_BOUNDS_MS",
    "MAX_HELD_EVENTS",
    "UNMATCHED_ROUTE",
    "_api_method",
    "_api_route_template",
    "_ip_hash",
    "request_country",
    "_usage_event_sample_rate",
    "_init_latency_buckets",
    "_latency_bucket_index",
    "_utc_now_naive",
    "UsageEvent",
    "AccessContextLike",
    "MockAuthUsageLike",
    "build_usage_event",
    "_increment_daily_usage",
    "_persist_usage_event",
]


# Canonical latency histogram bounds for every usage rollup (api_key, web
# session, MCP tools) so the dashboard can render one bucket legend.
# What a buffer holds while the database does not answer. It drops the rest.
MAX_HELD_EVENTS = 5_000

LATENCY_BUCKET_BOUNDS_MS = (25, 50, 100, 250, 500, 1000, 2000, 5000, 10000)


# The route of a request that matches none. Its path is any text that the caller
# likes, and each path would add a row to the usage tables.
UNMATCHED_ROUTE = "(unmatched)"
_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
# The largest number that the byte columns of api_request_events hold.
_MAX_BYTES = 2**31 - 1


def _api_route_template() -> str:
    rule = request.url_rule
    return rule.rule if rule is not None and rule.rule else UNMATCHED_ROUTE


def _api_method() -> str:
    """The method, or OTHER, because a client can send any word as one."""
    return request.method if request.method in _METHODS else "OTHER"


def _ip_hash(value: str | None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    secret = os.environ.get("AUTH_SECRET_KEY")
    if not isinstance(secret, str) or not secret.strip():
        return None
    digest = hmac.new(secret.encode("utf-8"), value.strip().encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()


def request_country() -> str | None:
    """Coarse request geo without storing PII.

    Prefers an ISO-3166 alpha-2 country code from a CDN header (uppercase),
    falling back to the Fly edge region that accepted the connection
    (lowercase 3-letter code) — distinguishable from countries by case and
    length. Returns None when neither is present.
    """
    for header in ("CF-IPCountry", "X-Vercel-IP-Country"):
        raw = request.headers.get(header)
        if isinstance(raw, str):
            value = raw.strip().upper()
            if len(value) == 2 and value.isalpha() and value != "XX":
                return value
    region = request.headers.get("Fly-Region")
    if isinstance(region, str):
        value = region.strip().lower()
        if 2 <= len(value) <= 4 and value.isalpha():
            return value
    return None


def _usage_event_sample_rate(status_code: int, *, sample_rate_2xx: float, sample_rate_3xx: float) -> float:
    if status_code == 429:
        # A caller over its limit can send any number of these. The hourly and
        # daily counts hold them, without a row for each.
        return 0.0
    if status_code >= 400:
        return 1.0
    if 300 <= status_code <= 399:
        return sample_rate_3xx
    return sample_rate_2xx


def _init_latency_buckets(bounds: tuple[int, ...]) -> list[int]:
    return [0] * (len(bounds) + 1)


def _latency_bucket_index(bounds: tuple[int, ...], elapsed_ms: int) -> int:
    for idx, bound in enumerate(bounds):
        if elapsed_ms <= bound:
            return idx
    return len(bounds)


def _utc_now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass(frozen=True)
class UsageEvent:
    api_key_id: str
    occurred_at: datetime
    day: date
    hour: datetime
    route: str
    method: str
    status_code: int
    status_class: int
    latency_ms: int
    request_bytes: int
    response_bytes: int
    ip_hash: str | None
    user_agent: str | None
    include_request_event: bool
    country: str | None = None


class AccessContextLike(Protocol):
    tier: str
    api_key_id: str | None


class MockAuthUsageLike(Protocol):
    def record_usage(self, *, api_key_id: str) -> None:
        ...


def build_usage_event(
    *,
    ctx: AccessContextLike,
    response: Response,
    request_ip_address: Callable[[], str | None],
    request_user_agent: Callable[[], str | None],
    sample_rate_2xx: float,
    sample_rate_3xx: float,
) -> UsageEvent | None:
    if ctx.tier != "api_key" or not ctx.api_key_id:
        return None
    if not request.path.startswith("/v1/"):
        return None
    if request.path.startswith("/v1/auth/"):
        return None

    now = _utc_now_naive()
    status_code = int(response.status_code)
    status_class = status_code // 100
    elapsed_ms = 0
    start = getattr(g, "request_start", None)
    if isinstance(start, (int, float)):
        elapsed_ms = max(0, int((time.perf_counter() - start) * 1000))
    req_bytes_int = min(int(request.content_length or 0), _MAX_BYTES)
    resp_bytes_int = min(int(response.content_length or 0), _MAX_BYTES)
    ip_hash = _ip_hash(request_ip_address())
    sample_rate = _usage_event_sample_rate(
        status_code, sample_rate_2xx=sample_rate_2xx, sample_rate_3xx=sample_rate_3xx
    )
    include_request_event = random.random() < sample_rate
    user_agent = request_user_agent()

    return UsageEvent(
        api_key_id=ctx.api_key_id,
        occurred_at=now,
        day=now.date(),
        hour=now.replace(minute=0, second=0, microsecond=0),
        route=_api_route_template(),
        method=_api_method(),
        status_code=status_code,
        status_class=status_class,
        latency_ms=elapsed_ms,
        request_bytes=req_bytes_int,
        response_bytes=resp_bytes_int,
        ip_hash=ip_hash,
        user_agent=user_agent,
        include_request_event=include_request_event,
        country=request_country(),
    )


def _increment_daily_usage(db: Any, model: Any, counts: dict[tuple[str, date], int]) -> None:
    """Serialize all writes for each API key and day until the caller commits.

    Both writers take the daily row first, including on the first request of
    the day. The same transaction can then safely merge hourly histograms
    and first-seen IPs. Order keys consistently across overlapping batches.
    """
    if not counts:
        return
    table = model.__table__
    dialect = db.session.get_bind(mapper=model).dialect.name
    insert = sqlite.insert if dialect == "sqlite" else postgresql.insert
    statement = insert(table).values([
        {"api_key_id": key, "day": day, "count": count}
        for (key, day), count in sorted(counts.items())
    ])
    _ = db.session.execute(statement.on_conflict_do_update(
        index_elements=[table.c.api_key_id, table.c.day],
        set_={"count": table.c.count + statement.excluded.count},
    ))


def _persist_usage_event(
    *,
    event: UsageEvent,
    db: Any,
    ApiUsageDaily: Any,
    ApiUsageHourly: Any,
    ApiUsageDailyIp: Any,
    ApiRequestEvent: Any,
    latency_bucket_bounds: tuple[int, ...],
) -> None:
    try:
        _increment_daily_usage(db, ApiUsageDaily, {(event.api_key_id, event.day): 1})

        hourly = ApiUsageHourly.query.populate_existing().filter_by(
            api_key_id=event.api_key_id,
            hour=event.hour,
            route=event.route,
            method=event.method,
            status_class=event.status_class,
        ).first()
        bucket_index = _latency_bucket_index(latency_bucket_bounds, event.latency_ms)
        if hourly is None:
            buckets = _init_latency_buckets(latency_bucket_bounds)
            buckets[bucket_index] = 1
            hourly = ApiUsageHourly(
                api_key_id=event.api_key_id,
                hour=event.hour,
                route=event.route,
                method=event.method,
                status_class=event.status_class,
                count=1,
                total_ms=event.latency_ms,
                max_ms=event.latency_ms,
                latency_buckets=buckets,
                request_bytes=event.request_bytes,
                response_bytes=event.response_bytes,
            )
            db.session.add(hourly)
        else:
            hourly.count = int(hourly.count) + 1
            hourly.total_ms = int(hourly.total_ms) + event.latency_ms
            hourly.max_ms = max(int(hourly.max_ms), event.latency_ms)
            buckets = hourly.latency_buckets
            if not isinstance(buckets, list) or len(buckets) != len(latency_bucket_bounds) + 1:
                buckets = _init_latency_buckets(latency_bucket_bounds)
            else:
                # Copy before mutating: reassigning the same list object to a
                # JSON column is not detected as a change by SQLAlchemy.
                buckets = list(buckets)
            buckets[bucket_index] = int(buckets[bucket_index]) + 1
            hourly.latency_buckets = buckets
            hourly.request_bytes = int(hourly.request_bytes) + event.request_bytes
            hourly.response_bytes = int(hourly.response_bytes) + event.response_bytes

        if event.ip_hash is not None:
            existing_ip = ApiUsageDailyIp.query.filter_by(
                api_key_id=event.api_key_id, day=event.day, ip_hash=event.ip_hash
            ).first()
            if existing_ip is None:
                db.session.add(
                    ApiUsageDailyIp(
                        api_key_id=event.api_key_id,
                        day=event.day,
                        ip_hash=event.ip_hash,
                        first_seen_at=event.occurred_at,
                        country=event.country,
                    )
                )

        if event.include_request_event:
            db.session.add(
                ApiRequestEvent(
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
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
