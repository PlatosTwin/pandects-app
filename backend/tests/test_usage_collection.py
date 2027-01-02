"""Tests for the usage-data collection paths added for the analytics
dashboard: page views, MCP/web hourly rollups, logout signon events, signup
attribution, coarse geo, and raw-event retention."""

import os
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Barrier
from typing import Any
from unittest.mock import patch

from flask import Response
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError

_USAGE_ENV = {
    "MCP_ZITADEL_CLIENT_ID": "test-zitadel-client-id",
    "MCP_OIDC_ISSUER": "https://pandects-test-zitadel.example.com",
    "MCP_OIDC_AUDIENCE": "https://api.pandects.org/mcp",
    # Exercise the synchronous (unbuffered) rollup path by default so tests
    # observe writes without racing a flush thread.
    "USAGE_LOG_BUFFER_ENABLED": "0",
}
# Set before backend.app is imported: services/side_effects.py reads
# USAGE_LOG_BUFFER_ENABLED once, at import.
os.environ.update(_USAGE_ENV)

from backend.tests.support.app_case import AuthDbTestCase  # noqa: E402
from backend.extensions import db  # noqa: E402
from backend.models import (  # noqa: E402
    ApiKey,
    ApiRequestEvent,
    ApiUsageDaily,
    ApiUsageDailyIp,
    ApiUsageHourly,
    AuthSignonEvent,
    AuthSignupAttribution,
    AuthUser,
    McpUsageHourly,
    PageView,
    WebUsageHourly,
)
from backend.auth.legal_runtime import record_signon_event  # noqa: E402
from backend.auth.mcp_oauth_runtime import access_token_claims  # noqa: E402
from backend.auth.mcp_runtime import McpPrincipal, _claim_client_id  # noqa: E402
from backend.auth.session_runtime import AccessContext, issue_session_token  # noqa: E402
import backend.services.usage_rollups as usage_rollups  # noqa: E402
from backend.services import side_effects  # noqa: E402
from backend.services.usage import (  # noqa: E402
    LATENCY_BUCKET_BOUNDS_MS,
    HourlyAggregate,
    HourlyRollupBuffer,
    UsageBuffer,
    UsageEvent,
    _commit_rollup_pending,
    _init_latency_buckets,
    _persist_usage_event,
    record_mcp_tool_usage,
    record_web_session_usage,
    request_country,
)


class UsageCollectionTests(AuthDbTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch.dict(os.environ, _USAGE_ENV))
        # Page views are written at once, not by the background thread.
        self.enterContext(patch.object(side_effects, "ASYNC_SIDE_EFFECTS_ENABLED", False))

    def _create_user(self, *, verified: bool = True) -> str:
        with self.app.app_context():
            user = AuthUser()
            user.email = f"user-{uuid.uuid4().hex[:10]}@example.com"
            if verified:
                user.email_verified_at = datetime.utcnow()
            db.session.add(user)
            db.session.commit()
            return user.id

    # ── page views ─────────────────────────────────────────────────────

    def test_page_view_recorded_anonymously(self) -> None:
        client = self.app.test_client()
        res = client.post(
            "/v1/page-views",
            json={"path": "/search?q=mae", "referrer": "https://news.example.com/x"},
            headers={"Fly-Region": "iad"},
        )
        self.assertEqual(res.status_code, 204)
        with self.app.app_context():
            rows = PageView.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].path, "/search?q=mae")
            self.assertIsNone(rows[0].user_id)
            self.assertEqual(rows[0].referrer, "https://news.example.com/x")
            self.assertEqual(rows[0].country, "iad")

    def test_page_view_rejects_bad_paths_silently(self) -> None:
        client = self.app.test_client()
        for payload in (
            {"path": "https://evil.example.com"},
            {"path": "//protocol-relative"},
            {"path": 42},
            {},
            None,
        ):
            res = client.post("/v1/page-views", json=payload)
            self.assertEqual(res.status_code, 204)
        with self.app.app_context():
            self.assertEqual(PageView.query.count(), 0)

    def test_page_view_is_csrf_exempt_with_session_cookie(self) -> None:
        client = self.app.test_client()
        client.set_cookie("pdcts_session", "some-session-token")
        res = client.post("/v1/page-views", json={"path": "/dashboard"})
        self.assertEqual(res.status_code, 204)

    def test_page_view_strips_controls_and_requires_http_referrer(self) -> None:
        client = self.app.test_client()
        res = client.post(
            "/v1/page-views",
            json={"path": "/a\x00b\x1fc", "referrer": "javascript:alert(1)"},
        )
        self.assertEqual(res.status_code, 204)
        with self.app.app_context():
            rows = PageView.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].path, "/abc")
            self.assertIsNone(rows[0].referrer)

    # ── MCP tool-call rollups ───────────────────────────────────────────

    def test_mcp_tool_usage_rolls_up_by_user_client_tool_status(self) -> None:
        user_id = self._create_user()
        with self.app.test_request_context("/mcp", method="POST"):
            record_mcp_tool_usage(
                user_id=user_id,
                client_id="client-abc",
                tool_name="search_sections",
                outcome="ok",
                error_category=None,
                latency_ms=120,
                request_bytes=300,
            )
            record_mcp_tool_usage(
                user_id=user_id,
                client_id="client-abc",
                tool_name="search_sections",
                outcome="ok",
                error_category=None,
                latency_ms=80,
                request_bytes=200,
            )
            record_mcp_tool_usage(
                user_id=user_id,
                client_id=None,
                tool_name="search_sections",
                outcome="error",
                error_category="validation",
                latency_ms=5,
            )
        with self.app.app_context():
            rows = McpUsageHourly.query.order_by(McpUsageHourly.status).all()
            self.assertEqual(len(rows), 2)
            ok_row = next(r for r in rows if r.status == "ok")
            self.assertEqual(ok_row.count, 2)
            self.assertEqual(ok_row.client_id, "client-abc")
            self.assertEqual(ok_row.total_ms, 200)
            self.assertEqual(ok_row.max_ms, 120)
            self.assertEqual(ok_row.request_bytes, 500)
            self.assertEqual(sum(ok_row.latency_buckets), 2)
            err_row = next(r for r in rows if r.status == "validation")
            self.assertEqual(err_row.count, 1)
            self.assertEqual(err_row.client_id, "")

    def test_mcp_tools_call_dispatch_persists_usage_row(self) -> None:
        """End-to-end wiring: an authenticated POST /mcp tools/call must leave
        a mcp_usage_hourly row via the g.mcp_principal stash, even when the
        tool name is unknown. The row does not take the name that the caller made up."""
        user_id = self._create_user()
        principal = McpPrincipal(
            access_context=AccessContext(tier="mcp", user_id=user_id),
            scopes=frozenset(),
            issuer="https://test-issuer",
            subject=user_id,
            user_id=user_id,
            client_id="client-e2e",
        )
        client = self.app.test_client()
        with patch(
            "backend.mcp.routes.authenticate_mcp_request", return_value=principal
        ):
            res = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "definitely_not_a_tool", "arguments": {}},
                },
            )
        self.assertEqual(res.status_code, 200)
        with self.app.app_context():
            rows = McpUsageHourly.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].user_id, user_id)
            self.assertEqual(rows[0].client_id, "client-e2e")
            self.assertEqual(rows[0].tool_name, "unknown_tool")
            self.assertEqual(rows[0].status, "unknown_tool")
            self.assertEqual(rows[0].count, 1)

    # ── web session rollups ─────────────────────────────────────────────

    def test_after_request_hook_records_web_usage_end_to_end(self) -> None:
        """The web rollup must be wired into the real after_request hook, not
        just callable: a session-authenticated /v1 request (here a 404) must
        leave a web_usage_hourly row."""
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        user_id = self._create_user()
        with self.app.test_request_context("/"):
            token = issue_session_token(user_id)
        client = self.app.test_client()
        res = client.get(
            "/v1/route-that-does-not-exist",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 404)
        with self.app.app_context():
            rows = WebUsageHourly.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].user_id, user_id)
            self.assertEqual(rows[0].route, "(unmatched)")
            self.assertEqual(rows[0].status_class, 4)

    def test_web_session_usage_recorded_for_user_tier(self) -> None:
        user_id = self._create_user()
        with self.app.test_request_context("/v1/agreements", method="GET"):
            from flask import Response as FlaskResponse

            ctx = AccessContext(tier="user", user_id=user_id)
            record_web_session_usage(
                ctx=ctx,
                response=FlaskResponse("[]", status=200),
            )
        with self.app.app_context():
            rows = WebUsageHourly.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].user_id, user_id)
            self.assertEqual(rows[0].route, "/v1/agreements")
            self.assertEqual(rows[0].method, "GET")
            self.assertEqual(rows[0].status_class, 2)
            self.assertEqual(rows[0].count, 1)

    def test_web_session_usage_skips_other_tiers_and_paths(self) -> None:
        user_id = self._create_user()
        from flask import Response as FlaskResponse

        cases = (
            ("/v1/agreements", AccessContext(tier="api_key", api_key_id="k1")),
            ("/v1/agreements", AccessContext(tier="anonymous")),
            ("/v1/auth/me", AccessContext(tier="user", user_id=user_id)),
            ("/v1/page-views", AccessContext(tier="user", user_id=user_id)),
            ("/healthz", AccessContext(tier="user", user_id=user_id)),
        )
        for path, ctx in cases:
            with self.app.test_request_context(path, method="GET"):
                record_web_session_usage(
                    ctx=ctx,
                    response=FlaskResponse("", status=200),
                )
        with self.app.app_context():
            self.assertEqual(WebUsageHourly.query.count(), 0)

    # ── rollup buffer ───────────────────────────────────────────────────

    def test_hourly_rollup_buffer_flushes_and_upserts(self) -> None:
        user_id = self._create_user()
        buffer = HourlyRollupBuffer(
            app=self.app,
            db=db,
            model=McpUsageHourly,
            key_columns=("user_id", "client_id", "hour", "tool_name", "status"),
            latency_bucket_bounds=LATENCY_BUCKET_BOUNDS_MS,
            flush_interval_seconds=3600,
            max_pending_events=10_000,
            thread_name="test-rollup-buffer",
        )
        try:
            hour = datetime(2026, 7, 19, 10, 0, 0)
            key = (user_id, "c1", hour, "get_agreement", "ok")
            buffer.record(key=key, latency_ms=40, request_bytes=10)
            buffer.record(key=key, latency_ms=60, request_bytes=20)
            buffer.flush()
            buffer.record(key=key, latency_ms=100, request_bytes=5)
            buffer.flush()
        finally:
            buffer.stop()
        with self.app.app_context():
            rows = McpUsageHourly.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].count, 3)
            self.assertEqual(rows[0].total_ms, 200)
            self.assertEqual(rows[0].max_ms, 100)
            self.assertEqual(rows[0].request_bytes, 35)
            self.assertEqual(sum(rows[0].latency_buckets), 3)

    def test_an_absurd_content_length_does_not_lose_the_other_rows(self) -> None:
        normal, absurd = self._create_user(), self._create_user()
        buffered = {"USAGE_LOG_BUFFER_ENABLED": "1", "USAGE_LOG_BUFFER_FLUSH_SECONDS": "3600"}
        with patch.dict(os.environ, buffered):
            for user_id, length in ((normal, 12), (absurd, 10**19)):
                with self.app.test_request_context(
                    "/v1/sections", environ_overrides={"CONTENT_LENGTH": str(length)}
                ):
                    record_web_session_usage(
                        ctx=AccessContext(tier="user", user_id=user_id), response=Response()
                    )
            buffer = self.app.extensions.pop("web_usage_buffer")
            buffer.flush()
            buffer.stop()
        with self.app.app_context():
            stored = {row.user_id: row.request_bytes for row in WebUsageHourly.query.all()}
        self.assertEqual(stored, {normal: 12, absurd: 2**31 - 1})

    def test_rollup_failures_log_under_the_usage_module_logger(self) -> None:
        ctx = AccessContext(tier="user", user_id="u1")
        failing = patch.object(
            usage_rollups, "_record_hourly_rollup", side_effect=RuntimeError("boom")
        )
        with (
            self.app.test_request_context("/v1/sections"),
            failing,
            self.assertLogs(level="ERROR") as logs,
        ):
            record_mcp_tool_usage(
                user_id="u1",
                client_id=None,
                tool_name="search_sections",
                outcome="ok",
                error_category=None,
                latency_ms=1,
            )
            record_web_session_usage(ctx=ctx, response=Response())
        self.assertEqual(
            [(r.name, r.getMessage()) for r in logs.records],
            [
                ("backend.services.usage", "mcp_usage_rollup_failed"),
                ("backend.services.usage", "web_usage_rollup_failed"),
            ],
        )

    def test_rollup_commit_retries_after_concurrent_insert_race(self) -> None:
        """If another worker wins the INSERT race, the losing flush must
        retry and merge instead of dropping its snapshot."""
        user_id = self._create_user()
        hour = datetime(2026, 7, 19, 11, 0, 0)
        key = (user_id, "c1", hour, "get_agreement", "ok")
        buckets = _init_latency_buckets(LATENCY_BUCKET_BOUNDS_MS)
        buckets[0] = 1
        pending = {
            key: HourlyAggregate(
                count=1,
                total_ms=10,
                max_ms=10,
                buckets=buckets,
                request_bytes=0,
                response_bytes=0,
            )
        }
        real_flush = usage_rollups._flush_rollup_rows
        calls = {"n": 0}

        def racing_flush(**kwargs) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise IntegrityError("INSERT", None, Exception("duplicate key"))
            real_flush(**kwargs)

        with self.app.app_context():
            with patch.object(usage_rollups, "_flush_rollup_rows", racing_flush):
                _commit_rollup_pending(
                    db=db,
                    model=McpUsageHourly,
                    key_columns=(
                        "user_id",
                        "client_id",
                        "hour",
                        "tool_name",
                        "status",
                    ),
                    pending=pending,
                )
            rows = McpUsageHourly.query.all()
            self.assertEqual(calls["n"], 2)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].count, 1)

    # ── logout signon events ────────────────────────────────────────────

    def test_logout_records_signon_event(self) -> None:
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        user_id = self._create_user()
        from backend.auth.session_runtime import issue_session_token

        with self.app.test_request_context("/"):
            token = issue_session_token(user_id)
        client = self.app.test_client()
        res = client.post(
            "/v1/auth/logout", headers={"Authorization": f"Bearer {token}"}
        )
        self.assertEqual(res.status_code, 200)
        with self.app.app_context():
            events = AuthSignonEvent.query.filter_by(action="logout").all()
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].user_id, user_id)
            self.assertEqual(events[0].provider, "session")

    # ── signup attribution ──────────────────────────────────────────────

    def test_register_signon_event_captures_attribution_cookie(self) -> None:
        user_id = self._create_user()
        cookie_value = (
            "%7B%22s%22%3A%22newsletter%22%2C%22m%22%3A%22email%22%2C"
            "%22r%22%3A%22https%3A%2F%2Fnews.example.com%2Fpost%22%2C"
            "%22l%22%3A%22%2Fpricing%22%7D"
        )
        with self.app.test_request_context(
            "/v1/auth/register",
            method="POST",
            headers={"Cookie": f"pdcts_attr={cookie_value}"},
        ):
            record_signon_event(user_id=user_id, provider="zitadel", action="register")
            db.session.commit()
        with self.app.app_context():
            rows = AuthSignupAttribution.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].user_id, user_id)
            self.assertEqual(rows[0].utm_source, "newsletter")
            self.assertEqual(rows[0].utm_medium, "email")
            self.assertEqual(rows[0].referrer, "https://news.example.com/post")
            self.assertEqual(rows[0].landing_path, "/pricing")

    def test_register_without_attribution_cookie_records_nothing(self) -> None:
        user_id = self._create_user()
        with self.app.test_request_context("/v1/auth/register", method="POST"):
            record_signon_event(user_id=user_id, provider="zitadel", action="register")
            db.session.commit()
        with self.app.app_context():
            self.assertEqual(AuthSignupAttribution.query.count(), 0)

    def test_login_action_does_not_capture_attribution(self) -> None:
        user_id = self._create_user()
        with self.app.test_request_context(
            "/v1/auth/login",
            method="POST",
            headers={"Cookie": "pdcts_attr=%7B%22s%22%3A%22x%22%7D"},
        ):
            record_signon_event(user_id=user_id, provider="zitadel", action="login")
            db.session.commit()
        with self.app.app_context():
            self.assertEqual(AuthSignupAttribution.query.count(), 0)

    # ── coarse geo ──────────────────────────────────────────────────────

    def test_request_country_prefers_cdn_header_over_fly_region(self) -> None:
        with self.app.test_request_context(
            "/", headers={"CF-IPCountry": "de", "Fly-Region": "fra"}
        ):
            self.assertEqual(request_country(), "DE")
        with self.app.test_request_context("/", headers={"Fly-Region": "FRA"}):
            self.assertEqual(request_country(), "fra")
        with self.app.test_request_context("/", headers={"CF-IPCountry": "XX"}):
            self.assertIsNone(request_country())
        with self.app.test_request_context("/"):
            self.assertIsNone(request_country())

    def test_concurrent_api_usage_writers_preserve_the_whole_batch(self) -> None:
        user_id = self._create_user()
        with self.app.app_context():
            key = ApiKey()
            key.user_id = user_id
            key.prefix = "pdcts_concurrent"
            key.key_hash = "hash"
            db.session.add(key)
            db.session.commit()
            key_id = key.id
            engine = db.engines["auth"]

        models: dict[str, Any] = dict(
            db=db,
            ApiUsageDaily=ApiUsageDaily,
            ApiUsageHourly=ApiUsageHourly,
            ApiUsageDailyIp=ApiUsageDailyIp,
            ApiRequestEvent=ApiRequestEvent,
            latency_bucket_bounds=LATENCY_BUCKET_BOUNDS_MS,
        )
        buffers = [
            UsageBuffer(app=self.app, flush_interval_seconds=3600, max_pending_events=1000, **models)
            for _ in range(2)
        ]
        for buffer in buffers:
            self.addCleanup(buffer._thread.join, 5)
            self.addCleanup(buffer.stop)

        def request(hour: datetime, latency: int) -> UsageEvent:
            return UsageEvent(
                api_key_id=key_id, day=hour.date(), hour=hour, occurred_at=hour,
                route="/v1/agreements", method="GET", status_code=200, status_class=2,
                latency_ms=latency, request_bytes=3, response_bytes=7,
                ip_hash="shared", user_agent=None, include_request_event=True,
            )

        # Synchronize the two readers if a read-before-write path is reintroduced.
        start = Barrier(2, timeout=10)
        readers = Barrier(2, timeout=10)

        def after_execute(_conn: Any, _cursor: Any, sql: str, *_args: Any) -> None:
            if sql.startswith("SELECT") and "FROM api_usage_daily " in sql:
                _ = readers.wait()

        def write(worker: int, hour: datetime, count: int) -> None:
            item = request(hour, 20 if worker == 0 else 60)
            _ = start.wait()
            if count == 1:
                with self.app.app_context():
                    _persist_usage_event(event=item, **models)
            else:
                for _ in range(count):
                    buffers[worker].enqueue(item)
                buffers[worker].flush()

        with ThreadPoolExecutor(max_workers=2) as pool:
            for day, (initial, left, right) in enumerate(((10, 3, 5), (0, 1, 4), (0, 1, 1)), start=1):
                hour = datetime(2026, 1, day)
                for _ in range(initial):
                    buffers[0].enqueue(request(hour, 20))
                buffers[0].flush()
                event.listen(engine, "after_cursor_execute", after_execute)
                try:
                    a = pool.submit(write, 0, hour, left)
                    b = pool.submit(write, 1, hour, right)
                    a.result()
                    b.result()
                finally:
                    event.remove(engine, "after_cursor_execute", after_execute)
                total = initial + left + right
                with self.app.app_context():
                    self.assertEqual(ApiUsageDaily.query.filter_by(day=hour.date()).one().count, total)
                    row = ApiUsageHourly.query.filter_by(hour=hour).one()
                    self.assertEqual(row.count, total)
                    self.assertEqual(row.total_ms, (initial + left) * 20 + right * 60)
                    self.assertEqual(row.max_ms, 60)
                    self.assertEqual(row.latency_buckets[:3], [initial + left, 0, right])
                    self.assertEqual((row.request_bytes, row.response_bytes), (total * 3, total * 7))
                    self.assertEqual(ApiUsageDailyIp.query.filter_by(day=hour.date()).count(), 1)
                    self.assertEqual(ApiRequestEvent.query.filter_by(occurred_at=hour).count(), total)

    # ── raw event retention ─────────────────────────────────────────────

    def test_usage_buffer_prunes_old_request_events(self) -> None:
        user_id = self._create_user()
        with self.app.app_context():
            key = ApiKey()
            key.user_id = user_id
            key.prefix = "pdcts_prunetest"
            key.key_hash = "hash"
            db.session.add(key)
            db.session.commit()
            key_id = key.id
            old_event = ApiRequestEvent()
            old_event.api_key_id = key_id
            old_event.occurred_at = datetime.utcnow() - timedelta(days=400)
            old_event.route = "/v1/agreements"
            old_event.method = "GET"
            old_event.status_code = 200
            old_event.status_class = 2
            old_event.latency_ms = 10
            fresh_event = ApiRequestEvent()
            fresh_event.api_key_id = key_id
            fresh_event.occurred_at = datetime.utcnow()
            fresh_event.route = "/v1/agreements"
            fresh_event.method = "GET"
            fresh_event.status_code = 200
            fresh_event.status_class = 2
            fresh_event.latency_ms = 10
            db.session.add_all([old_event, fresh_event])
            db.session.commit()

        buffer = UsageBuffer(
            app=self.app,
            db=db,
            ApiUsageDaily=ApiUsageDaily,
            ApiUsageHourly=ApiUsageHourly,
            ApiUsageDailyIp=ApiUsageDailyIp,
            ApiRequestEvent=ApiRequestEvent,
            latency_bucket_bounds=LATENCY_BUCKET_BOUNDS_MS,
            flush_interval_seconds=3600,
            max_pending_events=10_000,
            request_event_retention_days=180,
        )
        try:
            buffer._last_prune = 0.0  # prune clock starts at boot; force due
            with self.app.app_context():
                buffer._prune_request_events_if_due()
            with self.app.app_context():
                remaining = ApiRequestEvent.query.all()
                self.assertEqual(len(remaining), 1)
                self.assertGreater(
                    remaining[0].occurred_at,
                    datetime.utcnow() - timedelta(days=2),
                )
        finally:
            buffer.stop()

    # ── access-token client claim ───────────────────────────────────────

    def test_access_token_claims_include_client_id(self) -> None:
        claims = access_token_claims(
            subject="user-1",
            audience="https://api.pandects.org/mcp",
            scope="agreements:read",
            token_id="jti-1",
            client_id="client-xyz",
        )
        self.assertEqual(claims.get("client_id"), "client-xyz")
        self.assertEqual(_claim_client_id(claims), "client-xyz")
        legacy = access_token_claims(
            subject="user-1",
            audience="https://api.pandects.org/mcp",
            scope="agreements:read",
            token_id="jti-2",
        )
        self.assertNotIn("client_id", legacy)
        self.assertIsNone(_claim_client_id(legacy))
        self.assertEqual(_claim_client_id({"azp": "zitadel-app"}), "zitadel-app")



if __name__ == "__main__":
    unittest.main()
