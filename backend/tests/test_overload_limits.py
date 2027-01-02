"""A slow or silent service, or a flood of requests, leaves the rest of the site working."""

from __future__ import annotations

import socket
import time
import unittest
from collections.abc import Callable
from datetime import timedelta
from threading import Barrier, Event, Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import jwt
from botocore.exceptions import ReadTimeoutError
from flask import Response, g
from marshmallow import ValidationError

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
from backend.auth import mcp_runtime, oauth_runtime, provider_calls
from backend.auth.session_runtime import AccessContext
from backend.core import fulltext_slots
from backend.core.caching import clear_all_ttl_caches, ttl_cached
from backend.core.config import ConnectPause
from backend.core.runtime_utils import utc_now
from backend.extensions import db
from backend.models import AuthOAuthClient, PageView
from backend.routes import telemetry
from backend.routes.auth import mcp_oauth
from backend.schemas.tax_clauses import TaxClausesArgsSchema
from backend.services import dumps, sections_service, side_effects, usage_buffer
from backend.services.tax_clauses_service import _ClauseCounts, run_tax_clauses
from backend.services.usage_events import UNMATCHED_ROUTE, build_usage_event
from backend.tests.support.app_case import AuthDbTestCase
from backend.tests.test_fulltext_slots import _FakeEngine
from backend.tests.test_sections_text_search import (
    _CTX,
    _chained_query,
    _parsed_args,
    _service_deps,
    _statement_timeout,
)

_REGISTER = "/v1/auth/oauth/register"


class UsageFloodTests(AuthDbTestCase):
    def _event(self, path: str, status: int, method: str = "GET") -> Any:
        with self.app.test_request_context(path, method=method):
            return build_usage_event(
                ctx=AccessContext(tier="api_key", user_id="u", api_key_id="k"),
                response=Response("", status=status),
                request_ip_address=lambda: None,
                request_user_agent=lambda: None,
                sample_rate_2xx=1.0,
                sample_rate_3xx=1.0,
            )

    def _buffer(self) -> usage_buffer.UsageBuffer:
        buffer = usage_buffer.UsageBuffer(
            app=self.app,
            db=MagicMock(),
            ApiUsageDaily=MagicMock(),
            ApiUsageHourly=MagicMock(),
            ApiUsageDailyIp=MagicMock(),
            ApiRequestEvent=MagicMock(),
            latency_bucket_bounds=(10,),
            flush_interval_seconds=3600,
            max_pending_events=1,
        )
        self.addCleanup(buffer.stop)
        return buffer

    def test_text_that_a_caller_makes_up_is_not_stored(self) -> None:
        event = self._event("/v1/a%00b", 404, method="MADEUPMETHOD")
        self.assertEqual((event.route, event.method), (UNMATCHED_ROUTE, "OTHER"))
        self.assertEqual(self._event("/v1/agreements", 200).route, "/v1/agreements")

    def test_a_refused_request_adds_no_row_of_its_own(self) -> None:
        self.assertFalse(self._event("/v1/agreements", 429).include_request_event)
        self.assertTrue(self._event("/v1/agreements", 404).include_request_event)

    def test_no_error_ends_the_writer(self) -> None:
        buffer = self._buffer()
        written = Event()
        with patch.object(usage_buffer, "_increment_daily_usage", side_effect=ValueError("NUL")) as write:
            with self.assertLogs("backend.services.usage_buffer", "WARNING"):
                buffer.enqueue(self._event("/v1/agreements", 200))
                deadline = time.monotonic() + 5
                while write.call_count < 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                buffer._thread.join(0.1)
            write.side_effect = lambda *_args: written.set()
            buffer.enqueue(self._event("/v1/agreements", 200))
            self.assertTrue(written.wait(5))

    def test_a_buffer_that_cannot_write_stays_small(self) -> None:
        with patch.object(usage_buffer, "MAX_HELD_EVENTS", 3):
            buffer = self._buffer()
            with patch.object(buffer, "flush"):
                for _ in range(10):
                    buffer.enqueue(self._event("/v1/agreements", 404))
            self.assertEqual(len(buffer._pending_events), 3)


class SilentServerTests(AuthDbTestCase):
    def setUp(self) -> None:
        super().setUp()
        clear_all_ttl_caches()
        self.addCleanup(clear_all_ttl_caches)

    def test_one_request_asks_a_silent_server_and_the_others_go_on(self) -> None:
        asked, answer, calls = Event(), Event(), []

        @ttl_cached(60, retry_none_after=30, wait_for_refresh=0.05)
        def read() -> str | None:
            calls.append(1)
            asked.set()
            _ = answer.wait(5)
            return "new"

        first = Thread(target=read)
        first.start()
        self.assertTrue(asked.wait(5))
        with patch("backend.core.caching.FIRST_VALUE_WAIT_SECONDS", 0.05):
            self.assertIsNone(read())
        answer.set()
        first.join(5)
        self.assertEqual((read(), len(calls)), ("new", 1))

    def test_an_error_lets_the_next_request_ask(self) -> None:
        calls: list[int] = []

        @ttl_cached(60, wait_for_refresh=0.05)
        def read() -> str:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("broken")
            return "value"

        with self.assertRaises(RuntimeError):
            _ = read()
        self.assertEqual(read(), "value")

    def test_a_failure_counts_from_its_end(self) -> None:
        clock = [0.0]
        calls: list[int] = []

        @ttl_cached(10, retry_none_after=60)
        def read() -> str | None:
            calls.append(1)
            clock[0] += 120
            return None

        with patch("backend.core.caching.time.time", side_effect=lambda: clock[0]):
            self.assertEqual((read(), read()), (None, None))
        self.assertEqual(len(calls), 1)

    def test_the_health_check_does_not_wait_for_the_bulk_host(self) -> None:
        with patch.object(dumps, "fetch_latest_dump_version", return_value=None) as read:
            self.assertEqual(self.client.get("/healthz").status_code, 200)
            read.assert_not_called()
            _ = self.client.get("/v1/made-up")
            read.assert_called_once()

    def test_a_silent_r2_is_not_asked_for_every_manifest(self) -> None:
        names = [f"dumps/db_dump_2026-0{month}-01.sql.gz.manifest.json" for month in range(1, 6)]
        client = MagicMock()
        client.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": name, "ETag": name} for name in names]}
        ]
        client.get_object.side_effect = ReadTimeoutError(endpoint_url="https://r2.example.com")
        deps: Any = SimpleNamespace(client=client, R2_BUCKET_NAME="b", PUBLIC_BULK_BASE_URL="https://b.example.com")
        with self.assertLogs("backend.services.dumps", "WARNING"):
            self.assertIsNone(dumps.dump_list_cached(deps))
        self.assertEqual(client.get_object.call_count, 1)

    def test_a_silent_provider_holds_two_threads(self) -> None:
        held, answer = [Event(), Event()], Event()
        waiting = iter(held)

        def silent(*_args: object, **_kwargs: object) -> bytes:
            next(waiting).set()
            _ = answer.wait(5)
            return b"{}"

        def call() -> None:
            with self.app.app_context():
                _ = oauth_runtime.oauth_fetch_json("https://id.example.com/")

        with (
            patch.object(oauth_runtime, "_urlopen_read_bytes", silent),
            patch.object(provider_calls, "PROVIDER_TURN_SECONDS", 0.05),
        ):
            threads = [Thread(target=call) for _ in held]
            for thread in threads:
                thread.start()
            self.assertTrue(all(event.wait(5) for event in held))
            with self.assertRaises(provider_calls.ProviderBusy):
                call()
            answer.set()
            for thread in threads:
                thread.join(5)
        with patch.object(oauth_runtime, "_urlopen_read_bytes", return_value=b"{}"):
            call()

    def test_a_failed_connection_makes_the_next_ones_fail_at_once(self) -> None:
        class DriverError(Exception):
            pass

        dialect = MagicMock()
        dialect.loaded_dbapi.OperationalError = DriverError
        dialect.connect.side_effect = DriverError("timeout expired")
        pause = ConnectPause()
        with patch("backend.core.config.time.monotonic", return_value=100.0) as clock:
            for _ in range(3):
                with self.assertRaises(DriverError):
                    pause.connect(dialect, None, (), {})
            self.assertEqual(dialect.connect.call_count, 1)
            clock.return_value = 105.0
            dialect.connect.side_effect = None
            self.assertIs(pause.connect(dialect, None, (), {}), dialect.connect.return_value)


class SigningKeyTests(unittest.TestCase):
    def test_a_failed_download_of_the_keys_is_not_repeated_at_once(self) -> None:
        with socket.socket() as silent:
            silent.bind(("127.0.0.1", 0))
            silent.listen(5)
            url = f"http://127.0.0.1:{silent.getsockname()[1]}/keys"
            token = jwt.encode({"sub": "x"}, "k" * 32, algorithm="HS256", headers={"kid": "k"})
            with (
                patch.object(mcp_runtime, "mcp_jwks_url", return_value=url),
                patch.object(mcp_runtime, "_mcp_jwk_client", None),
                patch.object(mcp_runtime, "_KEY_SET_TIMEOUT_SECONDS", 0.2),
            ):
                started = time.monotonic()
                for _ in range(10):
                    with self.assertRaises(RuntimeError):
                        _ = mcp_runtime.signing_key_from_token(token)
                self.assertLess(time.monotonic() - started, 1.0)


class PageViewTests(AuthDbTestCase):
    def _post(self, payload: dict[str, object]) -> None:
        self.assertEqual(self.client.post("/v1/page-views", json=payload).status_code, 204)

    def test_a_visit_does_not_wait_for_the_database(self) -> None:
        runner = MagicMock()
        with patch.object(telemetry, "page_view_runner", return_value=runner):
            self._post({"path": "/search"})
        with self.app.app_context():
            self.assertEqual(PageView.query.count(), 0)
            runner.enqueue.call_args.args[0]()
            self.assertEqual([view.path for view in PageView.query.all()], ["/search"])

    def test_a_flood_stores_a_limited_number_of_short_rows(self) -> None:
        with (
            patch.object(side_effects, "ASYNC_SIDE_EFFECTS_ENABLED", False),
            patch.object(telemetry, "MAX_PAGE_VIEWS_PER_DAY", 2),
            patch.object(telemetry, "daily_page_views", telemetry._DailyLimit()),
            self.assertLogs("backend.routes.telemetry", "WARNING"),
        ):
            for _ in range(4):
                self._post({"path": "/a\U0001f43c\ud800b" + "c" * 600})
        with self.app.app_context():
            paths = [view.path for view in PageView.query.all()]
        self.assertEqual(paths, [("/ab" + "c" * 600)[:512]] * 2)


class ClientRegistrationTests(AuthDbTestCase):
    def _register(self, redirect_uris: list[str]) -> int:
        return self.client.post(
            _REGISTER,
            json={"client_name": "App", "redirect_uris": redirect_uris, "token_endpoint_auth_method": "none"},
        ).status_code

    def test_the_addresses_of_one_client_are_small(self) -> None:
        self.assertEqual(self._register(["https://app.example.com/\U0001f43c"]), 400)
        self.assertEqual(self._register([f"https://app.example.com/{i}{'a' * 1900}" for i in range(5)]), 400)
        self.assertEqual(self._register([f"https://app.example.com/{i}{'a' * 1900}" for i in range(4)]), 201)

    def test_many_unused_clients_go_after_an_hour(self) -> None:
        for limit, kept in ((10, True), (0, False)):
            with self.app.app_context():
                db.session.add(
                    AuthOAuthClient(
                        client_id=f"old-{limit}",
                        redirect_uris=[],
                        grant_types=[],
                        response_types=[],
                        created_at=utc_now() - timedelta(hours=2),
                    )
                )
                db.session.commit()
            with patch.object(mcp_oauth, "_DCR_MAX_UNUSED_CLIENTS", limit):
                self.assertEqual(self._register(["https://app.example.com/"]), 201)
            with self.app.app_context():
                self.assertEqual(db.session.get(AuthOAuthClient, f"old-{limit}") is not None, kept)


class SortLimitTests(AuthDbTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(fulltext_slots.slow_searches.reset)

    def test_only_a_section_page_without_an_index_takes_a_slot(self) -> None:
        deals: dict[str, object] = {"deal_type": ["merger"]}
        for args, names in (
            ({}, 0), ({"sort_by": "target"}, 1), ({"sort_by": "acquirer"}, 1),
            # The date index serves the order by year, at any depth, unless the search has a deal filter.
            ({"page": 1001}, 0), ({**deals, "page": 100}, 0), ({**deals, "page": 101}, 1),
            ({**deals, "page": 101, "agreement_uuid": "a1"}, 0),
        ):
            with self.subTest(args=args):
                query = _chained_query()
                query.all.return_value = []
                deps = _service_deps(query)
                engine: Any = _FakeEngine(set())
                engine.url = "mariadb://db.invalid/pdx"
                deps.db.engine = engine
                with patch.object(sections_service, "known_release_counts", return_value=None):
                    _ = sections_service.run_sections(deps, ctx=_CTX, parsed_args=_parsed_args(page_size=10, **args))
                self.assertEqual(len(engine.conns), names)
                query.execution_options.assert_any_call(max_statement_time=20)

    def test_a_limited_search_looks_up_hidden_agreements_in_its_slot(self) -> None:
        for args in ({"text_query": "escrow"}, {"sort_by": "target"}):
            with self.subTest(args=args):
                deps = _service_deps(_chained_query())
                deps.db.engine = _FakeEngine(set())
                held: list[int] = []

                def hidden(*_args: object, held: list[int] = held, engine: Any = deps.db.engine) -> tuple[str, ...]:
                    held.append(len(engine.held))
                    return ()

                with patch.object(sections_service, "excluded_agreement_uuids", side_effect=hidden):
                    _ = sections_service.run_sections(deps, ctx=_CTX, parsed_args=_parsed_args(**args))
                self.assertEqual(held[0], 1)

    def test_a_busy_sort_says_so(self) -> None:
        engine = _FakeEngine({"pandects:default:sort:0"})
        with patch.object(fulltext_slots, "FULLTEXT_SLOT_WAIT_SECONDS", 0):
            with self.assertRaises(fulltext_slots.FulltextSearchBusy) as caught:
                with fulltext_slots.sort_slot(engine):
                    self.fail("sorted beside another sort")
            self.assertEqual(caught.exception.description, fulltext_slots.SORT_BUSY_MESSAGE)
            for other in (fulltext_slots.fulltext_slot, fulltext_slots.deep_page_slot):
                with other(engine):
                    pass

    def test_pages_far_back_wait_only_for_each_other(self) -> None:
        engine = _FakeEngine(set())
        with patch.object(fulltext_slots, "FULLTEXT_SLOT_WAIT_SECONDS", 0), fulltext_slots.deep_page_slot(engine):
            with self.assertRaises(fulltext_slots.FulltextSearchBusy) as caught:
                with fulltext_slots.deep_page_slot(engine):
                    self.fail("read two pages far back at once")
            self.assertNotIn("year", caught.exception.description)
            for other in (fulltext_slots.fulltext_slot, fulltext_slots.sort_slot):
                with other(engine):
                    pass

    @staticmethod
    def _search_tax_clauses(args: dict[str, object], query: Any, count: Callable[[_FakeEngine], Any]) -> None:
        """Run the search on ``query``. ``count`` stands in for the totals after the page."""
        for name in ("join", "filter", "order_by", "offset", "limit", "execution_options", "correlate"):
            getattr(query, name).return_value = query
        deps = MagicMock()
        deps.db.session.query.return_value = query
        deps.db.engine = _FakeEngine(set())
        service = "backend.services.tax_clauses_service"
        with (
            patch(f"{service}.apply_agreement_filters", return_value=query),
            patch(f"{service}.clause_section_join_condition"),
            patch(f"{service}.and_"),
            patch(f"{service}.agreement_is_public_eligible_expr"),
            patch(f"{service}.asc"),
            patch(f"{service}.desc"),
            patch(f"{service}._count_clauses", side_effect=lambda *_args, **_kwargs: count(deps.db.engine)),
        ):
            parsed: Any = TaxClausesArgsSchema().load(args)
            _ = run_tax_clauses(deps, ctx=_CTX, parsed_args=parsed)

    def test_a_tax_clause_page_far_back_is_counted_in_the_slot(self) -> None:
        # Below 1,000 rows, a page reads only the first agreements.
        for args, slots in (
            ({"page": 99}, 0), ({"page": 100}, 1), ({"page": 100, "agreement_uuid": "a1"}, 0),
            ({"page": 1, "sort_by": "target"}, 1),
        ):
            with self.subTest(args=args):
                query, held = MagicMock(), []
                query.all.return_value = []

                def count(engine: _FakeEngine) -> _ClauseCounts:
                    held.append(len(engine.held))
                    return _ClauseCounts(0, False, "query_count", None)

                self._search_tax_clauses({"page_size": 10, **args}, query, count)
                self.assertEqual(held, [slots])

    def test_a_slow_page_of_tax_clauses_says_how_to_get_one(self) -> None:
        query = MagicMock()
        query.all.side_effect = _statement_timeout()
        with self.assertRaises(ValidationError) as caught:
            self._search_tax_clauses({"sort_by": "target", "page": "100000"}, query, self.fail)
        self.assertIn("ask for an earlier page", str(caught.exception))

    def test_one_more_search_waits_for_its_place(self) -> None:
        running, finish, done = Barrier(3), Event(), Event()

        def search(body: Any) -> None:
            # Parallel searches of one caller. Each engine has its own locks, so only
            # the limit in the process counts.
            with self.app.test_request_context():
                g.mcp_caller = "mcp:a"
                with fulltext_slots.fulltext_slot(_FakeEngine(set())):
                    body()

        def long_search() -> None:
            _ = running.wait(5)
            _ = finish.wait(5)

        threads = [Thread(target=search, args=(body,)) for body in (long_search, long_search, done.set)]
        for thread in threads[:2]:
            thread.start()
        _ = running.wait(5)
        threads[2].start()
        self.assertFalse(done.wait(0.1))
        with self.assertRaises(fulltext_slots.FulltextSearchBusy):
            search(lambda: self.fail("ran a fourth search"))
        finish.set()
        self.assertTrue(done.wait(5))
        for thread in threads:
            thread.join(5)


if __name__ == "__main__":
    _ = unittest.main()
