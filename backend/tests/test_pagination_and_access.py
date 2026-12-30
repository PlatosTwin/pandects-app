import os
import unittest
from unittest.mock import patch

from sqlalchemy.exc import OperationalError

from backend.tests.support.app_case import AuthDbTestCase
from backend.tests.support.assertions import assert_error
import backend.app as backend_app
from backend.core import rate_limit
from backend.core.runtime_utils import pagination_metadata


class PaginationAndAccessTests(AuthDbTestCase):
    def test_data_api_returns_503_when_session_lookup_fails(self):
        outage = OperationalError("SELECT auth_sessions", {}, Exception("connection refused"))
        with patch("backend.auth.session_runtime.session_token_hash", side_effect=outage):
            res = self.client.get("/v1/agreements", headers={"Authorization": "Bearer some-session"})
        assert_error(self, res, 503, "service_unavailable")
        self.assertIn("Auth backend is unavailable", res.get_json()["message"])

    def test_pagination_metadata_basic(self):
        meta = pagination_metadata(total_count=101, page=1, page_size=25)
        self.assertEqual(meta["total_pages"], 5)
        self.assertTrue(meta["has_next"])
        self.assertFalse(meta["has_prev"])
        self.assertEqual(meta["next_num"], 2)
        self.assertIsNone(meta["prev_num"])

    def test_pagination_metadata_empty(self):
        meta = pagination_metadata(total_count=0, page=1, page_size=25)
        self.assertEqual(meta["total_pages"], 0)
        self.assertFalse(meta["has_next"])
        self.assertFalse(meta["has_prev"])

    def test_search_reads_get_a_separate_higher_rate_limit_bucket(self):
        ctx = backend_app.AccessContext(tier="anonymous")
        for path in ("/v1/sections", "/v1/search/agreements", "/v1/tax-clauses"):
            with self.app.test_request_context(f"{path}?page=42", method="GET"):
                key, limit = backend_app._apply_search_read_rate_limit(ctx, "anon:ip", 60)
            self.assertEqual(limit, 300)
            # A distinct key prefix means search reads do not share the count
            # bucket with — or starve — other /v1 traffic.
            self.assertTrue(key.startswith("search:"))
        with self.app.test_request_context("/v1/filter-options/deal_type", method="GET"):
            _key, limit = backend_app._apply_search_read_rate_limit(ctx, "anon:ip", 60)
        self.assertEqual(limit, 300)

    def test_search_read_rate_limits_scale_with_tier(self):
        with self.app.test_request_context("/v1/search/agreements?page=2", method="GET"):
            self.assertEqual(
                backend_app._apply_search_read_rate_limit(
                    backend_app.AccessContext(tier="user"), "user:u", 120
                )[1],
                600,
            )
            self.assertEqual(
                backend_app._apply_search_read_rate_limit(
                    backend_app.AccessContext(tier="api_key"), "api_key:k", 300
                )[1],
                1200,
            )

    def test_non_search_requests_keep_their_base_rate_limit(self):
        ctx = backend_app.AccessContext(tier="anonymous")
        with self.app.test_request_context("/v1/agreements", method="GET"):
            self.assertEqual(
                backend_app._apply_search_read_rate_limit(ctx, "anon:ip", 60),
                ("anon:ip", 60),
            )
        # A write to a search path is not a search read and is not elevated.
        with self.app.test_request_context("/v1/sections", method="POST"):
            self.assertEqual(
                backend_app._apply_search_read_rate_limit(ctx, "anon:ip", 60),
                ("anon:ip", 60),
            )

    def test_csrf_required_cookie_transport(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        with self.app.test_request_context("/v1/auth/logout", method="POST"):
            self.assertTrue(backend_app._csrf_required("/v1/auth/logout"))

    def test_csrf_not_required_bearer_transport(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        with self.app.test_request_context("/v1/auth/logout", method="POST"):
            self.assertFalse(backend_app._csrf_required("/v1/auth/logout"))

    def test_return_fragments_belong_only_to_search_and_reader_pages(self):
        reader = "/agreements/e6ef8e96-61a9-57cf-b90f-0f57cf7e7d12"
        for path in ("/search?q=test#results", reader + "?from=%2Fsearch#s5.2(c)",
                     reader + "/transaction-structure?view=figures#figure-heading"):
            self.assertEqual(backend_app._safe_next_path(path), path)
        for path in ("/account#frag", "/v1/auth/oauth/authorize#frag", "/agreements/../account#frag",
                     "/searching#frag", "//example.com/search#frag", "https://example.com/search#frag"):
            self.assertIsNone(backend_app._safe_next_path(path))

    def test_safe_next_path_rejects_malformed_values(self):
        self.assertEqual(backend_app._safe_next_path("/account"), "/account")
        self.assertEqual(backend_app._safe_next_path("/account?x=1"), "/account?x=1")
        self.assertIsNone(backend_app._safe_next_path("https://evil.test/account"))
        self.assertIsNone(backend_app._safe_next_path("//evil.test/account"))
        self.assertIsNone(backend_app._safe_next_path("/account#frag"))
        self.assertIsNone(backend_app._safe_next_path("/account\\evil"))
        self.assertIsNone(backend_app._safe_next_path("/account\nx"))

    def test_rate_limit_pruning_caps_state_growth(self):
        old_max = rate_limit.RATE_LIMIT_MAX_KEYS
        old_interval = rate_limit.RATE_LIMIT_PRUNE_INTERVAL_SECONDS
        old_last_prune = rate_limit.rate_limit_last_prune_at
        try:
            rate_limit.RATE_LIMIT_MAX_KEYS = 3
            rate_limit.RATE_LIMIT_PRUNE_INTERVAL_SECONDS = 0.0
            rate_limit.rate_limit_last_prune_at = 0.0
            backend_app._rate_limit_state.clear()
            backend_app._endpoint_rate_limit_state.clear()

            now = 1000.0
            for idx in range(10):
                backend_app._rate_limit_state[f"r{idx}"] = {"ts": now + idx, "count": 1}
                backend_app._endpoint_rate_limit_state[f"e{idx}"] = {"ts": now + idx, "count": 1}

            backend_app._prune_rate_limit_state(now + 10.0)

            self.assertLessEqual(len(backend_app._rate_limit_state), 3)
            self.assertLessEqual(len(backend_app._endpoint_rate_limit_state), 3)
        finally:
            rate_limit.RATE_LIMIT_MAX_KEYS = old_max
            rate_limit.RATE_LIMIT_PRUNE_INTERVAL_SECONDS = old_interval
            rate_limit.rate_limit_last_prune_at = old_last_prune
            backend_app._rate_limit_state.clear()
            backend_app._endpoint_rate_limit_state.clear()

    def test_endpoint_rate_limit_state_is_bounded_under_high_cardinality_auth_requests(self):
        old_max = rate_limit.RATE_LIMIT_MAX_KEYS
        old_interval = rate_limit.RATE_LIMIT_PRUNE_INTERVAL_SECONDS
        old_last_prune = rate_limit.rate_limit_last_prune_at
        try:
            rate_limit.RATE_LIMIT_MAX_KEYS = 8
            rate_limit.RATE_LIMIT_PRUNE_INTERVAL_SECONDS = 0.0
            rate_limit.rate_limit_last_prune_at = 0.0
            backend_app._rate_limit_state.clear()
            backend_app._endpoint_rate_limit_state.clear()

            for idx in range(60):
                with patch("backend.app.time.time", return_value=1000.0 + idx):
                    with patch("backend.core.rate_limit.request_ip_address", return_value=f"10.0.0.{idx}"):
                        with self.app.test_request_context("/v1/auth/flag-inaccurate", method="POST"):
                            backend_app._check_endpoint_rate_limit()

            # Pruning runs before insertion, so transient max+1 is expected.
            self.assertLessEqual(len(backend_app._endpoint_rate_limit_state), 9)
            self.assertLessEqual(len(backend_app._rate_limit_state), 9)
            backend_app._prune_rate_limit_state(2000.0)
            self.assertLessEqual(len(backend_app._endpoint_rate_limit_state), 8)
            self.assertLessEqual(len(backend_app._rate_limit_state), 8)
        finally:
            rate_limit.RATE_LIMIT_MAX_KEYS = old_max
            rate_limit.RATE_LIMIT_PRUNE_INTERVAL_SECONDS = old_interval
            rate_limit.rate_limit_last_prune_at = old_last_prune
            backend_app._rate_limit_state.clear()
            backend_app._endpoint_rate_limit_state.clear()


if __name__ == "__main__":
    unittest.main()
