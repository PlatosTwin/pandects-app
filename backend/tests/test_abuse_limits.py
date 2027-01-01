"""One caller cannot use up the server, or reach the limits of other callers."""

from __future__ import annotations

import threading
from typing import Any
from unittest.mock import patch

from werkzeug.security import check_password_hash, generate_password_hash

import backend.tests.test_mcp as mcp_fixture
from backend.tests.support.app_case import AuthDbTestCase

import backend.app as backend_app
from backend.auth import api_keys, mcp_runtime
from backend.auth.session_runtime import AccessContext, safe_next_path
from backend.core import rate_limit
from backend.extensions import db
from backend.models.auth import ApiKey, AuthUser

_REGISTER = "/v1/auth/oauth/register"


class CallerLimitTests(AuthDbTestCase):
    def _statuses(self, addresses: list[str]) -> list[int]:
        return [
            self.client.get("/v1/me/favorite-projects", environ_base={"REMOTE_ADDR": address}).status_code
            for address in addresses
        ]

    def test_an_ipv6_network_counts_as_one_caller(self) -> None:
        one_network = [f"2001:db8:0:1::{index:x}" for index in range(1, 66)]
        self.assertEqual(self._statuses(one_network).count(429), 5)
        self.assertNotIn(429, self._statuses(["2001:db8:0:2::1", "198.51.100.7"]))

    def test_an_ipv4_address_in_ipv6_form_is_its_own_caller(self) -> None:
        for raw, expected in (
            ("::ffff:198.51.100.7", "198.51.100.7"),
            ("198.51.100.7", "198.51.100.7"),
            ("2001:db8:0:1:2:3:4:5", "2001:db8:0:1::/64"),
        ):
            with self.subTest(raw=raw), self.app.test_request_context("/", environ_base={"REMOTE_ADDR": raw}):
                self.assertEqual(rate_limit.caller_address(), expected)

    def test_the_keys_of_one_account_share_a_limit(self) -> None:
        buckets = {
            rate_limit.rate_limit_key(AccessContext(tier="api_key", user_id="u", api_key_id=key))
            for key in ("a", "b")
        }
        self.assertEqual(buckets, {("api_key:u", 300)})

    def test_text_that_is_not_ascii_is_a_wrong_csrf_token(self) -> None:
        self.client.set_cookie("pdcts_csrf", "token")
        self.client.set_cookie("pdcts_session", "session")
        with patch.dict("os.environ", {"AUTH_SESSION_TRANSPORT": "cookie"}):
            res = self.client.post("/v1/auth/logout", headers={"X-CSRF-Token": "t\u00f6ken"})
        self.assertEqual(res.status_code, 403)

    def test_json_nested_too_deeply_is_invalid_json(self) -> None:
        # The page-view route answers 204 to a body that it cannot read.
        for path, status in (("/v1/auth/login/password", 400), ("/v1/page-views", 204)):
            with self.subTest(path=path):
                res = self.client.post(path, data="[" * 400_000, content_type="application/json")
                self.assertEqual(res.status_code, status)

    def test_a_next_path_never_leaves_the_site(self) -> None:
        for value in ("//evil.test", "///evil.test", "https://evil.test"):
            self.assertIsNone(safe_next_path(value), value)
        self.assertEqual(safe_next_path("/search?q=//x"), "/search?q=//x")

    def test_client_registration_limits_the_redirect_addresses(self) -> None:
        for redirect_uris in (
            [f"https://app.example.com/{index}" for index in range(21)],
            ["https://app.example.com/" + "a" * 2048],
        ):
            res = self.client.post(
                _REGISTER,
                json={"client_name": "App", "redirect_uris": redirect_uris, "token_endpoint_auth_method": "none"},
            )
            self.assertEqual(res.status_code, 400)


class ApiKeyHashTests(AuthDbTestCase):
    def _key(self) -> str:
        with self.app.app_context():
            user = AuthUser()
            user.email = "keys@example.com"
            user.email_verified_at = backend_app._utc_now()
            db.session.add(user)
            db.session.commit()
            _, plaintext = api_keys.create_api_key(user_id=user.id, name=None)
            return plaintext

    def _stored_hash(self) -> str:
        with self.app.app_context():
            return ApiKey.query.one().key_hash

    def _resolves(self, raw_key: str) -> bool:
        with self.app.app_context():
            return api_keys.lookup_api_key(raw_key) is not None

    def test_an_unknown_key_costs_no_hash(self) -> None:
        _ = self._key()
        with patch.object(api_keys, "check_password_hash") as check:
            self.assertFalse(self._resolves("pdcts_x"))
            self.assertFalse(self._resolves("pdcts_" + "a" * 64))
            self.assertFalse(self._resolves("pdcts_" + "a" * 100_000))
        check.assert_not_called()

    def test_a_new_key_has_a_fast_hash(self) -> None:
        plaintext = self._key()
        self.assertTrue(self._stored_hash().startswith("pbkdf2:sha256:1$"))
        self.assertTrue(self._resolves(plaintext))
        self.assertFalse(self._resolves(plaintext[:-1] + ("0" if plaintext[-1] != "0" else "1")))

    def test_an_old_slow_hash_works_and_is_replaced_at_its_first_use(self) -> None:
        plaintext = self._key()
        with self.app.app_context():
            ApiKey.query.one().key_hash = generate_password_hash(plaintext, method="scrypt:1024:8:1")
            db.session.commit()
        self.assertFalse(self._resolves(plaintext[:20] + "0" * 50))
        self.assertTrue(self._stored_hash().startswith("scrypt:"))
        self.assertTrue(self._resolves(plaintext))
        self.assertTrue(self._stored_hash().startswith("pbkdf2:sha256:1$"))
        self.assertTrue(check_password_hash(self._stored_hash(), plaintext))
        self.assertTrue(self._resolves(plaintext))


class McpLimitTests(mcp_fixture.McpFixtureCase):
    def setUp(self) -> None:
        super().setUp()
        rate_limit.reset_rate_limit_state()
        self.addCleanup(rate_limit.reset_rate_limit_state)

    def _post(self, token: str, method: str = "ping", params: dict[str, object] | None = None) -> Any:
        return self.app.test_client().post(
            "/mcp",
            headers={"Authorization": token},
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
        )

    def _call(self, name: str, arguments: dict[str, object], scope: str | None = None) -> dict[str, Any]:
        token = self._bearer(scope=scope) if scope else self._bearer()
        return self._post(token, "tools/call", {"name": name, "arguments": arguments}).get_json()

    def _assert_told_to_wait(self, res: Any) -> None:
        self.assertEqual(res.status_code, 429)
        self.assertGreater(int(res.headers["Retry-After"]), 0)
        data = res.get_json()["error"]["data"]
        self.assertEqual((data["category"], data["retryable"]), ("rate_limited", True))
        self.assertNotIn("WWW-Authenticate", res.headers)

    def test_an_account_has_a_limit_over_all_methods(self) -> None:
        with patch.object(rate_limit, "MCP_RATE_LIMIT", 3):
            for _ in range(3):
                self.assertEqual(self._post(self._bearer()).status_code, 200)
            self._assert_told_to_wait(self._post(self._bearer()))

    def test_an_address_has_a_limit_of_wrong_tokens(self) -> None:
        with (
            patch.object(rate_limit, "EXTERNAL_TOKEN_FAILURE_LIMIT", 3),
            patch.object(
                mcp_runtime,
                "authenticate_external_identity",
                side_effect=mcp_runtime._invalid_or_expired_token_error(),
            ) as provider,
        ):
            for _ in range(3):
                self.assertEqual(self._post("Bearer opaque").status_code, 401)
            self._assert_told_to_wait(self._post("Bearer opaque"))
            self.assertEqual(provider.call_count, 3)

    def test_good_tokens_do_not_use_up_the_limit_of_the_address(self) -> None:
        with patch.object(rate_limit, "EXTERNAL_TOKEN_FAILURE_LIMIT", 2):
            for _ in range(5):
                self.assertEqual(self._post(self._bearer()).status_code, 200)

    def test_a_token_that_is_not_a_jwt_is_a_wrong_token(self) -> None:
        # The fixture replaces the function that reads the token, so call the original parts.
        with (
            patch.object(mcp_runtime, "mcp_jwks_url", return_value="https://issuer.example.com/keys"),
            patch.object(mcp_runtime, "_mcp_jwk_client", None),
            self.assertRaises(mcp_runtime._NotAJwtError),
        ):
            _ = mcp_runtime._signing_key_from_token("opaque")
        with (
            patch.object(mcp_runtime, "_decode_access_token", side_effect=mcp_runtime._NotAJwtError()),
            self.app.test_request_context("/mcp"),
            self.assertRaises(mcp_runtime.McpAuthError) as caught,
        ):
            _ = mcp_runtime.OidcMcpIdentityProvider().authenticate_access_token("opaque")
        self.assertEqual(caught.exception.status_code, 401)

    def test_arguments_that_take_long_to_process_are_refused(self) -> None:
        section = "00000000-0000-0000-0000-000000000001"
        for name, arguments in (
            ("suggest_clause_families", {"concept": "word " * 100}),
            ("get_section_snippet", {"section_uuid": section, "focus_terms": ["term"] * 21}),
            ("get_section_snippet", {"section_uuid": section, "focus_terms": ["t" * 201]}),
            ("get_section_snippets_batch", {"section_uuids": [section], "focus_terms": ["term"] * 21}),
            ("search_sections", {"include_snippet": True, "snippet_focus_terms": ["term"] * 21}),
            ("search_sections", {"standard_id": [f"made.up.{index}" for index in range(501)]}),
            ("search_sections", {"standard_id": ["a" * 129]}),
            ("search_agreements", {"query": "a" * 5001}),
        ):
            with self.subTest(name=name, argument=list(arguments)[-1]):
                body = self._call(name, arguments)
                self.assertEqual(body["error"]["code"], -32602, body)

    def test_a_page_of_full_text_is_short(self) -> None:
        scope = "agreements:search agreements:read_fulltext agreements:read sections:search"
        for include_xml, expected in ((True, 10), (False, 100)):
            body = self._call("list_agreements", {"include_xml": include_xml, "page_size": 100}, scope)
            self.assertEqual(body["result"]["structuredContent"]["page_size"], expected)

    def test_the_metrics_do_not_repeat_a_name_that_a_caller_made_up(self) -> None:
        body = self._call("SAY SOMETHING " + "x" * 1000, {})
        self.assertLess(len(body["error"]["message"]), 200)
        self.assertNotIn("SAY SOMETHING", str(self._call("get_server_metrics", {})))

    def test_json_nested_too_deeply_is_invalid_json(self) -> None:
        res = self.app.test_client().post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            data="[" * 400_000,
            content_type="application/json",
        )
        self.assertEqual(res.get_json()["error"]["code"], -32700)


class ListAgreementsPageSizeTests(mcp_fixture.McpFixtureCase):
    def test_a_page_of_full_text_is_short(self) -> None:
        member = AccessContext(tier="user", user_id="u")
        with patch.object(backend_app, "_current_access_context", return_value=member):
            for include_xml, expected in (("true", 10), ("false", 100)):
                res = self.client.get(f"/v1/agreements?include_xml={include_xml}&page_size=100")
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.get_json()["page_size"], expected)


class TextSearchThreadTests(AuthDbTestCase):
    def test_a_burst_of_searches_leaves_threads_free(self) -> None:
        from backend.core import fulltext_slots
        from backend.tests.test_fulltext_slots import _FakeEngine

        started, finish = threading.Barrier(3), threading.Event()

        def search() -> None:
            # Each engine has its own locks, so only the limit in the process counts.
            with fulltext_slots.fulltext_slot(_FakeEngine(set())):
                _ = started.wait(5)
                _ = finish.wait(5)

        threads = [threading.Thread(target=search) for _ in range(2)]
        for thread in threads:
            thread.start()
        _ = started.wait(5)
        engine = _FakeEngine(set())
        try:
            with self.assertRaises(fulltext_slots.FulltextSearchBusy):
                with fulltext_slots.fulltext_slot(engine):
                    self.fail("ran a third search")
            self.assertEqual(engine.conns, [])
        finally:
            finish.set()
            for thread in threads:
                thread.join(5)
        with fulltext_slots.fulltext_slot(engine):
            pass
