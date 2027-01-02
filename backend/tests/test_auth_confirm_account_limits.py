"""Per-account limit on the two code-confirm endpoints (password reset, email verification)."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import io
import json
import os
import tempfile
import unittest
from collections.abc import Callable
from email.message import Message
from typing import TYPE_CHECKING
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from werkzeug.exceptions import (
    BadGateway,
    BadRequest,
    Forbidden,
    NotFound,
    TooManyRequests,
    Unauthorized,
)

from backend.tests.support.linked_account import link_pending_account, user_lookup_answer

if TYPE_CHECKING:
    from flask import Flask

_ZITADEL_ISSUER = "https://pandects-test-zitadel.example.com"
_USER_ID = "312345678901234567"
_OTHER_USER_ID = "398765432109876543"
_UNKNOWN_USER_ID = "412345678901234567"
_RESET_PATH = "/v1/auth/password-reset/confirm"
_VERIFY_PATH = "/v1/auth/email/verify/confirm"
_BLOCKED_BODY = {
    "error": "rate_limited",
    "message": "Too many failed attempts. Please try again in 15 minutes.",
}


def _base_env(*, auth_db_uri: str) -> dict[str, str]:
    return {
        "SKIP_MAIN_DB_REFLECTION": "1",
        "AUTH_SECRET_KEY": "test-auth-secret",
        "PUBLIC_API_BASE_URL": "http://localhost:5000",
        "PUBLIC_FRONTEND_BASE_URL": "http://localhost:8080",
        "AUTH_DATABASE_URI": auth_db_uri,
        "AUTH_SESSION_TRANSPORT": "bearer",
        "MCP_IDENTITY_PROVIDER": "zitadel",
        "MCP_ZITADEL_CLIENT_ID": "test-zitadel-client-id",
        "MCP_OIDC_ISSUER": _ZITADEL_ISSUER,
        "MCP_OIDC_AUDIENCE": "https://api.pandects.org/mcp",
        "AUTH_ZITADEL_API_TOKEN": "test-zitadel-api-token",
        "TURNSTILE_ENABLED": "0",
    }


def _body(user_id: str) -> dict[str, str]:
    return {"user_id": user_id, "code": "ABC123", "password": "a-long-enough-password-1"}


def _raise(exc: Exception) -> Callable[[str], dict[str, object]]:
    def _provider(_url: str) -> dict[str, object]:
        raise exc

    return _provider


class ConfirmAccountLimitTests(unittest.TestCase):
    app: Flask
    env: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        auth_db = tempfile.NamedTemporaryFile(
            prefix="pandects_confirm_account_limits_", suffix=".sqlite", delete=False
        )
        auth_db.close()
        cls.addClassCleanup(os.unlink, auth_db.name)
        cls.env = _base_env(auth_db_uri=f"sqlite:///{auth_db.name}")
        with patch.dict(os.environ, cls.env):
            from backend.app import create_test_app
            from backend.extensions import db

            cls.app = create_test_app(
                config_overrides={
                    "SQLALCHEMY_DATABASE_URI": "sqlite://",
                    "SQLALCHEMY_BINDS": {"auth": f"sqlite:///{auth_db.name}"},
                }
            )
            with cls.app.app_context():
                db.create_all(bind_key="auth")
                for user_id in (_USER_ID, _OTHER_USER_ID):
                    link_pending_account(user_id, issuer=_ZITADEL_ISSUER)
        cls.addClassCleanup(cls._dispose_engines)

    @classmethod
    def _dispose_engines(cls) -> None:
        from backend.extensions import db

        with cls.app.app_context():
            for engine in db.engines.values():
                engine.dispose()

    def setUp(self) -> None:
        from backend.core.rate_limit import reset_rate_limit_state

        self.enterContext(patch.dict(os.environ, self.env))
        reset_rate_limit_state()
        self.addCleanup(reset_rate_limit_state)
        self._ip_counter = 0

    def _fresh_ip(self) -> str:
        self._ip_counter += 1
        return f"2001:db8:0:{self._ip_counter:x}::1"

    def _post(
        self,
        path: str,
        user_id: str,
        provider: Callable[[str], dict[str, object]],
        *,
        ip: str | None = None,
    ) -> tuple[int, list[str], dict[str, object] | None, str | None]:
        """POST once; return (status, provider URLs called, JSON body, Retry-After).

        Reads of a provider user get an answer and do not count as calls.
        """
        import backend.app as backend_app

        calls: list[str] = []

        def _recording_provider(
            url: str, *, method: str | None = None, **_kwargs: object
        ) -> dict[str, object]:
            if method == "GET" and (found := user_lookup_answer(url)) is not None:
                return found
            calls.append(url)
            return provider(url)

        client = self.app.test_client()
        with patch.object(backend_app, "_oauth_fetch_json", _recording_provider):
            res = client.post(
                path,
                json=_body(user_id),
                environ_base={"REMOTE_ADDR": ip or self._fresh_ip()},
            )
        return res.status_code, calls, res.get_json(silent=True), res.headers.get("Retry-After")

    def _fail_until_limit(self, path: str, user_id: str, exc: Exception, expected_status: int) -> None:
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT

        for attempt in range(1, ACCOUNT_LOGIN_FAILURE_LIMIT + 1):
            status, calls, _payload, _retry = self._post(path, user_id, _raise(exc))
            with self.subTest(path=path, attempt=attempt):
                self.assertEqual(status, expected_status)
                self.assertEqual(len(calls), 1)

    def _assert_blocked(self, path: str, user_id: str) -> None:
        status, calls, payload, retry_after = self._post(
            path, user_id, _raise(AssertionError("blocked request reached the provider"))
        )
        self.assertEqual(status, 429)
        self.assertEqual(calls, [])
        self.assertEqual(payload, _BLOCKED_BODY)
        assert retry_after is not None
        self.assertGreater(int(retry_after), 60)
        self.assertLessEqual(int(retry_after), 15 * 60)

    def test_failures_from_many_ips_block_the_user_id(self) -> None:
        for path in (_RESET_PATH, _VERIFY_PATH):
            with self.subTest(path=path):
                from backend.core.rate_limit import reset_rate_limit_state

                reset_rate_limit_state()
                self._fail_until_limit(path, _USER_ID, BadRequest("Code is invalid."), 400)
                self._assert_blocked(path, _USER_ID)

                # Another user id is not blocked.
                status, calls, _payload, _retry = self._post(
                    path, _OTHER_USER_ID, _raise(BadRequest("Code is invalid."))
                )
                self.assertEqual(status, 400)
                self.assertEqual(len(calls), 1)

    def test_both_endpoints_share_one_count_per_user_id(self) -> None:
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT

        for attempt in range(ACCOUNT_LOGIN_FAILURE_LIMIT):
            path = _RESET_PATH if attempt % 2 == 0 else _VERIFY_PATH
            status, calls, _payload, _retry = self._post(
                path, _USER_ID, _raise(BadRequest("Code is invalid."))
            )
            self.assertEqual((status, len(calls)), (400, 1))
        self._assert_blocked(_RESET_PATH, _USER_ID)
        self._assert_blocked(_VERIFY_PATH, _USER_ID)

    def test_unknown_user_id_is_blocked_the_same_way(self) -> None:
        # A block must not reveal whether the id exists, so an unknown one
        # counts like a wrong code and ends in the same body.
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT

        self._fail_until_limit(_VERIFY_PATH, _UNKNOWN_USER_ID, NotFound("Not found."), 400)
        self._assert_blocked(_VERIFY_PATH, _UNKNOWN_USER_ID)

        # Pandects sends reset links only for linked users, so the provider is not asked.
        unlinked = "512345678901234567"
        for _ in range(ACCOUNT_LOGIN_FAILURE_LIMIT):
            status, calls, _payload, _retry = self._post(
                _RESET_PATH, unlinked, _raise(AssertionError("the provider was asked"))
            )
            self.assertEqual((status, calls), (400, []))
        self._assert_blocked(_RESET_PATH, unlinked)

    def test_accepted_code_clears_the_count(self) -> None:
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT

        def _verify_ok_then_provider_down(url: str) -> dict[str, object]:
            # The code check passes; the follow-up user lookup fails. The
            # count clears on the accepted code, whatever happens after it.
            if url.endswith("/email/verify"):
                return {"details": {}}
            raise BadGateway("identity provider is not reachable in tests")

        accepted: dict[str, Callable[[str], dict[str, object]]] = {
            _RESET_PATH: lambda _url: {"details": {}},
            _VERIFY_PATH: _verify_ok_then_provider_down,
        }
        expected_status = {_RESET_PATH: 200, _VERIFY_PATH: 503}
        for path in (_RESET_PATH, _VERIFY_PATH):
            with self.subTest(path=path):
                for _ in range(ACCOUNT_LOGIN_FAILURE_LIMIT - 1):
                    status, _calls, _payload, _retry = self._post(
                        path, _USER_ID, _raise(BadRequest("Code is invalid."))
                    )
                    self.assertEqual(status, 400)

                status, _calls, _payload, _retry = self._post(path, _USER_ID, accepted[path])
                self.assertEqual(status, expected_status[path])

                # A full new run of failures is needed before the next block.
                self._fail_until_limit(path, _USER_ID, BadRequest("Code is invalid."), 400)
                self._assert_blocked(path, _USER_ID)
                from backend.core.rate_limit import reset_rate_limit_state

                reset_rate_limit_state()

    def test_provider_outage_does_not_count(self) -> None:
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT

        for _ in range(ACCOUNT_LOGIN_FAILURE_LIMIT + 2):
            status, calls, _payload, _retry = self._post(
                _VERIFY_PATH, _USER_ID, _raise(BadGateway("identity provider is down"))
            )
            self.assertEqual((status, len(calls)), (502, 1))

    def test_backend_access_errors_do_not_count(self) -> None:
        # 401, 403 and 429 are about the backend's own access to the provider
        # (revoked key, missing permission, the provider throttling us), not
        # about the user's code.
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT, reset_rate_limit_state

        for path in (_RESET_PATH, _VERIFY_PATH):
            for exc, status in ((Unauthorized(), 401), (Forbidden(), 403), (TooManyRequests(), 429)):
                with self.subTest(path=path, status=status):
                    reset_rate_limit_state()
                    for _ in range(ACCOUNT_LOGIN_FAILURE_LIMIT + 2):
                        got, calls, _payload, _retry = self._post(path, _USER_ID, _raise(exc))
                        self.assertEqual((got, len(calls)), (status, 1))

    def test_failing_service_token_fetch_does_not_count(self) -> None:
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT, reset_rate_limit_state
        from backend.routes.auth.zitadel_api import _TOKEN_CACHE

        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem = private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode("ascii")
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AUTH_ZITADEL_API_TOKEN": "",
                    "AUTH_ZITADEL_API_CLIENT_ID": "test-service-client",
                    "AUTH_ZITADEL_API_KEY_ID": "test-key-id",
                    "AUTH_ZITADEL_API_PRIVATE_KEY": pem,
                },
            )
        )

        def _token_endpoint_refuses(exc: Exception) -> Callable[[str], dict[str, object]]:
            def _provider(url: str) -> dict[str, object]:
                if url.endswith("/oauth/v2/token"):
                    raise exc
                raise AssertionError(f"code check ran without a service token: {url}")

            return _provider

        for path in (_RESET_PATH, _VERIFY_PATH):
            # An OAuth token endpoint answers a bad client assertion with 400 or 401.
            for exc, status in ((BadRequest("invalid_client"), 400), (Unauthorized("invalid_client"), 401)):
                with self.subTest(path=path, status=status):
                    reset_rate_limit_state()
                    _TOKEN_CACHE.clear()
                    self.addCleanup(_TOKEN_CACHE.clear)
                    for _ in range(ACCOUNT_LOGIN_FAILURE_LIMIT + 2):
                        got, calls, _payload, _retry = self._post(
                            path, _USER_ID, _token_endpoint_refuses(exc)
                        )
                        self.assertEqual(got, status)
                        self.assertEqual(len(calls), 1)
                        self.assertTrue(calls[0].endswith("/oauth/v2/token"))

    def _post_through_transport(self, path: str, user_id: str, status: int, message: str) -> tuple[int, int, dict[str, object] | None]:
        """POST with the real transport; the provider answers with a ZITADEL-style error."""
        urls: list[str] = []

        def _http_error(req: Request, **_kwargs: object) -> bytes:
            if req.get_method() == "GET" and (found := user_lookup_answer(req.full_url)) is not None:
                return json.dumps(found).encode("utf-8")
            urls.append(req.full_url)
            body = json.dumps({"code": 3, "message": message}).encode("utf-8")
            raise HTTPError(req.full_url, status, "error", Message(), io.BytesIO(body))

        client = self.app.test_client()
        with patch("backend.auth.oauth_runtime._urlopen_read_bytes", _http_error):
            res = client.post(path, json=_body(user_id), environ_base={"REMOTE_ADDR": self._fresh_ip()})
        return res.status_code, len(urls), res.get_json(silent=True)

    def test_wrong_code_counts_through_real_transport(self) -> None:
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT

        for _ in range(ACCOUNT_LOGIN_FAILURE_LIMIT):
            status, calls, payload = self._post_through_transport(
                _RESET_PATH, _USER_ID, 400, "Code is invalid (COMMAND-eis9R)"
            )
            self.assertEqual((status, calls), (400, 1))
            self.assertEqual(payload, {"error": "bad_request", "message": "Code is invalid"})
        self._assert_blocked(_RESET_PATH, _USER_ID)

    def test_password_policy_refusal_does_not_count(self) -> None:
        # ZITADEL checks the password policy only after it accepted the code,
        # so a refused password is not a wrong guess.
        from backend.core.rate_limit import ACCOUNT_LOGIN_FAILURE_LIMIT

        for _ in range(ACCOUNT_LOGIN_FAILURE_LIMIT + 2):
            status, calls, payload = self._post_through_transport(
                _RESET_PATH, _USER_ID, 400, "Password must contain lower case (DOMAIN-co3Xw)"
            )
            self.assertEqual((status, calls), (400, 1))
            # The id is stripped from what the client sees, as before.
            self.assertEqual(
                payload, {"error": "bad_request", "message": "Password must contain lower case"}
            )

    def test_per_ip_limit_still_applies(self) -> None:
        from backend.core.rate_limit import ENDPOINT_RATE_LIMITS

        ip = "203.0.113.7"
        limit = ENDPOINT_RATE_LIMITS[("POST", _VERIFY_PATH)]
        for attempt in range(limit):
            # A new user id each time, so the per-account limit never trips.
            status, calls, _payload, _retry = self._post(
                _VERIFY_PATH, f"4{attempt:017d}", _raise(BadRequest("Code is invalid.")), ip=ip
            )
            self.assertEqual((status, len(calls)), (400, 1))

        status, calls, payload, retry_after = self._post(
            _VERIFY_PATH, "499999999999999999", _raise(BadRequest("Code is invalid.")), ip=ip
        )
        self.assertEqual((status, len(calls)), (429, 0))
        self.assertEqual(
            payload, {"error": "rate_limited", "message": "Too many requests. Please retry shortly."}
        )
        assert retry_after is not None
        self.assertLessEqual(int(retry_after), 60)


if __name__ == "__main__":
    unittest.main()
