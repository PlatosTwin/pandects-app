"""Per-IP limits on the two code-confirm endpoints (password reset, email verification)."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import os
import tempfile
import unittest
from typing import TYPE_CHECKING
from unittest.mock import patch

from werkzeug.exceptions import BadGateway

from backend.tests.support.linked_account import link_pending_account

if TYPE_CHECKING:
    from flask import Flask

_ZITADEL_ISSUER = "https://pandects-test-zitadel.example.com"
_USER_ID = "312345678901234567"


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


class ConfirmEndpointRateLimitTests(unittest.TestCase):
    app: Flask
    env: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        auth_db = tempfile.NamedTemporaryFile(prefix="pandects_confirm_limits_", suffix=".sqlite", delete=False)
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
                link_pending_account(_USER_ID, issuer=_ZITADEL_ISSUER)
        cls.addClassCleanup(cls._dispose_engines)

    @classmethod
    def _dispose_engines(cls) -> None:
        from backend.extensions import db

        with cls.app.app_context():
            for engine in db.engines.values():
                engine.dispose()

    def setUp(self) -> None:
        import backend.app as backend_app

        self.enterContext(patch.dict(os.environ, self.env))
        backend_app._rate_limit_state.clear()
        backend_app._endpoint_rate_limit_state.clear()

    def _post_counting_provider_calls(
        self, path: str, body: dict[str, str], *, ip: str = "203.0.113.7"
    ) -> tuple[int, int, dict[str, object] | None, str | None]:
        """POST once; return (status, provider calls made, JSON body, Retry-After)."""
        import backend.app as backend_app

        calls: list[str] = []

        def _failing_provider(url: str, **_kwargs: object) -> dict[str, object]:
            calls.append(url)
            raise BadGateway("identity provider is not reachable in tests")

        client = self.app.test_client()
        with patch.object(backend_app, "_oauth_fetch_json", _failing_provider):
            res = client.post(path, json=body, environ_base={"REMOTE_ADDR": ip})
        return res.status_code, len(calls), res.get_json(silent=True), res.headers.get("Retry-After")

    def _assert_eleventh_call_is_limited(self, path: str, body: dict[str, str]) -> None:
        for attempt in range(1, 11):
            status, provider_calls, _payload, _retry = self._post_counting_provider_calls(path, body)
            with self.subTest(attempt=attempt):
                # The fake provider fails, so an allowed request ends in 502 after one call.
                self.assertEqual(status, 502)
                self.assertEqual(provider_calls, 1)

        status, provider_calls, payload, retry_after = self._post_counting_provider_calls(path, body)
        self.assertEqual(status, 429)
        self.assertEqual(provider_calls, 0)
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["error"], "rate_limited")
        self.assertIsNotNone(retry_after)
        assert retry_after is not None
        self.assertGreaterEqual(int(retry_after), 1)
        self.assertLessEqual(int(retry_after), 60)

        # A caller from another IP still reaches the provider.
        status, provider_calls, _payload, _retry = self._post_counting_provider_calls(
            path, body, ip="198.51.100.9"
        )
        self.assertEqual(status, 502)
        self.assertEqual(provider_calls, 1)

    def test_password_reset_confirm_eleventh_call_is_limited(self) -> None:
        self._assert_eleventh_call_is_limited(
            "/v1/auth/password-reset/confirm",
            {"user_id": _USER_ID, "code": "ABC123", "password": "a-long-enough-password-1"},
        )

    def test_email_verify_confirm_eleventh_call_is_limited(self) -> None:
        self._assert_eleventh_call_is_limited(
            "/v1/auth/email/verify/confirm",
            {"user_id": _USER_ID, "code": "ABC123", "password": "a-long-enough-password-1"},
        )

    def test_endpoint_limit_table(self) -> None:
        from backend.core.rate_limit import ENDPOINT_RATE_LIMITS

        self.assertEqual(
            ENDPOINT_RATE_LIMITS,
            {
                ("POST", "/v1/page-views"): 60,
                ("POST", "/v1/auth/flag-inaccurate"): 10,
                ("POST", "/v1/auth/signup/password"): 5,
                ("POST", "/v1/auth/login/password"): 10,
                ("POST", "/v1/auth/password-reset/request"): 3,
                ("POST", "/v1/auth/password-reset/confirm"): 10,
                ("POST", "/v1/auth/email/verify/confirm"): 10,
                ("POST", "/v1/auth/email/verify/resend"): 5,
                ("POST", "/v1/auth/zitadel/finalize"): 10,
                ("POST", "/v1/auth/oauth/register"): 10,
            },
        )


if __name__ == "__main__":
    unittest.main()
