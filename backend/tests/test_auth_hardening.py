from __future__ import annotations

import os
import tempfile
import unittest
from collections.abc import Mapping
from typing import TYPE_CHECKING
from unittest.mock import patch

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from backend.tests.support.linked_account import link_pending_account, user_lookup_answer

if TYPE_CHECKING:
    from flask import Flask

_ZITADEL_ISSUER = "https://pandects-test-zitadel.example.com"


def _base_env(*, auth_db_uri: str) -> dict[str, str]:
    return {
        "SKIP_MAIN_DB_REFLECTION": "1",
        "MARIADB_USER": "root",
        "MARIADB_PASSWORD": "password",
        "MARIADB_HOST": "127.0.0.1",
        "MARIADB_DATABASE": "pdx",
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
        "AUTH_ZITADEL_GOOGLE_IDP_ID": "google-idp-123",
        "TURNSTILE_ENABLED": "0",
    }


class _AuthAppTestCase(unittest.TestCase):
    app: Flask
    env: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        auth_db = tempfile.NamedTemporaryFile(prefix="pandects_auth_hardening_", suffix=".sqlite", delete=False)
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
        # Class cleanups run last-in, first-out: the engines close before the file goes.
        cls.addClassCleanup(cls._dispose_engines)

    @classmethod
    def _dispose_engines(cls) -> None:
        from backend.extensions import db

        with cls.app.app_context():
            for engine in db.engines.values():
                engine.dispose()

    def setUp(self) -> None:
        import backend.app as backend_app
        import backend.routes.auth as auth_routes

        self.enterContext(patch.dict(os.environ, self.env))
        backend_app._rate_limit_state.clear()
        backend_app._endpoint_rate_limit_state.clear()
        auth_routes._ZITADEL_API_TOKEN_CACHE.clear()


class ZitadelIdValidationTests(_AuthAppTestCase):
    """BE-MA-01: ids from anonymous request bodies must not reshape Zitadel API paths."""

    _PATH_CHARACTER_IDS = ("one/../two", "abc?x=1", "abc#frag", "..", "abc/password", "a%2Fb", "a b")

    def _recording_fetch(self, calls: list[tuple[str, str | None]]):
        def _fake_oauth_fetch_json(url: str, *, method: str | None = None, **_kwargs: object) -> dict[str, object]:
            calls.append((url, method))
            found = user_lookup_answer(url) if method == "GET" else None
            return found or {"details": {}}

        return _fake_oauth_fetch_json

    def test_email_verify_confirm_rejects_path_characters_in_user_id(self) -> None:
        import backend.app as backend_app

        client = self.app.test_client()
        for path_id in self._PATH_CHARACTER_IDS:
            with self.subTest(user_id=path_id):
                calls: list[tuple[str, str | None]] = []
                with patch.object(backend_app, "_oauth_fetch_json", self._recording_fetch(calls)):
                    res = client.post(
                        "/v1/auth/email/verify/confirm",
                        json={"user_id": path_id, "code": "123456"},
                    )
                self.assertEqual(res.status_code, 400)
                self.assertEqual(res.get_json()["message"], "User ID is required.")
                self.assertEqual(calls, [])

    def test_password_reset_confirm_rejects_path_characters_in_user_id(self) -> None:
        import backend.app as backend_app

        client = self.app.test_client()
        for path_id in self._PATH_CHARACTER_IDS:
            with self.subTest(user_id=path_id):
                calls: list[tuple[str, str | None]] = []
                with patch.object(backend_app, "_oauth_fetch_json", self._recording_fetch(calls)):
                    res = client.post(
                        "/v1/auth/password-reset/confirm",
                        json={"user_id": path_id, "code": "reset-code-123", "password": "N3wPassw0rd!"},
                    )
                self.assertEqual(res.status_code, 400)
                self.assertEqual(res.get_json()["message"], "User ID is required.")
                self.assertEqual(calls, [])

    def test_password_reset_confirm_accepts_uuid_and_numeric_ids(self) -> None:
        import backend.app as backend_app

        client = self.app.test_client()
        for good_id in ("164849326542455555", "3f2b8c1e-6d4a-4f0e-9b7a-2c5d8e1f0a9b", "zitadel-reset-user"):
            with self.subTest(user_id=good_id):
                with self.app.app_context():
                    link_pending_account(good_id, issuer=_ZITADEL_ISSUER)
                calls: list[tuple[str, str | None]] = []
                with patch.object(backend_app, "_oauth_fetch_json", self._recording_fetch(calls)):
                    res = client.post(
                        "/v1/auth/password-reset/confirm",
                        json={"user_id": f" {good_id} ", "code": "reset-code-123", "password": "N3wPassw0rd!"},
                    )
                self.assertEqual(res.status_code, 200)
                self.assertEqual(
                    calls,
                    [
                        (f"{_ZITADEL_ISSUER}/v2/users/{good_id}", "GET"),
                        (f"{_ZITADEL_ISSUER}/v2/users/{good_id}/password", "POST"),
                        (f"{_ZITADEL_ISSUER}/v2/users/{good_id}/links/_search", "POST"),
                    ],
                )

    def test_zitadel_complete_rejects_path_characters_in_intent_id(self) -> None:
        import backend.app as backend_app

        client = self.app.test_client()
        for path_id in self._PATH_CHARACTER_IDS:
            with self.subTest(intent_id=path_id):
                calls: list[tuple[str, str | None]] = []

                def _fake_oauth_fetch_json(
                    url: str, *, method: str | None = None, **_kwargs: object
                ) -> dict[str, object]:
                    calls.append((url, method))
                    if url == f"{_ZITADEL_ISSUER}/v2/idp_intents":
                        return {"authUrl": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"}
                    return {}

                with patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json):
                    start = client.get("/v1/auth/zitadel/google/start?next=/account")
                    self.assertEqual(start.status_code, 200)
                    res = client.post(
                        "/v1/auth/zitadel/complete",
                        json={"intent_id": path_id, "intent_token": "intent-token-123"},
                    )
                self.assertEqual(res.status_code, 400)
                self.assertEqual(res.get_json()["message"], "Missing auth provider callback payload.")
                self.assertEqual(calls, [(f"{_ZITADEL_ISSUER}/v2/idp_intents", "POST")])


class McpAuthUnavailableMessageTests(_AuthAppTestCase):
    """BE-MA-03: a 503 from MCP auth must not echo config names or upstream error text."""

    _CLIENT_MESSAGE = (
        "Authentication is temporarily unavailable. Retry shortly or contact support if the issue persists."
    )

    def _assert_generic_503(self, *, detail: str, patch_target: str, headers: dict[str, str]) -> None:
        import backend.auth.mcp_runtime as mcp_runtime

        with self.app.test_request_context("/mcp", method="POST", headers=headers):
            with patch.object(mcp_runtime, patch_target, side_effect=RuntimeError(detail)):
                with self.assertLogs(mcp_runtime.logger, level="WARNING") as logs:
                    with self.assertRaises(mcp_runtime.McpAuthError) as caught:
                        _ = mcp_runtime.authenticate_mcp_request()
        exc = caught.exception
        self.assertEqual(exc.status_code, 503)
        self.assertEqual(exc.message, "Authentication is temporarily unavailable.")
        self.assertNotIn(detail, exc.message)
        self.assertEqual(exc.client_message, self._CLIENT_MESSAGE)
        self.assertEqual(exc.reason, "auth_unavailable")
        self.assertEqual(exc.action, "retry")
        self.assertIsNone(exc.www_authenticate)
        self.assertIn(detail, "\n".join(logs.output))

    def test_missing_config_message_is_not_returned(self) -> None:
        self._assert_generic_503(
            detail="MCP_OIDC_ISSUER is required for MCP auth.",
            patch_target="mcp_authorization_server_url",
            headers={},
        )

    def test_upstream_introspection_error_text_is_not_returned(self) -> None:
        self._assert_generic_503(
            detail="MCP token introspection failed: upstream detail from the identity provider",
            patch_target="_authenticate_pandects_access_token",
            headers={"Authorization": "Bearer opaque-token"},
        )


class PandectsTokenKeyLookupTests(_AuthAppTestCase):
    """BE-MA-16: pick the signing key by kid and stop parsing every private PEM per request."""

    def setUp(self) -> None:
        super().setUp()
        import backend.app as backend_app
        from backend.auth.mcp_oauth_runtime import generate_signing_keypair
        from backend.extensions import db
        from backend.models.auth import AuthOAuthSigningKey, AuthUser

        with self.app.app_context():
            _ = AuthOAuthSigningKey.query.delete()
            self.keys: list[tuple[str, str]] = []
            for _index in range(3):
                kid, private_pem = generate_signing_keypair()
                key = AuthOAuthSigningKey()
                key.kid = kid
                key.private_pem = private_pem
                key.active = True
                db.session.add(key)
                self.keys.append((kid, private_pem))
            user = AuthUser()
            user.email = f"key-lookup-{self.keys[0][0]}@example.com"
            user.password_hash = backend_app.generate_password_hash("password123")
            user.email_verified_at = backend_app._utc_now()
            db.session.add(user)
            db.session.commit()
            self.user_id = user.id

    def _token(self, *, private_pem: str, kid: str, age_seconds: int = 0) -> str:
        import jwt

        from backend.auth.mcp_oauth_runtime import access_token_claims
        from backend.auth.mcp_runtime import mcp_resource_url

        claims = access_token_claims(
            subject=self.user_id,
            audience=mcp_resource_url(),
            scope="sections:search",
            token_id="token-id",
        )
        for claim in ("iat", "nbf", "exp"):
            claims[claim] -= age_seconds
        return jwt.encode(dict(claims), private_pem, algorithm="RS256", headers={"kid": kid, "typ": "JWT"})

    def _authenticate(self, token: str):
        import backend.auth.mcp_runtime as mcp_runtime

        with self.app.app_context():
            return mcp_runtime._authenticate_pandects_access_token(token)

    def test_repeat_requests_parse_at_most_one_private_key(self) -> None:
        import backend.auth.mcp_oauth_runtime as mcp_oauth_runtime

        kid, private_pem = self.keys[-1]
        token = self._token(private_pem=private_pem, kid=kid)
        real_load = mcp_oauth_runtime.serialization.load_pem_private_key
        with patch.object(
            mcp_oauth_runtime.serialization, "load_pem_private_key", side_effect=real_load
        ) as load_mock:
            first = self._authenticate(token)
            second = self._authenticate(token)

        assert first is not None and second is not None
        self.assertEqual(first.user_id, self.user_id)
        self.assertEqual(second.user_id, self.user_id)
        self.assertLessEqual(load_mock.call_count, 1)

    def test_token_with_wrong_kid_is_still_accepted_by_its_signing_key(self) -> None:
        _kid, private_pem = self.keys[1]
        token = self._token(private_pem=private_pem, kid=self.keys[0][0])

        principal = self._authenticate(token)

        assert principal is not None
        self.assertEqual(principal.user_id, self.user_id)

    def test_token_from_unknown_key_or_not_a_jwt_is_not_a_pandects_token(self) -> None:
        from backend.auth.mcp_oauth_runtime import generate_signing_keypair

        _other_kid, other_pem = generate_signing_keypair()
        self.assertIsNone(self._authenticate(self._token(private_pem=other_pem, kid=self.keys[0][0])))
        self.assertIsNone(self._authenticate("opaque-zitadel-access-token"))

    def _post_mcp_during_provider_outage(self, token: str):
        import backend.auth.mcp_runtime as mcp_runtime

        outage = RuntimeError("identity provider is down")
        with patch.object(
            mcp_runtime, "authenticate_external_identity", side_effect=outage
        ) as provider:
            res = self.app.test_client().post(
                "/mcp",
                headers={"Authorization": f"Bearer {token}"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
        return res, provider.call_count

    def test_expired_pandects_token_gets_401_without_a_provider_call(self) -> None:
        for named_kid in (self.keys[1][0], self.keys[0][0], "unknown-kid"):
            with self.subTest(kid=named_kid):
                token = self._token(private_pem=self.keys[1][1], kid=named_kid, age_seconds=3600)

                res, provider_calls = self._post_mcp_during_provider_outage(token)

                self.assertEqual(res.status_code, 401)
                challenge = res.headers["WWW-Authenticate"]
                self.assertTrue(challenge.startswith("Bearer "), challenge)
                self.assertIn('error="invalid_token"', challenge)
                self.assertIn("/.well-known/oauth-protected-resource", challenge)
                self.assertEqual(res.get_json()["error"]["data"]["reason"], "expired_token")
                self.assertEqual(provider_calls, 0)

    def test_expired_token_that_pandects_did_not_sign_still_goes_to_the_provider(self) -> None:
        from backend.auth.mcp_oauth_runtime import generate_signing_keypair

        _other_kid, other_pem = generate_signing_keypair()
        token = self._token(private_pem=other_pem, kid=self.keys[0][0], age_seconds=3600)

        res, provider_calls = self._post_mcp_during_provider_outage(token)

        self.assertEqual(res.status_code, 503)
        self.assertEqual(provider_calls, 1)


class OAuthMetadataScopesTests(_AuthAppTestCase):
    """BE-MA-17: OAuth metadata must list the scopes MCP auth accepts."""

    def test_default_scopes_are_unchanged(self) -> None:
        from backend.auth.mcp_oauth_runtime import mcp_oauth_metadata

        os.environ.pop("MCP_SUPPORTED_SCOPES", None)
        payload: Mapping[str, object] = mcp_oauth_metadata()
        self.assertEqual(
            payload["scopes_supported"],
            ["sections:search", "agreements:search", "agreements:read", "agreements:read_fulltext"],
        )

    def test_scopes_follow_mcp_supported_scopes_env(self) -> None:
        from backend.auth.mcp_oauth_runtime import mcp_oauth_metadata
        from backend.auth.mcp_scopes import mcp_supported_scopes

        os.environ["MCP_SUPPORTED_SCOPES"] = "sections:search, agreements:read"
        payload: Mapping[str, object] = mcp_oauth_metadata()
        self.assertEqual(payload["scopes_supported"], ["sections:search", "agreements:read"])
        self.assertEqual(payload["scopes_supported"], list(mcp_supported_scopes()))


if __name__ == "__main__":
    unittest.main()
