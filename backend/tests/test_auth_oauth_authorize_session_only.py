"""GET /v1/auth/oauth/authorize trusts only the website session.

POST /v1/auth/oauth/browser-session and its pdcts_oauth_browser cookie were removed.
"""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import os
import tempfile
import unittest
from typing import TYPE_CHECKING
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from itsdangerous import URLSafeTimedSerializer

if TYPE_CHECKING:
    from flask import Flask
    from flask.testing import FlaskClient

_ZITADEL_ISSUER = "https://pandects-test-zitadel.example.com"
_AUTH_SECRET = "test-auth-secret"
_CLIENT_ID = "session-only-client"
_REDIRECT_URI = "https://codex.example.com/callback"
_SCOPE = "agreements:read"
_FINALIZE_PATH = "/v1/auth/zitadel/finalize"
_LEGAL: dict[str, object] = {
    "legal": {"checked_at_ms": 1700000000000, "docs": ["tos", "privacy", "license"]}
}


def _base_env(*, auth_db_uri: str) -> dict[str, str]:
    return {
        "SKIP_MAIN_DB_REFLECTION": "1",
        "AUTH_SECRET_KEY": _AUTH_SECRET,
        "PUBLIC_API_BASE_URL": "http://localhost:5000",
        "PUBLIC_FRONTEND_BASE_URL": "http://localhost:8080",
        "AUTH_DATABASE_URI": auth_db_uri,
        "AUTH_SESSION_TRANSPORT": "cookie",
        "MCP_IDENTITY_PROVIDER": "zitadel",
        "MCP_ZITADEL_CLIENT_ID": "test-zitadel-client-id",
        "MCP_OIDC_ISSUER": _ZITADEL_ISSUER,
        "MCP_OIDC_AUDIENCE": "https://api.pandects.org/mcp",
        "AUTH_ZITADEL_API_TOKEN": "test-zitadel-api-token",
        "TURNSTILE_ENABLED": "0",
    }


def _old_browser_cookie(user_id: str) -> str:
    """A pdcts_oauth_browser value signed the way the removed route signed it."""
    serializer = URLSafeTimedSerializer(secret_key=_AUTH_SECRET, salt="pandects-oauth-browser-cookie")
    return serializer.dumps({"user_id": user_id})


class OAuthAuthorizeSessionOnlyTests(unittest.TestCase):
    app: Flask
    env: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        auth_db = tempfile.NamedTemporaryFile(prefix="pandects_authorize_session_", suffix=".sqlite", delete=False)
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
        cls.addClassCleanup(cls._dispose_engines)

    @classmethod
    def _dispose_engines(cls) -> None:
        from backend.extensions import db

        with cls.app.app_context():
            for engine in db.engines.values():
                engine.dispose()

    def setUp(self) -> None:
        import backend.app as backend_app
        from backend.extensions import db

        self.enterContext(patch.dict(os.environ, self.env))
        backend_app._rate_limit_state.clear()
        backend_app._endpoint_rate_limit_state.clear()
        with self.app.app_context():
            with db.engines["auth"].begin() as conn:
                for table in reversed(db.metadatas["auth"].sorted_tables):
                    conn.execute(table.delete())

    def _seed_granted_user(self) -> tuple[str, str]:
        """A verified user with current legal acceptances, a linked Zitadel
        subject and a grant for the test client. Returns (user_id, session token)."""
        import backend.app as backend_app
        from backend.extensions import db
        from backend.models.auth import (
            AuthExternalSubject,
            AuthOAuthClient,
            AuthOAuthUserGrant,
            AuthUser,
            LegalAcceptance,
        )

        with self.app.app_context():
            user = AuthUser()
            user.email = "authorize-session@example.com"
            user.password_hash = backend_app.generate_password_hash("password123")
            user.email_verified_at = backend_app._utc_now()
            db.session.add(user)
            db.session.flush()
            checked_at = backend_app._utc_now()
            for document, meta in backend_app._LEGAL_DOCS.items():
                acceptance = LegalAcceptance()
                acceptance.user_id = user.id
                acceptance.document = document
                acceptance.version = meta["version"]
                acceptance.document_hash = meta["sha256"]
                acceptance.checked_at = checked_at
                acceptance.submitted_at = checked_at
                db.session.add(acceptance)
            link = AuthExternalSubject()
            link.user_id = user.id
            link.issuer = _ZITADEL_ISSUER
            link.subject = "authorize-session-zitadel-user"
            db.session.add(link)
            oauth_client = AuthOAuthClient()
            oauth_client.client_id = _CLIENT_ID
            oauth_client.client_name = "Session-only client"
            oauth_client.redirect_uris = [_REDIRECT_URI]
            oauth_client.token_endpoint_auth_method = "none"
            oauth_client.grant_types = ["authorization_code", "refresh_token"]
            oauth_client.response_types = ["code"]
            db.session.add(oauth_client)
            grant = AuthOAuthUserGrant()
            grant.user_id = user.id
            grant.client_id = _CLIENT_ID
            grant.scope = _SCOPE
            db.session.add(grant)
            db.session.commit()
            user_id = user.id
            with self.app.test_request_context("/v1/auth/zitadel/complete", method="POST"):
                token = backend_app._issue_session_token(user_id)
        return user_id, token

    def _authorize(self, client: FlaskClient):
        return client.get(
            "/v1/auth/oauth/authorize",
            query_string={
                "client_id": _CLIENT_ID,
                "redirect_uri": _REDIRECT_URI,
                "response_type": "code",
                "scope": _SCOPE,
                "state": "test-state",
                "code_challenge": "test-challenge",
                "code_challenge_method": "S256",
            },
        )

    def test_browser_session_route_is_gone(self) -> None:
        _user_id, token = self._seed_granted_user()
        client = self.app.test_client()

        res = client.post("/v1/auth/oauth/browser-session", headers={"Authorization": f"Bearer {token}"})

        self.assertIn(res.status_code, (404, 405))
        self.assertIsNone(client.get_cookie("pdcts_oauth_browser", path="/v1/auth/oauth"))

    def test_browser_session_path_is_not_exempt_from_csrf(self) -> None:
        from backend.auth.session_runtime import csrf_required

        with self.app.test_request_context(
            "/v1/auth/oauth/browser-session",
            method="POST",
            headers={"Cookie": "pdcts_session=some-session"},
        ):
            self.assertTrue(csrf_required("/v1/auth/oauth/browser-session"))

    def test_authorize_ignores_old_browser_cookie_without_session(self) -> None:
        user_id, _token = self._seed_granted_user()
        client = self.app.test_client()
        client.set_cookie("pdcts_oauth_browser", _old_browser_cookie(user_id), path="/v1/auth/oauth")

        res = self._authorize(client)

        self.assertEqual(res.status_code, 302)
        location = urlparse(res.headers["Location"])
        self.assertEqual(f"{location.scheme}://{location.netloc}{location.path}", "http://localhost:8080/login")
        self.assertNotIn("code", parse_qs(location.query))

    def test_authorize_with_session_cookie_issues_code(self) -> None:
        _user_id, token = self._seed_granted_user()
        client = self.app.test_client()
        client.set_cookie("pdcts_session", token, path="/")

        res = self._authorize(client)

        self.assertEqual(res.status_code, 302)
        location = urlparse(res.headers["Location"])
        self.assertEqual(f"{location.scheme}://{location.netloc}{location.path}", _REDIRECT_URI)
        params = parse_qs(location.query)
        self.assertEqual(params["state"], ["test-state"])
        self.assertEqual(len(params["code"]), 1)

    # -- the terms prompt that the authorization page starts --------------------------------

    def _browser_with_an_open_terms_prompt(self) -> tuple[FlaskClient, str]:
        """A signed-in browser that has to accept new terms. Returns it with its prompt cookie."""
        from backend.extensions import db
        from backend.models.auth import LegalAcceptance

        _user_id, token = self._seed_granted_user()
        with self.app.app_context():
            _ = LegalAcceptance.query.delete()
            db.session.commit()
        client = self.app.test_client()
        client.set_cookie("pdcts_session", token, path="/")
        self.assertIn("terms=required", self._authorize(client).headers["Location"])
        prompt = client.get_cookie("pdcts_zitadel_pending", path=_FINALIZE_PATH)
        assert prompt is not None
        return client, prompt.value

    def _post(self, client: FlaskClient, path: str, json: dict[str, object] | None = None):
        _ = client.get("/v1/auth/csrf")
        csrf = client.get_cookie("pdcts_csrf")
        assert csrf is not None
        return client.post(path, json=json, headers={"X-CSRF-Token": csrf.value})

    def test_logout_ends_an_open_terms_prompt(self) -> None:
        client, _prompt = self._browser_with_an_open_terms_prompt()

        self.assertEqual(self._post(client, "/v1/auth/logout").status_code, 200)

        self.assertIsNone(client.get_cookie("pdcts_zitadel_pending", path=_FINALIZE_PATH))
        self.assertEqual(self._post(client, _FINALIZE_PATH, _LEGAL).status_code, 400)
        self.assertIsNone(client.get_cookie("pdcts_session"))

    def test_a_kept_terms_cookie_does_not_undo_a_logout(self) -> None:
        client, prompt = self._browser_with_an_open_terms_prompt()
        self.assertEqual(self._post(client, "/v1/auth/logout").status_code, 200)
        client.set_cookie("pdcts_zitadel_pending", prompt, path=_FINALIZE_PATH)

        res = self._post(client, _FINALIZE_PATH, _LEGAL)

        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["message"], "You are signed out. Please sign in again.")
        self.assertIsNone(client.get_cookie("pdcts_session"))

    def test_a_terms_prompt_needs_the_session_of_the_same_person(self) -> None:
        import backend.app as backend_app
        from backend.extensions import db
        from backend.models.auth import AuthUser

        client, _prompt = self._browser_with_an_open_terms_prompt()
        with self.app.app_context():
            other = AuthUser()
            other.email = "another-person@example.com"
            other.email_verified_at = backend_app._utc_now()
            db.session.add(other)
            db.session.commit()
            with self.app.test_request_context("/v1/auth/zitadel/complete", method="POST"):
                token = backend_app._issue_session_token(other.id)
        client.set_cookie("pdcts_session", token, path="/")

        self.assertEqual(self._post(client, _FINALIZE_PATH, _LEGAL).status_code, 400)

    def test_a_terms_prompt_finishes_in_the_live_session(self) -> None:
        client, _prompt = self._browser_with_an_open_terms_prompt()

        res = self._post(client, _FINALIZE_PATH, _LEGAL)

        self.assertEqual(res.status_code, 200, res.get_json())
        self.assertEqual(res.get_json()["status"], "authenticated")

    def test_an_expired_terms_prompt_starts_again_only_through_the_authorization_page(self) -> None:
        client, _prompt = self._browser_with_an_open_terms_prompt()

        with patch("backend.routes.auth.cookies._ZITADEL_PENDING_COOKIE_MAX_AGE", -1):
            expired = self._post(client, _FINALIZE_PATH, _LEGAL)
        self.assertEqual(expired.status_code, 400)
        self.assertEqual(
            expired.get_json(),
            {
                "error": "terms_prompt_expired",
                "message": "This page expired. Please sign in again.",
            },
        )
        # Nothing was accepted, so the page asks again. It sends no code to the app.
        location = urlparse(self._authorize(client).headers["Location"])
        self.assertEqual(location.path, "/login")
        self.assertEqual(parse_qs(location.query)["terms"], ["required"])
        self.assertEqual(self._post(client, _FINALIZE_PATH, _LEGAL).status_code, 200)
        self.assertIn("code", parse_qs(urlparse(self._authorize(client).headers["Location"]).query))

        # A signed-out browser gets no new prompt from the same address.
        stranger = self.app.test_client()
        location = urlparse(self._authorize(stranger).headers["Location"])
        self.assertNotIn("terms", parse_qs(location.query))
        self.assertIsNone(stranger.get_cookie("pdcts_zitadel_pending", path=_FINALIZE_PATH))


if __name__ == "__main__":
    unittest.main()
