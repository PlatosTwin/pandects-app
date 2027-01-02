"""The terms prompt (`/v1/auth/zitadel/finalize`): when it ends in a session."""

from __future__ import annotations

import os
import tempfile
import unittest
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

from sqlalchemy import text
from werkzeug.exceptions import BadRequest

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

if TYPE_CHECKING:
    from flask import Flask
    from flask.testing import FlaskClient
    from werkzeug.test import TestResponse

_ISSUER = "https://pandects-test-zitadel.example.com"
_LEGAL = {"legal": {"checked_at_ms": 1700000000000, "docs": ["tos", "privacy", "license"]}}
_ZITADEL_USER_ID = "zitadel-member"
_EMAIL = "member@example.com"
_PASSWORD = "the-member-password-1"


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
        "MCP_OIDC_ISSUER": _ISSUER,
        "MCP_OIDC_AUDIENCE": "https://api.pandects.org/mcp",
        "AUTH_ZITADEL_API_TOKEN": "test-zitadel-api-token",
        "AUTH_ZITADEL_PROJECT_ID": "",
        "AUTH_ZITADEL_PROJECT_NAME": "",
        "TURNSTILE_ENABLED": "0",
    }


class _FakeZitadel:
    """One ZITADEL user with a password, and the calls the website makes for it.

    A session gets the password factor only after a check with the right
    password, as in ZITADEL's session service.
    """

    def __init__(self) -> None:
        self.email_verified = True
        self.calls: list[tuple[str | None, str]] = []
        self.user_id = _ZITADEL_USER_ID
        self.sent_verification_emails = 0
        self._sessions_with_password: set[str] = set()

    def fetch(
        self,
        url: str,
        *,
        data: dict[str, str] | None = None,
        json_body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        method: str | None = None,
    ) -> dict[str, object]:
        assert data is None
        assert headers == {"Authorization": "Bearer test-zitadel-api-token"}
        assert url.startswith(_ISSUER)
        path = url[len(_ISSUER) :]
        self.calls.append((method, path))
        body = json_body or {}
        if (method, path) == ("DELETE", f"/v2/users/{self.user_id}"):
            return {}
        if (method, path) == ("POST", "/v2/users"):
            return {"result": [{"userId": self.user_id}]}
        if (method, path) == ("POST", "/v2/users/human"):
            self.user_id = f"{self.user_id}-new"
            return {"userId": self.user_id}
        if (method, path) == ("GET", f"/v2/users/{self.user_id}"):
            return {
                "user": {
                    "human": {
                        "profile": {"displayName": "Member"},
                        "email": {"email": _EMAIL, "isVerified": self.email_verified},
                    }
                }
            }
        if (method, path) == ("POST", f"/v2/users/{self.user_id}/email/send"):
            self.sent_verification_emails += 1
            return {}
        if (method, path) == ("POST", "/v2/sessions"):
            assert body == {"checks": {"user": {"loginName": _EMAIL}}}
            return {"sessionId": "session-1"}
        if (method, path) == ("PATCH", "/v2/sessions/session-1"):
            if body != {"checks": {"password": {"password": _PASSWORD}}}:
                raise BadRequest(description="Password is invalid")
            self._sessions_with_password.add("session-1")
            return {}
        if (method, path) == ("GET", "/v2/sessions/session-1"):
            factors: dict[str, object] = {"user": {"id": self.user_id}}
            if "session-1" in self._sessions_with_password:
                factors["password"] = {"verifiedAt": "2026-01-01T00:00:00Z"}
            return {"session": {"factors": factors}}
        raise AssertionError(f"Unexpected ZITADEL API request: {method} {path}")


class PendingFinalizeTests(unittest.TestCase):
    """Only a caller who proved who they are gets a session from the terms prompt."""

    app: Flask
    env: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        auth_db = tempfile.NamedTemporaryFile(
            prefix="pandects_auth_pending_", suffix=".sqlite", delete=False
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

    def setUp(self) -> None:
        import backend.app as backend_app
        import backend.routes.auth as auth_routes
        from backend.extensions import db
        from backend.services import notifications

        _ = self.enterContext(patch.dict(os.environ, self.env))
        with self.app.app_context():
            with db.engines["auth"].begin() as conn:
                for table in (
                    "auth_sessions",
                    "legal_acceptances",
                    "auth_external_subjects",
                    "auth_signon_events",
                    "auth_users",
                ):
                    _ = conn.execute(text(f"DELETE FROM {table}"))
        backend_app._rate_limit_state.clear()
        backend_app._endpoint_rate_limit_state.clear()
        backend_app._account_login_failure_state.clear()
        auth_routes._ZITADEL_API_TOKEN_CACHE.clear()
        self.zitadel = _FakeZitadel()
        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", self.zitadel.fetch))
        self.account_exists_emails: list[str] = []
        _ = self.enterContext(
            patch.object(
                notifications,
                "_run_in_background",
                lambda _send: self.account_exists_emails.append(_EMAIL),
            )
        )

    # -- fixtures -----------------------------------------------------------

    def _member_without_current_terms(self, *, verified: bool) -> str:
        import backend.app as backend_app
        from backend.extensions import db
        from backend.models.auth import AuthExternalSubject, AuthUser

        self.zitadel.email_verified = verified
        with self.app.app_context():
            user = AuthUser()
            user.email = _EMAIL
            user.email_verified_at = backend_app._utc_now() if verified else None
            db.session.add(user)
            db.session.flush()
            link = AuthExternalSubject()
            link.user_id = user.id
            link.issuer = _ISSUER
            link.subject = _ZITADEL_USER_ID
            db.session.add(link)
            db.session.commit()
            return cast(str, user.id)

    def _mark_email_verified(self) -> None:
        import backend.app as backend_app
        from backend.extensions import db
        from backend.models.auth import AuthUser

        self.zitadel.email_verified = True
        with self.app.app_context():
            user = AuthUser.query.filter_by(email=_EMAIL).one()
            user.email_verified_at = backend_app._utc_now()
            db.session.commit()

    def _count(self, table: str) -> int:
        from backend.extensions import db

        with self.app.app_context():
            with db.engines["auth"].begin() as conn:
                return cast(int, conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar())

    def _assert_no_session_and_no_terms_recorded(self) -> None:
        self.assertEqual(self._count("auth_sessions"), 0)
        self.assertEqual(self._count("auth_signon_events"), len(self.account_exists_emails))
        self.assertEqual(self._count("legal_acceptances"), 0)

    def _assert_only_told_to_check_email(self, finalize: TestResponse) -> None:
        self.assertEqual(finalize.status_code, 200)
        payload = finalize.get_json()
        self.assertEqual(payload.keys(), {"status", "next_path", "user"})
        self.assertEqual(payload["status"], "verification_required")

    def _signup(self, client: FlaskClient):
        return client.post(
            "/v1/auth/signup/password",
            json={"email": _EMAIL, "password": "a-password-typed-into-the-signup-form"},
        )

    # -- the sign-up form does not prove who the caller is -------------------------

    def test_signup_with_the_email_of_a_verified_account_ends_in_an_email_to_its_owner(self):
        user_id = self._member_without_current_terms(verified=True)
        client = self.app.test_client()

        signup = self._signup(client)

        self.assertEqual(signup.status_code, 200)
        payload = signup.get_json()
        self.assertEqual(payload["status"], "legal_required")
        self.assertEqual(payload["user"]["email"], _EMAIL)
        self.assertNotEqual(payload["user"]["id"], user_id)

        finalize = client.post("/v1/auth/zitadel/finalize", json=_LEGAL)

        self._assert_only_told_to_check_email(finalize)
        self.assertEqual(self.account_exists_emails, [_EMAIL])
        self._assert_no_session_and_no_terms_recorded()
        self.assertEqual(self.zitadel.sent_verification_emails, 0)

    def test_finalize_gives_no_session_for_a_prompt_that_the_signup_form_started(self):
        # The sign-up form starts the terms prompt for an account whose email
        # is not verified yet. The email is verified before the prompt is
        # answered.
        _ = self._member_without_current_terms(verified=False)
        client = self.app.test_client()
        signup = self._signup(client)
        self.assertEqual(signup.status_code, 200)
        self.assertEqual(signup.get_json()["status"], "legal_required")
        self._mark_email_verified()

        finalize = client.post("/v1/auth/zitadel/finalize", json=_LEGAL)

        self._assert_only_told_to_check_email(finalize)
        self.assertEqual(self.account_exists_emails, [_EMAIL])
        self._assert_no_session_and_no_terms_recorded()

    def test_signup_prompt_for_an_unverified_account_still_sends_the_verification_email(self):
        _ = self._member_without_current_terms(verified=False)
        client = self.app.test_client()
        signup = self._signup(client)
        self.assertEqual(signup.get_json()["status"], "legal_required")

        finalize = client.post("/v1/auth/zitadel/finalize", json=_LEGAL)

        self.assertEqual(finalize.status_code, 200)
        payload = finalize.get_json()
        self.assertEqual(payload["status"], "verification_required")
        self.assertNotIn("session_token", payload)
        self.assertEqual(self.zitadel.sent_verification_emails, 1)
        self.assertEqual(self._count("auth_sessions"), 0)
        self.assertEqual(self._count("legal_acceptances"), 3)

    # -- a password check proves who the caller is -----------------------------------

    def test_finalize_signs_in_after_a_password_login_started_the_prompt(self):
        _ = self._member_without_current_terms(verified=True)
        client = self.app.test_client()

        login = client.post("/v1/auth/login/password", json={"email": _EMAIL, "password": _PASSWORD})

        self.assertEqual(login.status_code, 200)
        self.assertEqual(login.get_json()["status"], "legal_required")
        self.assertEqual(self._count("auth_sessions"), 0)

        finalize = client.post("/v1/auth/zitadel/finalize", json=_LEGAL)

        self.assertEqual(finalize.status_code, 200)
        payload = finalize.get_json()
        self.assertEqual(payload["status"], "authenticated")
        me = client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {payload['session_token']}"}
        )
        self.assertEqual(me.get_json()["user"]["email"], _EMAIL)
        self.assertEqual(self._count("legal_acceptances"), 3)

    def test_a_wrong_password_starts_no_terms_prompt(self):
        _ = self._member_without_current_terms(verified=True)
        client = self.app.test_client()

        login = client.post(
            "/v1/auth/login/password", json={"email": _EMAIL, "password": "not-the-password-1"}
        )
        self.assertEqual(login.status_code, 401)

        finalize = client.post("/v1/auth/zitadel/finalize", json=_LEGAL)

        self.assertEqual(finalize.status_code, 400)
        self._assert_no_session_and_no_terms_recorded()


if __name__ == "__main__":
    _ = unittest.main()
