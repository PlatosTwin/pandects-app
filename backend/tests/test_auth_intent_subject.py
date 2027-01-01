"""Google sign-in through a ZITADEL identity provider intent: which account signs in."""

from __future__ import annotations

import os
import tempfile
import unittest
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

from sqlalchemy import text
from werkzeug.exceptions import BadRequest, Conflict

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
from backend.tests.support.fake_zitadel import state_of

if TYPE_CHECKING:
    from flask import Flask
    from flask.testing import FlaskClient

_ISSUER = "https://pandects-test-zitadel.example.com"
_GOOGLE_IDP_ID = "google-idp-123"
_INTENT_ID = "intent-123"
_INTENT_TOKEN = "intent-token-123"
_LEGAL = {"legal": {"checked_at_ms": 1700000000000, "docs": ["tos", "privacy", "license"]}}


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
        "AUTH_ZITADEL_GOOGLE_IDP_ID": _GOOGLE_IDP_ID,
        "AUTH_ZITADEL_PROJECT_ID": "",
        "AUTH_ZITADEL_PROJECT_NAME": "",
        "TURNSTILE_ENABLED": "0",
    }


def _google_user(*, sub: str, email: str, email_verified: bool = True) -> dict[str, object]:
    return {
        "sub": sub,
        "email": email,
        "email_verified": email_verified,
        "name": "Test Person",
        "given_name": "Test",
        "family_name": "Person",
    }


class _FakeZitadel:
    """The ZITADEL user-service calls that the Google sign-in makes.

    ZITADEL keeps, per Google identity, the ZITADEL user it is linked to (if
    any). ``RetrieveIdentityProviderIntent`` checks the intent token and
    returns the Google profile; it adds the top-level ``userId`` only when
    such a link exists. ``AddHumanUser`` refuses a login name or a Google
    identity that another user already holds.
    """

    def __init__(self) -> None:
        self.google_user: dict[str, object] | None = None
        self.linked_user_by_google_sub: dict[str, str] = {}
        self.user_by_login_name: dict[str, str] = {}
        self.created_users: list[dict[str, object]] = []
        self.retrieve_calls = 0
        self.state = ""

    def link(self, *, google_sub: str, zitadel_user_id: str, login_name: str) -> None:
        self.linked_user_by_google_sub[google_sub] = zitadel_user_id
        self.user_by_login_name[login_name] = zitadel_user_id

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
        body = json_body or {}
        if (method, path) == ("POST", "/v2/idp_intents"):
            self.state = state_of(body)
            return {"authUrl": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"}
        if (method, path) == ("POST", f"/v2/idp_intents/{_INTENT_ID}"):
            return self._retrieve_intent(body)
        if (method, path) == ("POST", "/v2/users/human"):
            return self._add_human_user(body)
        if (method, path) == ("POST", "/v2/users"):
            return self._search_by_login_name(body)
        raise AssertionError(f"Unexpected ZITADEL API request: {method} {path}")

    def _retrieve_intent(self, body: dict[str, object]) -> dict[str, object]:
        self.retrieve_calls += 1
        if self.google_user is None or body != {"idpIntentToken": _INTENT_TOKEN}:
            raise BadRequest(description="Intent token is invalid")
        google_sub = cast(str, self.google_user["sub"])
        response: dict[str, object] = {
            "details": {"sequence": "1", "resourceOwner": "org-1"},
            "idpInformation": {
                "oauth": {"accessToken": "google-access-token", "idToken": "google-id-token"},
                "idpId": _GOOGLE_IDP_ID,
                "userId": google_sub,
                "userName": self.google_user["email"],
                "rawInformation": {"User": dict(self.google_user)},
            },
        }
        linked_user_id = self.linked_user_by_google_sub.get(google_sub)
        if linked_user_id is not None:
            response["userId"] = linked_user_id
        return response

    def _add_human_user(self, body: dict[str, object]) -> dict[str, object]:
        login_name = cast(str, body["username"])
        idp_links = cast(list[dict[str, str]], body.get("idpLinks") or [])
        if login_name in self.user_by_login_name or any(
            idp_link["userId"] in self.linked_user_by_google_sub for idp_link in idp_links
        ):
            raise Conflict(description="User already exists")
        user_id = f"zitadel-created-{len(self.created_users) + 1}"
        self.created_users.append(body)
        self.user_by_login_name[login_name] = user_id
        for idp_link in idp_links:
            assert idp_link["idpId"] == _GOOGLE_IDP_ID
            self.linked_user_by_google_sub[idp_link["userId"]] = user_id
        return {"userId": user_id}

    def _search_by_login_name(self, body: dict[str, object]) -> dict[str, object]:
        queries = cast(list[dict[str, dict[str, str]]], body["queries"])
        user_id = self.user_by_login_name.get(queries[0]["loginNameQuery"]["loginName"])
        return {"result": [{"userId": user_id}] if user_id is not None else []}


class GoogleIntentSubjectTests(unittest.TestCase):
    """The account that signs in comes from ZITADEL's answer for the intent."""

    app: Flask
    env: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        auth_db = tempfile.NamedTemporaryFile(
            prefix="pandects_auth_intent_", suffix=".sqlite", delete=False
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
        from backend.auth import email_runtime
        from backend.extensions import db
        from backend.services import side_effects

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
        auth_routes._ZITADEL_API_TOKEN_CACHE.clear()
        self.zitadel = _FakeZitadel()
        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", self.zitadel.fetch))
        for sender in ("send_resend_text_email", "send_welcome_email"):
            _ = self.enterContext(patch.object(email_runtime, sender, lambda **_kwargs: None))
        _ = self.enterContext(patch.object(side_effects, "ASYNC_SIDE_EFFECTS_ENABLED", False))

    # -- fixtures -----------------------------------------------------------

    def _local_user(self, *, email: str, zitadel_user_id: str | None) -> str:
        import backend.app as backend_app
        from backend.extensions import db
        from backend.models.auth import AuthExternalSubject, AuthUser, LegalAcceptance

        with self.app.app_context():
            user = AuthUser()
            user.email = email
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
            if zitadel_user_id is not None:
                link = AuthExternalSubject()
                link.user_id = user.id
                link.issuer = _ISSUER
                link.subject = zitadel_user_id
                db.session.add(link)
            db.session.commit()
            return cast(str, user.id)

    def _links(self) -> set[tuple[str, str]]:
        from backend.models.auth import AuthExternalSubject, AuthUser

        with self.app.app_context():
            emails = {user.id: user.email for user in AuthUser.query.all()}
            return {(emails[link.user_id], link.subject) for link in AuthExternalSubject.query.all()}

    def _signon_events(self) -> list[tuple[str, str]]:
        from backend.extensions import db

        with self.app.app_context():
            with db.engines["auth"].begin() as conn:
                rows = conn.execute(
                    text(
                        "SELECT u.email, e.action FROM auth_signon_events e "
                        "JOIN auth_users u ON u.id = e.user_id ORDER BY e.id"
                    )
                ).fetchall()
        return [(cast(str, row[0]), cast(str, row[1])) for row in rows]

    def _session_count(self) -> int:
        from backend.extensions import db

        with self.app.app_context():
            with db.engines["auth"].begin() as conn:
                return cast(int, conn.execute(text("SELECT COUNT(*) FROM auth_sessions")).scalar())

    def _complete(self, client: FlaskClient, *, user_id: str | None = None, state: str | None = None):
        start = client.get("/v1/auth/zitadel/google/start?next=/account")
        self.assertEqual(start.status_code, 200)
        body = {
            "intent_id": _INTENT_ID,
            "intent_token": _INTENT_TOKEN,
            "state": self.zitadel.state if state is None else state,
        }
        if user_id is not None:
            body["user_id"] = user_id
        return client.post("/v1/auth/zitadel/complete", json=body)

    def _signed_in_email(self, client: FlaskClient, payload: dict[str, object]) -> str:
        self.assertEqual(payload.get("status"), "authenticated")
        me = client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {payload['session_token']}"}
        )
        self.assertEqual(me.status_code, 200)
        return cast(str, me.get_json()["user"]["email"])

    def _assert_refused(self, res) -> None:
        self.assertEqual(res.status_code, 400)
        payload = res.get_json()
        self.assertEqual(payload["message"], "Invalid authorization state.")
        self.assertNotIn("session_token", payload)
        self.assertEqual(self.zitadel.retrieve_calls, 1)
        self.assertEqual(self._session_count(), 0)
        self.assertEqual(self._signon_events(), [])
        self.assertEqual(self.zitadel.created_users, [])

    # -- the state from the start of the sign-in --------------------------------

    def test_an_intent_from_another_sign_in_is_refused(self):
        """A link with someone else's intent must not sign this browser in to their account."""
        _ = self._local_user(email="stranger@example.com", zitadel_user_id="zitadel-stranger")
        self.zitadel.google_user = _google_user(sub="stranger-sub", email="stranger@example.com")
        self.zitadel.link(
            google_sub="stranger-sub", zitadel_user_id="zitadel-stranger", login_name="stranger@example.com"
        )
        for state in ("", "another-state", "\u00e9"):
            with self.subTest(state=state):
                client = self.app.test_client()
                res = self._complete(client, state=state)
                self.assertEqual(res.status_code, 400)
                self.assertEqual(res.get_json()["message"], "Invalid authorization state.")
                # The refusal ends the sign-in, so the state cannot be guessed again.
                again = client.post(
                    "/v1/auth/zitadel/complete",
                    json={
                        "intent_id": _INTENT_ID,
                        "intent_token": _INTENT_TOKEN,
                        "state": self.zitadel.state,
                    },
                )
                self.assertEqual(again.status_code, 400)
        self.assertEqual(self.zitadel.retrieve_calls, 0)
        self.assertEqual(self._session_count(), 0)

    # -- a ``user_id`` in the request body ------------------------------------

    def test_body_user_id_is_refused_when_the_intent_has_no_linked_user(self):
        _ = self._local_user(email="member@example.com", zitadel_user_id="zitadel-member")
        self.zitadel.google_user = _google_user(sub="google-sub-caller", email="caller@example.com")
        links_before = self._links()

        res = self._complete(self.app.test_client(), user_id="zitadel-member")

        self._assert_refused(res)
        self.assertEqual(self._links(), links_before)

    def test_body_user_id_is_refused_when_the_intent_links_another_user(self):
        _ = self._local_user(email="member@example.com", zitadel_user_id="zitadel-member")
        _ = self._local_user(email="caller@example.com", zitadel_user_id="zitadel-caller")
        self.zitadel.google_user = _google_user(sub="google-sub-caller", email="caller@example.com")
        self.zitadel.link(
            google_sub="google-sub-caller",
            zitadel_user_id="zitadel-caller",
            login_name="caller@example.com",
        )
        links_before = self._links()

        res = self._complete(self.app.test_client(), user_id="zitadel-member")

        self._assert_refused(res)
        self.assertEqual(self._links(), links_before)

    def test_body_user_id_is_not_stored_as_a_link_for_the_caller(self):
        _ = self._local_user(email="caller@example.com", zitadel_user_id="zitadel-caller")
        self.zitadel.google_user = _google_user(sub="google-sub-caller", email="caller@example.com")
        links_before = self._links()

        res = self._complete(self.app.test_client(), user_id="zitadel-id-without-a-local-account")

        self._assert_refused(res)
        self.assertEqual(self._links(), links_before)

    def test_body_user_id_that_matches_the_linked_user_signs_in(self):
        _ = self._local_user(email="member@example.com", zitadel_user_id="zitadel-member")
        self.zitadel.google_user = _google_user(sub="google-sub-member", email="member@example.com")
        self.zitadel.link(
            google_sub="google-sub-member",
            zitadel_user_id="zitadel-member",
            login_name="member@example.com",
        )
        client = self.app.test_client()

        res = self._complete(client, user_id="zitadel-member")

        self.assertEqual(res.status_code, 200)
        self.assertEqual(self._signed_in_email(client, res.get_json()), "member@example.com")

    # -- returning user: ZITADEL already links the Google identity ---------------

    def test_returning_user_signs_in_as_the_user_zitadel_links(self):
        _ = self._local_user(email="member@example.com", zitadel_user_id="zitadel-member")
        _ = self._local_user(email="other@example.com", zitadel_user_id="zitadel-other")
        self.zitadel.google_user = _google_user(sub="google-sub-member", email="member@example.com")
        self.zitadel.link(
            google_sub="google-sub-member",
            zitadel_user_id="zitadel-member",
            login_name="member@example.com",
        )
        links_before = self._links()
        client = self.app.test_client()

        res = self._complete(client)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(self._signed_in_email(client, res.get_json()), "member@example.com")
        self.assertEqual(self._signon_events(), [("member@example.com", "login")])
        self.assertEqual(self._links(), links_before)
        self.assertEqual(self.zitadel.created_users, [])

    def test_returning_user_is_found_by_the_zitadel_link_not_by_the_google_email(self):
        # The Google account now reports a new address; ZITADEL still links the
        # same Google identity to the same user.
        _ = self._local_user(email="member@example.com", zitadel_user_id="zitadel-member")
        self.zitadel.google_user = _google_user(
            sub="google-sub-member", email="member-new-address@example.com"
        )
        self.zitadel.link(
            google_sub="google-sub-member",
            zitadel_user_id="zitadel-member",
            login_name="member@example.com",
        )
        links_before = self._links()
        client = self.app.test_client()

        res = self._complete(client)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(self._signed_in_email(client, res.get_json()), "member@example.com")
        self.assertEqual(self._links(), links_before)
        self.assertEqual(self.zitadel.created_users, [])

    # -- new user: sign-up through Google ---------------------------------------

    def test_google_user_created_before_registration_reopened_can_finish_signup(self):
        self.zitadel.google_user = _google_user(sub="google-sub", email="visitor@example.com")
        self.zitadel.link(
            google_sub="google-sub",
            zitadel_user_id="zitadel-existing",
            login_name="visitor@example.com",
        )
        client = self.app.test_client()

        first = self._complete(client)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.get_json()["status"], "legal_required")
        self.assertEqual(self.zitadel.created_users, [])
        self.assertEqual(self._links(), {("visitor@example.com", "zitadel-existing")})
        self.assertEqual(self._session_count(), 0)

        finalize = client.post("/v1/auth/zitadel/finalize", json=_LEGAL)
        self.assertEqual(finalize.status_code, 200)
        self.assertEqual(self._signed_in_email(client, finalize.get_json()), "visitor@example.com")

    def test_new_user_is_created_linked_and_signed_in_and_can_return(self):
        self.zitadel.google_user = _google_user(sub="google-sub-new", email="new@example.com")
        client = self.app.test_client()

        first = self._complete(client)

        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.get_json()["status"], "legal_required")
        self.assertEqual(first.get_json()["user"]["email"], "new@example.com")
        self.assertEqual(len(self.zitadel.created_users), 1)
        self.assertEqual(
            self.zitadel.created_users[0]["idpLinks"],
            [{"idpId": _GOOGLE_IDP_ID, "userId": "google-sub-new", "userName": "Test Person"}],
        )
        self.assertEqual(self._links(), {("new@example.com", "zitadel-created-1")})
        finalize = client.post("/v1/auth/zitadel/finalize", json=_LEGAL)
        self.assertEqual(finalize.status_code, 200)
        self.assertEqual(self._signed_in_email(client, finalize.get_json()), "new@example.com")

        returning_client = self.app.test_client()
        second = self._complete(returning_client)

        self.assertEqual(second.status_code, 200)
        self.assertEqual(
            self._signed_in_email(returning_client, second.get_json()), "new@example.com"
        )
        self.assertEqual(len(self.zitadel.created_users), 1)
        self.assertEqual(self._links(), {("new@example.com", "zitadel-created-1")})

    # -- existing account, first Google sign-in: matched by verified email ---------

    def test_existing_account_signs_in_with_google_for_the_first_time(self):
        _ = self._local_user(email="member@example.com", zitadel_user_id="zitadel-password-user")
        _ = self._local_user(email="other@example.com", zitadel_user_id="zitadel-other")
        self.zitadel.google_user = _google_user(sub="google-sub-member", email="member@example.com")
        self.zitadel.user_by_login_name["member@example.com"] = "zitadel-password-user"
        links_before = self._links()
        client = self.app.test_client()

        res = self._complete(client)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(self._signed_in_email(client, res.get_json()), "member@example.com")
        self.assertEqual(self._signon_events(), [("member@example.com", "login")])
        self.assertEqual(self._links(), links_before)
        self.assertEqual(self.zitadel.created_users, [])

    def test_existing_account_is_not_matched_by_an_unverified_google_email(self):
        _ = self._local_user(email="member@example.com", zitadel_user_id="zitadel-password-user")
        self.zitadel.google_user = _google_user(
            sub="google-sub-caller", email="member@example.com", email_verified=False
        )
        links_before = self._links()

        res = self._complete(self.app.test_client())

        self.assertEqual(res.status_code, 400)
        self.assertNotIn("session_token", res.get_json())
        self.assertEqual(self._session_count(), 0)
        self.assertEqual(self._links(), links_before)
        self.assertEqual(self.zitadel.created_users, [])


if __name__ == "__main__":
    _ = unittest.main()
