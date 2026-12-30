"""A password reset signs out every browser and disconnects every MCP app."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from base64 import urlsafe_b64encode
from hashlib import sha256
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlencode, urlparse

from sqlalchemy.exc import OperationalError
from werkzeug.exceptions import ServiceUnavailable

import backend.app as backend_app
from backend.auth.api_keys import lookup_api_key
from backend.extensions import db
from backend.models.auth import AuthUser, LegalAcceptance
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser
from backend.tests.support.fake_zitadel import SentEmail

_OLD_PASSWORD = "old-password-1"
_NEW_PASSWORD = "new-password-2"
_CONFIRM_PATH = "/v1/auth/password-reset/confirm"
_REDIRECT_URI = "https://app.example.com/callback"
_CODE_VERIFIER = "v" * 64


def _database_down() -> OperationalError:
    return OperationalError("UPDATE", {}, Exception("the database is gone"))


class PasswordResetSignOutTests(AuthFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        owner = Browser(self)
        mail = owner.sign_up_and_get_email(_OLD_PASSWORD)
        self.assertEqual(self.finish(owner, owner.open_link(mail)), EMAIL)

    # -- steps ------------------------------------------------------------------------

    def _signed_in(self) -> tuple[Browser, dict[str, str]]:
        browser = Browser(self)
        res = browser.sign_in(_OLD_PASSWORD)
        self.assertEqual(res.status_code, 200, res.get_json())
        return browser, {"Authorization": f"Bearer {res.get_json()['session_token']}"}

    def _reset_email(self) -> SentEmail:
        res = Browser(self).post("/v1/auth/password-reset/request", {"email": EMAIL})
        self.assertEqual(res.status_code, 200)
        return self.zitadel.last_email("reset-password")

    def _confirm(self, browser: Browser, mail: SentEmail, **extra: object) -> Any:
        return browser.post(
            _CONFIRM_PATH,
            {"user_id": mail.user_id, "code": mail.code, "password": _NEW_PASSWORD, **extra},
        )

    def _me(self, browser: Browser, session: dict[str, str]) -> int:
        return browser.client.get("/v1/auth/me", headers=session).status_code

    def _register_app(self, browser: Browser) -> str:
        res = browser.post(
            "/v1/auth/oauth/register",
            {
                "client_name": "Example MCP app",
                "redirect_uris": [_REDIRECT_URI],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(res.status_code, 201, res.get_json())
        return res.get_json()["client_id"]

    def _consent(self, browser: Browser, session: dict[str, str], client_id: str, scope: str) -> Any:
        return browser.client.post(
            "/v1/auth/oauth/consent",
            json={"client_id": client_id, "redirect_uri": _REDIRECT_URI, "scope": scope},
            headers=session,
        )

    def _authorize(self, browser: Browser, session: dict[str, str], client_id: str) -> Any:
        """Open the authorization page. Returns the parsed address it redirects to."""
        challenge = urlsafe_b64encode(sha256(_CODE_VERIFIER.encode()).digest()).rstrip(b"=").decode()
        query = urlencode(
            {
                "client_id": client_id,
                "redirect_uri": _REDIRECT_URI,
                "response_type": "code",
                "scope": "agreements:read",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        res = browser.client.get(f"/v1/auth/oauth/authorize?{query}", headers=session)
        self.assertEqual(res.status_code, 302, res.get_json(silent=True))
        return urlparse(res.headers["Location"])

    def _authorization_code(self, browser: Browser, session: dict[str, str], client_id: str) -> str:
        return parse_qs(self._authorize(browser, session, client_id).query)["code"][0]

    def _token(self, client_id: str, **form: str) -> Any:
        return Browser(self).client.post(
            "/v1/auth/oauth/token", data={"client_id": client_id, "redirect_uri": _REDIRECT_URI, **form}
        )

    def _exchange(self, client_id: str, code: str) -> Any:
        return self._token(
            client_id, grant_type="authorization_code", code=code, code_verifier=_CODE_VERIFIER
        )

    # -- tests ------------------------------------------------------------------------

    def test_a_reset_signs_out_every_browser_and_disconnects_mcp_apps(self) -> None:
        laptop, laptop_session = self._signed_in()
        phone, phone_session = self._signed_in()
        client_id = self._register_app(laptop)
        granted = self._consent(laptop, laptop_session, client_id, "agreements:read sections:search")
        self.assertEqual(granted.status_code, 200, granted.get_json())
        tokens = self._exchange(client_id, self._authorization_code(laptop, laptop_session, client_id))
        self.assertEqual(tokens.status_code, 200, tokens.get_json())
        unused_code = self._authorization_code(laptop, laptop_session, client_id)
        created = laptop.client.post(
            "/v1/auth/api-keys", json={"name": "script"}, headers=laptop_session
        )
        self.assertEqual(created.status_code, 200, created.get_json())
        api_key = created.get_json()["api_key_plaintext"]

        res = self._confirm(Browser(self), self._reset_email())

        self.assertEqual(res.status_code, 200, res.get_json())
        self.assertEqual(res.get_json(), {"status": "updated"})
        self.assertEqual(self._me(laptop, laptop_session), 401)
        self.assertEqual(self._me(phone, phone_session), 401)
        refreshed = self._token(
            client_id, grant_type="refresh_token", refresh_token=tokens.get_json()["refresh_token"]
        )
        self.assertEqual((refreshed.status_code, refreshed.get_json()["error"]), (400, "invalid_grant"))
        exchanged = self._exchange(client_id, unused_code)
        self.assertEqual((exchanged.status_code, exchanged.get_json()["error"]), (400, "invalid_grant"))
        with self.app.app_context():
            self.assertIsNotNone(lookup_api_key(api_key))
        self.assert_only_password(_NEW_PASSWORD, fail=(_OLD_PASSWORD,))

        # The app has to ask again. The new consent covers only what it asks for now.
        owner = Browser(self)
        session = {"Authorization": f"Bearer {owner.sign_in(_NEW_PASSWORD).get_json()['session_token']}"}
        self.assertEqual(self._authorize(owner, session, client_id).path, "/oauth/consent")
        again = self._consent(owner, session, client_id, "agreements:read")
        self.assertEqual(again.status_code, 200, again.get_json())
        self.assertEqual(again.get_json()["scope"], "agreements:read")
        code = self._authorization_code(owner, session, client_id)
        self.assertEqual(self._exchange(client_id, code).status_code, 200)

    def test_another_account_stays_signed_in(self) -> None:
        other = Browser(self)
        other_mail_count = len(self.zitadel.outbox)
        self.assertEqual(other.sign_up(_OLD_PASSWORD, "other@example.com").status_code, 200)
        self.assertEqual(other.accept_terms().status_code, 200)
        self.assertEqual(len(self.zitadel.outbox), other_mail_count + 1)
        opened = other.open_link(self.zitadel.outbox[-1])
        session = {"Authorization": f"Bearer {opened.get_json()['session_token']}"}

        self.assertEqual(self._confirm(Browser(self), self._reset_email()).status_code, 200)

        self.assertEqual(self._me(other, session), 200)

    def test_a_wrong_code_signs_nobody_out(self) -> None:
        browser, session = self._signed_in()
        mail = self._reset_email()

        res = browser.post(
            _CONFIRM_PATH, {"user_id": mail.user_id, "code": "wrong", "password": _NEW_PASSWORD}
        )

        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._me(browser, session), 200)
        self.assert_only_password(_OLD_PASSWORD, fail=(_NEW_PASSWORD,))

    def test_an_old_local_password_stops_working(self) -> None:
        with self.app.app_context():
            user = AuthUser.query.filter_by(email=EMAIL).one()
            user.password_hash = backend_app.generate_password_hash(_OLD_PASSWORD)
            db.session.commit()

        self.assertEqual(self._confirm(Browser(self), self._reset_email()).status_code, 200)

        self.assert_only_password(_NEW_PASSWORD, fail=(_OLD_PASSWORD,))

    def test_a_terms_prompt_from_before_the_reset_gives_no_session(self) -> None:
        with self.app.app_context():
            _ = LegalAcceptance.query.delete()
            db.session.commit()
        intruder, owner = Browser(self), Browser(self)
        self.assertEqual(intruder.sign_in(_OLD_PASSWORD).get_json()["status"], "legal_required")

        self.assertEqual(self._confirm(Browser(self), self._reset_email()).status_code, 200)

        self.assert_no_session(intruder.accept_terms())
        self.assertEqual(self.finish(owner, owner.sign_in(_NEW_PASSWORD)), EMAIL)

    def test_a_failed_sign_out_is_reported_and_can_be_repeated(self) -> None:
        laptop, laptop_session = self._signed_in()
        owner = Browser(self)
        mail = self._reset_email()
        with patch.object(db.session, "commit", side_effect=_database_down()):
            failed = self._confirm(owner, mail)

        self.assertEqual(failed.status_code, 503)
        self.assertEqual(
            failed.get_json(),
            {
                "error": "sign_out_incomplete",
                "message": "Your password was changed, but we could not sign out your other "
                "browsers and MCP apps. Try again.",
            },
        )
        self.assertEqual(self._me(laptop, laptop_session), 200)
        self.assert_only_password(_NEW_PASSWORD, fail=(_OLD_PASSWORD,))

        # Only the browser that sent the code may repeat the second half.
        for browser in (Browser(self), laptop):
            refused = self._confirm(browser, mail, sign_out_only=True)
            self.assertEqual(refused.status_code, 400, refused.get_json())
        self.assertEqual(self._me(laptop, laptop_session), 200)

        calls = len(self.zitadel.calls)
        done = self._confirm(owner, mail, sign_out_only=True)
        self.assertEqual((done.status_code, done.get_json()), (200, {"status": "updated"}))
        self.assertEqual(len(self.zitadel.calls), calls)
        self.assertEqual(self._me(laptop, laptop_session), 401)
        self.assertEqual(self._confirm(owner, mail, sign_out_only=True).status_code, 400)

    def test_the_code_is_not_used_when_the_database_or_the_provider_is_down(self) -> None:
        browser, session = self._signed_in()
        mail = self._reset_email()
        calls = len(self.zitadel.calls)
        with patch(
            "backend.auth.identity_links.linked_user_for_subject", side_effect=_database_down()
        ):
            self.assertEqual(self._confirm(Browser(self), mail).status_code, 503)
        self.assertEqual(len(self.zitadel.calls), calls)
        self.zitadel.fail_next("POST", r"/v2/users/[^/]+/password", ServiceUnavailable(description="Down"))
        down = self._confirm(Browser(self), mail)
        self.assertEqual((down.status_code, down.get_json()["error"]), (503, "service_unavailable"))
        self.assertEqual(self._me(browser, session), 200)

        self.assertEqual(self._confirm(Browser(self), mail).status_code, 200)
