"""Ways to get into an account with a provider user that is not the owner's.

Zitadel lets a person change the email of their own provider user, and have a
code sent to that address in a link of their choice. None of that may reach an
account of someone else.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from threading import Thread
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from werkzeug.exceptions import ServiceUnavailable

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
import backend.app as backend_app
import backend.routes.auth as auth_routes
from backend.auth import identity_links, mcp_runtime
from backend.auth.mcp_runtime import ExternalIdentity
from backend.extensions import db
from backend.models.auth import AuthExternalSubject, AuthOAuthUserGrant, AuthUser
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser
from backend.tests.support.fake_zitadel import ISSUER, FakeUser, SentEmail

_OWNER_PASSWORD = "owner-Pass-123"
_INTRUDER = "intruder@example.net"
_INTRUDER_PASSWORD = "intruder-Pass-123"
_NEW_PASSWORD = "brand-New-456"
_NEW_METHOD = "New sign-in method on your account"
_LINKS = "/v1/auth/external-subjects"


class SignInMethodTests(AuthFlowTestCase):
    def _verified(self, email: str, password: str) -> tuple[Browser, dict[str, str], FakeUser]:
        """A verified account: its browser, the headers of its session and its provider user."""
        browser = Browser(self)
        self.assertEqual(browser.sign_up(password, email).status_code, 200)
        self.assertEqual(browser.accept_terms().status_code, 200)
        res = browser.open_link(self.zitadel.last_email())
        self.assertEqual(res.get_json()["status"], "authenticated", res.get_json())
        headers = {"Authorization": f"Bearer {res.get_json()['session_token']}"}
        return browser, headers, self.zitadel.user_for(email)

    def _link(self, browser: Browser, headers: dict[str, str], user: FakeUser) -> Any:
        return browser.client.post(
            _LINKS, json={"access_token": f"access-{user.id}"}, headers=headers
        )

    def _unlinked_intruder(self) -> FakeUser:
        browser, headers, user = self._verified(_INTRUDER, _INTRUDER_PASSWORD)
        link = browser.client.get(_LINKS, headers=headers).get_json()["links"][0]
        res = browser.client.delete(f"{_LINKS}/{link['id']}", headers=headers)
        self.assertEqual(res.status_code, 200)
        return user

    def _subjects(self) -> set[str]:
        """The provider users that open the owner's account."""
        with self.app.app_context():
            owner = AuthUser.query.filter_by(email=EMAIL).one()
            return {link.subject for link in AuthExternalSubject.query.filter_by(user_id=owner.id)}

    def _reset_request(self) -> list[SentEmail]:
        before = len(self.zitadel.outbox)
        res = Browser(self).post("/v1/auth/password-reset/request", {"email": EMAIL})
        self.assertEqual(res.status_code, 200, res.get_json())
        return self.zitadel.outbox[before:]

    def _reset(self, mail: SentEmail) -> Any:
        return Browser(self).post(
            "/v1/auth/password-reset/confirm",
            {"user_id": mail.user_id, "code": mail.code, "password": _NEW_PASSWORD},
        )

    # -- the email webhook ----------------------------------------------------------------

    def _notify(self, url: str) -> tuple[Any, int]:
        """Send Zitadel's signed request for one email. Returns the answer and the emails sent."""
        body = json.dumps(
            {"contextInfo": {"recipientEmailAddress": EMAIL}, "templateData": {"url": url}}
        ).encode()
        now = str(int(time.time()))
        signature = hmac.new(b"key", f"{now}.".encode() + body, hashlib.sha256).hexdigest()
        with (
            patch.dict(os.environ, {"AUTH_ZITADEL_NOTIFICATION_SIGNING_KEY": "key"}),
            patch.object(auth_routes, "send_pandects_auth_email") as send,
        ):
            res = self.app.test_client().post(
                "/v1/auth/zitadel/notifications/email",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Zitadel-Signature": f"t={now},v1={signature}",
                },
            )
        return res, send.call_count

    def test_emails_never_carry_a_link_to_another_site(self) -> None:
        site = "http://localhost:8080"
        for path in ("/verify-email", "/reset-password/confirm"):
            query = f"{path}?user_id=u&code=c"
            sent, count = self._notify(f"{site}{query}")
            self.assertEqual((sent.status_code, count), (200, 1))
            for url in (
                f"https://evil.example{query}",
                f"{site}.evil.example{query}",
                f"{site}@evil.example{query}",
                f"https://evil.example/?next={site}{query}",
                f"//evil.example{query}",
                f"{site}/other{query}",
            ):
                with self.subTest(url=url):
                    ignored, count = self._notify(url)
                    self.assertEqual((ignored.status_code, count), (202, 0))

    # -- a code for an account that is already open -------------------------------------------

    def test_a_code_sent_to_the_owner_does_not_open_a_verified_account(self) -> None:
        self._verified(EMAIL, _OWNER_PASSWORD)
        owners = self._subjects()
        intruder = self._unlinked_intruder()
        intruder.email, intruder.email_verified, intruder.email_code = EMAIL, False, "code-1"
        mail = SentEmail("verify-email", EMAIL, intruder.id, "code-1")

        self.assert_password_required(Browser(self).open_link(mail))
        refused = Browser(self).open_link(mail, password=_NEW_PASSWORD)
        wrong = Browser(self).open_link(
            SentEmail("verify-email", "x@example.com", "unknown", "code-2"), password=_NEW_PASSWORD
        )

        self.assertEqual(refused.status_code, 400)
        self.assertEqual(refused.get_json()["error"], "verification_link_invalid")
        # The answer does not show that the address has an account.
        self.assertEqual(refused.get_json(), wrong.get_json())
        # The code stayed unused: a verified email there would open the account.
        self.assertFalse(intruder.email_verified)
        self.assertEqual(self._subjects(), owners)
        browser = Browser(self)
        session = self.zitadel.hosted_sign_in(email=_INTRUDER, password=_INTRUDER_PASSWORD)
        self.assert_no_session(browser.sign_in_through_provider(session))
        self.assert_only_password(_OWNER_PASSWORD, fail=(_NEW_PASSWORD, _INTRUDER_PASSWORD))

    def test_tries_at_an_open_accounts_address_count_like_wrong_codes(self) -> None:
        self._verified(EMAIL, _OWNER_PASSWORD)
        intruder = self._unlinked_intruder()
        intruder.email, intruder.email_verified = EMAIL, False
        mail = SentEmail("verify-email", EMAIL, intruder.id, "wrong")
        answers = [Browser(self).open_link(mail, password=_NEW_PASSWORD).status_code for _ in range(9)]
        self.assertEqual(answers, [400] * 8 + [429])

    def test_a_link_for_an_open_account_signs_no_browser_in(self) -> None:
        _browser, _headers, intruder = self._verified(_INTRUDER, _INTRUDER_PASSWORD)
        intruder.email_code = "code-1"
        mail = SentEmail("verify-email", _INTRUDER, intruder.id, "code-1")
        for password in (None, _NEW_PASSWORD):
            res = Browser(self).open_link(mail, password=password)
            self.assert_no_session(res)
            self.assertEqual(res.get_json()["error"], "verification_link_invalid")
        self.assertIn(intruder.id, self.zitadel.users)

    # -- password resets ----------------------------------------------------------------------

    def test_the_reset_email_goes_only_to_the_accounts_address(self) -> None:
        browser, headers, owner = self._verified(EMAIL, _OWNER_PASSWORD)
        intruder = self.zitadel.add_user(
            email=_INTRUDER, password=_INTRUDER_PASSWORD, verified=True
        )
        self.assertEqual(self._link(browser, headers, intruder).status_code, 201)
        self.assertEqual(self.security_notices, [(EMAIL, _NEW_METHOD)])

        # The intruder resets the password of their own provider user.
        intruder.reset_code = "code-1"
        res = self._reset(SentEmail("reset-password", _INTRUDER, intruder.id, "code-1"))
        self.assertEqual(res.status_code, 200, res.get_json())
        self.assertEqual(self._subjects(), {owner.id, intruder.id})
        self.assertEqual(self.security_notices[-1], (EMAIL, "Your password was changed"))

        mails = self._reset_request()
        self.assertEqual([(mail.to, mail.user_id) for mail in mails], [(EMAIL, owner.id)])
        self.assertEqual(self._reset(mails[0]).status_code, 200)
        self.assertEqual(self._subjects(), {owner.id})
        session = self.zitadel.hosted_sign_in(email=_INTRUDER, password=_NEW_PASSWORD)
        intruders_browser = Browser(self)
        res = intruders_browser.sign_in_through_provider(session)
        self.assertEqual(self.finish(intruders_browser, res), _INTRUDER)

    def test_an_owner_whose_own_link_is_gone_gets_the_account_back(self) -> None:
        browser, headers, owner = self._verified(EMAIL, _OWNER_PASSWORD)
        intruder = self.zitadel.add_user(
            email=_INTRUDER, password=_INTRUDER_PASSWORD, verified=True
        )
        self.assertEqual(self._link(browser, headers, intruder).status_code, 201)
        with self.app.app_context():
            AuthExternalSubject.query.filter_by(subject=owner.id).delete()
            db.session.commit()

        # Anyone can ask for a reset, so that alone removes nothing.
        mail = self._reset_request()[0]
        self.assertEqual(mail.to, EMAIL)
        self.assertEqual(self._subjects(), {intruder.id, mail.user_id})
        self.assertEqual(self._reset(mail).status_code, 200)
        self.assertEqual(self._subjects(), {mail.user_id})
        self.assert_only_password(_NEW_PASSWORD, fail=(_OWNER_PASSWORD,))

    def test_an_unproven_address_gets_no_reset_email(self) -> None:
        browser, headers, owner = self._verified(EMAIL, _OWNER_PASSWORD)
        intruder = self.zitadel.add_user(
            email=_INTRUDER, password=_INTRUDER_PASSWORD, verified=True
        )
        with self.app.app_context():
            AuthExternalSubject.query.filter_by(subject=owner.id).delete()
            db.session.commit()
        self.assertEqual(self._link(browser, headers, intruder).status_code, 201)
        intruder.email, intruder.email_verified = EMAIL, False
        self.assertEqual([mail.user_id for mail in self._reset_request()], [owner.id])

    def test_a_reset_code_for_a_user_without_an_account_is_refused(self) -> None:
        self._verified(EMAIL, _OWNER_PASSWORD)
        intruder = self._unlinked_intruder()
        intruder.email, intruder.email_verified, intruder.reset_code = EMAIL, False, "code-1"
        calls = len(self.zitadel.calls)
        res = self._reset(SentEmail("reset-password", EMAIL, intruder.id, "code-1"))
        self.assertEqual(res.status_code, 400)
        self.assertEqual(len(self.zitadel.calls), calls)
        self.assertEqual(intruder.password, _INTRUDER_PASSWORD)

    def test_an_outage_looks_the_same_with_and_without_an_account(self) -> None:
        self._verified(EMAIL, _OWNER_PASSWORD)
        for email in (EMAIL, "nobody@example.com"):
            for method, path in (("GET", r"/v2/users/[^/]+"), ("POST", "/v2/users")):
                self.zitadel.fail_next(method, path, ServiceUnavailable(description="Down"))
            res = Browser(self).post("/v1/auth/password-reset/request", {"email": email})
            self.assertEqual(res.status_code, 503, email)
            self.zitadel._failures.clear()

    # -- a request under way during a reset ------------------------------------------------------

    def _reset_in_another_request(self) -> None:
        def reset() -> None:
            with self.app.app_context():
                self.assertEqual(self._reset(self._reset_request()[0]).status_code, 200)

        other = Thread(target=reset)
        other.start()
        other.join()

    def test_a_link_under_way_during_a_reset_is_refused(self) -> None:
        browser, headers, owner = self._verified(EMAIL, _OWNER_PASSWORD)
        intruder = self.zitadel.add_user(
            email=_INTRUDER, password=_INTRUDER_PASSWORD, verified=True
        )

        def slow_check(**kwargs: Any) -> Any:
            self._reset_in_another_request()
            return self.zitadel.authenticate_external_identity(**kwargs)

        with patch.object(backend_app, "_authenticate_external_identity", slow_check):
            res = self._link(browser, headers, intruder)
        self.assertEqual(res.status_code, 400, res.get_json())
        self.assertEqual(res.get_json()["message"], "Your password was reset. Please sign in again.")
        self.assertEqual(self._subjects(), {owner.id})

    def test_an_mcp_token_link_under_way_during_a_reset_is_refused(self) -> None:
        browser, headers, owner = self._verified(EMAIL, _OWNER_PASSWORD)
        _ = self.zitadel.add_user(email=_INTRUDER, password=_INTRUDER_PASSWORD, verified=True)
        provider_session = self.zitadel.hosted_sign_in(
            email=_INTRUDER, password=_INTRUDER_PASSWORD
        )
        code = self.zitadel.hosted_authorization_code(provider_session)
        start = browser.client.get("/v1/auth/mcp-token/start", headers=headers).get_json()
        state = parse_qs(urlparse(start["authorize_url"]).query)["state"][0]
        self.zitadel.after_next("POST", "/oauth/v2/token", self._reset_in_another_request)
        res = browser.client.post(
            "/v1/auth/zitadel/complete", json={"code": code, "state": state}, headers=headers
        )
        self.assertEqual(res.status_code, 400, res.get_json())
        self.assertEqual(self._subjects(), {owner.id})

    def test_a_token_of_the_provider_ends_with_sign_out_everywhere(self) -> None:
        browser, headers, owner = self._verified(EMAIL, _OWNER_PASSWORD)

        def mcp_status(issued_at: float) -> int:
            identity = ExternalIdentity(
                issuer=ISSUER,
                subject=owner.id,
                scopes=frozenset({"agreements:read"}),
                audiences=frozenset(),
                claims={"iat": int(issued_at)},
            )
            with patch.object(mcp_runtime, "authenticate_external_identity", return_value=identity):
                return Browser(self).client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    headers={"Authorization": "Bearer token", "Accept": "application/json"},
                ).status_code

        self.assertEqual(mcp_status(time.time() - 60), 200)
        res = browser.client.post("/v1/auth/logout/everywhere", headers=headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(mcp_status(time.time() - 60), 401)
        self.assertEqual(mcp_status(time.time() + 1), 200)

    # -- resets ---------------------------------------------------------------------------

    def test_asking_for_a_reset_never_deletes_the_owners_sign_in(self) -> None:
        _browser, _headers, owner = self._verified(EMAIL, _OWNER_PASSWORD)
        owner.email = "changed@example.org"
        self.assertEqual(self._reset_request(), [])
        self.assertIn(owner.id, self.zitadel.users)
        self.assertEqual(Browser(self).sign_in(_OWNER_PASSWORD).status_code, 200)

    def test_a_reset_with_a_lost_answer_says_that_the_password_may_be_new(self) -> None:
        _browser, _headers, owner = self._verified(EMAIL, _OWNER_PASSWORD)
        mail = self._reset_request()[0]

        def lose_the_answer() -> None:
            raise ServiceUnavailable()

        self.zitadel.after_next("POST", f"/v2/users/{owner.id}/password", lose_the_answer)
        res = self._reset(mail)
        self.assertEqual(res.status_code, 503)
        self.assertIn("may already be the new one", res.get_json()["message"])
        self.assertEqual(self._reset(self._reset_request()[0]).status_code, 200)

    def test_a_second_google_tab_does_not_lose_its_sign_in(self) -> None:
        browser = Browser(self)
        self.zitadel.google_profile = {
            "sub": "g", "email": EMAIL, "email_verified": True, "name": "V"
        }
        states = []
        for _ in range(2):
            _ = browser.client.get("/v1/auth/zitadel/google/start")
            states.append(self.zitadel.google_state)
        answers = [
            browser.post(
                "/v1/auth/zitadel/complete",
                {"intent_id": "i", "intent_token": "t", "state": state},
            ).status_code
            for state in states
        ]
        self.assertEqual(answers, [400, 200])

    def test_an_mcp_consent_under_way_during_a_reset_is_refused(self) -> None:
        browser, headers, _owner = self._verified(EMAIL, _OWNER_PASSWORD)
        redirect_uri = "http://127.0.0.1:8123/callback"
        client_id = browser.post(
            "/v1/auth/oauth/register",
            {
                "client_name": "Example app",
                "redirect_uris": [redirect_uri],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        ).get_json()["client_id"]
        body = {"client_id": client_id, "redirect_uri": redirect_uri, "scope": "agreements:read"}
        path = "/v1/auth/oauth/consent"

        lock_user = identity_links.lock_user
        waiting = [True]

        def reset_just_before(*args: Any, **options: Any) -> Any:
            if waiting:
                waiting.clear()
                self._reset_in_another_request()
            return lock_user(*args, **options)

        with patch.object(identity_links, "lock_user", reset_just_before):
            res = browser.client.post(path, json=body, headers=headers)
        self.assertEqual(res.status_code, 400, res.get_json())
        with self.app.app_context():
            self.assertEqual(AuthOAuthUserGrant.query.count(), 0)

    # -- notices ------------------------------------------------------------------------------

    def test_the_owner_hears_of_a_second_sign_in_with_the_same_email(self) -> None:
        self._verified(EMAIL, _OWNER_PASSWORD)
        self.assertEqual(self.security_notices, [])
        other = self.zitadel.add_user(email=_INTRUDER, password=_INTRUDER_PASSWORD, verified=True)
        other.email = EMAIL
        for _ in range(2):
            browser = Browser(self)
            session = self.zitadel.hosted_sign_in(email=_INTRUDER, password=_INTRUDER_PASSWORD)
            self.assertEqual(self.finish(browser, browser.sign_in_through_provider(session)), EMAIL)
        self.assertEqual(self.security_notices, [(EMAIL, _NEW_METHOD)])
        with self.app.app_context():
            self.assertEqual(AuthExternalSubject.query.filter_by(issuer=ISSUER).count(), 2)
