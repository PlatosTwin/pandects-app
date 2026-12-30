"""Only the person who owns the email ends up with access to a new account.

Anyone can type any email into the sign-up form. These tests run whole sign-ups
through HTTP, from several browsers, against a provider that keeps state.
"""

from __future__ import annotations

import os
import re
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from werkzeug.exceptions import Conflict, NotFound, ServiceUnavailable

import backend.app as backend_app
from backend.auth import email_runtime
from backend.extensions import db
from backend.models.auth import AuthExternalSubject, AuthUser
from backend.services import side_effects
from backend.tests.support.app_case import AuthDbTestCase
from backend.tests.support.fake_zitadel import (
    FAKE_ZITADEL_ENV,
    ISSUER,
    FakeUser,
    FakeZitadel,
    SentEmail,
)

_EMAIL = "victim@example.com"
_STRANGER_PASSWORD = "stranger-password-1"
_VICTIM_PASSWORD = "victim-password-2"
_CHOSEN_PASSWORD = "chosen-later-password-3"
_LEGAL = {"legal": {"checked_at_ms": 1700000000000, "docs": ["tos", "privacy", "license"]}}
_VERIFY_PATH = "/v1/auth/email/verify/confirm"


class Browser:
    """One person's browser: its own cookies and its own network address."""

    _addresses = 0

    def __init__(self, test: SignupTakeoverTests) -> None:
        Browser._addresses += 1
        self._environ = {"REMOTE_ADDR": f"10.0.{Browser._addresses // 250}.{Browser._addresses % 250 + 1}"}
        self._zitadel = test.zitadel
        self.client = test.app.test_client()

    def post(self, path: str, json: dict[str, object]) -> Any:
        return self.client.post(path, json=json, environ_base=self._environ)

    def sign_up(self, password: str, email: str = _EMAIL) -> Any:
        return self.post("/v1/auth/signup/password", {"email": email, "password": password})

    def accept_terms(self) -> Any:
        return self.post("/v1/auth/zitadel/finalize", _LEGAL)

    def sign_up_and_get_email(self, password: str) -> SentEmail:
        """Sign up, accept the terms if asked, and return the email that was sent."""
        before = len(self._zitadel.outbox)
        res = self.sign_up(password)
        assert res.status_code == 200, res.get_json()
        if res.get_json()["status"] == "legal_required":
            res = self.accept_terms()
        assert res.get_json()["status"] == "verification_required", res.get_json()
        assert len(self._zitadel.outbox) == before + 1
        return self._zitadel.outbox[-1]

    def open_link(self, mail: SentEmail, password: str | None = None) -> Any:
        body: dict[str, object] = {"user_id": mail.user_id, "code": mail.code}
        if password is not None:
            body["password"] = password
        return self.post(_VERIFY_PATH, body)

    def sign_in(self, password: str, email: str = _EMAIL) -> Any:
        return self.post("/v1/auth/login/password", {"email": email, "password": password})

    def sign_in_through_provider(self, session_id: str | None) -> Any:
        """Come back from ZITADEL's own sign-in page with an open session there."""
        code = self._zitadel.hosted_authorization_code(session_id)
        start = self.client.get("/v1/auth/zitadel/start", environ_base=self._environ)
        state = parse_qs(urlparse(start.get_json()["authorize_url"]).query)["state"][0]
        return self.post("/v1/auth/zitadel/complete", {"code": code or "none", "state": state})

    def sign_in_with_google(self, *, sub: str = "google-sub", email: str = _EMAIL) -> Any:
        self._zitadel.google_profile = {
            "sub": sub, "email": email, "email_verified": True, "name": "Victim Person",
        }
        assert self.client.get("/v1/auth/zitadel/google/start", environ_base=self._environ).status_code == 200
        return self.post(
            "/v1/auth/zitadel/complete", {"intent_id": "intent-1", "intent_token": "intent-token-1"}
        )


class SignupTakeoverTests(AuthDbTestCase):
    @classmethod
    @contextmanager
    def _test_env(cls) -> Generator[None]:
        with super()._test_env():
            os.environ.update(FAKE_ZITADEL_ENV)
            yield

    def setUp(self) -> None:
        super().setUp()
        self.zitadel = FakeZitadel()
        for target, name, value in (
            (backend_app, "_oauth_fetch_json", self.zitadel.fetch),
            (backend_app, "_authenticate_external_identity", self.zitadel.authenticate_external_identity),
            (backend_app, "_auth_enumeration_delay", lambda: None),
            (email_runtime, "send_resend_text_email", lambda **_kwargs: None),
            (email_runtime, "send_welcome_email", lambda **_kwargs: None),
            (side_effects, "ASYNC_SIDE_EFFECTS_ENABLED", False),
        ):
            _ = self.enterContext(patch.object(target, name, value))

    # -- assertions ---------------------------------------------------------------

    def _finish(self, browser: Browser, res: Any) -> str:
        """Accept the terms if asked, then return the email that is signed in."""
        self.assertEqual(res.status_code, 200, res.get_json())
        if res.get_json()["status"] == "legal_required":
            res = browser.accept_terms()
            self.assertEqual(res.status_code, 200, res.get_json())
        self.assertEqual(res.get_json()["status"], "authenticated")
        me = browser.client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {res.get_json()['session_token']}"}
        )
        self.assertEqual(me.status_code, 200)
        return me.get_json()["user"]["email"]

    def _assert_no_session(self, res: Any) -> None:
        self.assertGreaterEqual(res.status_code, 400, res.get_json())
        self.assertNotIn("session_token", res.get_json())

    def _assert_password_required(self, res: Any) -> None:
        self.assertEqual(res.status_code, 200, res.get_json())
        self.assertEqual(res.get_json(), {"status": "password_required", "next_path": "/account"})

    def _assert_only_password(self, works: str, *, fail: tuple[str, ...]) -> None:
        for password in fail:
            self._assert_no_session(Browser(self).sign_in(password))
        browser = Browser(self)
        self.assertEqual(self._finish(browser, browser.sign_in(works)), _EMAIL)

    def _assert_account_closed(self) -> None:
        with self.app.app_context():
            self.assertIsNone(AuthUser.query.filter_by(email=_EMAIL).one().email_verified_at)

    # -- the attack, and its variants -----------------------------------------------

    def test_stranger_signs_up_first_then_the_victim_signs_up_and_verifies(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        stranger_mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        stranger_session = self.zitadel.hosted_sign_in(email=_EMAIL, password=_STRANGER_PASSWORD)
        self.assertIsNotNone(stranger_session)

        victim_mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        opened = victim.open_link(victim_mail)

        self.assertEqual(self._finish(victim, opened), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))
        self._assert_no_session(stranger.sign_in_through_provider(stranger_session))
        self._assert_no_session(stranger.accept_terms())
        self._assert_no_session(stranger.open_link(stranger_mail))
        self._assert_no_session(stranger.open_link(victim_mail))
        self._assert_no_session(stranger.open_link(victim_mail, _STRANGER_PASSWORD))

    def test_stranger_signs_up_and_the_victim_only_opens_the_email(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        stranger_session = self.zitadel.hosted_sign_in(email=_EMAIL, password=_STRANGER_PASSWORD)

        self._assert_password_required(victim.open_link(mail))
        self._assert_account_closed()
        # The question did not use up the code.
        opened = victim.open_link(mail, _VICTIM_PASSWORD)

        self.assertEqual(self._finish(victim, opened), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))
        self._assert_no_session(stranger.sign_in_through_provider(stranger_session))
        self._assert_no_session(stranger.accept_terms())
        self._assert_no_session(stranger.open_link(mail, _STRANGER_PASSWORD))

    def test_victim_signs_up_first_and_the_stranger_signs_up_after(self) -> None:
        victim, stranger = Browser(self), Browser(self)
        first_mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        second_mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)

        # The victim's browser made an earlier sign-up, so it proves nothing
        # about the password that the account has now.
        self._assert_no_session(victim.open_link(first_mail, _CHOSEN_PASSWORD))
        self._assert_password_required(victim.open_link(second_mail))
        opened = victim.open_link(second_mail, _CHOSEN_PASSWORD)

        self.assertEqual(self._finish(victim, opened), _EMAIL)
        self._assert_only_password(_CHOSEN_PASSWORD, fail=(_STRANGER_PASSWORD, _VICTIM_PASSWORD))

    def test_the_email_opened_on_another_device_asks_for_a_password(self) -> None:
        desktop, phone = Browser(self), Browser(self)
        mail = desktop.sign_up_and_get_email(_VICTIM_PASSWORD)

        self._assert_password_required(phone.open_link(mail))
        opened = phone.open_link(mail, _CHOSEN_PASSWORD)

        self.assertEqual(self._finish(phone, opened), _EMAIL)
        self._assert_only_password(_CHOSEN_PASSWORD, fail=(_VICTIM_PASSWORD,))

    def test_a_repeated_signup_from_one_browser_uses_the_latest_password(self) -> None:
        browser = Browser(self)
        _ = browser.sign_up_and_get_email(_STRANGER_PASSWORD)
        mail = browser.sign_up_and_get_email(_VICTIM_PASSWORD)

        self.assertEqual(self._finish(browser, browser.open_link(mail)), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_a_resent_email_keeps_the_browser_rule(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        _ = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        res = stranger.post("/v1/auth/email/verify/resend", {"email": _EMAIL})
        self.assertEqual(res.status_code, 200)
        resent = self.zitadel.last_email()

        self._assert_password_required(Browser(self).open_link(resent))
        self.assertEqual(self._finish(victim, victim.open_link(resent)), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_a_strangers_open_terms_prompt_gives_nothing_after_verification(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        self.assertEqual(stranger.sign_up(_STRANGER_PASSWORD).get_json()["status"], "legal_required")
        victim_mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self._finish(victim, victim.open_link(victim_mail)), _EMAIL)

        self._assert_no_session(stranger.accept_terms())
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_a_link_from_before_the_deploy_works_through_the_password_form(self) -> None:
        old_user = self._pending_account(password=_STRANGER_PASSWORD, user_id="312345678901234567")
        victim = Browser(self)
        res = victim.post("/v1/auth/email/verify/resend", {"email": _EMAIL})
        self.assertEqual(res.status_code, 200)
        mail = self.zitadel.last_email()
        self.assertEqual(mail.user_id, old_user.id)

        self._assert_password_required(victim.open_link(mail))
        self.assertEqual(self._finish(victim, victim.open_link(mail, _VICTIM_PASSWORD)), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    # -- the browser cookie ------------------------------------------------------------

    def test_the_signup_cookie_is_private_and_names_nobody(self) -> None:
        browser = Browser(self)
        mail = browser.sign_up_and_get_email(_VICTIM_PASSWORD)
        cookie = browser.client.get_cookie("pdcts_signup", path=_VERIFY_PATH)
        assert cookie is not None
        self.assertTrue(cookie.http_only)
        self.assertEqual(cookie.same_site, "Lax")
        self.assertEqual(cookie.max_age, 24 * 60 * 60)
        # The provider's user id is half of an emailed link.
        self.assertNotIn(mail.user_id, cookie.value)
        forged = Browser(self)
        forged.client.set_cookie("pdcts_signup", cookie.value[:-2] + "xx", path=_VERIFY_PATH)
        self._assert_password_required(forged.open_link(mail))

    def test_signup_for_an_open_account_changes_nothing_and_looks_like_a_pending_one(self) -> None:
        owner = Browser(self)
        mail = owner.sign_up_and_get_email(_VICTIM_PASSWORD)
        pending_answer = Browser(self).sign_up(_VICTIM_PASSWORD)
        mail = self.zitadel.last_email()
        self.assertEqual(self._finish(owner, owner.open_link(mail, _VICTIM_PASSWORD)), _EMAIL)
        subject = self.zitadel.user_for(_EMAIL).id
        calls = len(self.zitadel.calls)
        stranger = Browser(self)

        open_answer = stranger.sign_up(_STRANGER_PASSWORD)

        self.assertEqual(len(self.zitadel.calls), calls)
        self.assertEqual(self.zitadel.user_for(_EMAIL).id, subject)
        self.assertEqual(open_answer.status_code, pending_answer.status_code)
        self.assertEqual(open_answer.get_json().keys(), pending_answer.get_json().keys())
        self.assertEqual(open_answer.get_json()["status"], pending_answer.get_json()["status"])

        def cookie_shapes(answer: Any) -> list[str]:
            return [
                re.sub(r"=[^;]+", "=value", header, count=1)
                for header in answer.headers.getlist("Set-Cookie")
            ]

        self.assertEqual(cookie_shapes(open_answer), cookie_shapes(pending_answer))
        self.assertTrue(any(shape.startswith("pdcts_signup=") for shape in cookie_shapes(open_answer)))
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    # -- a failure between the code check and the new password -------------------------

    def test_a_failure_after_the_code_check_never_lets_an_earlier_password_in(self) -> None:
        for method, path in (("GET", r"/v2/users/[^/]+"), ("DELETE", r"/v2/users/[^/]+"), ("POST", "/v2/users/human")):
            with self.subTest(failing=f"{method} {path}"):
                self.setUp_accounts()
                stranger, victim = Browser(self), Browser(self)
                mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
                stranger_session = self.zitadel.hosted_sign_in(email=_EMAIL, password=_STRANGER_PASSWORD)
                self.zitadel.fail_next(method, path, ServiceUnavailable(description="Provider is down"))

                failed = victim.open_link(mail, _VICTIM_PASSWORD)

                self.assertEqual(failed.status_code, 503)
                self._assert_account_closed()
                self._assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))
                self._assert_no_session(stranger.sign_in_through_provider(stranger_session))
                self._assert_no_session(stranger.open_link(mail, _STRANGER_PASSWORD))
                self._assert_account_closed()

                # The provider accepts a code once. This browser may try again.
                retried = victim.open_link(mail, _VICTIM_PASSWORD)
                self.assertEqual(self._finish(victim, retried), _EMAIL)
                self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def setUp_accounts(self) -> None:
        from backend.tests.support.app_case import reset_runtime_state, wipe_auth_tables

        reset_runtime_state()
        wipe_auth_tables(self.app)
        self.zitadel.users.clear()

    def test_a_password_that_the_provider_refuses_can_be_corrected(self) -> None:
        victim = Browser(self)
        mail = Browser(self).sign_up_and_get_email(_STRANGER_PASSWORD)

        refused = victim.open_link(mail, "no-digits-here")
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(refused.get_json()["message"], "Password must contain a number")
        self.assertEqual(self._finish(victim, victim.open_link(mail, _VICTIM_PASSWORD)), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_the_right_to_retry_ends_with_a_newer_signup_or_an_open_account(self) -> None:
        victim = Browser(self)
        mail = Browser(self).sign_up_and_get_email(_STRANGER_PASSWORD)
        self.assertEqual(victim.open_link(mail, "no-digits-here").status_code, 400)
        newer = Browser(self).sign_up_and_get_email(_CHOSEN_PASSWORD)
        self._assert_no_session(victim.open_link(mail, _VICTIM_PASSWORD))
        self._assert_account_closed()

        self.assertEqual(victim.open_link(newer, "no-digits-here").status_code, 400)
        other = Browser(self)
        self._assert_no_session(other.open_link(newer, _VICTIM_PASSWORD))
        self.assertEqual(self._finish(victim, victim.open_link(newer, _VICTIM_PASSWORD)), _EMAIL)
        self._assert_no_session(victim.open_link(newer, _CHOSEN_PASSWORD))
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_CHOSEN_PASSWORD,))

    def test_a_failed_signup_never_leaves_an_earlier_password_usable(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        self.zitadel.fail_next("POST", "/v2/users/human", ServiceUnavailable(description="Provider is down"))
        self.assertEqual(victim.sign_up(_VICTIM_PASSWORD).status_code, 503)
        self._assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))

        mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self._finish(victim, victim.open_link(mail)), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_two_signups_at_once_never_share_one_provider_user(self) -> None:
        _ = Browser(self).sign_up_and_get_email("an-earlier-password-0")
        victim, stranger = Browser(self), Browser(self)
        # The stranger's sign-up creates its provider user after the victim's
        # request deleted the old one and before it creates its own.
        self.zitadel.fail_next(
            "POST",
            "/v2/users/human",
            Conflict(description="User already exists"),
            before=lambda: self.zitadel.add_user(
                email=_EMAIL, password=_STRANGER_PASSWORD, verified=False
            ) and None,
        )
        mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self._finish(victim, victim.open_link(mail)), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))
        self._assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))

    # -- the other ways to a verified account ---------------------------------------------

    def _pending_account(
        self, *, password: str | None, user_id: str | None = None, local_password: str | None = None,
        linked: bool = True,
    ) -> FakeUser:
        """An unverified account that no current sign-up made."""
        remote = self.zitadel.add_user(email=_EMAIL, password=password, verified=False, user_id=user_id)
        with self.app.app_context():
            user = AuthUser()
            user.email = _EMAIL
            if local_password is not None:
                user.password_hash = backend_app.generate_password_hash(local_password)
            db.session.add(user)
            db.session.flush()
            if linked:
                link = AuthExternalSubject()
                link.user_id, link.issuer, link.subject = user.id, ISSUER, remote.id
                db.session.add(link)
            db.session.commit()
        return remote

    def test_google_sign_in_ends_the_strangers_access(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        stranger_session = self.zitadel.hosted_sign_in(email=_EMAIL, password=_STRANGER_PASSWORD)

        self.assertEqual(self._finish(victim, victim.sign_in_with_google()), _EMAIL)

        self._assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))
        self._assert_no_session(stranger.sign_in_through_provider(stranger_session))
        self._assert_no_session(stranger.accept_terms())
        self._assert_no_session(stranger.open_link(mail))
        self._assert_no_session(stranger.open_link(mail, _STRANGER_PASSWORD))
        again = Browser(self)
        self.assertEqual(self._finish(again, again.sign_in_with_google()), _EMAIL)
        self.assertEqual(len(self.zitadel.users), 1)

    def test_google_sign_in_does_not_adopt_an_unverified_provider_user(self) -> None:
        # A sign-up can leave a provider user behind without a local account.
        _ = self.zitadel.add_user(email=_EMAIL, password=_STRANGER_PASSWORD, verified=False)
        stranger, victim = Browser(self), Browser(self)
        stranger_session = self.zitadel.hosted_sign_in(email=_EMAIL, password=_STRANGER_PASSWORD)

        self.assertEqual(self._finish(victim, victim.sign_in_with_google()), _EMAIL)

        self._assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))
        self._assert_no_session(stranger.sign_in_through_provider(stranger_session))

    def test_the_providers_own_sign_in_page_never_opens_a_pending_account(self) -> None:
        for provider_says_verified in (False, True):
            with self.subTest(provider_says_verified=provider_says_verified):
                self.setUp_accounts()
                stranger = Browser(self)
                _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
                self.zitadel.user_for(_EMAIL).email_verified = provider_says_verified
                session = self.zitadel.hosted_sign_in(email=_EMAIL, password=_STRANGER_PASSWORD)

                res = stranger.sign_in_through_provider(session)

                self._assert_no_session(res)
                self.assertEqual(res.get_json()["message"], "Verify your email before signing in.")
                self._assert_account_closed()

    def test_password_reset_on_a_pending_account_does_not_open_it(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        stranger_session = self.zitadel.hosted_sign_in(email=_EMAIL, password=_STRANGER_PASSWORD)
        self.assertEqual(victim.post("/v1/auth/password-reset/request", {"email": _EMAIL}).status_code, 200)
        reset = self.zitadel.last_email("reset-password")
        done = victim.post(
            "/v1/auth/password-reset/confirm",
            {"user_id": reset.user_id, "code": reset.code, "password": _CHOSEN_PASSWORD},
        )
        self.assertEqual(done.status_code, 200, done.get_json())
        self._assert_account_closed()
        self._assert_no_session(victim.sign_in(_CHOSEN_PASSWORD))

        _ = victim.post("/v1/auth/email/verify/resend", {"email": _EMAIL})
        mail = self.zitadel.last_email()
        self._assert_password_required(victim.open_link(mail))
        self.assertEqual(self._finish(victim, victim.open_link(mail, _VICTIM_PASSWORD)), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD, _CHOSEN_PASSWORD))
        self._assert_no_session(stranger.sign_in_through_provider(stranger_session))

    def test_password_reset_requests_never_verify_an_old_local_account(self) -> None:
        with self.app.app_context():
            user = AuthUser()
            user.email = _EMAIL
            user.password_hash = backend_app.generate_password_hash(_STRANGER_PASSWORD)
            db.session.add(user)
            db.session.commit()
        for _attempt in range(3):
            res = Browser(self).post("/v1/auth/password-reset/request", {"email": _EMAIL})
            self.assertEqual(res.status_code, 200)
            self._assert_account_closed()
        self._assert_no_session(Browser(self).sign_in(_STRANGER_PASSWORD))
        self.assertEqual(self.zitadel.last_email("reset-password").to, _EMAIL)

    def test_an_old_local_password_stops_working_when_the_email_is_verified(self) -> None:
        for linked in (True, False):
            for finish in ("signup", "link", "google"):
                with self.subTest(finish=finish, linked=linked):
                    self.setUp_accounts()
                    _ = self._pending_account(
                        password=_STRANGER_PASSWORD, local_password=_STRANGER_PASSWORD, linked=linked
                    )
                    victim = Browser(self)
                    if finish == "signup":
                        mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
                        res = victim.open_link(mail)
                    elif finish == "link":
                        _ = victim.post("/v1/auth/email/verify/resend", {"email": _EMAIL})
                        res = victim.open_link(self.zitadel.last_email(), _VICTIM_PASSWORD)
                    else:
                        res = victim.sign_in_with_google()
                    self.assertEqual(self._finish(victim, res), _EMAIL)
                    self._assert_no_session(Browser(self).sign_in(_STRANGER_PASSWORD))
                    if finish != "google":
                        self._assert_only_password(_VICTIM_PASSWORD, fail=())

    def test_an_open_old_account_never_adopts_an_unverified_provider_user(self) -> None:
        with self.app.app_context():
            user = AuthUser()
            user.email = _EMAIL
            user.email_verified_at = backend_app._utc_now()
            user.password_hash = backend_app.generate_password_hash(_VICTIM_PASSWORD)
            db.session.add(user)
            db.session.commit()
        leftover = self.zitadel.add_user(email=_EMAIL, password=_STRANGER_PASSWORD, verified=False)

        res = Browser(self).post("/v1/auth/password-reset/request", {"email": _EMAIL})

        self.assertEqual(res.status_code, 200)
        self.assertNotIn(leftover.id, self.zitadel.users)
        self.assertNotEqual(self.zitadel.last_email("reset-password").user_id, leftover.id)
        self._assert_no_session(Browser(self).sign_in(_STRANGER_PASSWORD))

    def test_a_signup_does_not_delete_a_provider_user_that_proved_the_email(self) -> None:
        # The provider user is not linked to the account, and its email is
        # verified there. A sign-up form proves nothing, so it may not delete it.
        remote = self._pending_account(password=_CHOSEN_PASSWORD, linked=False)
        remote.email_verified = True
        stranger, owner = Browser(self), Browser(self)

        mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)

        self.assertIs(self.zitadel.user_for(_EMAIL), remote)
        self._assert_password_required(stranger.open_link(mail))
        self.assertEqual(self._finish(owner, owner.open_link(mail, _VICTIM_PASSWORD)), _EMAIL)
        self._assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD, _CHOSEN_PASSWORD))

    def test_a_code_sent_to_another_address_does_not_open_the_account(self) -> None:
        # Whoever holds the provider user could change its email at the provider.
        stranger = Browser(self)
        _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        self.zitadel.user_for(_EMAIL).email = "stranger@example.com"
        _ = stranger.post("/v1/auth/email/verify/resend", {"email": _EMAIL})
        mail = self.zitadel.last_email()
        self.assertEqual(mail.to, "stranger@example.com")

        for password in (None, _STRANGER_PASSWORD):
            self._assert_no_session(stranger.open_link(mail, password))
        self._assert_account_closed()

    def test_the_provider_user_of_a_pending_account_can_be_missing(self) -> None:
        _ = self._pending_account(password=_STRANGER_PASSWORD)
        self.zitadel.users.clear()
        self.zitadel.fail_next("DELETE", r"/v2/users/[^/]+", NotFound(description="User could not be found"))
        victim = Browser(self)
        mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self._finish(victim, victim.open_link(mail)), _EMAIL)
