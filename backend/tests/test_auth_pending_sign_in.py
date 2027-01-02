"""Password sign-in checks the password before it says that the email is not verified."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from typing import Any
from unittest.mock import patch

import backend.app as backend_app
from backend.core import rate_limit
from backend.extensions import db
from backend.models.auth import AuthExternalSubject, AuthSession, AuthUser, LegalAcceptance
from backend.routes.auth import website_auth
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser

_PASSWORD = "right-password-1"
_SECOND_PASSWORD = "second-password-2"
_WRONG_PASSWORD = "wrong-password-3"


class PendingSignInTests(AuthFlowTestCase):
    def _sign_in(self, password: str, email: str = EMAIL) -> Any:
        return Browser(self).sign_in(password, email)

    def _failures(self, email: str = EMAIL) -> int:
        state = rate_limit.account_login_failure_state.get(rate_limit.account_login_key(email))
        return 0 if state is None else int(state["count"])

    def _assert_refused(self, res: Any) -> None:
        self.assertEqual(res.status_code, 401)
        self.assertEqual(
            res.get_json(), {"error": "unauthorized", "message": "Invalid email or password."}
        )
        self.assertEqual(res.headers.getlist("Set-Cookie"), [])

    def _assert_asked_to_verify(self, res: Any) -> None:
        self.assertEqual(res.status_code, 400)
        self.assertEqual(
            res.get_json(), {"error": "bad_request", "message": "Verify your email before signing in."}
        )
        self.assertEqual(res.headers.getlist("Set-Cookie"), [])
        self.assert_account_closed()
        with self.app.app_context():
            self.assertEqual(AuthSession.query.count(), 0)

    # -- a pending account ------------------------------------------------------------

    def test_a_wrong_password_gets_the_answer_of_an_unknown_email(self) -> None:
        for accepted_terms in (False, True):
            with self.subTest(accepted_terms=accepted_terms):
                self.start_over()
                browser = Browser(self)
                self.assertEqual(browser.sign_up(_PASSWORD).status_code, 200)
                if accepted_terms:
                    self.assertEqual(browser.accept_terms().status_code, 200)
                with patch.object(website_auth, "hold_answer") as hold:
                    pending = self._sign_in(_WRONG_PASSWORD)
                    unknown = self._sign_in(_WRONG_PASSWORD, "nobody@example.com")
                self._assert_refused(pending)
                self._assert_refused(unknown)
                self.assertEqual(hold.call_count, 2)
                self.assertEqual((self._failures(), self._failures("nobody@example.com")), (1, 1))

    def test_the_right_password_asks_to_verify_the_email(self) -> None:
        _ = Browser(self).sign_up_and_get_email(_PASSWORD)
        self._assert_refused(self._sign_in(_WRONG_PASSWORD))

        self._assert_asked_to_verify(self._sign_in(_PASSWORD))

        # It is no failure, and it does not clear the one before it.
        self.assertEqual(self._failures(), 1)

    def test_a_missing_provider_user_has_no_right_password(self) -> None:
        _ = Browser(self).sign_up_and_get_email(_PASSWORD)
        self.zitadel.users.clear()
        self._assert_refused(self._sign_in(_PASSWORD))
        self.assertEqual(self._failures(), 1)

    def test_only_the_password_of_the_latest_signup_is_right(self) -> None:
        _ = Browser(self).sign_up_and_get_email(_PASSWORD)
        _ = Browser(self).sign_up_and_get_email(_SECOND_PASSWORD)
        self._assert_refused(self._sign_in(_PASSWORD))
        self._assert_asked_to_verify(self._sign_in(_SECOND_PASSWORD))

    def test_a_verified_provider_email_does_not_open_the_account(self) -> None:
        for linked in (True, False):
            with self.subTest(linked=linked):
                self.start_over()
                _ = Browser(self).sign_up_and_get_email(_PASSWORD)
                self.zitadel.user_for(EMAIL).email_verified = True
                if not linked:
                    with self.app.app_context():
                        _ = AuthExternalSubject.query.delete()
                        db.session.commit()
                self._assert_refused(self._sign_in(_WRONG_PASSWORD))
                self._assert_asked_to_verify(self._sign_in(_PASSWORD))
                self.assertEqual(self._failures(), 1)

    def test_failed_tries_lock_a_pending_account(self) -> None:
        mail = Browser(self).sign_up_and_get_email(_PASSWORD)
        guesser = Browser(self)
        for _ in range(rate_limit.ACCOUNT_LOGIN_FAILURE_LIMIT):
            self._assert_refused(guesser.sign_in(_WRONG_PASSWORD))
        locked = guesser.sign_in(_PASSWORD)
        self.assertEqual((locked.status_code, locked.get_json()["error"]), (429, "rate_limited"))

        # The lock is for passwords. The emailed link still works.
        owner = Browser(self)
        self.assert_password_required(owner.open_link(mail))
        self.assertEqual(self.finish(owner, owner.open_link(mail, _SECOND_PASSWORD)), EMAIL)

    def test_the_owner_can_ask_for_a_new_email_and_then_sign_in(self) -> None:
        browser = Browser(self)
        _ = browser.sign_up_and_get_email(_PASSWORD)
        self._assert_asked_to_verify(browser.sign_in(_PASSWORD))
        res = browser.post("/v1/auth/email/verify/resend", {"email": EMAIL})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.finish(browser, browser.open_link(self.zitadel.last_email())), EMAIL)
        self.assert_only_password(_PASSWORD, fail=(_WRONG_PASSWORD,))

    # -- every other account behaves as before --------------------------------------------

    def test_a_verified_account_signs_in_and_clears_its_failures(self) -> None:
        for terms_current in (True, False):
            with self.subTest(terms_current=terms_current):
                self.start_over()
                owner = Browser(self)
                opened = owner.open_link(owner.sign_up_and_get_email(_PASSWORD))
                self.assertEqual(self.finish(owner, opened), EMAIL)
                if not terms_current:
                    with self.app.app_context():
                        _ = LegalAcceptance.query.delete()
                        db.session.commit()
                self._assert_refused(self._sign_in(_WRONG_PASSWORD))
                self.assertEqual(self._failures(), 1)
                res = owner.sign_in(_PASSWORD)
                self.assertEqual(
                    res.get_json()["status"], "authenticated" if terms_current else "legal_required"
                )
                self.assertEqual(self._failures(), 0)
                self.assertEqual(self.finish(owner, res), EMAIL)

    def test_a_google_only_account_has_no_password(self) -> None:
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.sign_in_with_google()), EMAIL)
        self._assert_refused(self._sign_in(_PASSWORD))
        self.assertEqual(self._failures(), 1)
        again = Browser(self)
        self.assertEqual(self.finish(again, again.sign_in_with_google()), EMAIL)

    def test_an_old_local_password_still_moves_to_the_provider(self) -> None:
        with self.app.app_context():
            db.session.add(
                AuthUser(
                    email=EMAIL,
                    email_verified_at=backend_app._utc_now(),
                    password_hash=backend_app.generate_password_hash(_PASSWORD),
                )
            )
            db.session.commit()
        self._assert_refused(self._sign_in(_WRONG_PASSWORD))
        self.assertEqual(self.zitadel.users, {})
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.sign_in(_PASSWORD)), EMAIL)
        self.assertEqual(self.zitadel.user_for(EMAIL).password, _PASSWORD)
