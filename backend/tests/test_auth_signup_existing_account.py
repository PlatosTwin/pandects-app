"""A sign-up with the email of a verified account: the same answers, and one email to the owner."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import re
from collections.abc import Callable
from datetime import timedelta
from typing import Any
from unittest.mock import patch

from werkzeug.exceptions import ServiceUnavailable

import backend.app as backend_app
from backend.auth import email_runtime
from backend.auth.session_runtime import load_session_token
from backend.extensions import db
from backend.models.auth import AuthSession, AuthSignonEvent, AuthUser, LegalAcceptance
from backend.routes.auth import cookies
from backend.tests.support.app_case import reset_runtime_state
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser

_OWNER_PASSWORD = "owner-password-1"
_TYPED_PASSWORD = "typed-password-2"
_NEW_PASSWORD = "new-password-3"
_RESEND_PATH = "/v1/auth/email/verify/resend"
_NEXT_PATH = "/search?year=2024&q=example#results"
_READABLE_COOKIES = {
    "pdcts_zitadel_pending": cookies._ZITADEL_PENDING_COOKIE_SALT,
    "pdcts_signup": cookies._SIGNUP_COOKIE_SALT,
}


class SignupExistingAccountTests(AuthFlowTestCase):
    # -- accounts -----------------------------------------------------------------

    def _no_account(self) -> None:
        pass

    def _account_with_a_password(self) -> None:
        owner = Browser(self)
        opened = owner.open_link(owner.sign_up_and_get_email(_OWNER_PASSWORD))
        self.assertEqual(self.finish(owner, opened), EMAIL)

    def _account_with_google_only(self) -> None:
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.sign_in_with_google()), EMAIL)
        self.assertIsNone(self.zitadel.user_for(EMAIL).password)

    def _account_without_current_terms(self) -> None:
        self._account_with_a_password()
        with self.app.app_context():
            _ = LegalAcceptance.query.delete()
            db.session.commit()

    def _known_accounts(self) -> tuple[Callable[[], None], ...]:
        return (
            self._account_with_a_password,
            self._account_with_google_only,
            self._account_without_current_terms,
        )

    def _start_with(self, make_account: Callable[[], None]) -> None:
        self.start_over()
        make_account()
        self.zitadel.outbox.clear()
        reset_runtime_state()

    # -- what a caller sees ---------------------------------------------------------

    def _sign_up(self, browser: Browser) -> Any:
        return browser.post(
            "/v1/auth/signup/password",
            {"email": EMAIL, "password": _TYPED_PASSWORD, "next": _NEXT_PATH},
        )

    def _visible(self, res: Any) -> dict[str, object]:
        """Everything in an answer except clock times and the values of opaque cookies."""
        shown_cookies: list[str] = []
        for header in res.headers.getlist("Set-Cookie"):
            pair, _, attributes = header.partition(";")
            name, _, value = pair.partition("=")
            # These two are signed but not encrypted, so the caller can read them.
            if name in _READABLE_COOKIES and value:
                with self.app.app_context():
                    value = cookies._signed_cookie_serializer(_READABLE_COOKIES[name]).loads(value)
                if name == "pdcts_signup":
                    # A digest of a random id, for every account.
                    value = {key: len(digest) for key, digest in value.items()}
            else:
                value = len(value)
            shown_cookies.append(f"{name}={value}; {re.sub(r'Expires=[^;]+', '', attributes)}")
        headers = [(k, v) for k, v in res.headers if k not in {"Set-Cookie", "Date"}]
        return {
            "status": res.status_code,
            "body": res.get_json(),
            "headers": headers,
            "cookies": shown_cookies,
        }

    def _whole_signup(self) -> list[dict[str, object]]:
        browser = Browser(self)
        steps = [
            self._sign_up(browser),
            browser.accept_terms(),
            browser.post(_RESEND_PATH, {"email": EMAIL}),
            browser.accept_terms(),  # The prompt was used.
            self._sign_up(browser),  # A second try from the start.
            browser.accept_terms(),
            self._sign_up(Browser(self)),
        ]
        return [self._visible(res) for res in steps]

    # -- the same answers ------------------------------------------------------------

    def test_every_step_answers_the_same_for_a_new_and_a_known_email(self) -> None:
        self._start_with(self._no_account)
        expected = self._whole_signup()
        self.assertEqual(
            [(step["status"], dict(step["body"])["status" if step["status"] == 200 else "error"])
             for step in expected],
            [
                (200, "legal_required"),
                (200, "verification_required"),
                (200, "verification_required"),
                (400, "terms_prompt_expired"),
                (200, "legal_required"),
                (200, "verification_required"),
                (200, "legal_required"),
            ],
        )
        self.assertEqual([mail.kind for mail in self.zitadel.outbox], ["verify-email"] * 3)
        self.assertEqual(self.account_exists_emails, [])

        for make_account in self._known_accounts():
            with self.subTest(make_account.__name__):
                self._start_with(make_account)
                self.assertEqual(self._whole_signup(), expected)
                self.assertEqual(self.zitadel.outbox, [])
                self.assertEqual(self.account_exists_emails, [EMAIL] * 3)

    def test_the_answers_do_not_show_the_id_of_the_account(self) -> None:
        self._account_with_a_password()
        with self.app.app_context():
            user_id = AuthUser.query.filter_by(email=EMAIL).one().id
        for step in self._whole_signup():
            self.assertNotIn(user_id, str(step))

    def test_an_outage_of_the_provider_answers_the_same_and_sends_nothing(self) -> None:
        answers: dict[str, list[dict[str, object]]] = {}
        for make_account in (self._no_account, self._account_with_a_password):
            self._start_with(make_account)
            down = ServiceUnavailable(description="Remote auth provider is unavailable right now.")
            browser = Browser(self)
            self.zitadel.fail_next("POST", r"/v2/users(/human)?", down)
            steps = [self._sign_up(browser), self._sign_up(browser)]
            self.zitadel.fail_next("POST", r"/v2/users(/[^/]+/email/send)?", down)
            steps += [browser.accept_terms(), browser.accept_terms()]
            answers[make_account.__name__] = [self._visible(res) for res in steps]

        first, second = answers.values()
        self.assertEqual([step["status"] for step in first], [503, 200, 503, 200])
        self.assertEqual(first, second)
        self.assertEqual(self.account_exists_emails, [EMAIL])

    def test_a_failed_email_does_not_change_the_answer(self) -> None:
        self._account_with_a_password()
        browser = Browser(self)
        _ = self._sign_up(browser)
        with (
            patch.object(email_runtime, "send_account_exists_email", side_effect=OSError("down")),
            self.assertLogs(self.app.logger, "ERROR") as logs,
        ):
            self.assert_only_told_to_check_email(browser.accept_terms())
        self.assertIn("Existing-account email failed.", "\n".join(logs.output))
        self.assertNotIn(EMAIL, "\n".join(logs.output))

    def test_each_step_for_a_known_email_waits_as_the_provider_work_would(self) -> None:
        self._account_with_a_password()
        browser = Browser(self)
        for step in (
            lambda: self._sign_up(browser),
            browser.accept_terms,
            lambda: browser.post(_RESEND_PATH, {"email": EMAIL}),
            lambda: browser.post(_RESEND_PATH, {"email": "nobody@example.com"}),
        ):
            self.zitadel.calls.clear()
            with patch.object(backend_app.random, "uniform", return_value=0.0) as delay:
                self.assertEqual(step().status_code, 200)
            self.assertEqual(self.zitadel.calls, [("POST", "/v2/users")])
            delay.assert_called_once()

    # -- the account stays as it is -----------------------------------------------------

    def test_the_signup_changes_nothing_in_the_account(self) -> None:
        self._account_without_current_terms()
        with self.app.app_context():
            sessions = AuthSession.query.count()

        _ = self._whole_signup()

        with self.app.app_context():
            self.assertEqual(AuthSession.query.count(), sessions)
            self.assertEqual(LegalAcceptance.query.count(), 0)
        self.assert_only_password(_OWNER_PASSWORD, fail=(_TYPED_PASSWORD,))

    def test_a_signed_in_owner_stays_signed_in(self) -> None:
        owner = Browser(self)
        opened = owner.open_link(owner.sign_up_and_get_email(_OWNER_PASSWORD))
        token = opened.get_json()["session_token"]
        _ = self._whole_signup()
        with self.app.app_context():
            self.assertIsNotNone(load_session_token(token))

    # -- how many emails one address can get ----------------------------------------------

    def test_one_address_gets_three_emails_a_day_from_all_callers_and_workers(self) -> None:
        self._account_with_a_password()
        for _ in range(6):
            reset_runtime_state()  # Another worker has its own counts.
            browser = Browser(self)
            _ = self._sign_up(browser)
            self.assert_only_told_to_check_email(browser.accept_terms())
            resent = browser.post(_RESEND_PATH, {"email": EMAIL})
            self.assertEqual(resent.status_code, 200)
            self.assertEqual(
                resent.get_json(), {"status": "verification_required", "user": {"email": EMAIL}}
            )
        self.assertEqual(self.account_exists_emails, [EMAIL] * 3)

        with self.app.app_context():
            events = AuthSignonEvent.query.filter_by(action="account_exists_email")
            self.assertEqual(events.count(), 3)
            for event in events:
                event.occurred_at -= timedelta(hours=24)
            db.session.commit()
        _ = Browser(self).post(_RESEND_PATH, {"email": EMAIL})
        self.assertEqual(self.account_exists_emails, [EMAIL] * 4)

    def test_the_limit_of_one_account_leaves_another_alone(self) -> None:
        self._account_with_a_password()
        with self.app.app_context():
            db.session.add(
                AuthUser(email="other@example.com", email_verified_at=backend_app._utc_now())
            )
            db.session.commit()
        for _ in range(4):
            _ = Browser(self).post(_RESEND_PATH, {"email": EMAIL})
        _ = Browser(self).post(_RESEND_PATH, {"email": "other@example.com"})
        self.assertEqual(self.account_exists_emails, [EMAIL] * 3 + ["other@example.com"])

    # -- the email ------------------------------------------------------------------------

    def test_the_reset_link_works_for_an_account_that_only_used_google(self) -> None:
        self._account_with_google_only()

        asked = Browser(self).post("/v1/auth/password-reset/request", {"email": EMAIL})
        self.assertEqual(asked.status_code, 200)
        mail = self.zitadel.last_email("reset-password")
        done = Browser(self).post(
            "/v1/auth/password-reset/confirm",
            {"user_id": mail.user_id, "code": mail.code, "password": _NEW_PASSWORD},
        )

        self.assertEqual(done.status_code, 200)
        for sign_in in (lambda b: b.sign_in(_NEW_PASSWORD), lambda b: b.sign_in_with_google()):
            browser = Browser(self)
            self.assertEqual(self.finish(browser, sign_in(browser)), EMAIL)
