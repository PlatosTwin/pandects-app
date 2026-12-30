"""Only the person who owns the email ends up with access to a new account.

Anyone can type any email into the sign-up form. These tests run whole sign-ups
through HTTP, from several browsers, against a provider that keeps state.
"""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import re
from typing import Any

from werkzeug.exceptions import Conflict, NotFound, ServiceUnavailable

import backend.app as backend_app
from backend.extensions import db
from backend.models.auth import AuthExternalSubject, AuthUser
from backend.tests.support.auth_flow_case import EMAIL, VERIFY_PATH, AuthFlowTestCase, Browser
from backend.tests.support.fake_zitadel import ISSUER, FakeUser, SentEmail

_STRANGER_PASSWORD = "stranger-password-1"
_VICTIM_PASSWORD = "victim-password-2"
_CHOSEN_PASSWORD = "chosen-later-password-3"


class SignupTakeoverTests(AuthFlowTestCase):
    # -- the attack, and its variants -----------------------------------------------

    def test_stranger_signs_up_first_then_the_victim_signs_up_and_verifies(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        stranger_mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        stranger_session = self.zitadel.hosted_sign_in(email=EMAIL, password=_STRANGER_PASSWORD)
        self.assertIsNotNone(stranger_session)

        victim_mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        opened = victim.open_link(victim_mail)

        self.assertEqual(self.finish(victim, opened), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))
        self.assert_no_session(stranger.sign_in_through_provider(stranger_session))
        self.assert_no_session(stranger.accept_terms())
        self.assert_no_session(stranger.open_link(stranger_mail))
        self.assert_no_session(stranger.open_link(victim_mail))
        self.assert_no_session(stranger.open_link(victim_mail, _STRANGER_PASSWORD))

    def test_stranger_signs_up_and_the_victim_only_opens_the_email(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        stranger_session = self.zitadel.hosted_sign_in(email=EMAIL, password=_STRANGER_PASSWORD)

        self.assert_password_required(victim.open_link(mail))
        self.assert_account_closed()
        # The question did not use up the code.
        opened = victim.open_link(mail, _VICTIM_PASSWORD)

        self.assertEqual(self.finish(victim, opened), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))
        self.assert_no_session(stranger.sign_in_through_provider(stranger_session))
        self.assert_no_session(stranger.accept_terms())
        self.assert_no_session(stranger.open_link(mail, _STRANGER_PASSWORD))

    def test_victim_signs_up_first_and_the_stranger_signs_up_after(self) -> None:
        victim, stranger = Browser(self), Browser(self)
        first_mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        second_mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)

        # The victim's browser made an earlier sign-up, so it proves nothing
        # about the password that the account has now.
        self.assert_no_session(victim.open_link(first_mail, _CHOSEN_PASSWORD))
        self.assert_password_required(victim.open_link(second_mail))
        opened = victim.open_link(second_mail, _CHOSEN_PASSWORD)

        self.assertEqual(self.finish(victim, opened), EMAIL)
        self.assert_only_password(_CHOSEN_PASSWORD, fail=(_STRANGER_PASSWORD, _VICTIM_PASSWORD))

    def test_the_email_opened_on_another_device_asks_for_a_password(self) -> None:
        desktop, phone = Browser(self), Browser(self)
        mail = desktop.sign_up_and_get_email(_VICTIM_PASSWORD)

        self.assert_password_required(phone.open_link(mail))
        opened = phone.open_link(mail, _CHOSEN_PASSWORD)

        self.assertEqual(self.finish(phone, opened), EMAIL)
        self.assert_only_password(_CHOSEN_PASSWORD, fail=(_VICTIM_PASSWORD,))

    def test_a_repeated_signup_from_one_browser_uses_the_latest_password(self) -> None:
        browser = Browser(self)
        _ = browser.sign_up_and_get_email(_STRANGER_PASSWORD)
        mail = browser.sign_up_and_get_email(_VICTIM_PASSWORD)

        self.assertEqual(self.finish(browser, browser.open_link(mail)), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_a_resent_email_keeps_the_browser_rule(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        _ = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        res = stranger.post("/v1/auth/email/verify/resend", {"email": EMAIL})
        self.assertEqual(res.status_code, 200)
        resent = self.zitadel.last_email()

        self.assert_password_required(Browser(self).open_link(resent))
        self.assertEqual(self.finish(victim, victim.open_link(resent)), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_a_strangers_open_terms_prompt_gives_nothing_after_verification(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        self.assertEqual(stranger.sign_up(_STRANGER_PASSWORD).get_json()["status"], "legal_required")
        victim_mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self.finish(victim, victim.open_link(victim_mail)), EMAIL)

        self.assert_only_told_to_check_email(stranger.accept_terms())
        self.assertEqual(self.account_exists_emails, [EMAIL])
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_a_link_from_before_the_deploy_works_through_the_password_form(self) -> None:
        old_user = self._pending_account(password=_STRANGER_PASSWORD, user_id="312345678901234567")
        victim = Browser(self)
        res = victim.post("/v1/auth/email/verify/resend", {"email": EMAIL})
        self.assertEqual(res.status_code, 200)
        mail = self.zitadel.last_email()
        self.assertEqual(mail.user_id, old_user.id)

        self.assert_password_required(victim.open_link(mail))
        self.assertEqual(self.finish(victim, victim.open_link(mail, _VICTIM_PASSWORD)), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    # -- a link that cannot work any more --------------------------------------------------

    def _assert_link_refused(self, res: Any) -> None:
        self.assertEqual(res.status_code, 400)
        self.assertEqual(
            res.get_json(),
            {
                "error": "verification_link_invalid",
                "message": "This link expired, or it was already used or replaced. Get a new email, or sign in.",
            },
        )

    def test_a_replaced_link_is_refused_before_it_asks_for_a_password(self) -> None:
        browser = Browser(self)
        first = browser.sign_up_and_get_email(_STRANGER_PASSWORD)
        second = browser.sign_up_and_get_email(_VICTIM_PASSWORD)

        for opener in (browser, Browser(self)):
            self._assert_link_refused(opener.open_link(first))
        self._assert_link_refused(Browser(self).open_link(first, _CHOSEN_PASSWORD))

        self.assertEqual(self.finish(browser, browser.open_link(second)), EMAIL)

    def test_a_used_link_gets_the_answer_of_an_unknown_one(self) -> None:
        browser = Browser(self)
        mail = browser.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self.finish(browser, browser.open_link(mail)), EMAIL)
        unknown = SentEmail("verify-email", EMAIL, "312345678901234567", mail.code)

        for link in (mail, unknown):
            for password in (None, _CHOSEN_PASSWORD):
                self._assert_link_refused(Browser(self).open_link(link, password))
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_CHOSEN_PASSWORD,))

    def test_an_older_email_for_the_same_signup_is_refused_after_the_password(self) -> None:
        browser, phone = Browser(self), Browser(self)
        mail = browser.sign_up_and_get_email(_VICTIM_PASSWORD)
        _ = browser.post("/v1/auth/email/verify/resend", {"email": EMAIL})

        # Only the provider knows that the code is old, and it checks a code once.
        self.assert_password_required(phone.open_link(mail))
        self._assert_link_refused(phone.open_link(mail, _CHOSEN_PASSWORD))
        self._assert_link_refused(browser.open_link(mail))
        self.assertEqual(self.finish(browser, browser.open_link(self.zitadel.last_email())), EMAIL)

    # -- the browser cookie ------------------------------------------------------------

    def test_the_signup_cookie_is_private_and_names_nobody(self) -> None:
        browser = Browser(self)
        mail = browser.sign_up_and_get_email(_VICTIM_PASSWORD)
        cookie = browser.client.get_cookie("pdcts_signup", path=VERIFY_PATH)
        assert cookie is not None
        self.assertTrue(cookie.http_only)
        self.assertEqual(cookie.same_site, "Lax")
        self.assertEqual(cookie.max_age, 24 * 60 * 60)
        # The provider's user id is half of an emailed link.
        self.assertNotIn(mail.user_id, cookie.value)
        forged = Browser(self)
        forged.client.set_cookie("pdcts_signup", "x" + cookie.value, path=VERIFY_PATH)
        self.assert_password_required(forged.open_link(mail))

    def test_signup_for_an_open_account_changes_nothing_and_looks_like_a_pending_one(self) -> None:
        owner = Browser(self)
        mail = owner.sign_up_and_get_email(_VICTIM_PASSWORD)
        again = Browser(self)
        pending_answer = again.sign_up(_VICTIM_PASSWORD)
        _ = again.accept_terms()
        mail = self.zitadel.last_email()
        self.assertEqual(self.finish(owner, owner.open_link(mail, _VICTIM_PASSWORD)), EMAIL)
        subject = self.zitadel.user_for(EMAIL).id
        calls = len(self.zitadel.calls)
        stranger = Browser(self)

        open_answer = stranger.sign_up(_STRANGER_PASSWORD)

        # Only a lookup, which takes the time of the calls for a pending account.
        self.assertEqual(self.zitadel.calls[calls:], [("POST", "/v2/users")])
        self.assertEqual(self.zitadel.user_for(EMAIL).id, subject)
        self.assertEqual(open_answer.status_code, pending_answer.status_code)
        self.assertEqual(open_answer.get_json(), pending_answer.get_json())

        def cookie_shapes(answer: Any) -> list[str]:
            # Expires is a clock time, so it can differ by a second. Max-Age says the same.
            return [
                re.sub(r"Expires=[^;]+", "Expires=date", re.sub(r"=[^;]+", "=value", header, count=1))
                for header in answer.headers.getlist("Set-Cookie")
            ]

        self.assertEqual(cookie_shapes(open_answer), cookie_shapes(pending_answer))
        self.assertTrue(any(shape.startswith("pdcts_signup=") for shape in cookie_shapes(open_answer)))
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    # -- a failure between the code check and the new password -------------------------

    def test_a_failure_after_the_code_check_never_lets_an_earlier_password_in(self) -> None:
        for method, path in (("GET", r"/v2/users/[^/]+"), ("DELETE", r"/v2/users/[^/]+"), ("POST", "/v2/users/human")):
            with self.subTest(failing=f"{method} {path}"):
                self.start_over()
                stranger, victim = Browser(self), Browser(self)
                mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
                stranger_session = self.zitadel.hosted_sign_in(email=EMAIL, password=_STRANGER_PASSWORD)
                self.zitadel.fail_next(method, path, ServiceUnavailable(description="Provider is down"))

                failed = victim.open_link(mail, _VICTIM_PASSWORD)

                self.assertEqual(failed.status_code, 503)
                self.assert_account_closed()
                self.assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))
                self.assert_no_session(stranger.sign_in_through_provider(stranger_session))
                self.assert_no_session(stranger.open_link(mail, _STRANGER_PASSWORD))
                self.assert_account_closed()

                # The provider accepts a code once. This browser may try again.
                retried = victim.open_link(mail, _VICTIM_PASSWORD)
                self.assertEqual(self.finish(victim, retried), EMAIL)
                self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_a_password_that_the_provider_refuses_can_be_corrected(self) -> None:
        victim = Browser(self)
        mail = Browser(self).sign_up_and_get_email(_STRANGER_PASSWORD)

        refused = victim.open_link(mail, "no-digits-here")
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(refused.get_json()["message"], "Password must contain a number")
        self.assertEqual(self.finish(victim, victim.open_link(mail, _VICTIM_PASSWORD)), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

    def test_the_right_to_retry_ends_with_a_newer_signup_or_an_open_account(self) -> None:
        victim = Browser(self)
        mail = Browser(self).sign_up_and_get_email(_STRANGER_PASSWORD)
        self.assertEqual(victim.open_link(mail, "no-digits-here").status_code, 400)
        newer = Browser(self).sign_up_and_get_email(_CHOSEN_PASSWORD)
        self.assert_no_session(victim.open_link(mail, _VICTIM_PASSWORD))
        self.assert_account_closed()

        self.assertEqual(victim.open_link(newer, "no-digits-here").status_code, 400)
        other = Browser(self)
        self.assert_no_session(other.open_link(newer, _VICTIM_PASSWORD))
        self.assertEqual(self.finish(victim, victim.open_link(newer, _VICTIM_PASSWORD)), EMAIL)
        self.assert_no_session(victim.open_link(newer, _CHOSEN_PASSWORD))
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_CHOSEN_PASSWORD,))

    def test_a_failed_signup_never_leaves_an_earlier_password_usable(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        self.zitadel.fail_next("POST", "/v2/users/human", ServiceUnavailable(description="Provider is down"))
        self.assertEqual(victim.sign_up(_VICTIM_PASSWORD).status_code, 503)
        self.assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))

        mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self.finish(victim, victim.open_link(mail)), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))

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
                email=EMAIL, password=_STRANGER_PASSWORD, verified=False
            ) and None,
        )
        mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self.finish(victim, victim.open_link(mail)), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))
        self.assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))

    def test_two_first_signups_at_once_both_get_the_usual_answer(self) -> None:
        first, second = Browser(self), Browser(self)
        # The first sign-up saves the account while the second waits for the provider.
        self.zitadel.after_next(
            "POST", "/v2/users/human", lambda: self.assertEqual(
                first.sign_up(_STRANGER_PASSWORD).get_json()["status"], "legal_required"
            )
        )
        mail = second.sign_up_and_get_email(_VICTIM_PASSWORD)

        self.assertEqual(self.finish(second, second.open_link(mail)), EMAIL)
        self.assert_only_told_to_check_email(first.accept_terms())
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD,))
        self.assertEqual(len(self.zitadel.users), 1)

    # -- the other ways to a verified account ---------------------------------------------

    def _pending_account(
        self, *, password: str | None, user_id: str | None = None, local_password: str | None = None,
        linked: bool = True,
    ) -> FakeUser:
        """An unverified account that no current sign-up made."""
        remote = self.zitadel.add_user(email=EMAIL, password=password, verified=False, user_id=user_id)
        with self.app.app_context():
            user = AuthUser()
            user.email = EMAIL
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
        stranger_session = self.zitadel.hosted_sign_in(email=EMAIL, password=_STRANGER_PASSWORD)

        self.assertEqual(self.finish(victim, victim.sign_in_with_google()), EMAIL)

        self.assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))
        self.assert_no_session(stranger.sign_in_through_provider(stranger_session))
        self.assert_no_session(stranger.accept_terms())
        self.assert_no_session(stranger.open_link(mail))
        self.assert_no_session(stranger.open_link(mail, _STRANGER_PASSWORD))
        again = Browser(self)
        self.assertEqual(self.finish(again, again.sign_in_with_google()), EMAIL)
        self.assertEqual(len(self.zitadel.users), 1)

    def test_google_sign_in_does_not_adopt_an_unverified_provider_user(self) -> None:
        # A sign-up can leave a provider user behind without a local account.
        _ = self.zitadel.add_user(email=EMAIL, password=_STRANGER_PASSWORD, verified=False)
        stranger, victim = Browser(self), Browser(self)
        stranger_session = self.zitadel.hosted_sign_in(email=EMAIL, password=_STRANGER_PASSWORD)

        self.assertEqual(self.finish(victim, victim.sign_in_with_google()), EMAIL)

        self.assert_no_session(stranger.sign_in(_STRANGER_PASSWORD))
        self.assert_no_session(stranger.sign_in_through_provider(stranger_session))

    def test_the_providers_own_sign_in_page_never_opens_a_pending_account(self) -> None:
        for provider_says_verified in (False, True):
            with self.subTest(provider_says_verified=provider_says_verified):
                self.start_over()
                stranger = Browser(self)
                _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
                self.zitadel.user_for(EMAIL).email_verified = provider_says_verified
                session = self.zitadel.hosted_sign_in(email=EMAIL, password=_STRANGER_PASSWORD)

                res = stranger.sign_in_through_provider(session)

                self.assert_no_session(res)
                self.assertEqual(res.get_json()["message"], "Verify your email before signing in.")
                self.assert_account_closed()

    def test_password_reset_on_a_pending_account_does_not_open_it(self) -> None:
        stranger, victim = Browser(self), Browser(self)
        _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        stranger_session = self.zitadel.hosted_sign_in(email=EMAIL, password=_STRANGER_PASSWORD)
        self.assertEqual(victim.post("/v1/auth/password-reset/request", {"email": EMAIL}).status_code, 200)
        reset = self.zitadel.last_email("reset-password")
        done = victim.post(
            "/v1/auth/password-reset/confirm",
            {"user_id": reset.user_id, "code": reset.code, "password": _CHOSEN_PASSWORD},
        )
        self.assertEqual(done.status_code, 200, done.get_json())
        self.assert_account_closed()
        self.assert_no_session(victim.sign_in(_CHOSEN_PASSWORD))

        _ = victim.post("/v1/auth/email/verify/resend", {"email": EMAIL})
        mail = self.zitadel.last_email()
        self.assert_password_required(victim.open_link(mail))
        self.assertEqual(self.finish(victim, victim.open_link(mail, _VICTIM_PASSWORD)), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD, _CHOSEN_PASSWORD))
        self.assert_no_session(stranger.sign_in_through_provider(stranger_session))

    def test_password_reset_requests_never_verify_an_old_local_account(self) -> None:
        with self.app.app_context():
            user = AuthUser()
            user.email = EMAIL
            user.password_hash = backend_app.generate_password_hash(_STRANGER_PASSWORD)
            db.session.add(user)
            db.session.commit()
        for _attempt in range(3):
            res = Browser(self).post("/v1/auth/password-reset/request", {"email": EMAIL})
            self.assertEqual(res.status_code, 200)
            self.assert_account_closed()
        self.assert_no_session(Browser(self).sign_in(_STRANGER_PASSWORD))
        self.assertEqual(self.zitadel.last_email("reset-password").to, EMAIL)

    def test_an_old_local_password_stops_working_when_the_email_is_verified(self) -> None:
        for linked in (True, False):
            for finish in ("signup", "link", "google"):
                with self.subTest(finish=finish, linked=linked):
                    self.start_over()
                    _ = self._pending_account(
                        password=_STRANGER_PASSWORD, local_password=_STRANGER_PASSWORD, linked=linked
                    )
                    victim = Browser(self)
                    if finish == "signup":
                        mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
                        res = victim.open_link(mail)
                    elif finish == "link":
                        _ = victim.post("/v1/auth/email/verify/resend", {"email": EMAIL})
                        res = victim.open_link(self.zitadel.last_email(), _VICTIM_PASSWORD)
                    else:
                        res = victim.sign_in_with_google()
                    self.assertEqual(self.finish(victim, res), EMAIL)
                    self.assert_no_session(Browser(self).sign_in(_STRANGER_PASSWORD))
                    if finish != "google":
                        self.assert_only_password(_VICTIM_PASSWORD, fail=())

    def test_an_open_old_account_never_adopts_an_unverified_provider_user(self) -> None:
        with self.app.app_context():
            user = AuthUser()
            user.email = EMAIL
            user.email_verified_at = backend_app._utc_now()
            user.password_hash = backend_app.generate_password_hash(_VICTIM_PASSWORD)
            db.session.add(user)
            db.session.commit()
        leftover = self.zitadel.add_user(email=EMAIL, password=_STRANGER_PASSWORD, verified=False)

        res = Browser(self).post("/v1/auth/password-reset/request", {"email": EMAIL})

        self.assertEqual(res.status_code, 200)
        self.assertNotIn(leftover.id, self.zitadel.users)
        self.assertNotEqual(self.zitadel.last_email("reset-password").user_id, leftover.id)
        self.assert_no_session(Browser(self).sign_in(_STRANGER_PASSWORD))

    def test_a_signup_does_not_delete_a_provider_user_that_proved_the_email(self) -> None:
        # The provider user is not linked to the account, and its email is
        # verified there. A sign-up form proves nothing, so it may not delete it.
        remote = self._pending_account(password=_CHOSEN_PASSWORD, linked=False)
        remote.email_verified = True
        stranger, owner = Browser(self), Browser(self)

        mail = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)

        self.assertIs(self.zitadel.user_for(EMAIL), remote)
        self.assert_password_required(stranger.open_link(mail))
        self.assertEqual(self.finish(owner, owner.open_link(mail, _VICTIM_PASSWORD)), EMAIL)
        self.assert_only_password(_VICTIM_PASSWORD, fail=(_STRANGER_PASSWORD, _CHOSEN_PASSWORD))

    def test_a_code_sent_to_another_address_does_not_open_the_account(self) -> None:
        # Whoever holds the provider user could change its email at the provider.
        stranger = Browser(self)
        _ = stranger.sign_up_and_get_email(_STRANGER_PASSWORD)
        remote = self.zitadel.user_for(EMAIL)
        # The provider's own page sent this code, not the website.
        remote.email, remote.email_code = "stranger@example.com", "code-from-the-provider"
        mail = SentEmail("verify-email", remote.email, remote.id, remote.email_code)

        for password in (None, _STRANGER_PASSWORD):
            self.assert_no_session(stranger.open_link(mail, password))
        self.assert_account_closed()

    def test_the_provider_user_of_a_pending_account_can_be_missing(self) -> None:
        _ = self._pending_account(password=_STRANGER_PASSWORD)
        self.zitadel.users.clear()
        self.zitadel.fail_next("DELETE", r"/v2/users/[^/]+", NotFound(description="User could not be found"))
        victim = Browser(self)
        mail = victim.sign_up_and_get_email(_VICTIM_PASSWORD)
        self.assertEqual(self.finish(victim, victim.open_link(mail)), EMAIL)
