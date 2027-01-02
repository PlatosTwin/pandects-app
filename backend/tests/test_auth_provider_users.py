"""How the website creates, keeps and deletes the provider user of an unverified account."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from typing import Any
from unittest.mock import patch

from sqlalchemy.exc import OperationalError
from werkzeug.exceptions import Forbidden, HTTPException, NotFound, ServiceUnavailable

from backend.core.errors import REMOTE_ERROR_ID_ATTR
from backend.core.rate_limit import count_verification_mail_request
from backend.core.runtime_utils import utc_now
from backend.extensions import db
from backend.models.auth import AuthExternalSubject, AuthUser
from backend.tests.support.app_case import reset_runtime_state
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser
from backend.tests.support.fake_zitadel import ISSUER

_FIRST_PASSWORD = "first-password-1"
_SECOND_PASSWORD = "second-password-2"
_CHOSEN_PASSWORD = "chosen-later-password-3"
_USER_PATH = r"/v2/users/[^/]+"


def _refusal(error: HTTPException, error_id: str) -> HTTPException:
    setattr(error, REMOTE_ERROR_ID_ATTR, error_id)
    return error


class ProviderUserTests(AuthFlowTestCase):
    # -- a delete that the provider refuses -----------------------------------------------

    def _refusals(self) -> list[HTTPException]:
        return [
            _refusal(Forbidden(description="No matching permissions found"), "AUTH-AWfge"),
            # ZITADEL answers 404 when the service account has no role at all.
            _refusal(NotFound(description="membership not found"), "AUTHZ-cdgFk"),
        ]

    def test_a_refused_delete_is_logged_and_explained_in_plain_words(self) -> None:
        for refusal in self._refusals():
            for step in ("signup", "link"):
                with self.subTest(status=refusal.code, step=step):
                    self.start_over()
                    first, second = Browser(self), Browser(self)
                    mail = first.sign_up_and_get_email(_FIRST_PASSWORD)
                    self.zitadel.fail_next("DELETE", _USER_PATH, refusal)
                    with self.assertLogs(self.app.logger, "ERROR") as logs:
                        if step == "signup":
                            res = second.sign_up(_SECOND_PASSWORD)
                        else:
                            res = second.open_link(mail, _SECOND_PASSWORD)

                    self.assertEqual(res.status_code, 503)
                    self.assertEqual(
                        res.get_json()["message"],
                        "We could not finish setting up this account. Please try again later.",
                    )
                    text = "\n".join(logs.output)
                    self.assertIn(
                        f"zitadel_user_delete_refused zitadel_subject={mail.user_id} "
                        f"status={refusal.code} error_id={getattr(refusal, REMOTE_ERROR_ID_ATTR)}",
                        text,
                    )
                    self.assertNotIn(EMAIL, text)
                    self.assertNotIn(mail.code, text)
                    self.assert_account_closed()
                    self.assert_no_session(first.sign_in(_FIRST_PASSWORD))

    def test_account_deletion_finishes_and_logs_a_refused_delete(self) -> None:
        for refusal in self._refusals():
            with self.subTest(status=refusal.code):
                self.start_over()
                owner = Browser(self)
                mail = owner.sign_up_and_get_email(_FIRST_PASSWORD)
                token = owner.open_link(mail).get_json()["session_token"]
                self.zitadel.fail_next("DELETE", _USER_PATH, refusal)
                with self.assertLogs(self.app.logger, "ERROR") as logs:
                    res = owner.client.post(
                        "/v1/auth/account/delete",
                        json={"confirm": "Delete"},
                        headers={"Authorization": f"Bearer {token}"},
                    )
                self.assertEqual(res.status_code, 200)
                self.assertIn("zitadel_user_delete_refused", "\n".join(logs.output))

    def test_account_deletion_goes_on_after_an_error_of_any_kind(self) -> None:
        for error in (LookupError("no exception for 520"), TimeoutError("timed out")):
            with self.subTest(error=type(error).__name__):
                self.start_over()
                owner = Browser(self)
                mail = owner.sign_up_and_get_email(_FIRST_PASSWORD)
                token = owner.open_link(mail).get_json()["session_token"]
                other = self.zitadel.add_user(email="other@example.com", password=None, verified=True)
                with self.app.app_context():
                    link = AuthExternalSubject()
                    link.user_id, link.issuer, link.subject = AuthUser.query.one().id, ISSUER, other.id
                    db.session.add(link)
                    db.session.commit()
                self.zitadel.fail_next("DELETE", _USER_PATH, error)
                with self.assertLogs(self.app.logger, "ERROR") as logs:
                    res = owner.client.post(
                        "/v1/auth/account/delete",
                        json={"confirm": "Delete"},
                        headers={"Authorization": f"Bearer {token}"},
                    )
                self.assertEqual(res.status_code, 200)
                self.assertEqual(list(self.zitadel.users), [mail.user_id])
                self.assertIn(f"zitadel_user_delete_failed zitadel_subject={mail.user_id}", logs.output[0])

    # -- a provider user whose email is verified ------------------------------------------

    def _assert_kept_and_asks_for_a_password(self, kept_id: str) -> None:
        """Two more sign-ups keep the provider user, and the owner still gets in."""
        for password in (_FIRST_PASSWORD, _SECOND_PASSWORD):
            browser = Browser(self)
            mail = browser.sign_up_and_get_email(password)
            self.assertEqual((mail.user_id, mail.to), (kept_id, EMAIL))
            self.assertEqual(list(self.zitadel.users), [kept_id])
            self.assert_password_required(browser.open_link(mail))
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.open_link(mail, _CHOSEN_PASSWORD)), EMAIL)
        self.assert_only_password(_CHOSEN_PASSWORD, fail=(_FIRST_PASSWORD, _SECOND_PASSWORD))

    def test_signups_keep_a_verified_user_that_a_signup_linked(self) -> None:
        kept = self.zitadel.add_user(email=EMAIL, password="unknown-password-9", verified=True)
        with self.app.app_context():
            db.session.add(AuthUser(email=EMAIL))
            db.session.commit()
        self._assert_kept_and_asks_for_a_password(kept.id)

    def test_signups_keep_a_user_whose_code_was_accepted(self) -> None:
        browser = Browser(self)
        mail = browser.sign_up_and_get_email(_FIRST_PASSWORD)
        self.zitadel.fail_next("GET", _USER_PATH, ServiceUnavailable(description="Down"))
        self.assertEqual(browser.open_link(mail).status_code, 503)
        self.assertTrue(self.zitadel.users[mail.user_id].email_verified)
        self._assert_kept_and_asks_for_a_password(mail.user_id)

    def test_signups_keep_a_google_user_whose_account_was_not_saved(self) -> None:
        _ = Browser(self).sign_up_and_get_email(_FIRST_PASSWORD)
        down = OperationalError("COMMIT", {}, Exception("the database is gone"))
        with patch.object(db.session, "commit", side_effect=down):
            self.assertEqual(Browser(self).sign_in_with_google().status_code, 503)
        google_user = self.zitadel.user_for(EMAIL)
        self.assertEqual(google_user.google_subs, {"google-sub"})
        self._assert_kept_and_asks_for_a_password(google_user.id)

    def test_a_user_with_another_verified_email_is_never_adopted(self) -> None:
        for has_account in (False, True):
            for step in ("signup", "resend", "google"):
                if step == "resend" and not has_account:
                    continue
                with self.subTest(has_account=has_account, step=step):
                    self.start_over()
                    self.zitadel.outbox.clear()
                    other = self.zitadel.add_user(email=EMAIL, password=_FIRST_PASSWORD, verified=True)
                    other.email = "other@example.com"
                    if has_account:
                        with self.app.app_context():
                            db.session.add(AuthUser(email=EMAIL))
                            db.session.commit()
                    browser = Browser(self)
                    if step == "signup":
                        mail = browser.sign_up_and_get_email(_SECOND_PASSWORD)
                        self.assertEqual(self.finish(browser, browser.open_link(mail)), EMAIL)
                    elif step == "resend":
                        res = browser.post("/v1/auth/email/verify/resend", {"email": EMAIL})
                        self.assertEqual(res.status_code, 200)
                    else:
                        self.assertEqual(self.finish(browser, browser.sign_in_with_google()), EMAIL)
                    self.assertEqual({mail.to for mail in self.zitadel.outbox} - {EMAIL}, set())
                    # At most, the password opens the account of its own address.
                    res = Browser(self).sign_in(_FIRST_PASSWORD).get_json()
                    self.assertNotEqual(res.get("user", {}).get("email"), EMAIL)

    def test_a_signup_never_touches_the_provider_user_of_another_account(self) -> None:
        # The other account's provider user still has this email as its login name.
        owner = self.zitadel.add_user(email=EMAIL, password=_FIRST_PASSWORD, verified=True)
        owner.email = "other@example.com"
        with self.app.app_context():
            user = AuthUser(email="other@example.com", email_verified_at=utc_now())
            db.session.add(user)
            db.session.flush()
            db.session.add(AuthExternalSubject(user_id=user.id, issuer=ISSUER, subject=owner.id))
            db.session.commit()

        res = Browser(self).sign_up(_SECOND_PASSWORD)

        self.assertEqual(res.status_code, 503)
        self.assertEqual(
            res.get_json()["message"],
            "We could not finish setting up this account. Please try again later.",
        )
        self.assertIn(owner.id, self.zitadel.users)
        self.assertEqual(self.zitadel.outbox, [])

    def test_no_link_goes_to_an_address_that_the_provider_user_changed_to(self) -> None:
        stranger = Browser(self)
        mail = stranger.sign_up_and_get_email(_FIRST_PASSWORD)
        self.zitadel.users[mail.user_id].email = "stranger@example.com"
        self.zitadel.outbox.clear()

        _ = stranger.post("/v1/auth/email/verify/resend", {"email": EMAIL})

        self.assertEqual({mail.to for mail in self.zitadel.outbox} - {EMAIL}, set())

    # -- a pending account without a provider user ------------------------------------------

    def test_resend_works_again_after_a_step_that_left_no_provider_user(self) -> None:
        for failure in ("refused password", "outage"):
            for origin in ("signup", "link"):
                with self.subTest(failure=failure, origin=origin):
                    self.start_over()
                    mail = Browser(self).sign_up_and_get_email(_FIRST_PASSWORD)
                    browser = Browser(self)
                    password = "no-digits-here"
                    if failure == "outage":
                        password = _SECOND_PASSWORD
                        self.zitadel.fail_next(
                            "POST", "/v2/users/human", ServiceUnavailable(description="Down")
                        )
                    if origin == "signup":
                        self.assertGreaterEqual(browser.sign_up(password).status_code, 400)
                    else:
                        self.assertGreaterEqual(browser.open_link(mail, password).status_code, 400)
                    self.assertEqual(self.zitadel.users, {})
                    self.zitadel.outbox.clear()

                    # Another browser: it has no cookie that lets it retry.
                    owner = Browser(self)
                    res = owner.post("/v1/auth/email/verify/resend", {"email": EMAIL})

                    self.assertEqual(res.status_code, 200)
                    self.assertEqual([sent.to for sent in self.zitadel.outbox], [EMAIL])
                    resent = self.zitadel.outbox[0]
                    self.assert_password_required(owner.open_link(resent))
                    opened = owner.open_link(resent, _CHOSEN_PASSWORD)
                    self.assertEqual(self.finish(owner, opened), EMAIL)
                    self.assert_only_password(
                        _CHOSEN_PASSWORD, fail=(_FIRST_PASSWORD, _SECOND_PASSWORD)
                    )

    def test_a_password_that_nobody_knows_always_passes_a_password_policy(self) -> None:
        with self.app.app_context():
            db.session.add(AuthUser(email=EMAIL, password_hash="old-local-hash"))
            db.session.commit()
        with patch(
            "backend.routes.auth.website_auth.secrets.token_urlsafe", return_value="nodigitshere"
        ):
            for path in ("/v1/auth/email/verify/resend", "/v1/auth/password-reset/request"):
                with self.subTest(path=path):
                    self.zitadel.users.clear()
                    self.zitadel.outbox.clear()
                    with self.app.app_context():
                        _ = AuthExternalSubject.query.delete()
                        db.session.commit()
                    self.assertEqual(Browser(self).post(path, {"email": EMAIL}).status_code, 200)
                    self.assertEqual([mail.to for mail in self.zitadel.outbox], [EMAIL])

    # -- a first sign-up whose answer was lost -----------------------------------------------

    def test_a_signup_that_was_not_saved_does_not_block_the_email(self) -> None:
        down = OperationalError("COMMIT", {}, Exception("the database is gone"))
        with patch.object(db.session, "commit", side_effect=down):
            self.assertEqual(Browser(self).sign_up(_FIRST_PASSWORD).status_code, 503)
        self.assertEqual(self.zitadel.user_for(EMAIL).password, _FIRST_PASSWORD)

        browser = Browser(self)
        mail = browser.sign_up_and_get_email(_SECOND_PASSWORD)

        self.assertEqual(self.finish(browser, browser.open_link(mail)), EMAIL)
        self.assert_only_password(_SECOND_PASSWORD, fail=(_FIRST_PASSWORD,))
        self.assertEqual(len(self.zitadel.users), 1)

    def test_a_first_signup_keeps_a_verified_user_and_does_not_reveal_it(self) -> None:
        plain = Browser(self).sign_up(_FIRST_PASSWORD, "nobody@example.com")
        kept = self.zitadel.add_user(email=EMAIL, password="unknown-password-9", verified=True)
        browser = Browser(self)

        res = browser.sign_up(_FIRST_PASSWORD)

        self.assertEqual(res.status_code, plain.status_code)
        self.assertEqual(res.get_json().keys(), plain.get_json().keys())
        self.assertEqual(res.get_json()["status"], plain.get_json()["status"])
        self.assertEqual(browser.accept_terms().status_code, 200)
        mail = self.zitadel.last_email()
        self.assertEqual((mail.user_id, mail.to), (kept.id, EMAIL))
        self.assert_password_required(browser.open_link(mail))
        self.assertEqual(self.finish(browser, browser.open_link(mail, _CHOSEN_PASSWORD)), EMAIL)
        self.assert_only_password(_CHOSEN_PASSWORD, fail=(_FIRST_PASSWORD, "unknown-password-9"))

    # -- letter case --------------------------------------------------------------------------

    def test_a_google_user_gets_the_address_in_lower_case(self) -> None:
        browser = Browser(self)
        self.assertEqual(self.finish(browser, browser.sign_in_with_google(email="Victim@Example.COM")), EMAIL)
        user = self.zitadel.users.popitem()[1]
        self.assertEqual((user.login_name, user.email), (EMAIL, EMAIL))

    # -- how many verification emails one address can get ----------------------------------

    def _assert_limited(self, res: Any) -> None:
        self.assertEqual((res.status_code, res.get_json()["error"]), (429, "rate_limited"))
        self.assertEqual(
            res.get_json()["message"],
            "Too many attempts for this email. Please try again in 15 minutes.",
        )
        self.assertGreater(int(res.headers["Retry-After"]), 0)

    def test_one_terms_cookie_cannot_send_many_emails(self) -> None:
        browser = Browser(self)
        self.assertEqual(browser.sign_up(_FIRST_PASSWORD).get_json()["status"], "legal_required")
        cookie = browser.client.get_cookie("pdcts_zitadel_pending", path="/v1/auth/zitadel/finalize")
        assert cookie is not None

        answers: list[Any] = []
        for _ in range(26):
            replay = Browser(self)  # each one from another address
            replay.client.set_cookie(cookie.key, cookie.value, path="/v1/auth/zitadel/finalize")
            answers.append(replay.accept_terms())

        self._assert_limited(answers[-1])
        # The sign-up counted as the first of 24.
        self.assertEqual(len(self.zitadel.outbox), 23)

    def test_the_email_limit_does_not_tell_whether_an_account_exists(self) -> None:
        with self.app.app_context():
            db.session.add(AuthUser(email="open@example.com", email_verified_at=utc_now()))
            db.session.add(AuthUser(email="pending@example.com"))
            db.session.commit()
        for path in ("/v1/auth/email/verify/resend", "/v1/auth/signup/password"):
            for email in ("nobody@example.com", "open@example.com", "pending@example.com"):
                with self.subTest(path=path, email=email):
                    reset_runtime_state()
                    body: dict[str, object] = {"email": email}
                    if "signup" in path:
                        body["password"] = _FIRST_PASSWORD
                    for _ in range(24):
                        self.assertEqual(Browser(self).post(path, body).status_code, 200)
                    self._assert_limited(Browser(self).post(path, body))
                    # Letter case makes no difference, and another address is free.
                    self._assert_limited(Browser(self).post(path, {**body, "email": email.upper()}))
                    free = Browser(self).post(path, {**body, "email": "free@example.com"})
                    self.assertEqual(free.status_code, 200)

    def test_one_caller_cannot_use_up_the_email_limit_of_another_person(self) -> None:
        def ask(address: str) -> int:
            with self.app.test_request_context(environ_base={"REMOTE_ADDR": address}):
                try:
                    count_verification_mail_request(EMAIL)
                except HTTPException as exc:
                    return exc.get_response().status_code
            return 200

        self.assertEqual([ask("10.1.0.1") for _ in range(40)], [200] * 8 + [429] * 32)
        self.assertEqual(ask("10.1.0.2"), 200)
        with self.app.test_request_context(environ_base={"REMOTE_ADDR": "10.1.0.1"}):
            count_verification_mail_request("free@example.com")

    def test_the_email_limit_leaves_sign_in_alone(self) -> None:
        browser = Browser(self)
        opened = browser.open_link(browser.sign_up_and_get_email(_FIRST_PASSWORD))
        self.assertEqual(self.finish(browser, opened), EMAIL)
        for _ in range(24):
            _ = Browser(self).post("/v1/auth/email/verify/resend", {"email": EMAIL})
        self._assert_limited(Browser(self).post("/v1/auth/email/verify/resend", {"email": EMAIL}))
        self.assert_only_password(_FIRST_PASSWORD, fail=())
