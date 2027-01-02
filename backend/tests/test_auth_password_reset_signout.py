"""A password reset and "sign out everywhere" end every session and disconnect every MCP app."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from base64 import urlsafe_b64encode
from collections.abc import Generator
from contextlib import contextmanager
from hashlib import sha256
from typing import Any, cast
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlencode, urlparse

from sqlalchemy import event, update
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import ORMExecuteState, Session
from sqlalchemy.sql import ClauseElement
from werkzeug.exceptions import NotFound, ServiceUnavailable

import backend.app as backend_app
from backend.auth import identity_links
from backend.auth.api_keys import lookup_api_key
from backend.core import rate_limit
from backend.core.runtime_utils import utc_now
from backend.extensions import db
from backend.models.auth import AuthExternalSubject, AuthOAuthUserGrant, AuthSession, AuthUser, LegalAcceptance
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser
from backend.tests.support.fake_zitadel import SentEmail

_OLD_PASSWORD = "old-password-1"
_NEW_PASSWORD = "new-password-2"
_CONFIRM_PATH = "/v1/auth/password-reset/confirm"
_EVERYWHERE_PATH = "/v1/auth/logout/everywhere"
_REDIRECT_URI = "https://app.example.com/callback"
_CODE_VERIFIER = "v" * 64


def _database_down() -> OperationalError:
    return OperationalError("UPDATE", {}, Exception("the database is gone"))


class PasswordResetSignOutTests(AuthFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._owner_signs_up()

    def _owner_signs_up(self) -> None:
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
        self.assertEqual(self.security_notices[-1], (EMAIL, "Your password was changed"))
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

    # -- sign out everywhere ----------------------------------------------------------------

    def _sign_out_everywhere(self, browser: Browser, session: dict[str, str]) -> Any:
        return browser.client.post(_EVERYWHERE_PATH, headers=session)

    def test_sign_out_everywhere_ends_every_session_and_mcp_app_of_this_account_only(self) -> None:
        laptop, laptop_session = self._signed_in()
        phone, phone_session = self._signed_in()
        other = Browser(self)
        self.assertEqual(other.sign_up(_OLD_PASSWORD, "other@example.com").status_code, 200)
        self.assertEqual(other.accept_terms().status_code, 200)
        opened = other.open_link(self.zitadel.outbox[-1])
        other_session = {"Authorization": f"Bearer {opened.get_json()['session_token']}"}
        client_id = self._register_app(laptop)
        granted = self._consent(laptop, laptop_session, client_id, "agreements:read")
        self.assertEqual(granted.status_code, 200, granted.get_json())
        tokens = self._exchange(client_id, self._authorization_code(laptop, laptop_session, client_id))
        unused_code = self._authorization_code(laptop, laptop_session, client_id)
        made = laptop.client.post("/v1/auth/api-keys", json={"name": "k"}, headers=laptop_session)
        api_key = made.get_json()["api_key_plaintext"]

        # An API key is not a sign-in.
        by_key = self._sign_out_everywhere(Browser(self), {"X-API-Key": api_key})
        self.assertEqual(by_key.status_code, 401)
        self.assertEqual(self._me(phone, phone_session), 200)

        res = self._sign_out_everywhere(laptop, laptop_session)

        self.assertEqual((res.status_code, res.get_json()), (200, {"status": "ok"}))
        self.assertEqual(res.headers["Cache-Control"], "no-store")
        self.assertEqual(self._me(laptop, laptop_session), 401)
        self.assertEqual(self._me(phone, phone_session), 401)
        self.assertEqual(self._me(other, other_session), 200)
        for refused in (
            self._token(
                client_id,
                grant_type="refresh_token",
                refresh_token=tokens.get_json()["refresh_token"],
            ),
            self._exchange(client_id, unused_code),
        ):
            self.assertEqual(
                (refused.status_code, refused.get_json()["error"]), (400, "invalid_grant")
            )
        with self.app.app_context():
            self.assertIsNotNone(lookup_api_key(api_key))
        self.assert_only_password(_OLD_PASSWORD, fail=())
        self.assertEqual(self._sign_out_everywhere(laptop, laptop_session).status_code, 401)

    def test_sign_out_everywhere_also_ends_a_sign_in_that_started_before_it(self) -> None:
        laptop, laptop_session = self._signed_in()
        intruder = Browser(self)
        answers: list[Any] = []

        def owner_signs_out() -> None:
            # Without its own context, this request would take the intruder's caller.
            with self.app.app_context():
                answers.append(self._sign_out_everywhere(laptop, laptop_session))

        self.zitadel.after_next("PATCH", r"/v2/sessions/[^/]+", owner_signs_out)

        res = intruder.sign_in(_OLD_PASSWORD)

        self.assertEqual([(a.status_code, a.get_json()) for a in answers], [(200, {"status": "ok"})])

        self.assert_no_session(res)
        self.assertEqual(
            res.get_json()["message"], "You signed out everywhere. Please sign in again."
        )
        self.assert_only_password(_OLD_PASSWORD, fail=())

    def test_sign_out_everywhere_does_not_end_the_lock_after_failed_sign_ins(self) -> None:
        laptop, laptop_session = self._signed_in()
        guesser = Browser(self)
        while guesser.sign_in("wrong-password").status_code != 429:
            pass

        self.assertEqual(self._sign_out_everywhere(laptop, laptop_session).status_code, 200)

        self.assertEqual(guesser.sign_in(_OLD_PASSWORD).status_code, 429)

    def test_a_failed_sign_out_everywhere_says_so_and_keeps_the_session(self) -> None:
        laptop, laptop_session = self._signed_in()
        phone, phone_session = self._signed_in()
        with patch.object(db.session, "commit", side_effect=_database_down()):
            failed = self._sign_out_everywhere(laptop, laptop_session)

        self.assertEqual(failed.status_code, 503)
        self.assertNotIn("Set-Cookie", failed.headers)
        self.assertEqual(self._me(laptop, laptop_session), 200)
        self.assertEqual(self._me(phone, phone_session), 200)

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

    # -- the lock after failed sign-ins ----------------------------------------------------------

    def _lock(self, email: str = EMAIL) -> None:
        for _ in range(rate_limit.ACCOUNT_LOGIN_FAILURE_LIMIT_ALL_CALLERS):
            self.assertEqual(Browser(self).sign_in("wrong-password-1", email).status_code, 401)
        self.assertEqual(Browser(self).sign_in(_OLD_PASSWORD, email).status_code, 429)

    def test_one_stranger_cannot_lock_the_owner_out(self) -> None:
        stranger = Browser(self)
        for _ in range(rate_limit.ACCOUNT_LOGIN_FAILURE_LIMIT):
            self.assertEqual(stranger.sign_in("wrong-password-1").status_code, 401)
        self.assertEqual(stranger.sign_in("wrong-password-1").status_code, 429)
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.sign_in(_OLD_PASSWORD)), EMAIL)

    def test_reset_emails_have_a_limit_per_address_that_tells_nothing(self) -> None:
        for email in (EMAIL, "nobody@example.com"):
            with self.subTest(email=email):
                codes = [
                    Browser(self).post("/v1/auth/password-reset/request", {"email": email}).status_code
                    for _ in range(rate_limit.PASSWORD_RESET_MAIL_LIMIT_PER_EMAIL + 1)
                ]
                self.assertEqual(codes, [200] * rate_limit.PASSWORD_RESET_MAIL_LIMIT_PER_EMAIL + [429])

    def test_a_reset_removes_the_other_sign_in_links(self) -> None:
        """A provider account that an intruder linked must not open the account after a reset."""
        with self.app.app_context():
            owner_link = AuthExternalSubject.query.one()
            user_id, subject = owner_link.user_id, owner_link.subject
            other = AuthExternalSubject()
            other.user_id, other.issuer, other.subject = user_id, owner_link.issuer, "intruder"
            db.session.add(other)
            db.session.commit()
        self._reset_now()
        with self.app.app_context():
            self.assertEqual([link.subject for link in AuthExternalSubject.query.all()], [subject])
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.sign_in(_NEW_PASSWORD)), EMAIL)

    def test_a_reset_removes_the_identities_linked_inside_the_provider(self) -> None:
        """Someone with the old password can link a Google account on the provider's own page."""
        provider_user = self.zitadel.user_for(EMAIL)
        provider_user.google_subs = {"intruder-sub", "owner-sub"}
        intruder = Browser(self)
        mail = self._reset_email()
        self.assertEqual(
            self.finish(intruder, intruder.sign_in_with_google(sub="intruder-sub", email="intruder@example.com")),
            EMAIL,
        )
        self.assertEqual(self._confirm(Browser(self), mail).status_code, 200)

        self.assertEqual(provider_user.google_subs, set())
        res = Browser(self).sign_in_with_google(sub="intruder-sub", email="intruder@example.com")
        self.assertNotEqual(res.get_json()["user"]["email"], EMAIL)
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.sign_in_with_google(sub="owner-sub")), EMAIL)

    def test_a_failed_removal_of_linked_identities_can_be_repeated(self) -> None:
        provider_user = self.zitadel.user_for(EMAIL)
        for method, path in (("POST", "_search"), ("DELETE", "[^_].*")):
            with self.subTest(method=method):
                provider_user.google_subs = {"sub-1", "sub-2"}
                laptop = Browser(self)
                session = {"Authorization": f"Bearer {laptop.sign_in(_OLD_PASSWORD).get_json()['session_token']}"}
                owner, mail = Browser(self), self._reset_email()
                self.security_notices.clear()
                for again in (False, True):
                    self.zitadel.fail_next(
                        method, rf"/v2/users/[^/]+/links/{path}", ServiceUnavailable(description="Down")
                    )
                    with self.assertLogs(self.app.logger, "ERROR"):
                        failed = self._confirm(owner, mail, password=_OLD_PASSWORD, sign_out_only=again)
                    self.assertEqual(
                        (failed.status_code, failed.get_json()["error"]), (503, "sign_out_incomplete")
                    )
                    self.assertEqual(self._me(laptop, session), 401)
                    self.assertEqual(provider_user.google_subs, {"sub-1", "sub-2"})
                    # The owner hears of the change at once, and only once.
                    self.assertEqual(self.security_notices, [(EMAIL, "Your password was changed")])

                done = self._confirm(owner, mail, password=_OLD_PASSWORD, sign_out_only=True)
                self.assertEqual(done.status_code, 200)
                self.assertEqual(provider_user.google_subs, set())
                self.assertEqual(len(self.security_notices), 1)

    def test_a_linked_identity_that_is_gone_already_is_no_failure(self) -> None:
        self.zitadel.user_for(EMAIL).google_subs = {"sub-1"}
        self.zitadel.fail_next("DELETE", r"/v2/users/[^/]+/links/.+", NotFound(description="External IDP not found"))
        self._reset_now()

    def test_a_reset_ends_the_lock_after_failed_sign_ins(self) -> None:
        self._lock()
        mail = self._reset_email()
        self.assertEqual(Browser(self).sign_in(_OLD_PASSWORD).status_code, 429)
        failures = dict(rate_limit.account_login_failure_state)

        self.assertEqual(self._confirm(Browser(self), mail).status_code, 200)

        # The reset itself leaves the counts in memory alone. It can run in another
        # worker, so this worker must see it in the database.
        self.assertEqual(rate_limit.account_login_failure_state, failures)
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.sign_in(_NEW_PASSWORD)), EMAIL)

    def test_failures_from_before_a_reset_no_longer_count(self) -> None:
        for _ in range(rate_limit.ACCOUNT_LOGIN_FAILURE_LIMIT_ALL_CALLERS - 1):
            _ = Browser(self).sign_in("wrong-password-1")
        self._reset_now()
        self.assertEqual(Browser(self).sign_in("wrong-password-1").status_code, 401)
        owner = Browser(self)
        self.assertEqual(self.finish(owner, owner.sign_in(_NEW_PASSWORD)), EMAIL)

    def test_failures_after_a_reset_lock_the_account_again(self) -> None:
        self._reset_now()
        self._lock()
        self.assertEqual(Browser(self).sign_in(_NEW_PASSWORD).status_code, 429)

    def test_a_reset_that_does_not_finish_keeps_the_lock(self) -> None:
        self._lock()
        mail = self._reset_email()
        wrong = SentEmail(mail.kind, mail.to, mail.user_id, "wrong-code")
        self.assertEqual(self._confirm(Browser(self), wrong).status_code, 400)
        self.assertEqual(Browser(self).sign_in(_OLD_PASSWORD).status_code, 429)

    def test_a_reset_leaves_the_lock_of_another_email_and_the_limit_per_address(self) -> None:
        self._lock()
        self._lock("other@example.com")
        self.assertEqual(self._confirm(Browser(self), self._reset_email()).status_code, 200)
        self.assertEqual(Browser(self).sign_in(_NEW_PASSWORD, "other@example.com").status_code, 429)

        one_address = Browser(self)
        limit = rate_limit.ENDPOINT_RATE_LIMITS[("POST", "/v1/auth/login/password")]
        for _ in range(limit):
            self.assertNotEqual(one_address.sign_in(_NEW_PASSWORD).status_code, 429)
        self._reset_now()
        self.assertEqual(one_address.sign_in(_NEW_PASSWORD).status_code, 429)
        self.assertEqual(Browser(self).sign_in(_NEW_PASSWORD).status_code, 200)

    # -- a request that is under way during the reset -----------------------------------------

    def _reset_now(self) -> None:
        self.assertEqual(self._confirm(Browser(self), self._reset_email()).status_code, 200)

    def test_a_sign_in_under_way_during_a_reset_gives_no_session(self) -> None:
        for terms_missing in (False, True):
            for flow in ("password", "provider page", "google"):
                with self.subTest(flow=flow, terms_missing=terms_missing):
                    self.start_over()
                    self._owner_signs_up()
                    if terms_missing:
                        with self.app.app_context():
                            _ = LegalAcceptance.query.delete()
                            db.session.commit()
                    intruder = Browser(self)
                    if flow == "password":
                        self.zitadel.after_next("PATCH", r"/v2/sessions/[^/]+", self._reset_now)
                        res = intruder.sign_in(_OLD_PASSWORD)
                    elif flow == "provider page":
                        session = self.zitadel.hosted_sign_in(email=EMAIL, password=_OLD_PASSWORD)
                        self.zitadel.after_next("POST", "/oauth/v2/token", self._reset_now)
                        res = intruder.sign_in_through_provider(session)
                    else:
                        self.zitadel.after_next("POST", r"/v2/idp_intents/[^/]+", self._reset_now)
                        res = intruder.sign_in_with_google()

                    self.assert_no_session(res)
                    self.assertEqual(
                        res.get_json()["message"], "Your password was reset. Please sign in again."
                    )
                    self.assert_no_session(intruder.accept_terms())
                    with self.app.app_context():
                        self.assertEqual(AuthSession.query.filter_by(revoked_at=None).count(), 0)

    def _deleted_during_the_wait(self) -> Any:
        """Another request deletes the account just before this one gets the lock."""
        lock_user = identity_links.lock_user

        def deleted_just_before(deps: Any, user: Any, **options: Any) -> Any:
            _ = db.session.execute(
                update(AuthUser)
                .where(AuthUser.id == user.id)
                .values(email=f"deleted+{user.id}@deleted.invalid", email_verified_at=None),
                execution_options={"synchronize_session": False},
            )
            return lock_user(deps, user, **options)

        return patch.object(identity_links, "lock_user", side_effect=deleted_just_before)

    def test_a_sign_in_under_way_during_an_account_deletion_gives_no_session(self) -> None:
        with self._deleted_during_the_wait():
            res = Browser(self).sign_in(_OLD_PASSWORD)

        self.assert_no_session(res)
        self.assertEqual(res.status_code, 401)

    def test_a_sign_up_or_resend_under_way_during_a_deletion_sends_no_email(self) -> None:
        pending = "pending@example.com"
        self.assertEqual(Browser(self).sign_up(_OLD_PASSWORD, pending).status_code, 200)
        emails = len(self.zitadel.outbox)
        with self._deleted_during_the_wait():
            sign_up = Browser(self).sign_up(_NEW_PASSWORD, pending)
            resend = Browser(self).post("/v1/auth/email/verify/resend", {"email": pending})

        self.assertEqual(sign_up.status_code, 503)
        self.assertNotIn("deleted.invalid", sign_up.get_data(as_text=True))
        self.assertEqual(resend.status_code, 200)
        self.assertEqual(len(self.zitadel.outbox), emails)

    def test_an_app_gets_a_stored_token_when_its_last_use_cannot_be_written(self) -> None:
        browser, session = self._signed_in()
        client_id = self._register_app(browser)
        self.assertEqual(self._consent(browser, session, client_id, "agreements:read").status_code, 200)
        tokens = self._exchange(client_id, self._authorization_code(browser, session, client_id)).get_json()

        def timed_out(_conn: object, _cursor: object, statement: str, *_rest: object) -> None:
            if statement.startswith("UPDATE auth_oauth_clients"):
                raise _database_down()

        with self.app.app_context():
            engine = db.engines["auth"]
        event.listen(engine, "before_cursor_execute", timed_out)
        try:
            refreshed = self._token(
                client_id, grant_type="refresh_token", refresh_token=tokens["refresh_token"]
            )
        finally:
            event.remove(engine, "before_cursor_execute", timed_out)

        self.assertEqual(refreshed.status_code, 200, refreshed.get_json())
        again = self._token(
            client_id, grant_type="refresh_token", refresh_token=refreshed.get_json()["refresh_token"]
        )
        self.assertEqual(again.status_code, 200, again.get_json())

    def test_a_provider_page_sign_in_from_before_a_reset_gives_no_session(self) -> None:
        # The provider checked the old password before the browser came back.
        session = self.zitadel.hosted_sign_in(email=EMAIL, password=_OLD_PASSWORD)

        res = Browser(self).sign_in_through_provider(session, before_return=self._reset_now)

        self.assert_no_session(res)
        self.assertEqual(
            res.get_json()["message"], "Your password was reset. Please sign in again."
        )

    def test_an_mcp_app_without_a_live_consent_gets_no_token(self) -> None:
        # What a refresh or a code exchange that was under way during a reset finds.
        browser, session = self._signed_in()
        client_id = self._register_app(browser)
        self.assertEqual(
            self._consent(browser, session, client_id, "agreements:read").status_code, 200
        )
        tokens = self._exchange(client_id, self._authorization_code(browser, session, client_id))
        refresh_token = tokens.get_json()["refresh_token"]
        code = self._authorization_code(browser, session, client_id)
        with self.app.app_context():
            AuthOAuthUserGrant.query.filter_by(client_id=client_id).one().revoked_at = utc_now()
            db.session.commit()

        for res in (
            self._token(client_id, grant_type="refresh_token", refresh_token=refresh_token),
            self._exchange(client_id, code),
        ):
            self.assertEqual((res.status_code, res.get_json()["error"]), (400, "invalid_grant"))

    def test_an_mcp_token_is_written_under_the_lock_that_a_reset_takes(self) -> None:
        browser, session = self._signed_in()
        client_id = self._register_app(browser)
        self.assertEqual(
            self._consent(browser, session, client_id, "agreements:read").status_code, 200
        )
        code = self._authorization_code(browser, session, client_id)
        with self._recorded_statements() as exchange:
            tokens = self._exchange(client_id, code)
        with self._recorded_statements() as refresh:
            refreshed = self._token(
                client_id,
                grant_type="refresh_token",
                refresh_token=tokens.get_json()["refresh_token"],
            )
        self.assertEqual((tokens.status_code, refreshed.status_code), (200, 200))
        for seen in (exchange, refresh):
            lock = next(i for i, s in enumerate(seen) if "auth_users" in s and "FOR NO KEY UPDATE" in s)
            check = next(i for i, s in enumerate(seen) if "FROM auth_oauth_user_grants" in s)
            written = seen.index("WRITE AuthOAuthRefreshToken")
            self.assertLess(lock, check)
            self.assertLess(check, written)
            self.assertNotIn("COMMIT", seen[lock:written])

    def test_account_deletion_takes_the_same_lock(self) -> None:
        browser, session = self._signed_in()
        with self._recorded_statements() as seen:
            self._delete_account(browser, session)
        lock = next(i for i, s in enumerate(seen) if "auth_users" in s and s.endswith("FOR UPDATE"))
        ended = next(i for i, s in enumerate(seen) if s.startswith("UPDATE auth_sessions "))
        self.assertLess(lock, ended)
        self.assertNotIn("COMMIT", seen[lock:ended])

    def test_a_session_is_written_under_the_lock_that_a_reset_takes(self) -> None:
        # SQLite ignores row locks, so this reads the order of the statements.
        browser = Browser(self)
        with self._recorded_statements() as signed_in:
            self.assertEqual(browser.sign_in(_OLD_PASSWORD).status_code, 200)
        lock = next(i for i, s in enumerate(signed_in) if "auth_users" in s and "FOR NO KEY UPDATE" in s)
        check = next(i for i, s in enumerate(signed_in) if "auth_signon_events" in s)
        written = signed_in.index("WRITE AuthSession")
        self.assertLess(lock, check)
        self.assertLess(check, written)
        self.assertNotIn("COMMIT", signed_in[lock:written])

        mail = self._reset_email()
        with self._recorded_statements() as reset:
            self.assertEqual(self._confirm(Browser(self), mail).status_code, 200)
        lock = next(i for i, s in enumerate(reset) if "auth_users" in s and s.endswith("FOR UPDATE"))
        for table in ("auth_sessions", "auth_oauth_user_grants", "auth_oauth_refresh_tokens"):
            ended = next(i for i, s in enumerate(reset) if s.startswith(f"UPDATE {table} "))
            self.assertLess(lock, ended)
            self.assertNotIn("COMMIT", reset[lock:ended])

    def test_a_reset_writes_to_the_user_only_after_it_has_the_lock(self) -> None:
        # A write takes a weaker lock. Raising that one can deadlock with a sign-in.
        with self.app.app_context():
            _ = AuthUser.query.update({"password_hash": "an-old-local-hash"})
            db.session.commit()
        mail = self._reset_email()
        with self._sent_sql() as sent:
            self.assertEqual(self._confirm(Browser(self), mail).status_code, 200)

        # The lock comes just before the sessions end.
        updates = [s.split()[1] for s in sent if s.startswith("UPDATE ")]
        self.assertLess(updates.index("auth_sessions"), updates.index("auth_users"))

    def test_a_deletion_reads_the_links_and_writes_only_after_it_has_the_lock(self) -> None:
        browser, session = self._signed_in()
        with self._sent_sql() as sent:
            self._delete_account(browser, session)

        # The lock comes just before the sessions end.
        ended = next(i for i, s in enumerate(sent) if s.startswith("UPDATE auth_sessions "))
        for statement in ("UPDATE auth_users ", "DELETE FROM auth_external_subjects "):
            first = next(i for i, s in enumerate(sent) if s.startswith(statement))
            self.assertLess(ended, first, statement)
        links_read = [i for i, s in enumerate(sent) if "FROM auth_external_subjects" in s]
        self.assertLess(ended, min(links_read))

    def test_only_a_reset_or_a_deletion_waits_for_the_lock_without_a_limit(self) -> None:
        # SQLite has no lock to wait for, so this reads what PostgreSQL would get.
        for exclusive, limit in ((False, ["SET LOCAL lock_timeout = '5s'"]), (True, [])):
            with self.subTest(exclusive=exclusive):
                deps = MagicMock()
                connection = deps.db.session.connection.return_value
                connection.dialect.name = "postgresql"
                lock = deps.AuthUser.query.filter_by.return_value.populate_existing.return_value
                sent = connection.exec_driver_sql
                lock.with_for_update.side_effect = lambda **_: self.assertEqual(
                    [call.args[0] for call in sent.call_args_list], limit
                ) or MagicMock()
                _ = identity_links.lock_user(deps, MagicMock(id="u"), exclusive=exclusive)
                lock.with_for_update.assert_called_once_with(key_share=not exclusive)
                # The writes that follow wait as long as before.
                ended = ["SET LOCAL lock_timeout = DEFAULT"] if limit else []
                self.assertEqual([call.args[0] for call in sent.call_args_list], limit + ended)

    def test_a_request_that_waited_too_long_gets_a_503(self) -> None:
        pending = "pending@example.com"
        self.assertEqual(Browser(self).sign_up(_OLD_PASSWORD, pending).status_code, 200)
        timed_out = OperationalError("SELECT", {}, Exception("canceling statement due to lock timeout"))
        with patch.object(identity_links, "lock_user", side_effect=timed_out):
            for res in (
                Browser(self).sign_in(_OLD_PASSWORD),
                Browser(self).sign_up(_OLD_PASSWORD, pending),
            ):
                self.assertEqual((res.status_code, res.get_json()["error"]), (503, "service_unavailable"))
        self.assertEqual(Browser(self).sign_in(_OLD_PASSWORD).status_code, 200)

    def _delete_account(self, browser: Browser, session: dict[str, str]) -> None:
        res = browser.client.post(
            "/v1/auth/account/delete", json={"confirm": "Delete"}, headers=session
        )
        self.assertEqual(res.status_code, 200)

    @contextmanager
    def _sent_sql(self) -> Generator[list[str]]:
        """The SQL that reaches the auth database, writes included, in order."""
        with self.app.app_context():
            engine = db.session.get_bind(AuthUser)
        sent: list[str] = []

        def record(_conn: object, _cursor: object, statement: str, *_rest: object) -> None:
            sent.append(statement)

        event.listen(engine, "before_cursor_execute", record)
        try:
            yield sent
        finally:
            event.remove(engine, "before_cursor_execute", record)

    @contextmanager
    def _recorded_statements(self) -> Generator[list[str]]:
        """The statements as PostgreSQL gets them, the rows written, and the commits, in order."""
        seen: list[str] = []

        def executed(state: ORMExecuteState) -> None:
            statement = cast(ClauseElement, cast(object, state.statement))
            seen.append(" ".join(str(statement.compile(dialect=postgresql.dialect())).split()))

        def flushed(session: Session, _context: object, _instances: object) -> None:
            seen.extend(f"WRITE {type(row).__name__}" for row in session.new)

        def committed(_session: Session) -> None:
            seen.append("COMMIT")

        listeners = (("do_orm_execute", executed), ("before_flush", flushed), ("after_commit", committed))
        for name, listener in listeners:
            event.listen(db.session, name, listener)
        try:
            yield seen
        finally:
            for name, listener in listeners:
                event.remove(db.session, name, listener)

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
                "message": "Your password was changed, but we could not finish securing your "
                "account. Try again.",
            },
        )
        self.assertEqual(self._me(laptop, laptop_session), 200)
        self.assertEqual(self.security_notices, [])
        self.assert_only_password(_NEW_PASSWORD, fail=(_OLD_PASSWORD,))

        # Only the browser that sent the code may repeat the second half.
        for browser in (Browser(self), laptop):
            refused = self._confirm(browser, mail, sign_out_only=True)
            self.assertEqual(refused.status_code, 400, refused.get_json())
        self.assertEqual(self._me(laptop, laptop_session), 200)

        calls = len(self.zitadel.calls)
        done = self._confirm(owner, mail, sign_out_only=True)
        self.assertEqual((done.status_code, done.get_json()), (200, {"status": "updated"}))
        self.assertEqual(self.security_notices, [(EMAIL, "Your password was changed")])
        self.assertEqual(
            self.zitadel.calls[calls:],
            [("GET", f"/v2/users/{mail.user_id}"), ("POST", f"/v2/users/{mail.user_id}/links/_search")],
        )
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
