"""Whole sign-in flows over HTTP: several browsers against a provider that keeps state."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import backend.app as backend_app
from backend.auth import email_runtime
from backend.models.auth import AuthUser
from backend.services import side_effects
from backend.tests.support.app_case import AuthDbTestCase, reset_runtime_state, wipe_auth_tables
from backend.tests.support.fake_zitadel import FAKE_ZITADEL_ENV, FakeZitadel, SentEmail

EMAIL = "victim@example.com"
LEGAL = {"legal": {"checked_at_ms": 1700000000000, "docs": ["tos", "privacy", "license"]}}
VERIFY_PATH = "/v1/auth/email/verify/confirm"


class Browser:
    """One person's browser: its own cookies and its own network address."""

    _addresses = 0

    def __init__(self, test: AuthFlowTestCase) -> None:
        Browser._addresses += 1
        self.address = f"10.0.{Browser._addresses // 250}.{Browser._addresses % 250 + 1}"
        self._environ = {"REMOTE_ADDR": self.address}
        self._zitadel = test.zitadel
        self.client = test.app.test_client()

    def post(self, path: str, json: dict[str, object]) -> Any:
        return self.client.post(path, json=json, environ_base=self._environ)

    def sign_up(self, password: str, email: str = EMAIL) -> Any:
        return self.post("/v1/auth/signup/password", {"email": email, "password": password})

    def accept_terms(self) -> Any:
        return self.post("/v1/auth/zitadel/finalize", LEGAL)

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
        return self.post(VERIFY_PATH, body)

    def sign_in(self, password: str, email: str = EMAIL) -> Any:
        return self.post("/v1/auth/login/password", {"email": email, "password": password})

    def sign_in_through_provider(
        self, session_id: str | None, *, before_return: Callable[[], None] = lambda: None
    ) -> Any:
        """Come back from ZITADEL's own sign-in page with an open session there."""
        code = self._zitadel.hosted_authorization_code(session_id)
        start = self.client.get("/v1/auth/zitadel/start", environ_base=self._environ)
        state = parse_qs(urlparse(start.get_json()["authorize_url"]).query)["state"][0]
        before_return()
        return self.post("/v1/auth/zitadel/complete", {"code": code or "none", "state": state})

    def sign_in_with_google(self, *, sub: str = "google-sub", email: str = EMAIL) -> Any:
        self._zitadel.google_profile = {
            "sub": sub, "email": email, "email_verified": True, "name": "Victim Person",
        }
        assert self.client.get("/v1/auth/zitadel/google/start", environ_base=self._environ).status_code == 200
        return self.post(
            "/v1/auth/zitadel/complete",
            {
                "intent_id": "intent-1",
                "intent_token": "intent-token-1",
                "state": self._zitadel.google_state,
            },
        )


class AuthFlowTestCase(AuthDbTestCase):
    zitadel: FakeZitadel
    account_exists_emails: list[str]
    security_notices: list[tuple[str, str]]

    @classmethod
    @contextmanager
    def _test_env(cls) -> Generator[None]:
        with super()._test_env():
            os.environ.update(FAKE_ZITADEL_ENV)
            yield

    def setUp(self) -> None:
        super().setUp()
        self.zitadel = FakeZitadel()
        # The addresses that got the "You already have an account" email.
        self.account_exists_emails: list[str] = []
        # The address and title of each security notice.
        self.security_notices: list[tuple[str, str]] = []
        for target, name, value in (
            (backend_app, "_oauth_fetch_json", self.zitadel.fetch),
            (backend_app, "_authenticate_external_identity", self.zitadel.authenticate_external_identity),
            # The app holds the delay function itself, so make the delay zero.
            (backend_app, "random", SimpleNamespace(uniform=lambda _low, _high: 0.0)),
            (email_runtime, "send_resend_text_email", lambda **_kwargs: None),
            (email_runtime, "send_welcome_email", lambda **_kwargs: None),
            (
                email_runtime,
                "send_account_exists_email",
                lambda *, to_email: self.account_exists_emails.append(to_email),
            ),
            (
                email_runtime,
                "send_security_notice_email",
                lambda *, to_email, title, message: self.security_notices.append((to_email, title)),
            ),
            (side_effects, "ASYNC_SIDE_EFFECTS_ENABLED", False),
        ):
            _ = self.enterContext(patch.object(target, name, value))

    def start_over(self) -> None:
        """Forget every account, for a test that runs one flow several times."""
        reset_runtime_state()
        wipe_auth_tables(self.app)
        self.zitadel.users.clear()
        self.zitadel.outbox.clear()
        self.account_exists_emails.clear()

    # -- assertions ---------------------------------------------------------------

    def finish(self, browser: Browser, res: Any) -> str:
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

    def assert_no_session(self, res: Any) -> None:
        self.assertGreaterEqual(res.status_code, 400, res.get_json())
        self.assertNotIn("session_token", res.get_json())

    def assert_only_told_to_check_email(self, res: Any) -> None:
        self.assertEqual(res.status_code, 200, res.get_json())
        self.assertEqual(res.get_json().keys(), {"status", "next_path", "user"})
        self.assertEqual(res.get_json()["status"], "verification_required")

    def assert_password_required(self, res: Any) -> None:
        self.assertEqual(res.status_code, 200, res.get_json())
        self.assertEqual(res.get_json(), {"status": "password_required", "next_path": "/account"})

    def assert_only_password(self, works: str, *, fail: tuple[str, ...]) -> None:
        for password in fail:
            self.assert_no_session(Browser(self).sign_in(password))
        browser = Browser(self)
        self.assertEqual(self.finish(browser, browser.sign_in(works)), EMAIL)

    def assert_account_closed(self) -> None:
        with self.app.app_context():
            self.assertIsNone(AuthUser.query.filter_by(email=EMAIL).one().email_verified_at)

