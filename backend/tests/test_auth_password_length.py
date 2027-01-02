"""A new password has at most 72 bytes. An old one can be longer, and still signs in."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from werkzeug.security import generate_password_hash

from backend.auth.account import NEW_PASSWORD_MESSAGE
from backend.core.runtime_utils import utc_now
from backend.extensions import db
from backend.models.auth import AuthUser
from backend.tests.support.auth_flow_case import EMAIL, VERIFY_PATH, AuthFlowTestCase, Browser

_PASSWORD = "a-good-password-1"
_LONGEST = "1" + "a" * 71
_TOO_LONG = ("1" + "a" * 72, "1" + "é" * 39)
_CONFIRM_PATH = "/v1/auth/password-reset/confirm"


class PasswordLengthTests(AuthFlowTestCase):
    def test_a_new_password_over_the_limit_is_refused_before_any_provider_call(self) -> None:
        for password in (*_TOO_LONG, "short-1"):
            for path, body in (
                ("/v1/auth/signup/password", {"email": EMAIL}),
                (_CONFIRM_PATH, {"user_id": "user-1", "code": "code-1"}),
                (VERIFY_PATH, {"user_id": "user-1", "code": "code-1"}),
            ):
                with self.subTest(path=path, password=password):
                    res = Browser(self).post(path, {**body, "password": password})
                    self.assertEqual((res.status_code, res.get_json()["message"]), (400, NEW_PASSWORD_MESSAGE))
        self.assertEqual(self.zitadel.calls, [])

    def test_the_longest_password_works(self) -> None:
        owner = Browser(self)
        self.assertEqual(
            self.finish(owner, owner.open_link(owner.sign_up_and_get_email(_LONGEST))), EMAIL
        )
        self.assert_only_password(_LONGEST, fail=(_LONGEST[:-1],))

    def test_an_old_local_password_over_the_limit_keeps_working(self) -> None:
        old_password = "1" + "a" * 99
        with self.app.app_context():
            db.session.add(
                AuthUser(
                    email=EMAIL,
                    password_hash=generate_password_hash(old_password),
                    email_verified_at=utc_now(),
                )
            )
            db.session.commit()
        for _ in range(2):
            owner = Browser(self)
            self.assertEqual(self.finish(owner, owner.sign_in(old_password)), EMAIL)
        self.assertEqual(len(self.zitadel.users), 1)
        self.assert_no_session(Browser(self).sign_in(old_password[:72]))
