"""A new password that is in a known leak is refused. The network call is patched."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import os
import unittest
from hashlib import sha1
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import Request

from flask import Flask
from werkzeug.exceptions import BadRequest

from backend.auth import leaked_passwords
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser

_LEAKED = "password123"
_GOOD = "a-long-and-unusual-password-1"
_MESSAGE = "This password was in a data leak at another site. Choose a different one."


def _digest(password: str) -> str:
    return sha1(password.encode(), usedforsecurity=False).hexdigest().upper()


class _LeakList:
    """Stands in for ``urlopen_read_bytes``. Knows one leaked password."""

    def __init__(self) -> None:
        self.requests: list[Request] = []
        self.error: Exception | None = None
        self.count = "2031"

    def __call__(self, req: Request, *, timeout: float = 15) -> bytes:
        assert timeout <= 3
        self.requests.append(req)
        if self.error is not None:
            raise self.error
        lines = ["0" * 35 + ":4"]
        digest = _digest(_LEAKED)
        if req.full_url.endswith(digest[:5]):
            lines.append(f"{digest[5:]}:{self.count}")
        return "\r\n".join(lines).encode()


class LeakedPasswordCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.leaks = _LeakList()
        _ = self.enterContext(patch.object(leaked_passwords, "urlopen_read_bytes", self.leaks))
        _ = self.enterContext(patch.dict(os.environ, {"LEAKED_PASSWORD_CHECK_ENABLED": "1"}))
        self.app = Flask(__name__)
        _ = self.enterContext(self.app.app_context())

    def test_only_the_start_of_the_hash_is_sent(self) -> None:
        with self.assertRaises(BadRequest) as refused:
            leaked_passwords.refuse_leaked_password(_LEAKED)

        self.assertEqual(refused.exception.description, _MESSAGE)
        (req,) = self.leaks.requests
        self.assertEqual(
            req.full_url, f"https://api.pwnedpasswords.com/range/{_digest(_LEAKED)[:5]}"
        )
        self.assertIsNone(req.data)
        self.assertEqual(req.get_header("Add-padding"), "true")

    def test_a_password_that_is_not_in_the_list_passes(self) -> None:
        for password in (_GOOD, "p\u00e4ssw\u00f6rd \U0001f511", "half \ud800 pair"):
            leaked_passwords.refuse_leaked_password(password)
        self.assertEqual(len(self.leaks.requests), 3)

    def test_a_padding_line_is_not_a_leak(self) -> None:
        self.leaks.count = "0"
        leaked_passwords.refuse_leaked_password(_LEAKED)

    def test_a_list_that_does_not_answer_lets_the_password_through(self) -> None:
        self.leaks.error = URLError("timed out")
        with self.assertLogs(self.app.logger, "WARNING") as logs:
            leaked_passwords.refuse_leaked_password(_LEAKED)
        self.assertIn("leaked_password_check_failed", logs.output[0])
        self.assertNotIn(_digest(_LEAKED)[:5], logs.output[0])

    def test_when_the_check_runs(self) -> None:
        for setting, on_fly, runs in (
            ("1", False, True), ("0", True, False), ("", True, True), ("", False, False),
        ):
            with (
                self.subTest(setting=setting, on_fly=on_fly),
                patch.dict(os.environ, {"LEAKED_PASSWORD_CHECK_ENABLED": setting}),
                patch.object(leaked_passwords, "is_running_on_fly", return_value=on_fly),
            ):
                self.leaks.requests.clear()
                leaked_passwords.refuse_leaked_password(_GOOD)
                self.assertEqual(bool(self.leaks.requests), runs)


class LeakedPasswordFlowTests(AuthFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.leaks = _LeakList()
        _ = self.enterContext(patch.object(leaked_passwords, "urlopen_read_bytes", self.leaks))
        _ = self.enterContext(patch.dict(os.environ, {"LEAKED_PASSWORD_CHECK_ENABLED": "1"}))

    def _assert_refused(self, res: object) -> None:
        self.assertEqual(getattr(res, "status_code"), 400)
        self.assertEqual(getattr(res, "get_json")()["message"], _MESSAGE)

    def _owner_signs_up(self) -> None:
        owner = Browser(self)
        mail = owner.sign_up_and_get_email(_GOOD)
        self.assertEqual(self.finish(owner, owner.open_link(mail)), EMAIL)

    def test_a_sign_up_is_refused_in_the_same_way_for_a_new_and_a_known_email(self) -> None:
        self._owner_signs_up()
        calls = len(self.zitadel.calls)

        for email in (EMAIL, "new@example.com"):
            self._assert_refused(Browser(self).sign_up(_LEAKED, email))

        self.assertEqual(len(self.zitadel.calls), calls)

    def test_a_refused_password_does_not_use_up_the_verification_link(self) -> None:
        mail = Browser(self).sign_up_and_get_email(_GOOD)
        other = Browser(self)
        self.assert_password_required(other.open_link(mail))

        self._assert_refused(other.open_link(mail, _LEAKED))

        self.assertEqual(self.finish(other, other.open_link(mail, "another-good-password-2")), EMAIL)

    def test_a_refused_password_does_not_use_up_the_reset_link(self) -> None:
        self._owner_signs_up()
        browser = Browser(self)
        _ = browser.post("/v1/auth/password-reset/request", {"email": EMAIL})
        mail = self.zitadel.last_email("reset-password")

        def confirm(password: str) -> object:
            return browser.post(
                "/v1/auth/password-reset/confirm",
                {"user_id": mail.user_id, "code": mail.code, "password": password},
            )

        self._assert_refused(confirm(_LEAKED))
        self.assertEqual(getattr(confirm("another-good-password-2"), "status_code"), 200)
        self.assert_only_password("another-good-password-2", fail=(_GOOD,))

    def test_sign_in_does_not_check_the_password(self) -> None:
        self._owner_signs_up()
        self.zitadel.user_for(EMAIL).password = _LEAKED
        self.leaks.requests.clear()

        browser = Browser(self)
        self.assertEqual(self.finish(browser, browser.sign_in(_LEAKED)), EMAIL)

        self.assertEqual(self.leaks.requests, [])


if __name__ == "__main__":
    _ = unittest.main()
