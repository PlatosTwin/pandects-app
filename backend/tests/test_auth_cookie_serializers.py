"""Pin the signed auth cookies: salts, names, paths, lifetimes and errors.

A cookie signed before a deploy must still load after it, and a cookie
signed for one purpose must never load as another.
"""

import os
import time
import unittest
from typing import ClassVar
from unittest.mock import patch

from flask import Flask, make_response
from itsdangerous import URLSafeTimedSerializer
from werkzeug.exceptions import ServiceUnavailable

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
from backend.routes.auth import cookies

_SECRET = "pin-secret"
_PAYLOAD = {"state": "s", "next": "/account"}

# (name, salt, path, max_age, set, load, clear)
_COOKIES = (
    (
        "pdcts_zitadel_link",
        "pandects-zitadel-link-cookie",
        "/v1/auth/external-subjects/zitadel/complete",
        600,
        cookies._set_zitadel_link_cookie,
        cookies._load_zitadel_link_cookie,
        cookies._clear_zitadel_link_cookie,
    ),
    (
        "pdcts_zitadel_web",
        "pandects-zitadel-web-cookie",
        "/v1/auth/zitadel/complete",
        600,
        cookies._set_zitadel_web_cookie,
        cookies._load_zitadel_web_cookie,
        cookies._clear_zitadel_web_cookie,
    ),
    (
        "pdcts_zitadel_pending",
        "pandects-zitadel-pending-cookie",
        "/v1/auth/zitadel/finalize",
        1200,
        cookies._set_zitadel_pending_cookie,
        cookies._load_zitadel_pending_cookie,
        cookies._clear_zitadel_pending_cookie,
    ),
)


def _signed(salt: str, payload: object = _PAYLOAD) -> str:
    return URLSafeTimedSerializer(secret_key=_SECRET, salt=salt).dumps(payload)


class SignedCookieTests(unittest.TestCase):
    app: ClassVar[Flask]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.app = Flask(__name__)

    def setUp(self) -> None:
        env_patch = patch.dict(
            os.environ,
            {"AUTH_SECRET_KEY": _SECRET, "SESSION_COOKIE_SAMESITE": "", "SESSION_COOKIE_SECURE": "0"},
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def _load(self, load, name: str, value: str):
        with self.app.test_request_context("/", headers={"Cookie": f"{name}={value}"}):
            return load()

    def test_cookie_signed_with_each_salt_loads(self) -> None:
        for name, salt, _path, _max_age, _set, load, _clear in _COOKIES:
            with self.subTest(name=name):
                self.assertEqual(self._load(load, name, _signed(salt)), _PAYLOAD)

    def test_cookie_signed_with_another_salt_does_not_load(self) -> None:
        for name, salt, _path, _max_age, _set, load, _clear in _COOKIES:
            for _other, other_salt, *_ in _COOKIES:
                if other_salt == salt:
                    continue
                with self.subTest(name=name, other_salt=other_salt):
                    self.assertIsNone(self._load(load, name, _signed(other_salt)))

    def test_bad_payloads_do_not_load(self) -> None:
        for name, salt, _path, _max_age, _set, load, _clear in _COOKIES:
            with self.subTest(name=name):
                self.assertIsNone(self._load(load, name, "tampered"))
                self.assertIsNone(self._load(load, name, _signed(salt, ["not", "a", "dict"])))
                self.assertIsNone(self._load(load, name, _signed(salt, {"n": 1})))
                with self.app.test_request_context("/"):
                    self.assertIsNone(load())

    def test_expired_cookie_does_not_load(self) -> None:
        for name, salt, _path, max_age, _set, load, _clear in _COOKIES:
            with self.subTest(name=name):
                value = _signed(salt)
                now = time.time()
                with patch("itsdangerous.timed.time.time", return_value=now + max_age - 5):
                    self.assertEqual(self._load(load, name, value), _PAYLOAD)
                with patch("itsdangerous.timed.time.time", return_value=now + max_age + 5):
                    self.assertIsNone(self._load(load, name, value))

    def test_set_cookie_header(self) -> None:
        for name, salt, path, max_age, set_cookie, _load, _clear in _COOKIES:
            with self.subTest(name=name), self.app.test_request_context("/"):
                resp = make_response("")
                set_cookie(resp, dict(_PAYLOAD))
                (header,) = resp.headers.getlist("Set-Cookie")
                value, attrs = header.split(";", 1)
                self.assertEqual(value.split("=", 1)[0], name)
                loaded = URLSafeTimedSerializer(secret_key=_SECRET, salt=salt).loads(
                    value.split("=", 1)[1]
                )
                self.assertEqual(loaded, _PAYLOAD)
                expires = attrs.split("Expires=", 1)[1].split(";", 1)[0]
                self.assertEqual(
                    attrs,
                    f" Expires={expires}; Max-Age={max_age}; HttpOnly; Path={path}; SameSite=Lax",
                )

    def test_set_cookie_header_secure_none(self) -> None:
        with patch.dict(os.environ, {"SESSION_COOKIE_SAMESITE": "none", "SESSION_COOKIE_SECURE": "1"}):
            for name, _salt, path, _max_age, set_cookie, _load, _clear in _COOKIES:
                with self.subTest(name=name), self.app.test_request_context("/"):
                    resp = make_response("")
                    set_cookie(resp, dict(_PAYLOAD))
                    (header,) = resp.headers.getlist("Set-Cookie")
                    self.assertTrue(header.endswith(f"; Secure; HttpOnly; Path={path}; SameSite=None"))

    def test_clear_cookie_header(self) -> None:
        clears = [(c[0], c[2], c[6]) for c in _COOKIES] + [
            ("pdcts_oauth_authorize", "/v1/auth/oauth/authorize", cookies._clear_oauth_authorize_cookie)
        ]
        for name, path, clear in clears:
            with self.subTest(name=name), self.app.test_request_context("/"):
                resp = make_response("")
                clear(resp)
                (header,) = resp.headers.getlist("Set-Cookie")
                self.assertEqual(
                    header,
                    f"{name}=; Expires=Thu, 01 Jan 1970 00:00:00 GMT; Max-Age=0; Path={path}; SameSite=Lax",
                )

    def test_missing_secret_is_503(self) -> None:
        for name, _salt, _path, _max_age, set_cookie, load, _clear in _COOKIES:
            with self.subTest(name=name), patch.dict(os.environ, {"AUTH_SECRET_KEY": ""}):
                with self.app.test_request_context("/", headers={"Cookie": f"{name}=x"}):
                    with self.assertRaises(ServiceUnavailable) as ctx:
                        load()
                    self.assertEqual(
                        ctx.exception.description,
                        "Auth is not configured (missing AUTH_SECRET_KEY).",
                    )
                    with self.assertRaises(ServiceUnavailable):
                        set_cookie(make_response(""), dict(_PAYLOAD))


if __name__ == "__main__":
    unittest.main()
