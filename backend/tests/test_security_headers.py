"""Security headers that core/hooks.py adds to every response."""

import os
import tempfile
import unittest
from unittest.mock import patch

for _key, _value in {
    "SKIP_MAIN_DB_REFLECTION": "1",
    "MARIADB_USER": "root",
    "MARIADB_PASSWORD": "password",
    "MARIADB_HOST": "127.0.0.1",
    "MARIADB_DATABASE": "pdx",
    "AUTH_SECRET_KEY": "test-auth-secret",
    "PUBLIC_API_BASE_URL": "http://localhost:5000",
    "PUBLIC_FRONTEND_BASE_URL": "http://localhost:8080",
}.items():
    os.environ.setdefault(_key, _value)
_AUTH_DB_TEMP = tempfile.NamedTemporaryFile(prefix="pandects_headers_", suffix=".sqlite", delete=False)
_AUTH_DB_TEMP.close()
os.environ.setdefault("AUTH_DATABASE_URI", f"sqlite:///{_AUTH_DB_TEMP.name}")

from backend.app import create_test_app, db  # noqa: E402

_V1_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
_HSTS = "max-age=15552000; includeSubDomains"
_V1_PATH = "/v1/auth/captcha/site-key"
_ORIGIN = "http://localhost:8080"


class SecurityHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_test_app(
            config_overrides={"SQLALCHEMY_BINDS": {"auth": f"sqlite:///{_AUTH_DB_TEMP.name}"}}
        )
        with cls.app.app_context():
            db.create_all(bind_key="auth")

    def setUp(self) -> None:
        env_patch = patch.dict(os.environ, {"TURNSTILE_ENABLED": "0", "TEMPORARY_ACCESS_LOCKDOWN": "0"})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        os.environ.pop("FLY_APP_NAME", None)
        os.environ.pop("FLY_REGION", None)

    def test_v1_response_carries_security_headers(self) -> None:
        res = self.app.test_client().get(_V1_PATH, headers={"Origin": _ORIGIN})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(res.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin")
        self.assertEqual(res.headers.get("Content-Security-Policy"), _V1_CSP)
        vary = [part.strip() for part in (res.headers.get("Vary") or "").split(",")]
        self.assertEqual(vary.count("Origin"), 1)
        self.assertNotIn("Strict-Transport-Security", res.headers)

    def test_hsts_is_set_on_fly(self) -> None:
        with patch.dict(os.environ, {"FLY_APP_NAME": "pandects-test"}):
            res = self.app.test_client().get(_V1_PATH)
        self.assertEqual(res.headers.get("Strict-Transport-Security"), _HSTS)

    def test_healthz_has_no_csp_but_keeps_base_headers(self) -> None:
        res = self.app.test_client().get("/healthz")
        self.assertEqual(res.status_code, 200)
        self.assertNotIn("Content-Security-Policy", res.headers)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")

    def test_error_responses_carry_csp(self) -> None:
        res = self.app.test_client().get("/v1/does-not-exist")
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.headers.get("Content-Security-Policy"), _V1_CSP)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")


def tearDownModule() -> None:
    os.unlink(_AUTH_DB_TEMP.name)


if __name__ == "__main__":
    unittest.main()
