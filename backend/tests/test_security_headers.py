"""Security headers that core/hooks.py adds to every response."""

import os
import unittest
from unittest.mock import patch
from urllib.robotparser import RobotFileParser

from backend.tests.support.app_case import AuthDbTestCase

_V1_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
_HSTS = "max-age=15552000; includeSubDomains"
_V1_PATH = "/v1/auth/captcha/site-key"
_ORIGIN = "http://localhost:8080"


class SecurityHeaderTests(AuthDbTestCase):
    def test_v1_response_carries_security_headers(self) -> None:
        res = self.app.test_client().get(_V1_PATH, headers={"Origin": _ORIGIN})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(res.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin")
        self.assertEqual(res.headers.get("Content-Security-Policy"), _V1_CSP)
        self.assertEqual(res.headers.get("X-Robots-Tag"), "noindex")
        vary = [part.strip() for part in (res.headers.get("Vary") or "").split(",")]
        self.assertEqual(vary.count("Origin"), 1)
        self.assertNotIn("Strict-Transport-Security", res.headers)

    def test_hsts_is_set_on_fly(self) -> None:
        with patch.dict(os.environ, {"FLY_APP_NAME": "pandects-test"}):
            res = self.app.test_client().get(_V1_PATH)
        self.assertEqual(res.headers.get("Strict-Transport-Security"), _HSTS)

    def test_robots_txt_stops_only_the_crawlers_that_run_scripts(self) -> None:
        res = self.app.test_client().get("/robots.txt")
        self.assertEqual((res.status_code, res.mimetype), (200, "text/plain"))
        rules = RobotFileParser()
        rules.parse(res.get_data(as_text=True).splitlines())
        for agent, path, allowed in (
            ("Googlebot", "agreements/x/sections", False),
            ("bingbot", "auth/me", False),
            ("Googlebot", "taxonomy", True),
            ("Googlebot", "agreements-summary", True),
            ("Claude-User", "agreements/x", True),
        ):
            self.assertEqual(rules.can_fetch(agent, f"https://api.pandects.org/v1/{path}"), allowed, (agent, path))

    def test_healthz_has_no_csp_but_keeps_base_headers(self) -> None:
        res = self.app.test_client().get("/healthz")
        self.assertEqual(res.status_code, 200)
        self.assertNotIn("Content-Security-Policy", res.headers)
        self.assertNotIn("X-Robots-Tag", res.headers)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")

    def test_openapi_spec_stays_out_of_search_results(self) -> None:
        res = self.app.test_client().get("/openapi.json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Robots-Tag"), "noindex")

    def test_error_responses_carry_csp(self) -> None:
        res = self.app.test_client().get("/v1/does-not-exist")
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.headers.get("Content-Security-Policy"), _V1_CSP)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")


if __name__ == "__main__":
    unittest.main()
