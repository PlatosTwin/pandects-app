"""CORS preflights: cheap, uncounted answers that leave the real limits alone."""

import unittest
from unittest.mock import patch

from backend.auth import access
from backend.core.rate_limit import rate_limit_state, reset_rate_limit_state
from backend.services import dumps
from backend.tests.support.app_case import AuthDbTestCase

_ORIGIN = "http://localhost:8080"
_PATH = "/v1/me/favorites"
_PREFLIGHT = {
    "Origin": _ORIGIN,
    "Access-Control-Request-Method": "POST",
    "Access-Control-Request-Headers": "content-type,x-csrf-token",
}
_ANONYMOUS_LIMIT = 60


class CorsPreflightTests(AuthDbTestCase):
    def setUp(self) -> None:
        super().setUp()
        reset_rate_limit_state()
        self.addCleanup(reset_rate_limit_state)

    def test_preflights_do_not_use_up_the_address_limit(self) -> None:
        client = self.app.test_client()
        for _ in range(_ANONYMOUS_LIMIT + 5):
            res = client.options(_PATH, headers=_PREFLIGHT)
            self.assertEqual(res.status_code, 200)
        self.assertEqual(rate_limit_state, {})
        res = client.get(_PATH, headers={"Origin": _ORIGIN})
        self.assertEqual(res.status_code, 401)

    def test_a_preflight_keeps_its_cors_answer_and_can_be_cached(self) -> None:
        res = self.app.test_client().options(_PATH, headers=_PREFLIGHT)
        self.assertEqual(res.headers["Access-Control-Allow-Origin"], _ORIGIN)
        self.assertEqual(res.headers["Access-Control-Allow-Credentials"], "true")
        self.assertIn("POST", res.headers["Access-Control-Allow-Methods"])
        self.assertIn("x-csrf-token", res.headers["Access-Control-Allow-Headers"].lower())
        self.assertEqual(res.headers["Access-Control-Max-Age"], "3600")

    def test_a_preflight_looks_up_neither_credentials_nor_the_release(self) -> None:
        with (
            patch.object(access, "lookup_api_key") as key_lookup,
            patch.object(dumps, "fetch_latest_dump_version") as release,
        ):
            res = self.app.test_client().options(
                _PATH, headers={**_PREFLIGHT, "X-API-Key": "pdcts_unknown"}
            )
        self.assertEqual(res.status_code, 200)
        key_lookup.assert_not_called()
        release.assert_not_called()

    def test_other_requests_still_count(self) -> None:
        requests = {
            "plain OPTIONS": ("OPTIONS", _PATH, {}),
            "OPTIONS without an origin": ("OPTIONS", _PATH, {"Access-Control-Request-Method": "POST"}),
            "OPTIONS on an unknown route": ("OPTIONS", "/v1/does-not-exist", _PREFLIGHT),
            "a write that carries preflight headers": ("POST", _PATH, _PREFLIGHT),
        }
        for name, (method, path, headers) in requests.items():
            with self.subTest(name):
                reset_rate_limit_state()
                client = self.app.test_client()
                for _ in range(_ANONYMOUS_LIMIT):
                    res = client.open(path, method=method, headers=headers)
                    self.assertNotEqual(res.status_code, 429)
                res = client.open(path, method=method, headers=headers)
                self.assertEqual(res.status_code, 429)

    def test_error_responses_can_be_read_across_origins(self) -> None:
        client = self.app.test_client()
        statuses = {
            client.get(path, headers={"Origin": _ORIGIN}).status_code: client.get(
                path, headers={"Origin": _ORIGIN}
            )
            for path in (_PATH, "/v1/does-not-exist")
        }
        for _ in range(_ANONYMOUS_LIMIT):
            _ = client.get(_PATH, headers={"Origin": _ORIGIN})
        limited = client.get(_PATH, headers={"Origin": _ORIGIN})
        statuses[limited.status_code] = limited
        self.assertEqual(set(statuses), {401, 404, 429})
        for status, res in statuses.items():
            with self.subTest(status):
                self.assertEqual(res.headers["Access-Control-Allow-Origin"], _ORIGIN)
                self.assertEqual(res.headers["Access-Control-Allow-Credentials"], "true")
                self.assertEqual(res.headers.getlist("Vary"), ["Origin"])


if __name__ == "__main__":
    unittest.main()
