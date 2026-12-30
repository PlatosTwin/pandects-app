import json
import sqlite3
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast
from unittest.mock import patch

from sqlalchemy import event, text
from sqlalchemy.exc import SQLAlchemyError

from backend.tests.support.app_case import AuthDbTestCase
from backend.core.caching import TESTING_OPT_IN_CONFIG_KEY, clear_all_ttl_caches
from backend.core.errors import handle_sqlalchemy_error
from backend.extensions import db
from backend.services import dumps, reference_data_service

# The cached payload builders ignore their deps argument for keying.
_ANY_DEPS = cast(Any, None)


class DatabaseErrorLogTests(AuthDbTestCase):
    _EMAIL = "private@example.com"

    def _logged(self, bind: str | None, path: str) -> str:
        """What the server logs when a statement with an email address fails."""
        with self.app.test_request_context(path, method="POST", json={"id": 1}):
            engine = db.engines[bind]
            try:
                with engine.connect() as connection:
                    connection.execute(text("SELECT :email FROM missing"), {"email": self._EMAIL})
            except SQLAlchemyError as error:
                with self.assertLogs(self.app.logger, "ERROR") as logs:
                    self.assertEqual(handle_sqlalchemy_error(error).status_code, 503)
                return "\n".join(logs.output)
        self.fail("The statement did not fail.")

    def test_the_log_of_a_failed_statement_has_no_values(self) -> None:
        def on_postgresql(*_args: object) -> None:
            raise sqlite3.IntegrityError(
                "duplicate key value"
                f"\nLINE 1: ... WHERE email = '{self._EMAIL}'\n                      ^"
                f"\nDETAIL:  Key (email)=({self._EMAIL}) already exists.\n"
            )

        with self.app.app_context():
            auth_engine = db.engines["auth"]
        for path in ("/v1/auth/me", "/mcp"):
            with self.subTest(path=path, error="missing table"):
                logged = self._logged("auth", path)
                self.assertIn("SELECT ? FROM missing", logged)
                self.assertNotIn(self._EMAIL, logged)
            event.listen(auth_engine, "do_execute", on_postgresql)
            try:
                with self.subTest(path=path, error="duplicate key"):
                    logged = self._logged("auth", path)
                    self.assertIn("duplicate key value", logged)
                    self.assertNotIn(self._EMAIL, logged)
            finally:
                event.remove(auth_engine, "do_execute", on_postgresql)

    def test_every_engine_hides_statement_values(self) -> None:
        with self.app.app_context():
            for bind, engine in db.engines.items():
                with self.subTest(bind=bind):
                    self.assertTrue(engine.hide_parameters)


class ApiValidationTests(AuthDbTestCase):
    def test_zitadel_start_rejects_unsupported_provider(self):
        client = self.app.test_client()
        res = client.get("/v1/auth/zitadel/start?provider=github")
        self.assertEqual(res.status_code, 400)
        body = res.get_json()
        self.assertIsInstance(body, dict)
        self.assertEqual(body.get("error"), "bad_request")

    def test_zitadel_start_rejects_unsupported_prompt(self):
        client = self.app.test_client()
        res = client.get("/v1/auth/zitadel/start?provider=email&prompt=consent")
        self.assertEqual(res.status_code, 400)
        body = res.get_json()
        self.assertIsInstance(body, dict)
        self.assertEqual(body.get("error"), "bad_request")

    def test_legacy_register_route_is_not_registered(self):
        client = self.app.test_client()
        for path in (
            "/v1/auth/register",
            "/v1/auth/login",
            "/v1/auth/password/forgot",
            "/v1/auth/password/reset",
            "/v1/auth/email/resend",
            "/v1/auth/email/verify",
            "/v1/auth/google/credential",
        ):
            with self.subTest(path=path):
                res = client.post(path, json={})
                self.assertEqual(res.status_code, 404)
                self.assertEqual((res.get_json() or {}).get("error"), "not_found")

    def test_generic_errors_use_machine_codes_in_envelope(self):
        client = self.app.test_client()
        cases = [
            (client.get("/v1/does-not-exist"), 404, "not_found"),
            (client.post("/v1/taxonomy"), 405, "method_not_allowed"),
            (client.get("/v1/agreements?page_size=abc"), 422, "validation_error"),
        ]
        for res, status, code in cases:
            body = res.get_json()
            self.assertEqual(res.status_code, status)
            self.assertIsInstance(body, dict)
            self.assertEqual(set(body), {"error", "message"})
            self.assertEqual(body["error"], code)
            self.assertTrue(body["message"])
        validation_body = cases[2][0].get_json()
        self.assertEqual(validation_body["message"], "page_size: Not a valid integer.")

    def test_error_code_for_status_covers_unlisted_statuses(self):
        from backend.core.errors import error_code_for_status

        self.assertEqual(error_code_for_status(429), "rate_limited")
        self.assertEqual(error_code_for_status(500), "internal_error")
        self.assertEqual(error_code_for_status(410), "gone")
        self.assertEqual(error_code_for_status(418), "im_a_teapot")

    @contextmanager
    def _ttl_caching(self) -> Iterator[None]:
        """Turn the testing bypass off so seeded `ttl_cached` entries serve."""
        clear_all_ttl_caches()
        self.app.config[TESTING_OPT_IN_CONFIG_KEY] = True
        try:
            yield
        finally:
            self.app.config[TESTING_OPT_IN_CONFIG_KEY] = False
            clear_all_ttl_caches()

    def test_dumps_cache_returns_cached_payload(self):
        payload: list[dict[str, object]] = [{"timestamp": "2025-01-01"}]
        with self._ttl_caching():
            dumps.dump_list_cached.cache_set(payload, _ANY_DEPS)
            client = self.app.test_client()
            res = client.get("/v1/dumps")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.get_json(), payload)
            self.assertEqual(res.headers.get("Cache-Control"), None)

    def test_requests_carry_the_dump_hash_from_the_bulk_host(self):
        client = self.app.test_client()
        manifest = json.dumps({"state": "active", "sha256": "a" * 64, "timestamp": "2026-12-01T00:00:00Z"}).encode()
        with patch.object(dumps, "_read_serving_version", return_value=manifest):
            res = client.get("/v1/changelog")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Pandects-Dump-Hash"), "a" * 64)
        # The test env never reaches the bulk host, so the version is unknown.
        self.assertNotIn("X-Pandects-Dump-Hash", client.get("/v1/changelog").headers)

    def test_changelog_returns_empty_when_unavailable(self):
        # No R2 client and no cache in the test app => graceful empty payload.
        client = self.app.test_client()
        res = client.get("/v1/changelog")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.get_json(),
            {"latest_version": None, "latest_released": None, "releases": []},
        )

    def test_changelog_serves_and_filters_cached_payload(self):
        releases = [
            {
                "version": "2026-08-01",
                "released": "2026-08-01T00:00:00Z",
                "dump_sha256": "b" * 64,
                "dump_key": "dumps/public_2026-08-01.sql.gz",
                "changes": [{"type": "data", "severity": "notable", "summary": "fix"}],
            },
            {
                "version": "2026-07-19",
                "released": "2026-07-20T06:32:18Z",
                "dump_sha256": "a" * 64,
                "dump_key": "dumps/public_2026-07-19.sql.gz",
                "changes": [{"type": "docs", "severity": "minor", "summary": "baseline"}],
            },
        ]
        with self._ttl_caching():
            reference_data_service.changelog_payload_cached.cache_set(
                {
                    "latest_version": "2026-08-01",
                    "latest_released": "2026-08-01T00:00:00Z",
                    "releases": releases,
                },
                _ANY_DEPS,
            )
            client = self.app.test_client()

            res = client.get("/v1/changelog")
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body["latest_version"], "2026-08-01")
            self.assertEqual([r["version"] for r in body["releases"]], ["2026-08-01", "2026-07-19"])

            res = client.get("/v1/changelog?since=2026-07-19")
            self.assertEqual([r["version"] for r in res.get_json()["releases"]], ["2026-08-01"])

            res = client.get(f"/v1/changelog?dump_sha256={'a' * 64}")
            body = res.get_json()
            self.assertEqual([r["version"] for r in body["releases"]], ["2026-07-19"])
            # latest_* still describe the newest published release when filtered.
            self.assertEqual(body["latest_version"], "2026-08-01")

    def test_changelog_sanitizes_malformed_stats_instead_of_500(self):
        # The payload comes from an R2 object; a corrupted row_counts value
        # must be dropped by the route, not crash marshmallow at dump time.
        malformed: dict[str, object] = {
            "latest_version": "2026-08-01",
            "latest_released": "2026-08-01T00:00:00Z",
            "releases": [
                {
                    "version": "2026-08-01",
                    "released": "2026-08-01T00:00:00Z",
                    "dump_sha256": "b" * 64,
                    "dump_key": "dumps/public_2026-08-01.sql.gz",
                    "stats": {"row_counts": {"agreements": "notanint", "sections": 5}},
                    "changes": [{"type": "data", "severity": "minor", "summary": "x"}],
                },
                {
                    "version": "2026-07-19",
                    "released": "2026-07-20T06:32:18Z",
                    "dump_sha256": "a" * 64,
                    "dump_key": "dumps/public_2026-07-19.sql.gz",
                    "stats": "notadict",
                    "changes": [{"type": "docs", "severity": "minor", "summary": "y"}],
                },
                {
                    "version": "2026-07-01",
                    "released": "2026-07-01T00:00:00Z",
                    "dump_sha256": "c" * 64,
                    "dump_key": "dumps/public_2026-07-01.sql.gz",
                    # Non-iterables in list-typed fields raise in marshmallow's
                    # List._serialize; the sanitizer must drop them.
                    "changes": [
                        {"type": "data", "severity": "minor", "summary": "z", "tables": 7, "refs": 9},
                        "notadict",
                    ],
                },
                {
                    "version": "2026-06-01",
                    "released": "2026-06-01T00:00:00Z",
                    "dump_sha256": "d" * 64,
                    "dump_key": "dumps/public_2026-06-01.sql.gz",
                    "changes": 42,
                },
            ],
        }
        with self._ttl_caching():
            reference_data_service.changelog_payload_cached.cache_set(malformed, _ANY_DEPS)
            res = self.app.test_client().get("/v1/changelog")
            self.assertEqual(res.status_code, 200)
            releases = res.get_json()["releases"]
            self.assertEqual(releases[0]["stats"], {"row_counts": {"sections": 5}})
            self.assertIsNone(releases[1]["stats"])
            self.assertEqual(
                releases[2]["changes"],
                [{"type": "data", "severity": "minor", "summary": "z"}],
            )
            self.assertEqual(releases[3]["changes"], [])

    def test_changelog_serves_stale_payload_when_refresh_fails(self):
        # An expired TTL plus a failed refresh (no R2 client in tests) must
        # serve the stale copy, not an affirmative "no releases" lie — and the
        # negative-cache window must do the same.
        payload: dict[str, object] = {
            "latest_version": "2026-08-01",
            "latest_released": "2026-08-01T00:00:00Z",
            "releases": [
                {
                    "version": "2026-08-01",
                    "released": "2026-08-01T00:00:00Z",
                    "dump_sha256": "b" * 64,
                    "dump_key": "dumps/public_2026-08-01.sql.gz",
                    "changes": [{"type": "data", "severity": "minor", "summary": "x"}],
                }
            ],
        }
        ttl = reference_data_service.CHANGELOG_CACHE_TTL_SECONDS
        fail_ttl = reference_data_service.CHANGELOG_FAIL_TTL_SECONDS
        with self._ttl_caching():
            with patch("backend.core.caching.time.time", return_value=1000.0):
                reference_data_service.changelog_payload_cached.cache_set(payload, _ANY_DEPS)
            client = self.app.test_client()
            expired_at = 1000.0 + ttl + 1
            with patch("backend.core.caching.time.time", return_value=expired_at):
                res = client.get("/v1/changelog")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.get_json()["latest_version"], "2026-08-01")
            # The failed refresh armed the negative cache; the stale copy must
            # still be served inside that window, without another R2 read.
            with (
                patch("backend.core.caching.time.time", return_value=expired_at + fail_ttl - 1),
                patch.object(
                    reference_data_service.changelog_payload_cached,
                    "__wrapped__",
                    side_effect=AssertionError("refetched inside the negative-cache window"),
                ),
            ):
                res = client.get("/v1/changelog")
            self.assertEqual(res.get_json()["latest_version"], "2026-08-01")



if __name__ == "__main__":
    unittest.main()
