"""Helpers that parse untrusted remote responses: Turnstile, OAuth and the dump manifest.

Each test patches the network call with ``patch.object`` and runs the real
parser, so the fail-open and fail-closed branches run without a network.
"""

import io
import json
import os
import unittest
from email.message import Message
from typing import cast
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs
from urllib.request import Request

from flask import Flask, Response, g
from werkzeug.exceptions import HTTPException

from backend.auth import captcha_runtime, oauth_runtime
from backend.core.caching import clear_all_ttl_caches
from backend.services import dumps
from backend.tests.support import env


def _http_error(code: int, body: bytes) -> HTTPError:
    return HTTPError("https://remote.example.com", code, "error", Message(), io.BytesIO(body))


class _Recorder:
    """A stand-in for urlopen_read_bytes that records each request."""

    def __init__(self, *, body: bytes | None = None, error: Exception | None = None) -> None:
        self.body = body
        self.error = error
        self.requests: list[Request] = []

    def __call__(self, req: Request, *, timeout: float = 15) -> bytes:
        self.requests.append(req)
        if self.error is not None:
            raise self.error
        assert self.body is not None
        return self.body

    def form(self) -> dict[str, list[str]]:
        data = cast(bytes, self.requests[-1].data)
        return parse_qs(data.decode("utf-8"))


class _NetworkCase(unittest.TestCase):
    def setUp(self) -> None:
        self.app = Flask(__name__)
        env_patch = patch.dict(os.environ)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        os.environ.pop("FLY_APP_NAME", None)
        os.environ.pop("FLY_REGION", None)

    def assert_aborts(self, call, status: int, error: str | None = None) -> HTTPException:
        with self.assertRaises(HTTPException) as caught:
            call()
        exc = caught.exception
        response = exc.get_response()
        self.assertEqual(response.status_code, status)
        if error is not None:
            self.assertEqual(cast(dict[str, object], json.loads(response.get_data())).get("error"), error)
        return exc


class VerifyTurnstileTokenTests(_NetworkCase):
    def setUp(self) -> None:
        super().setUp()
        os.environ["TURNSTILE_SECRET_KEY"] = "test-turnstile-secret"

    def _verify(self, recorder: _Recorder) -> None:
        with self.app.test_request_context("/v1/auth/signup/password", method="POST"):
            with patch.object(captcha_runtime, "_urlopen_read_bytes", recorder):
                captcha_runtime.verify_turnstile_token(token="client-token")

    def test_success_returns_none_and_posts_secret_and_response(self) -> None:
        recorder = _Recorder(body=b'{"success": true}')
        self._verify(recorder)
        self.assertEqual(len(recorder.requests), 1)
        req = recorder.requests[0]
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.full_url, "https://challenges.cloudflare.com/turnstile/v0/siteverify")
        form = recorder.form()
        self.assertEqual(form["secret"], ["test-turnstile-secret"])
        self.assertEqual(form["response"], ["client-token"])

    def test_unsuccessful_or_non_object_result_is_412(self) -> None:
        for body in (b'{"success": false}', b'{"success": "true"}', b"[]"):
            with self.subTest(body=body):
                self.assert_aborts(lambda: self._verify(_Recorder(body=body)), 412, "captcha_failed")

    def test_invalid_json_is_503(self) -> None:
        self.assert_aborts(lambda: self._verify(_Recorder(body=b"not json")), 503)

    def test_network_errors_are_503(self) -> None:
        for error in (URLError("down"), _http_error(500, b"oops")):
            with self.subTest(error=type(error).__name__):
                self.assert_aborts(lambda: self._verify(_Recorder(error=error)), 503)

    def test_missing_secret_is_503_without_a_request(self) -> None:
        os.environ.pop("TURNSTILE_SECRET_KEY", None)
        recorder = _Recorder(body=b'{"success": true}')
        self.assert_aborts(lambda: self._verify(recorder), 503)
        self.assertEqual(recorder.requests, [])


class OAuthFetchJsonTests(_NetworkCase):
    def _fetch(self, recorder: _Recorder, **kwargs) -> dict[str, object]:
        with self.app.test_request_context("/"):
            with patch.object(oauth_runtime, "_urlopen_read_bytes", recorder):
                return oauth_runtime.oauth_fetch_json("https://idp.example.com/oauth/v2/token", **kwargs)

    def test_object_response_is_returned_from_a_get(self) -> None:
        recorder = _Recorder(body=b'{"access_token": "abc"}')
        self.assertEqual(self._fetch(recorder), {"access_token": "abc"})
        req = recorder.requests[0]
        self.assertEqual(req.get_method(), "GET")
        self.assertIsNone(req.data)
        self.assertEqual(req.get_header("Accept"), "application/json")

    def test_data_is_posted_form_encoded(self) -> None:
        recorder = _Recorder(body=b"{}")
        self._fetch(recorder, data={"grant_type": "authorization_code", "code": "c 1"})
        req = recorder.requests[0]
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Content-type"), "application/x-www-form-urlencoded")
        self.assertEqual(recorder.form(), {"grant_type": ["authorization_code"], "code": ["c 1"]})

    def test_json_body_is_posted_as_json(self) -> None:
        recorder = _Recorder(body=b"{}")
        self._fetch(recorder, json_body={"userId": "u1"})
        req = recorder.requests[0]
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(cast(bytes, req.data)), {"userId": "u1"})

    def test_non_object_and_invalid_json_are_502(self) -> None:
        for body in (b"[1, 2]", b"not json"):
            with self.subTest(body=body):
                self.assert_aborts(lambda: self._fetch(_Recorder(body=body)), 502)

    def test_http_error_description_is_cleaned(self) -> None:
        body = json.dumps({"error": "invalid_grant", "error_description": "Code is invalid (OIDC-ab12)"}).encode()
        exc = self.assert_aborts(lambda: self._fetch(_Recorder(error=_http_error(400, body))), 400)
        self.assertEqual(exc.description, "Code is invalid")

    def test_http_error_falls_back_to_message_then_generic(self) -> None:
        message_body = json.dumps({"message": "User not found (USER-42)"}).encode()
        exc = self.assert_aborts(lambda: self._fetch(_Recorder(error=_http_error(404, message_body))), 404)
        self.assertEqual(exc.description, "User not found")
        exc = self.assert_aborts(lambda: self._fetch(_Recorder(error=_http_error(500, b"<html>"))), 500)
        self.assertEqual(exc.description, "Remote auth provider error (500).")

    def test_url_error_is_503(self) -> None:
        self.assert_aborts(lambda: self._fetch(_Recorder(error=URLError("down"))), 503)


class _ManifestResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> "_ManifestResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


class FetchLatestDumpVersionTests(_NetworkCase):
    def setUp(self) -> None:
        super().setUp()
        clear_all_ttl_caches()
        self.addCleanup(clear_all_ttl_caches)
        # The test env stubs the bulk host; these tests run the real reader.
        self.enterContext(
            patch.object(dumps, "_read_latest_dump_manifest", env.real_read_latest_dump_manifest)
        )

    def _fetch(self, urlopen) -> object:
        with patch.object(dumps.urllib.request, "urlopen", urlopen):
            return dumps.fetch_latest_dump_version()

    def test_manifest_gives_hash_and_timestamp(self) -> None:
        seen: list[Request] = []

        def _urlopen(req: Request, **_kwargs: object) -> _ManifestResponse:
            seen.append(req)
            return _ManifestResponse(b'{"sha256": "abc123", "timestamp": "2026-12-01T00:00:00Z"}')

        self.assertEqual(self._fetch(_urlopen), {"hash": "abc123", "dump_ts": "2026-12-01T00:00:00Z"})
        self.assertEqual(seen[0].full_url, "https://bulk.pandects.org/dumps/latest.json")

    def test_bad_manifests_and_errors_give_none(self) -> None:
        bodies = (
            b'{"sha256": "abc123"}',
            b'{"sha256": 1, "timestamp": "t"}',
            b'["abc123"]',
            b"not json",
        )
        for body in bodies:
            with self.subTest(body=body):
                clear_all_ttl_caches()
                self.assertIsNone(self._fetch(lambda req, timeout=None, b=body: _ManifestResponse(b)))

        def _boom(_req: Request, **_kwargs: object) -> _ManifestResponse:
            raise OSError("network down")

        clear_all_ttl_caches()
        self.assertIsNone(self._fetch(_boom))

    def test_unexpected_parse_error_gives_none_and_backs_off(self) -> None:
        nested = b"[" * 100_000
        calls: list[int] = []

        def _read() -> bytes:
            calls.append(1)
            return nested

        with patch.object(dumps, "_read_latest_dump_manifest", _read):
            with self.assertLogs("backend.services.dumps", level="ERROR"):
                with patch("backend.core.caching.time.time", return_value=1000.0):
                    self.assertIsNone(dumps.fetch_latest_dump_version())
            back_off = dumps.DUMP_VERSION_FAILURE_TTL_SECONDS
            with patch("backend.core.caching.time.time", return_value=1000.0 + back_off - 1):
                self.assertIsNone(dumps.fetch_latest_dump_version())
        self.assertEqual(len(calls), 1)

    def test_hook_sets_dump_hash_header_outside_testing(self) -> None:
        info: dumps.DumpVersionInfo = {"hash": "abc123", "dump_ts": "2026-12-01T00:00:00Z"}
        self.assertFalse(self.app.testing)
        with self.app.test_request_context("/v1/agreements"):
            with patch.object(dumps, "fetch_latest_dump_version", return_value=info):
                dumps.populate_dump_version()
            self.assertEqual(g.dump_version, info)
            response = dumps.attach_dump_version_header(Response("{}"))
        self.assertEqual(response.headers.get("X-Pandects-Dump-Hash"), "abc123")

    def test_no_header_when_version_is_unknown(self) -> None:
        with self.app.test_request_context("/v1/agreements"):
            with patch.object(dumps, "fetch_latest_dump_version", return_value=None):
                dumps.populate_dump_version()
            response = dumps.attach_dump_version_header(Response("{}"))
        self.assertNotIn("X-Pandects-Dump-Hash", response.headers)


if __name__ == "__main__":
    unittest.main()
