"""Helpers that parse untrusted remote responses: Turnstile, OAuth, OIDC discovery and the dump manifest.

Each test patches the network call with ``patch.object`` and runs the real
parser, so the fail-open and fail-closed branches run without a network.
"""

import io
import json
import os
import unittest
from email.message import Message
from http.client import BadStatusLine, IncompleteRead, RemoteDisconnected
from typing import cast
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs
from urllib.request import Request

from flask import Flask, Response, g
from werkzeug.exceptions import HTTPException

from backend.auth import captcha_runtime, mcp_runtime, oauth_runtime
from backend.core import runtime_utils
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


class UrlopenReadBytesTests(unittest.TestCase):
    """Every caller handles URLError, so every network failure must be one."""

    def _read(self, *, open_error: Exception | None = None, read_error: Exception | None = None) -> bytes:
        response = MagicMock()
        response.__enter__.return_value.read.side_effect = read_error
        with patch.object(runtime_utils, "urlopen", side_effect=open_error, return_value=response):
            return runtime_utils.urlopen_read_bytes(Request("https://remote.example.com"))

    def test_timeouts_and_dropped_connections_are_url_errors(self) -> None:
        for error in (
            TimeoutError("timed out"), RemoteDisconnected("closed"), ConnectionResetError("reset"),
            IncompleteRead(b"{"), BadStatusLine(""),
        ):
            for stage in ("open_error", "read_error"):
                with self.subTest(error=type(error).__name__, stage=stage):
                    with self.assertRaises(URLError) as caught:
                        self._read(**{stage: error})
                    self.assertIs(caught.exception.reason, error)

    def test_an_http_error_is_not_changed(self) -> None:
        error = _http_error(404, b"{}")
        with self.assertRaises(HTTPError) as caught:
            self._read(open_error=error)
        self.assertIs(caught.exception, error)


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

    def test_a_status_that_werkzeug_does_not_know_becomes_a_502(self) -> None:
        for status in (520, 499):
            with self.subTest(status=status), self.assertLogs(self.app.logger, "WARNING") as logs:
                with self.assertRaises(HTTPException) as caught:
                    self._fetch(_Recorder(error=_http_error(status, b"<html>")))
                self.assertEqual(caught.exception.code, 502)
                self.assertEqual(caught.exception.description, f"Remote auth provider error ({status}).")
                self.assertIn(f"status={status}", logs.output[0])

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

    def test_http_error_keeps_its_status_when_its_body_cannot_be_read(self) -> None:
        error = _http_error(404, b"")
        with patch.object(error, "read", side_effect=TimeoutError("timed out")):
            self.assert_aborts(lambda: self._fetch(_Recorder(error=error)), 404)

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
            patch.object(dumps, "_read_serving_version", env.real_read_serving_version)
        )

    def _fetch(self, urlopen) -> object:
        with patch.object(dumps.urllib.request, "urlopen", urlopen):
            return dumps.fetch_latest_dump_version()

    def test_manifest_gives_hash_and_timestamp(self) -> None:
        seen: list[Request] = []

        def _urlopen(req: Request, **_kwargs: object) -> _ManifestResponse:
            seen.append(req)
            return _ManifestResponse(json.dumps({"state": "active", "sha256": "a" * 64, "timestamp": "2026-12-01T00:00:00Z"}).encode())

        self.assertEqual(self._fetch(_urlopen), {"hash": "a" * 64, "dump_ts": "2026-12-01T00:00:00Z"})
        self.assertTrue(seen[0].full_url.startswith("https://bulk.pandects.org/serving/active.json?read="))

    def test_first_rollover_never_labels_the_old_database_with_the_new_download(self) -> None:
        latest = {"sha256": dumps._BOOTSTRAP_SHA256, "timestamp": "2026-12-27T05:46:32Z"}

        def before_first_marker(req: Request, **_kwargs: object) -> _ManifestResponse:
            if req.full_url.startswith(dumps.SERVING_VERSION_URL + "?read="):
                raise _http_error(404, b"")
            self.assertEqual(req.full_url, "https://bulk.pandects.org/dumps/latest.json")
            return _ManifestResponse(json.dumps(latest).encode())

        self.assertEqual(self._fetch(before_first_marker), {
            "hash": latest["sha256"], "dump_ts": latest["timestamp"],
        })
        latest["sha256"] = "b" * 64
        clear_all_ttl_caches()
        self.assertIsNone(self._fetch(before_first_marker))

    def test_cached_version_expires_before_restore_and_fails_closed(self) -> None:
        active = {"state": "active", "sha256": "a" * 64, "timestamp": "old"}
        responses = [
            json.dumps(active).encode(), OSError("offline"), b'{"state":"restoring"}',
            json.dumps({**active, "sha256": "b" * 64, "timestamp": "new"}).encode(),
        ]
        with patch.object(dumps, "_read_serving_version", side_effect=responses):
            with patch("backend.core.caching.time.time", return_value=1000.0) as clock:
                self.assertEqual(dumps.fetch_latest_dump_version(), {"hash": "a" * 64, "dump_ts": "old"})
                for ts in (1040, 1080):
                    clock.return_value = ts
                    self.assertIsNone(dumps.fetch_latest_dump_version())
                clock.return_value = 1120
                self.assertEqual(dumps.fetch_latest_dump_version(), {"hash": "b" * 64, "dump_ts": "new"})

    def test_bad_manifests_and_errors_give_none(self) -> None:
        bodies = (
            b'{"state": "active", "sha256": "a"}',
            b'{"sha256": 1, "timestamp": "t"}',
            b'[1]',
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

        with patch.object(dumps, "_read_serving_version", _read):
            with self.assertLogs("backend.services.dumps", level="ERROR"):
                with patch("backend.core.caching.time.time", return_value=1000.0):
                    self.assertIsNone(dumps.fetch_latest_dump_version())
            back_off = dumps.DUMP_VERSION_FAILURE_TTL_SECONDS
            with patch("backend.core.caching.time.time", return_value=1000.0 + back_off - 1):
                self.assertIsNone(dumps.fetch_latest_dump_version())
        self.assertEqual(len(calls), 1)

    def test_hook_sets_dump_hash_header_outside_testing(self) -> None:
        info: dumps.DumpVersionInfo = {"hash": "a" * 64, "dump_ts": "2026-12-01T00:00:00Z"}
        self.assertFalse(self.app.testing)
        with self.app.test_request_context("/v1/agreements"):
            with patch.object(dumps, "fetch_latest_dump_version", return_value=info):
                dumps.populate_dump_version()
            self.assertEqual(g.dump_version, info)
            response = dumps.attach_dump_version_header(Response("{}"))
        self.assertEqual(response.headers.get("X-Pandects-Dump-Hash"), "a" * 64)

    def test_no_header_when_version_is_unknown(self) -> None:
        with self.app.test_request_context("/v1/agreements"):
            with patch.object(dumps, "fetch_latest_dump_version", return_value=None):
                dumps.populate_dump_version()
            response = dumps.attach_dump_version_header(Response("{}"))
        self.assertNotIn("X-Pandects-Dump-Hash", response.headers)



class OidcDiscoveryTests(_NetworkCase):
    _WELL_KNOWN = "https://issuer.example.com/.well-known/openid-configuration"

    def setUp(self) -> None:
        super().setUp()
        mcp_runtime._oidc_discovery_document.cache_clear()
        self.addCleanup(mcp_runtime._oidc_discovery_document.cache_clear)
        os.environ["MCP_OIDC_ISSUER"] = "https://issuer.example.com/"
        for key in ("MCP_OIDC_DISCOVERY_URL", "MCP_OIDC_JWKS_URL", "MCP_OIDC_INTROSPECTION_ENDPOINT"):
            os.environ.pop(key, None)

    def _serve(self, body: bytes | None = None, error: Exception | None = None) -> list[str]:
        """Patch urlopen for the test; the returned list records each URL fetched."""
        urls: list[str] = []

        def _urlopen(url: str, *, timeout: float) -> _ManifestResponse:
            self.assertEqual(timeout, 5)
            urls.append(url)
            if error is not None:
                raise error
            assert body is not None
            return _ManifestResponse(body)

        self.enterContext(patch.object(mcp_runtime, "urlopen", _urlopen))
        return urls

    def test_document_is_read_once_from_the_issuer_well_known_url(self) -> None:
        urls = self._serve(b'{"jwks_uri": "https://issuer.example.com/keys"}')
        first = mcp_runtime._oidc_discovery_document()
        second = mcp_runtime._oidc_discovery_document()
        self.assertEqual(first, {"jwks_uri": "https://issuer.example.com/keys"})
        self.assertIs(first, second)
        self.assertEqual(urls, [self._WELL_KNOWN])

    def test_explicit_discovery_url_wins(self) -> None:
        os.environ["MCP_OIDC_DISCOVERY_URL"] = " https://other.example.com/discovery "
        urls = self._serve(b"{}")
        mcp_runtime._oidc_discovery_document()
        self.assertEqual(urls, ["https://other.example.com/discovery"])

    def test_bad_documents_and_network_errors_raise_and_are_not_cached(self) -> None:
        cases: tuple[tuple[bytes | None, Exception | None, str], ...] = (
            (b'["jwks_uri"]', None, "not a JSON object"),
            (b"not json", None, "Failed to load"),
            (None, URLError("down"), "Failed to load"),
            (None, OSError("reset"), "Failed to load"),
            (None, IncompleteRead(b"{"), "Failed to load"),
        )
        for body, error, message in cases:
            with self.subTest(body=body, error=error):
                with patch.object(mcp_runtime, "urlopen") as urlopen:
                    if error is not None:
                        urlopen.side_effect = error
                    else:
                        assert body is not None
                        urlopen.return_value = _ManifestResponse(body)
                    with self.assertRaisesRegex(RuntimeError, message):
                        mcp_runtime._oidc_discovery_document()
        # A failure is not cached: the next call fetches again.
        urls = self._serve(b'{"issuer": "https://issuer.example.com"}')
        self.assertEqual(mcp_runtime._oidc_discovery_document(), {"issuer": "https://issuer.example.com"})
        self.assertEqual(urls, [self._WELL_KNOWN])

    def test_env_endpoints_win_without_a_fetch(self) -> None:
        os.environ["MCP_OIDC_JWKS_URL"] = " https://keys.example.com/jwks "
        os.environ["MCP_OIDC_INTROSPECTION_ENDPOINT"] = " https://keys.example.com/introspect "
        urls = self._serve(error=AssertionError("discovery must not be fetched"))
        self.assertEqual(mcp_runtime.mcp_jwks_url(), "https://keys.example.com/jwks")
        self.assertEqual(mcp_runtime.mcp_introspection_endpoint(), "https://keys.example.com/introspect")
        self.assertEqual(urls, [])

    def test_endpoints_fall_back_to_the_discovery_document(self) -> None:
        _ = self._serve(
            b'{"jwks_uri": "https://issuer.example.com/keys",'
            b' "introspection_endpoint": "https://issuer.example.com/introspect"}'
        )
        self.assertEqual(mcp_runtime.mcp_jwks_url(), "https://issuer.example.com/keys")
        self.assertEqual(mcp_runtime.mcp_introspection_endpoint(), "https://issuer.example.com/introspect")

    def test_missing_or_blank_discovered_endpoints_raise(self) -> None:
        for document in (b"{}", b'{"jwks_uri": "  ", "introspection_endpoint": 7}'):
            with self.subTest(document=document):
                mcp_runtime._oidc_discovery_document.cache_clear()
                _ = self._serve(document)
                with self.assertRaisesRegex(RuntimeError, "missing jwks_uri"):
                    mcp_runtime.mcp_jwks_url()
                with self.assertRaisesRegex(RuntimeError, "missing introspection_endpoint"):
                    mcp_runtime.mcp_introspection_endpoint()


if __name__ == "__main__":
    unittest.main()
