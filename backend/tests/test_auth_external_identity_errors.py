"""Pin how the auth routes map external identity errors to responses.

Three routes check an external access token: POST /external-subjects, the
ZITADEL link completion and the ZITADEL website completion. Each maps the
same errors to the same status codes and messages.
"""

from unittest.mock import patch

from itsdangerous import URLSafeTimedSerializer

from backend.tests.test_auth_authorize_start import _STATE, _VERIFIER, _ZitadelCase

# backend.app reads the env at import, so the test support above comes first.
import backend.app as backend_app
from backend.auth.mcp_runtime import McpAuthError, UnsupportedIdentityProviderError

_UNSUPPORTED = (400, "Unsupported external identity provider.")
_INVALID = (400, "External access token is invalid or expired.")
_UNAVAILABLE = (503, "External identity provider is unavailable right now.")

# (exception raised by the identity check, expected status and message)
_CASES = (
    (UnsupportedIdentityProviderError("Unsupported MCP identity provider: nope."), _UNSUPPORTED),
    (McpAuthError(status_code=401, message="bad token", www_authenticate="Bearer"), _INVALID),
    (McpAuthError(status_code=403, message="forbidden", www_authenticate="Bearer"), _INVALID),
    (McpAuthError(status_code=500, message="down", www_authenticate="Bearer"), _UNAVAILABLE),
    (McpAuthError(status_code=503, message="down", www_authenticate="Bearer"), _UNAVAILABLE),
    (RuntimeError("network failed"), _UNAVAILABLE),
    (ValueError("anything else"), _UNAVAILABLE),
)


class ExternalIdentityErrorTests(_ZitadelCase):
    def _assert(self, res, expected: tuple[int, str]) -> None:
        self.assertEqual((res.status_code, (res.get_json() or {}).get("message")), expected)

    def _link_subject(self, token: str, **body):
        return self.client.post(
            "/v1/auth/external-subjects",
            json={"access_token": "external-token", **body},
            headers={"Authorization": f"Bearer {token}"},
        )

    def _complete(self, *, path: str, cookie_name: str, salt: str, provider: str, token: str | None):
        cookie = URLSafeTimedSerializer(secret_key="test-auth-secret", salt=salt).dumps(
            {"state": _STATE, "code_verifier": _VERIFIER, "next": "/account", "provider": provider}
        )
        self.client.set_cookie(cookie_name, cookie, path=path)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.post(path, json={"code": "c", "state": _STATE}, headers=headers)

    def _link_complete(self, token: str, provider: str = "zitadel"):
        return self._complete(
            path="/v1/auth/external-subjects/zitadel/complete",
            cookie_name="pdcts_zitadel_link",
            salt="pandects-zitadel-link-cookie",
            provider=provider,
            token=token,
        )

    def _web_complete(self):
        return self._complete(
            path="/v1/auth/zitadel/complete",
            cookie_name="pdcts_zitadel_web",
            salt="pandects-zitadel-web-cookie",
            provider="zitadel",
            token=None,
        )

    def test_link_subject_maps_errors(self) -> None:
        token = self._verified_token()
        for exc, expected in _CASES:
            with self.subTest(exc=repr(exc)):
                with patch.object(backend_app, "_authenticate_external_identity", side_effect=exc):
                    self._assert(self._link_subject(token), expected)

    def test_link_complete_maps_errors(self) -> None:
        token = self._verified_token()
        for exc, expected in _CASES:
            with self.subTest(exc=repr(exc)):
                with (
                    patch.object(backend_app, "_oauth_fetch_json", return_value={"access_token": "a"}),
                    patch.object(backend_app, "_authenticate_external_identity", side_effect=exc),
                ):
                    self._assert(self._link_complete(token), expected)

    def test_web_complete_maps_errors(self) -> None:
        for exc, expected in _CASES:
            with self.subTest(exc=repr(exc)):
                with (
                    patch.object(backend_app, "_oauth_fetch_json", return_value={"access_token": "a"}),
                    patch.object(backend_app, "_authenticate_external_identity", side_effect=exc),
                ):
                    self._assert(self._web_complete(), expected)

    def test_unknown_provider_from_the_registry_is_400(self) -> None:
        token = self._verified_token()
        self._assert(self._link_subject(token, provider="no-such-provider"), _UNSUPPORTED)
        with patch.object(backend_app, "_oauth_fetch_json", return_value={"access_token": "a"}):
            self._assert(self._link_complete(token, provider="no-such-provider"), _UNSUPPORTED)

    def test_token_response_without_access_token_is_502(self) -> None:
        token = self._verified_token()
        with patch.object(backend_app, "_oauth_fetch_json", return_value={}):
            self._assert(
                self._link_complete(token),
                (502, "ZITADEL token response did not include an access token."),
            )
            self._assert(
                self._web_complete(),
                (502, "ZITADEL token response did not include an access token."),
            )
