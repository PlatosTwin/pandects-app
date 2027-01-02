"""Pin the ZITADEL authorize requests that the auth routes build.

The three start routes (account link, website sign-in, MCP token) and the two
code exchanges must send exactly these parameters, in this order, and set
exactly these cookies.
"""

import base64
import hashlib
import os
import uuid
from datetime import datetime
from unittest.mock import patch
from urllib.parse import urlencode

from itsdangerous import URLSafeTimedSerializer

from backend.tests.support.app_case import AuthDbTestCase

# backend.app reads the env at import, so the test support above comes first.
import backend.app as backend_app
from backend.app import db
from backend.auth.mcp_runtime import ExternalIdentity
from backend.models.auth import AuthUser, LegalAcceptance
from backend.routes.auth import cookies

_AUTHORIZE = "https://idp.example.com/oauth/v2/authorize"
_TOKEN = "https://idp.example.com/oauth/v2/token"
_STATE = "fixed-state"
_VERIFIER = "fixed-verifier"
_STARTED_AT = "2026-01-02T03:04:05"
_SECRET = "test-auth-secret"

_ZITADEL_ENV = {
    "MCP_ZITADEL_CLIENT_ID": "zitadel-client",
    "MCP_OIDC_AUTHORIZATION_ENDPOINT": _AUTHORIZE,
    "MCP_OIDC_TOKEN_ENDPOINT": _TOKEN,
    "MCP_ZITADEL_SCOPES": "openid  email mcp:read",
    "MCP_ZITADEL_REDIRECT_URI": "https://app.example.com/link-callback",
    "AUTH_ZITADEL_REDIRECT_URI": "https://app.example.com/web-callback",
    "MCP_ZITADEL_RESOURCE": "https://api.example.com/resource",
    "MCP_ZITADEL_AUDIENCE": "https://api.example.com/audience",
    "AUTH_ZITADEL_GOOGLE_IDP_HINT": "google-hint",
}

# MCP_OIDC_AUDIENCE="," parses to no audiences, so neither param is sent.
_NO_RESOURCE_ENV = {
    "MCP_ZITADEL_RESOURCE": "",
    "MCP_ZITADEL_AUDIENCE": "",
    "MCP_OIDC_AUDIENCE": ",",
}


def _challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _base_params(redirect_uri: str) -> list[tuple[str, str]]:
    return [
        ("client_id", "zitadel-client"),
        ("redirect_uri", redirect_uri),
        ("response_type", "code"),
        ("scope", "openid email mcp:read"),
        ("state", _STATE),
        ("code_challenge", _challenge(_VERIFIER)),
        ("code_challenge_method", "S256"),
    ]


_RESOURCE_PARAMS = [
    ("resource", "https://api.example.com/resource"),
    ("audience", "https://api.example.com/audience"),
]


def _url(params: list[tuple[str, str]]) -> str:
    return f"{_AUTHORIZE}?{urlencode(params)}"


def _serializer(salt: str) -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(secret_key=_SECRET, salt=salt)


class _ZitadelCase(AuthDbTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch.dict(os.environ, _ZITADEL_ENV))

    def _fixed_tokens(self):
        return patch(
            "backend.routes.auth.secrets.token_urlsafe",
            side_effect=[_STATE, _VERIFIER],
        )

    def _verified_token(self) -> str:
        with self.app.app_context():
            user = AuthUser()
            user.email = f"pin-{uuid.uuid4().hex}@example.com"
            user.password_hash = None
            user.email_verified_at = backend_app._utc_now()
            db.session.add(user)
            db.session.flush()
            for doc, meta in backend_app._LEGAL_DOCS.items():
                acceptance = LegalAcceptance()
                acceptance.user_id = user.id
                acceptance.document = doc
                acceptance.version = meta["version"]
                acceptance.document_hash = meta["sha256"]
                acceptance.checked_at = backend_app._utc_now()
                acceptance.submitted_at = acceptance.checked_at
                db.session.add(acceptance)
            db.session.commit()
            with self.app.test_request_context("/v1/auth/zitadel/complete", method="POST"):
                return backend_app._issue_session_token(user.id)

    def _cookie(self, res, name: str) -> str:
        headers = [h for h in res.headers.getlist("Set-Cookie") if h.startswith(f"{name}=")]
        self.assertEqual(len(headers), 1, headers)
        return headers[0]

    def _cookie_value(self, header: str) -> str:
        return header.split(";", 1)[0].split("=", 1)[1]


class AuthorizeStartPinTests(_ZitadelCase):
    def _start(self, path: str, *, token: str | None = None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        clock = patch.object(cookies, "utc_now", return_value=datetime.fromisoformat(_STARTED_AT))
        with self._fixed_tokens() as tokens, clock:
            res = self.client.get(path, headers=headers)
        self.assertEqual([c.args for c in tokens.call_args_list], [(32,), (64,)])
        self.assertEqual(res.status_code, 200, res.get_json())
        self.assertEqual(res.headers.get("Cache-Control"), "no-store")
        return res

    def test_link_start(self) -> None:
        res = self._start(
            "/v1/auth/external-subjects/zitadel/start?next=/settings", token=self._verified_token()
        )
        self.assertEqual(
            res.get_json(),
            {
                "authorize_url": _url(
                    _base_params("https://app.example.com/link-callback") + _RESOURCE_PARAMS
                )
            },
        )
        header = self._cookie(res, "pdcts_zitadel_link")
        self.assertIn(
            "; Max-Age=600; HttpOnly; Path=/v1/auth/external-subjects/zitadel/complete; SameSite=Lax",
            header,
        )
        self.assertEqual(
            _serializer("pandects-zitadel-link-cookie").loads(self._cookie_value(header)),
            {
                "state": _STATE,
                "code_verifier": _VERIFIER,
                "next": "/settings",
                "provider": "zitadel",
            },
        )

    def test_link_start_without_resource_or_audience(self) -> None:
        with patch.dict(os.environ, _NO_RESOURCE_ENV):
            res = self._start(
                "/v1/auth/external-subjects/zitadel/start", token=self._verified_token()
            )
        self.assertEqual(
            res.get_json()["authorize_url"],
            _url(_base_params("https://app.example.com/link-callback")),
        )

    def test_web_start_email(self) -> None:
        res = self._start("/v1/auth/zitadel/start?next=/search")
        self.assertEqual(
            res.get_json(),
            {
                "authorize_url": _url(
                    _base_params("https://app.example.com/web-callback") + _RESOURCE_PARAMS
                )
            },
        )
        header = self._cookie(res, "pdcts_zitadel_web")
        self.assertIn("; Max-Age=600; HttpOnly; Path=/v1/auth/zitadel/complete; SameSite=Lax", header)
        self.assertEqual(
            _serializer("pandects-zitadel-web-cookie").loads(self._cookie_value(header)),
            {
                "state": _STATE,
                "code_verifier": _VERIFIER,
                "next": "/search",
                "provider": "email",
                "started_at": _STARTED_AT,
            },
        )

    def test_web_start_google_with_prompt(self) -> None:
        res = self._start("/v1/auth/zitadel/start?provider=Google&prompt=Select_Account")
        self.assertEqual(
            res.get_json()["authorize_url"],
            _url(
                _base_params("https://app.example.com/web-callback")
                + _RESOURCE_PARAMS
                + [("prompt", "select_account"), ("idp_hint", "google-hint")]
            ),
        )
        header = self._cookie(res, "pdcts_zitadel_web")
        self.assertEqual(
            _serializer("pandects-zitadel-web-cookie").loads(self._cookie_value(header)),
            {
                "state": _STATE,
                "code_verifier": _VERIFIER,
                "next": "/account",
                "provider": "google",
                "started_at": _STARTED_AT,
            },
        )

    def test_web_start_without_resource_or_audience(self) -> None:
        with patch.dict(os.environ, {**_NO_RESOURCE_ENV, "AUTH_ZITADEL_GOOGLE_IDP_HINT": ""}):
            res = self._start("/v1/auth/zitadel/start?provider=google&prompt=login")
        self.assertEqual(
            res.get_json()["authorize_url"],
            _url(_base_params("https://app.example.com/web-callback") + [("prompt", "login")]),
        )

    def test_web_start_rejects_bad_provider_and_prompt(self) -> None:
        res = self.client.get("/v1/auth/zitadel/start?provider=github")
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["message"], "Unsupported auth provider.")
        res = self.client.get("/v1/auth/zitadel/start?prompt=consent")
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["message"], "Unsupported auth prompt.")

    def test_mcp_token_start(self) -> None:
        res = self._start("/v1/auth/mcp-token/start?next=/mcp", token=self._verified_token())
        self.assertEqual(
            res.get_json(),
            {
                "authorize_url": _url(
                    _base_params("https://app.example.com/web-callback")
                    + [("prompt", "login")]
                    + _RESOURCE_PARAMS
                )
            },
        )
        header = self._cookie(res, "pdcts_zitadel_web")
        self.assertIn("; Max-Age=600; HttpOnly; Path=/v1/auth/zitadel/complete; SameSite=Lax", header)
        self.assertEqual(
            _serializer("pandects-zitadel-web-cookie").loads(self._cookie_value(header)),
            {
                "state": _STATE,
                "code_verifier": _VERIFIER,
                "next": "/mcp",
                "provider": "zitadel",
                "flow": "mcp_token",
            },
        )

    def test_mcp_token_start_without_resource_or_audience(self) -> None:
        with patch.dict(os.environ, _NO_RESOURCE_ENV):
            res = self._start("/v1/auth/mcp-token/start", token=self._verified_token())
        self.assertEqual(
            res.get_json()["authorize_url"],
            _url(_base_params("https://app.example.com/web-callback") + [("prompt", "login")]),
        )

    def test_missing_config_errors_keep_their_order(self) -> None:
        token = self._verified_token()
        paths = (
            "/v1/auth/external-subjects/zitadel/start",
            "/v1/auth/zitadel/start",
            "/v1/auth/mcp-token/start",
        )
        unset_redirects = {
            "MCP_ZITADEL_REDIRECT_URI": "",
            "AUTH_ZITADEL_REDIRECT_URI": "",
            "PUBLIC_FRONTEND_BASE_URL": "",
        }
        for path in paths:
            with self.subTest(path=path):
                with patch.dict(os.environ, {**unset_redirects, "MCP_ZITADEL_CLIENT_ID": ""}):
                    res = self.client.get(path, headers={"Authorization": f"Bearer {token}"})
                self.assertEqual(
                    (res.status_code, res.get_json()["message"]),
                    (503, "ZITADEL linking is not configured (missing MCP_ZITADEL_CLIENT_ID)."),
                )
                with patch.dict(os.environ, unset_redirects):
                    res = self.client.get(path, headers={"Authorization": f"Bearer {token}"})
                self.assertEqual(
                    (res.status_code, res.get_json()["message"]),
                    (503, "Google auth is not configured (missing PUBLIC_FRONTEND_BASE_URL)."),
                )
                with patch.dict(os.environ, {"MCP_ZITADEL_AUDIENCE": "", "MCP_OIDC_AUDIENCE": ""}):
                    with self.assertRaisesRegex(RuntimeError, "MCP_OIDC_AUDIENCE is required"):
                        self.client.get(path, headers={"Authorization": f"Bearer {token}"})

    def test_start_cookie_is_secure_when_samesite_none(self) -> None:
        with patch.dict(os.environ, {"SESSION_COOKIE_SAMESITE": "none", "SESSION_COOKIE_SECURE": "1"}):
            res = self._start("/v1/auth/zitadel/start")
        header = self._cookie(res, "pdcts_zitadel_web")
        self.assertIn("; Secure; HttpOnly; Path=/v1/auth/zitadel/complete; SameSite=None", header)


class CodeExchangePinTests(_ZitadelCase):
    def _identity(self) -> ExternalIdentity:
        return ExternalIdentity(
            issuer="https://idp.example.com",
            subject="zitadel-subject-1",
            scopes=frozenset(),
            audiences=frozenset(),
            claims={"email": "pin-exchange@example.com", "email_verified": True},
        )

    def _exchange(self, *, path: str, cookie_name: str, salt: str, cookie_path: str, token: str | None):
        cookie = _serializer(salt).dumps(
            {"state": _STATE, "code_verifier": _VERIFIER, "next": "/account", "provider": "zitadel"}
        )
        self.client.set_cookie(cookie_name, cookie, path=cookie_path)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with (
            patch.object(
                backend_app, "_oauth_fetch_json", return_value={"access_token": "zitadel-access"}
            ) as fetch,
            patch.object(
                backend_app, "_authenticate_external_identity", return_value=self._identity()
            ) as authenticate,
        ):
            _ = self.client.post(path, json={"code": " the-code ", "state": _STATE}, headers=headers)
        self.assertEqual(authenticate.call_args.kwargs["access_token"], "zitadel-access")
        return fetch

    def test_link_complete_token_request(self) -> None:
        fetch = self._exchange(
            path="/v1/auth/external-subjects/zitadel/complete",
            cookie_name="pdcts_zitadel_link",
            salt="pandects-zitadel-link-cookie",
            cookie_path="/v1/auth/external-subjects/zitadel/complete",
            token=self._verified_token(),
        )
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args, (_TOKEN,))
        data = fetch.call_args.kwargs["data"]
        self.assertEqual(
            list(data.items()),
            [
                ("grant_type", "authorization_code"),
                ("client_id", "zitadel-client"),
                ("code", "the-code"),
                ("code_verifier", _VERIFIER),
                ("redirect_uri", "https://app.example.com/link-callback"),
                ("resource", "https://api.example.com/resource"),
                ("audience", "https://api.example.com/audience"),
            ],
        )

    def test_link_complete_token_request_without_resource_or_audience(self) -> None:
        with patch.dict(os.environ, _NO_RESOURCE_ENV):
            fetch = self._exchange(
                path="/v1/auth/external-subjects/zitadel/complete",
                cookie_name="pdcts_zitadel_link",
                salt="pandects-zitadel-link-cookie",
                cookie_path="/v1/auth/external-subjects/zitadel/complete",
                token=self._verified_token(),
            )
        self.assertNotIn("resource", fetch.call_args.kwargs["data"])
        self.assertNotIn("audience", fetch.call_args.kwargs["data"])

    def test_web_complete_token_request(self) -> None:
        fetch = self._exchange(
            path="/v1/auth/zitadel/complete",
            cookie_name="pdcts_zitadel_web",
            salt="pandects-zitadel-web-cookie",
            cookie_path="/v1/auth/zitadel/complete",
            token=None,
        )
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args, (_TOKEN,))
        self.assertEqual(
            list(fetch.call_args.kwargs["data"].items()),
            [
                ("grant_type", "authorization_code"),
                ("client_id", "zitadel-client"),
                ("code", "the-code"),
                ("code_verifier", _VERIFIER),
                ("redirect_uri", "https://app.example.com/web-callback"),
                ("resource", "https://api.example.com/resource"),
                ("audience", "https://api.example.com/audience"),
            ],
        )
