"""A stand-in for ZITADEL that keeps state: users, passwords, codes and sessions.

It answers the provider calls the website makes, with ZITADEL's rules:

- a login name belongs to one user, and is free again after that user is deleted;
- a user is created with an unverified email unless the caller says otherwise;
- an emailed code works once, and a new code replaces the one before it;
- a password check fails for a wrong password, and passes whether or not the
  email is verified;
- a password is hashed with bcrypt, which takes at most 72 bytes;
- a hosted sign-in session lasts until the user is deleted. ZITADEL may end it
  sooner, for example on a password change. The tests do not rely on that.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast
from urllib.parse import parse_qs, urlparse

from werkzeug.exceptions import BadRequest, Conflict, HTTPException, InternalServerError, NotFound

from backend.auth.mcp_runtime import ExternalIdentity
from backend.core.errors import REMOTE_ERROR_ID_ATTR

ISSUER = "https://pandects-test-zitadel.example.com"
GOOGLE_IDP_ID = "google-idp-123"
API_TOKEN = "test-zitadel-api-token"
FAKE_ZITADEL_ENV = {
    "MCP_IDENTITY_PROVIDER": "zitadel",
    "MCP_ZITADEL_CLIENT_ID": "test-zitadel-client-id",
    "MCP_OIDC_ISSUER": ISSUER,
    "MCP_OIDC_AUDIENCE": "https://api.pandects.org/mcp",
    "MCP_OIDC_TOKEN_ENDPOINT": f"{ISSUER}/oauth/v2/token",
    "MCP_OIDC_AUTHORIZATION_ENDPOINT": f"{ISSUER}/oauth/v2/authorize",
    "AUTH_ZITADEL_API_TOKEN": API_TOKEN,
    "AUTH_ZITADEL_GOOGLE_IDP_ID": GOOGLE_IDP_ID,
    "AUTH_ZITADEL_PROJECT_ID": "",
    "AUTH_ZITADEL_PROJECT_NAME": "",
}


def state_of(intent_body: object) -> str:
    """The state that the app put in the address a Google sign-in comes back to."""
    urls = cast(dict[str, dict[str, str]], intent_body)["urls"]
    assert urls["successUrl"] == urls["failureUrl"]
    return parse_qs(urlparse(urls["successUrl"]).query)["state"][0]


@dataclass
class FakeUser:
    id: str
    login_name: str
    email: str
    email_verified: bool
    password: str | None
    profile: dict[str, object]
    email_code: str | None = None
    reset_code: str | None = None
    google_subs: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class SentEmail:
    kind: str
    to: str
    user_id: str
    code: str


def _provider_error(error: HTTPException, error_id: str) -> HTTPException:
    setattr(error, REMOTE_ERROR_ID_ATTR, error_id)
    return error


class FakeZitadel:
    def __init__(self) -> None:
        self.users: dict[str, FakeUser] = {}
        self.outbox: list[SentEmail] = []
        self.google_state = ""
        self.calls: list[tuple[str, str]] = []
        self.google_profile: dict[str, object] | None = None
        self._api_sessions: dict[str, tuple[str, bool]] = {}
        self._hosted_sessions: dict[str, str] = {}
        self._oauth_codes: dict[str, str] = {}
        self._then: list[tuple[str, re.Pattern[str], Callable[[], None]]] = []
        self._failures: list[tuple[str, re.Pattern[str], Exception, Callable[[], None] | None]] = []

    # -- what a test arranges or reads --------------------------------------------

    def fail_next(
        self,
        method: str,
        path_pattern: str,
        error: Exception,
        *,
        before: Callable[[], None] | None = None,
    ) -> None:
        """Answer the next matching call with ``error``. ``before`` runs first."""
        self._failures.append((method, re.compile(path_pattern), error, before))

    def after_next(self, method: str, path_pattern: str, then: Callable[[], None]) -> None:
        """Run ``then`` after the next matching call is answered, before the caller goes on."""
        self._then.append((method, re.compile(path_pattern), then))

    def add_user(
        self, *, email: str, password: str | None, verified: bool, user_id: str | None = None
    ) -> FakeUser:
        user = FakeUser(
            id=user_id or f"zitadel-{secrets.token_hex(8)}",
            login_name=email,
            email=email,
            email_verified=verified,
            password=password,
            profile={"displayName": email},
        )
        self.users[user.id] = user
        return user

    def user_for(self, email: str) -> FakeUser:
        return next(user for user in self.users.values() if user.login_name == email)

    def last_email(self, kind: str = "verify-email") -> SentEmail:
        return next(mail for mail in reversed(self.outbox) if mail.kind == kind)

    def hosted_sign_in(self, *, email: str, password: str) -> str | None:
        """Sign in on ZITADEL's own page. Returns the browser's ZITADEL session."""
        user = next((u for u in self.users.values() if u.login_name == email), None)
        if user is None or user.password != password:
            return None
        session_id = secrets.token_hex(8)
        self._hosted_sessions[session_id] = user.id
        return session_id

    def hosted_authorization_code(self, session_id: str | None) -> str | None:
        """An OAuth code from an open ZITADEL session, without a password prompt."""
        user_id = self._hosted_sessions.get(session_id or "")
        if user_id not in self.users:
            return None
        code = secrets.token_hex(8)
        self._oauth_codes[code] = user_id
        return code

    # -- the backend's side ---------------------------------------------------------

    def authenticate_external_identity(
        self, *, access_token: str, provider_name: str | None = None
    ) -> ExternalIdentity:
        user = self.users[access_token.removeprefix("access-")]
        return ExternalIdentity(
            issuer=ISSUER,
            subject=user.id,
            scopes=frozenset(),
            audiences=frozenset(),
            claims={"email": user.email, "email_verified": user.email_verified},
        )

    def fetch(
        self,
        url: str,
        *,
        data: dict[str, str] | None = None,
        json_body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        method: str | None = None,
    ) -> dict[str, object]:
        answer = self._fetch(url, data=data, json_body=json_body, headers=headers, method=method)
        called = (method or "POST", url.removeprefix(ISSUER))
        for index, (then_method, pattern, then) in enumerate(self._then):
            if then_method == called[0] and pattern.fullmatch(called[1]):
                del self._then[index]
                then()
                break
        return answer

    def _fetch(
        self,
        url: str,
        *,
        data: dict[str, str] | None = None,
        json_body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        method: str | None = None,
    ) -> dict[str, object]:
        assert url.startswith(ISSUER), url
        path = url[len(ISSUER) :]
        if path == "/oauth/v2/token":
            assert data is not None
            user_id = self._oauth_codes.pop(data["code"], None)
            if user_id is None or user_id not in self.users:
                raise BadRequest(description="Errors.AuthRequest.InvalidCode")
            return {"access_token": f"access-{user_id}", "expires_in": 3600}
        assert data is None
        assert headers == {"Authorization": f"Bearer {API_TOKEN}"}
        assert method is not None
        self.calls.append((method, path))
        for index, (fail_method, pattern, error, before) in enumerate(self._failures):
            if fail_method == method and pattern.fullmatch(path):
                del self._failures[index]
                if before is not None:
                    before()
                raise error
        return self._answer(method, path, json_body or {})

    def _user(self, user_id: str) -> FakeUser:
        user = self.users.get(user_id)
        if user is None:
            raise _provider_error(NotFound(description="User could not be found"), "COMMAND-ieJ2e")
        return user

    def _answer(self, method: str, path: str, body: dict[str, object]) -> dict[str, object]:
        if (method, path) == ("POST", "/v2/users/human"):
            return self._add_human_user(body)
        if (method, path) == ("POST", "/v2/users"):
            queries = cast(list[dict[str, dict[str, str]]], body["queries"])
            name = queries[0]["loginNameQuery"]["loginName"]
            return {"result": [{"userId": u.id} for u in self.users.values() if u.login_name == name]}
        if (method, path) == ("POST", "/v2/sessions"):
            return self._create_session(body)
        if match := re.fullmatch(r"/v2/sessions/([^/]+)", path):
            return self._session(method, match[1], body)
        if (method, path) == ("POST", "/v2/idp_intents"):
            self.google_state = state_of(body)
            return {"authUrl": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"}
        if method == "POST" and re.fullmatch(r"/v2/idp_intents/[^/]+", path):
            return self._retrieve_google_intent()
        if match := re.fullmatch(r"/v2/users/([^/]+)", path):
            user = self._user(match[1])
            if method == "DELETE":
                del self.users[user.id]
                return {"details": {}}
            assert method == "GET"
            return {
                "user": {
                    "userId": user.id,
                    "human": {
                        "profile": dict(user.profile),
                        "email": {"email": user.email, "isVerified": user.email_verified},
                    },
                }
            }
        if match := re.fullmatch(r"/v2/users/([^/]+)/links/(.+)", path):
            return self._identity_links(method, self._user(match[1]), match[2])
        match = re.fullmatch(r"/v2/users/([^/]+)/(email/send|email/verify|password_reset|password)", path)
        assert match is not None and method == "POST", f"Unexpected ZITADEL API request: {method} {path}"
        user = self._user(match[1])
        if match[2] == "email/send":
            user.email_code = secrets.token_hex(4)
            self._send("verify-email", user, user.email_code, body, "sendCode")
        elif match[2] == "password_reset":
            user.reset_code = secrets.token_hex(4)
            self._send("reset-password", user, user.reset_code, body, "sendLink")
        elif match[2] == "email/verify":
            if user.email_code is None or body["verificationCode"] != user.email_code:
                raise _provider_error(BadRequest(description="Code is invalid"), "CODE-woT0xc")
            user.email_code = None
            user.email_verified = True
        else:
            if user.reset_code is None or body["verificationCode"] != user.reset_code:
                raise _provider_error(BadRequest(description="Code is invalid"), "CODE-woT0xc")
            new_password = cast(dict[str, str], body["newPassword"])["password"]
            self._check_policy(new_password)
            user.reset_code = None
            user.password = new_password
        return {"details": {}}

    def _identity_links(self, method: str, user: FakeUser, rest: str) -> dict[str, object]:
        if (method, rest) == ("POST", "_search"):
            links = [
                {"idpId": GOOGLE_IDP_ID, "userId": sub, "userName": "A Person"}
                for sub in sorted(user.google_subs)
            ]
            return {"details": {"totalResult": str(len(links))}, "result": links} if links else {"details": {}}
        idp_id, _, sub = rest.partition("/")
        assert (method, idp_id) == ("DELETE", GOOGLE_IDP_ID)
        if sub not in user.google_subs:
            raise NotFound(description="External IDP not found")
        user.google_subs.remove(sub)
        return {"details": {}}

    def _send(self, kind: str, user: FakeUser, code: str, body: dict[str, object], key: str) -> None:
        template = cast(dict[str, str], body[key])["urlTemplate"]
        link = template.replace("{{.UserID}}", user.id).replace("{{.Code}}", code).replace("{{.OrgID}}", "org-1")
        query = parse_qs(urlparse(link).query)
        assert query["user_id"] == [user.id] and query["code"] == [code]
        self.outbox.append(SentEmail(kind=kind, to=user.email, user_id=user.id, code=code))

    def _check_policy(self, password: str) -> None:
        if len(password.encode()) > 72:
            raise InternalServerError(description="An internal error occurred")
        if not any(ch.isdigit() for ch in password):
            raise _provider_error(BadRequest(description="Password must contain a number"), "DOMAIN-ZBv4H")

    def _add_human_user(self, body: dict[str, object]) -> dict[str, object]:
        login_name = cast(str, body["username"])
        google_subs = {link["userId"] for link in cast(list[dict[str, str]], body.get("idpLinks") or [])}
        if any(u.login_name == login_name or u.google_subs & google_subs for u in self.users.values()):
            raise Conflict(description="User already exists")
        password = cast(dict[str, str], body.get("password") or {}).get("password")
        if password is not None:
            self._check_policy(password)
        email = cast(dict[str, object], body["email"])
        user = self.add_user(
            email=cast(str, email["email"]),
            password=password,
            verified=email.get("isVerified") is True,
            user_id=cast("str | None", body.get("userId")),
        )
        user.profile = cast(dict[str, object], body["profile"])
        user.google_subs = google_subs
        return {"userId": user.id}

    def _create_session(self, body: dict[str, object]) -> dict[str, object]:
        checks = cast(dict[str, dict[str, str]], body["checks"])
        user = next((u for u in self.users.values() if u.login_name == checks["user"]["loginName"]), None)
        if user is None:
            raise NotFound(description="User could not be found")
        session_id = secrets.token_hex(8)
        self._api_sessions[session_id] = (user.id, False)
        return {"sessionId": session_id}

    def _session(self, method: str, session_id: str, body: dict[str, object]) -> dict[str, object]:
        user_id, checked = self._api_sessions[session_id]
        if method == "PATCH":
            checks = cast(dict[str, dict[str, str]], body["checks"])
            if self._user(user_id).password != checks["password"]["password"]:
                raise BadRequest(description="Password is invalid")
            self._api_sessions[session_id] = (user_id, True)
            return {}
        factors: dict[str, object] = {"user": {"id": user_id}}
        if checked:
            factors["password"] = {"verifiedAt": "2026-01-01T00:00:00Z"}
        return {"session": {"factors": factors}}

    def _retrieve_google_intent(self) -> dict[str, object]:
        assert self.google_profile is not None
        answer: dict[str, object] = {
            "idpInformation": {
                "idpId": GOOGLE_IDP_ID,
                "rawInformation": {"User": dict(self.google_profile)},
            }
        }
        linked = next(
            (u for u in self.users.values() if self.google_profile["sub"] in u.google_subs), None
        )
        if linked is not None:
            answer["userId"] = linked.id
        return answer
