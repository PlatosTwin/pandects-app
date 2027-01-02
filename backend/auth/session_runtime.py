from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from datetime import datetime, timedelta
from typing import cast
from urllib.parse import urlsplit

from flask import Flask, abort, has_request_context, request
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.wrappers.response import Response as WerkzeugResponse

from backend.core.config import effective_auth_database_uri as _effective_auth_database_uri
from backend.core.runtime_utils import (
    request_ip_address as _request_ip_address_util,
    request_user_agent as _request_user_agent_util,
    utc_now as _utc_now,
)
from backend.extensions import db
from backend.models import AuthSession, AuthUser


def safe_next_path(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    if not value or len(value) > 2048:
        return None
    if any(ord(ch) < 32 for ch in value):
        return None
    # urlsplit finds no host in "///host", but a browser goes to that host.
    if value.startswith("//"):
        return None
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc:
        return None
    path = parsed.path
    if not path.startswith("/") or path.startswith("//"):
        return None
    if "\\" in path:
        return None
    # These pages use fragments for in-page navigation after sign-in.
    if parsed.fragment and not re.fullmatch(r"/(?:search|agreements/[A-Za-z0-9_-]+(?:/transaction-structure)?)/?", path):
        return None
    return value


def is_running_on_fly() -> bool:
    return bool(os.environ.get("FLY_APP_NAME") or os.environ.get("FLY_REGION"))


_SESSION_COOKIE_NAME = "pdcts_session"
_CSRF_COOKIE_NAME = "pdcts_csrf"


def auth_session_transport() -> str:
    raw = os.environ.get("AUTH_SESSION_TRANSPORT", "").strip().lower()
    if raw in ("cookie", "bearer"):
        return raw
    return "cookie"


def cookie_samesite() -> str:
    raw = os.environ.get("SESSION_COOKIE_SAMESITE", "").strip().lower()
    if raw in ("lax", "strict", "none"):
        return raw
    # Lax everywhere: www.pandects.org → api.pandects.org is same-site (one
    # registrable domain), so Lax cookies flow on all first-party requests
    # while restoring SameSite as a CSRF defense layer on top of the
    # double-submit token. Set SESSION_COOKIE_SAMESITE=none to roll back
    # without a deploy if a cross-site flow turns out to need it.
    return "lax"


def cookie_secure() -> bool:
    if os.environ.get("SESSION_COOKIE_SECURE", "").strip() == "0":
        return False
    if os.environ.get("SESSION_COOKIE_SECURE", "").strip() == "1":
        return True
    return is_running_on_fly()


def cookie_settings() -> tuple[str, bool]:
    samesite = cookie_samesite()
    secure = cookie_secure()
    if samesite == "none" and not secure:
        raise RuntimeError("SESSION_COOKIE_SAMESITE=None requires SESSION_COOKIE_SECURE=1.")
    return samesite, secure


def set_auth_cookies(resp: WerkzeugResponse, *, session_token: str) -> None:
    max_age = 60 * 60 * 24 * 14
    csrf_token = secrets.token_urlsafe(32)
    samesite, secure = cookie_settings()
    resp.set_cookie(
        _SESSION_COOKIE_NAME,
        session_token,
        max_age=max_age,
        httponly=True,
        secure=secure,
        samesite=samesite.capitalize() if samesite != "none" else "None",
        path="/",
    )
    resp.set_cookie(
        _CSRF_COOKIE_NAME,
        csrf_token,
        max_age=max_age,
        httponly=False,
        secure=secure,
        samesite=samesite.capitalize() if samesite != "none" else "None",
        path="/",
    )


def set_csrf_cookie(resp: WerkzeugResponse, value: str, *, max_age: int) -> None:
    samesite, secure = cookie_settings()
    resp.set_cookie(
        _CSRF_COOKIE_NAME,
        value,
        max_age=max_age,
        httponly=False,
        secure=secure,
        samesite=samesite.capitalize() if samesite != "none" else "None",
        path="/",
    )


def csrf_cookie_value() -> str | None:
    existing = request.cookies.get(_CSRF_COOKIE_NAME)
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    return None


def clear_auth_cookies(resp: WerkzeugResponse) -> None:
    samesite, secure = cookie_settings()
    resp.delete_cookie(
        _SESSION_COOKIE_NAME,
        path="/",
        secure=secure,
        samesite=samesite.capitalize() if samesite != "none" else "None",
    )
    resp.delete_cookie(
        _CSRF_COOKIE_NAME,
        path="/",
        secure=secure,
        samesite=samesite.capitalize() if samesite != "none" else "None",
    )


def csrf_required(path: str) -> bool:
    if auth_session_transport() != "cookie":
        return False
    if not path.startswith("/v1/"):
        return False
    if path in {
        "/v1/auth/oauth/register",
        "/v1/auth/oauth/token",
        # Fire-and-forget page-view telemetry: sent via sendBeacon/keepalive
        # fetch (no custom headers), writes nothing security-relevant.
        "/v1/page-views",
    }:
        return False
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return False
    if request.cookies.get(_SESSION_COOKIE_NAME):
        return True
    return path in (
        "/v1/auth/logout",
    )


AUTH_DATABASE_URI = _effective_auth_database_uri()


def ensure_auth_tables_exist(target_app: Flask) -> None:
    """Bootstrap the implicit local dev/test SQLite database at startup.

    Configured databases (AUTH_DATABASE_URI / DATABASE_URL — i.e. production)
    are never touched here: their schema is managed exclusively by Alembic
    via ``backend.init_auth_db``, which runs as the deploy release command.
    Running DDL from app startup would race across gunicorn workers and
    machines.
    """
    with target_app.app_context():
        if AUTH_DATABASE_URI is None:
            db.create_all(bind_key="auth")


def auth_db_is_configured() -> bool:
    if AUTH_DATABASE_URI is not None:
        return True
    return not is_running_on_fly()


_AUTH_LOOKUP_FAILED_KEY = "pandects.auth_lookup_failed"


def note_auth_lookup_failed() -> None:
    """Record that this request's credentials could not be checked (auth DB error).

    If no credential resolves, the data API answers 503 so clients can retry
    instead of losing their signed-in access. The session is rolled back so later
    lookups in the same request can reconnect instead of raising PendingRollbackError.
    """
    try:
        db.session.rollback()
    except SQLAlchemyError:
        pass
    # Kept on the request, not `g`: an app context can outlive one request.
    if has_request_context():
        request.environ[_AUTH_LOOKUP_FAILED_KEY] = True


def auth_lookup_failed() -> bool:
    return has_request_context() and bool(request.environ.get(_AUTH_LOOKUP_FAILED_KEY))


def require_auth_db() -> None:
    if auth_db_is_configured():
        try:
            if AuthUser.query.limit(1).first() is not None:
                pass
        except SQLAlchemyError:
            abort(503, description="Auth backend is unavailable right now.")
        else:
            return
    abort(
        503,
        description=(
            "Auth is not configured (missing AUTH_DATABASE_URI / DATABASE_URL). "
            "Search is available in limited mode."
        ),
    )


class AccessContext:
    def __init__(
        self,
        *,
        tier: str,
        user_id: str | None = None,
        api_key_id: str | None = None,
    ):
        self.tier = tier
        self.user_id = user_id
        self.api_key_id = api_key_id

    @property
    def is_authenticated(self) -> bool:
        return self.user_id is not None


def request_ip_address() -> str | None:
    return _request_ip_address_util(is_running_on_fly=is_running_on_fly())


def request_user_agent() -> str | None:
    return _request_user_agent_util()


def session_token_hash(token: str) -> str:
    secret = os.environ.get("AUTH_SECRET_KEY")
    if not isinstance(secret, str) or not secret.strip():
        abort(503, description="Auth is not configured (missing AUTH_SECRET_KEY).")
    digest = hmac.new(secret.encode("utf-8"), token.encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()


def issue_session_token(user_id: str) -> str:
    token = secrets.token_urlsafe(48)
    now = _utc_now()
    expires_at = now + timedelta(days=14)
    ip_address = request_ip_address()
    user_agent = request_user_agent()
    session = AuthSession()
    session.user_id = user_id
    session.token_hash = session_token_hash(token)
    session.created_at = now
    session.expires_at = expires_at
    session.ip_address = ip_address
    session.user_agent = user_agent
    db.session.add(session)
    db.session.commit()
    return token


def load_session_token(token: str) -> str | None:
    if not token:
        return None
    try:
        session = cast(
            AuthSession | None,
            AuthSession.query.filter_by(
                token_hash=session_token_hash(token), revoked_at=None
            ).first(),
        )
    except SQLAlchemyError:
        note_auth_lookup_failed()
        return None
    if session is None:
        return None
    expires_at = cast(object, session.expires_at)
    if not isinstance(expires_at, datetime) or expires_at <= _utc_now():
        return None
    user_id = cast(object, session.user_id)
    return user_id if isinstance(user_id, str) else None


def revoke_session_token(token: str) -> None:
    if not token:
        return
    now = _utc_now()
    try:
        _ = AuthSession.query.filter_by(token_hash=session_token_hash(token)).update(
            {"revoked_at": now}, synchronize_session=False
        )
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        raise
