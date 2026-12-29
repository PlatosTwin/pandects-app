"""Short-lived cookies for the auth blueprint.

Each flow has its own purpose. The verification return is encrypted because
the destination can include a search query or an OAuth authorization URL.
"""

from __future__ import annotations

import os
from base64 import urlsafe_b64encode

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from flask import Response, abort, request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from backend.auth.session_runtime import cookie_settings, safe_next_path


_ZITADEL_LINK_COOKIE_NAME = "pdcts_zitadel_link"
_ZITADEL_LINK_COOKIE_MAX_AGE = 60 * 10
_ZITADEL_WEB_COOKIE_NAME = "pdcts_zitadel_web"
_ZITADEL_WEB_COOKIE_MAX_AGE = 60 * 10
_ZITADEL_PENDING_COOKIE_NAME = "pdcts_zitadel_pending"
_ZITADEL_PENDING_COOKIE_MAX_AGE = 60 * 20
_OAUTH_AUTHORIZE_COOKIE_NAME = "pdcts_oauth_authorize"
_VERIFY_RETURN_NAME = "pdcts_verify_return"
_VERIFY_RETURN_PATH = "/v1/auth/email/verify/confirm"
_VERIFY_RETURN_TTL = 15 * 60


_ZITADEL_LINK_COOKIE_SALT = "pandects-zitadel-link-cookie"
_ZITADEL_WEB_COOKIE_SALT = "pandects-zitadel-web-cookie"
_ZITADEL_PENDING_COOKIE_SALT = "pandects-zitadel-pending-cookie"


def _signed_cookie_serializer(salt: str) -> URLSafeTimedSerializer:
    secret = os.environ.get("AUTH_SECRET_KEY")
    if not secret:
        abort(503, description="Auth is not configured (missing AUTH_SECRET_KEY).")
    return URLSafeTimedSerializer(secret_key=secret, salt=salt)


def _set_signed_cookie(
    *,
    name: str,
    serializer: URLSafeTimedSerializer,
    payload: dict[str, str],
    max_age: int,
    path: str,
    resp,
) -> None:
    value = serializer.dumps(payload)
    samesite, secure = cookie_settings()
    resp.set_cookie(
        name,
        value,
        max_age=max_age,
        httponly=True,
        secure=secure,
        samesite=samesite.capitalize() if samesite != "none" else "None",
        path=path,
    )


def _load_signed_cookie(
    *,
    name: str,
    serializer: URLSafeTimedSerializer,
    max_age: int,
) -> dict[str, str] | None:
    raw = request.cookies.get(name)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        payload_obj = serializer.loads(raw, max_age=max_age)
    except (BadSignature, SignatureExpired):
        return None
    if not isinstance(payload_obj, dict):
        return None
    payload = payload_obj
    if not all(isinstance(value, str) for value in payload.values()):
        return None
    return payload


def _clear_signed_cookie(*, name: str, path: str, resp) -> None:
    samesite, secure = cookie_settings()
    resp.delete_cookie(
        name,
        path=path,
        secure=secure,
        samesite=samesite.capitalize() if samesite != "none" else "None",
    )


def _return_cipher(user_id: str) -> Fernet:
    secret = os.environ.get("AUTH_SECRET_KEY")
    if not secret:
        abort(503, description="Auth is not configured (missing AUTH_SECRET_KEY).")
    # Bind the destination to the local account. Only the server resolves
    # this ID, after the provider has accepted the verification code.
    key = HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None,
        info=b"pandects:verification-return:v1:" + user_id.encode(),
    ).derive(secret.encode())
    return Fernet(urlsafe_b64encode(key))


def clear_verification_return(resp: Response) -> None:
    _clear_signed_cookie(name=_VERIFY_RETURN_NAME, path=_VERIFY_RETURN_PATH, resp=resp)


def set_verification_return(resp: Response, user_id: str, next_path: str) -> None:
    path = safe_next_path(next_path)
    # Leave room in a 4 KiB cookie for the encrypted envelope and attributes.
    if not path or path == "/account" or len(path.encode()) > 2600:
        clear_verification_return(resp)
        return
    samesite, secure = cookie_settings()
    resp.set_cookie(
        _VERIFY_RETURN_NAME, _return_cipher(user_id).encrypt(path.encode()).decode("ascii"),
        max_age=_VERIFY_RETURN_TTL, httponly=True, secure=secure,
        samesite=samesite.capitalize(), path=_VERIFY_RETURN_PATH,
    )


def verification_return(user_id: str) -> str | None:
    raw = request.cookies.get(_VERIFY_RETURN_NAME)
    if not raw:
        return None
    try:
        return safe_next_path(_return_cipher(user_id).decrypt(raw, ttl=_VERIFY_RETURN_TTL).decode())
    except InvalidToken:
        return None


def _set_zitadel_link_cookie(resp, payload: dict[str, str]) -> None:
    _set_signed_cookie(
        name=_ZITADEL_LINK_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_ZITADEL_LINK_COOKIE_SALT),
        payload=payload,
        max_age=_ZITADEL_LINK_COOKIE_MAX_AGE,
        path="/v1/auth/external-subjects/zitadel/complete",
        resp=resp,
    )


def _load_zitadel_link_cookie() -> dict[str, str] | None:
    return _load_signed_cookie(
        name=_ZITADEL_LINK_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_ZITADEL_LINK_COOKIE_SALT),
        max_age=_ZITADEL_LINK_COOKIE_MAX_AGE,
    )


def _clear_zitadel_link_cookie(resp) -> None:
    _clear_signed_cookie(
        name=_ZITADEL_LINK_COOKIE_NAME,
        path="/v1/auth/external-subjects/zitadel/complete",
        resp=resp,
    )


def _set_zitadel_web_cookie(resp, payload: dict[str, str]) -> None:
    _set_signed_cookie(
        name=_ZITADEL_WEB_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_ZITADEL_WEB_COOKIE_SALT),
        payload=payload,
        max_age=_ZITADEL_WEB_COOKIE_MAX_AGE,
        path="/v1/auth/zitadel/complete",
        resp=resp,
    )


def _load_zitadel_web_cookie() -> dict[str, str] | None:
    return _load_signed_cookie(
        name=_ZITADEL_WEB_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_ZITADEL_WEB_COOKIE_SALT),
        max_age=_ZITADEL_WEB_COOKIE_MAX_AGE,
    )


def _clear_zitadel_web_cookie(resp) -> None:
    _clear_signed_cookie(
        name=_ZITADEL_WEB_COOKIE_NAME,
        path="/v1/auth/zitadel/complete",
        resp=resp,
    )


def _set_zitadel_pending_cookie(resp, payload: dict[str, str]) -> None:
    _set_signed_cookie(
        name=_ZITADEL_PENDING_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_ZITADEL_PENDING_COOKIE_SALT),
        payload=payload,
        max_age=_ZITADEL_PENDING_COOKIE_MAX_AGE,
        path="/v1/auth/zitadel/finalize",
        resp=resp,
    )


def _load_zitadel_pending_cookie() -> dict[str, str] | None:
    return _load_signed_cookie(
        name=_ZITADEL_PENDING_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_ZITADEL_PENDING_COOKIE_SALT),
        max_age=_ZITADEL_PENDING_COOKIE_MAX_AGE,
    )


def _clear_zitadel_pending_cookie(resp) -> None:
    _clear_signed_cookie(
        name=_ZITADEL_PENDING_COOKIE_NAME,
        path="/v1/auth/zitadel/finalize",
        resp=resp,
    )


def _clear_oauth_authorize_cookie(resp) -> None:
    _clear_signed_cookie(
        name=_OAUTH_AUTHORIZE_COOKIE_NAME,
        path="/v1/auth/oauth/authorize",
        resp=resp,
    )
