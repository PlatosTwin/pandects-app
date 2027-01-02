"""Short-lived cookies for the auth blueprint.

Each flow has its own purpose. The verification return is encrypted because
the destination can include a search query or an OAuth authorization URL.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import uuid
from base64 import urlsafe_b64encode
from datetime import datetime

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from flask import Response, abort, request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from backend.auth.session_runtime import cookie_settings, safe_next_path
from backend.core.runtime_utils import utc_now


_ZITADEL_LINK_COOKIE_NAME = "pdcts_zitadel_link"
_ZITADEL_LINK_COOKIE_MAX_AGE = 60 * 10
_ZITADEL_WEB_COOKIE_NAME = "pdcts_zitadel_web"
_ZITADEL_WEB_COOKIE_MAX_AGE = 60 * 10
_STARTED_AT_FIELD = "started_at"
_ZITADEL_PENDING_COOKIE_NAME = "pdcts_zitadel_pending"
_ZITADEL_PENDING_COOKIE_MAX_AGE = 60 * 20
_OAUTH_AUTHORIZE_COOKIE_NAME = "pdcts_oauth_authorize"
_OAUTH_AUTHORIZE_PATH = "/v1/auth/oauth/authorize"
_OAUTH_CONSENT_COOKIE_NAME = "pdcts_oauth_consent"
_OAUTH_CONSENT_COOKIE_MAX_AGE = 60 * 60
_VERIFY_RETURN_NAME = "pdcts_verify_return"
_VERIFY_RETURN_PATH = "/v1/auth/email/verify/confirm"
_VERIFY_RETURN_TTL = 15 * 60
_SIGNUP_COOKIE_NAME = "pdcts_signup"
_SIGNUP_COOKIE_MAX_AGE = 60 * 60 * 24
_CODE_ACCEPTED_COOKIE_NAME = "pdcts_code_accepted"
_CODE_ACCEPTED_COOKIE_MAX_AGE = 60 * 20
_OWNER_TOLD_FIELD = "owner_told"


_ZITADEL_LINK_COOKIE_SALT = "pandects-zitadel-link-cookie"
_ZITADEL_WEB_COOKIE_SALT = "pandects-zitadel-web-cookie"
_ZITADEL_PENDING_COOKIE_SALT = "pandects-zitadel-pending-cookie"
_SIGNUP_COOKIE_SALT = "pandects-signup-cookie"
_CODE_ACCEPTED_COOKIE_SALT = "pandects-code-accepted-cookie"
_OAUTH_CONSENT_COOKIE_SALT = "pandects-oauth-consent-cookie"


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


def _subject_digest(subject: str) -> str:
    """Name a provider user in a cookie without showing its id, which is half of an emailed link."""
    secret = os.environ.get("AUTH_SECRET_KEY")
    if not secret:
        abort(503, description="Auth is not configured (missing AUTH_SECRET_KEY).")
    return hmac.new(secret.encode(), b"zitadel-subject:" + subject.encode(), hashlib.sha256).hexdigest()


def signup_user_id(email: str) -> str:
    """The user id in a sign-up answer.

    It is the same for one email at every try and is no real id, so it does not
    show whether the email had an account.
    """
    secret = os.environ.get("AUTH_SECRET_KEY")
    if not secret:
        abort(503, description="Auth is not configured (missing AUTH_SECRET_KEY).")
    digest = hmac.new(secret.encode(), b"signup-user:" + email.encode(), hashlib.sha256).digest()
    return str(uuid.UUID(bytes=digest[:16], version=4))


def _cookie_names_subject(payload: dict[str, str] | None, subject: str) -> bool:
    return payload is not None and hmac.compare_digest(
        payload.get("subject", ""), _subject_digest(subject)
    )


def set_signup_cookie(resp: Response, *, subject: str) -> None:
    """Mark this browser as the one whose sign-up created the provider user ``subject``."""
    _set_signed_cookie(
        name=_SIGNUP_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_SIGNUP_COOKIE_SALT),
        payload={"subject": _subject_digest(subject)},
        max_age=_SIGNUP_COOKIE_MAX_AGE,
        path=_VERIFY_RETURN_PATH,
        resp=resp,
    )


def signup_cookie_matches(subject: str) -> bool:
    payload = _load_signed_cookie(
        name=_SIGNUP_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_SIGNUP_COOKIE_SALT),
        max_age=_SIGNUP_COOKIE_MAX_AGE,
    )
    return _cookie_names_subject(payload, subject)


def clear_signup_cookie(resp: Response) -> None:
    _clear_signed_cookie(name=_SIGNUP_COOKIE_NAME, path=_VERIFY_RETURN_PATH, resp=resp)


def _code_accepted_serializer() -> URLSafeTimedSerializer:
    # One salt per route: a code accepted for one purpose proves nothing for another.
    return _signed_cookie_serializer(f"{_CODE_ACCEPTED_COOKIE_SALT}:{request.path}")


def set_code_accepted_cookie(resp: Response, *, subject: str, owner_told: bool = False) -> None:
    """Remember that this browser sent a valid emailed code for ``subject`` to this route.

    The provider accepts a code once. After a failure in a later step, the
    cookie lets the same browser finish without a second email. ``owner_told``
    says that the owner has the notice about the change already.
    """
    _set_signed_cookie(
        name=_CODE_ACCEPTED_COOKIE_NAME,
        serializer=_code_accepted_serializer(),
        payload={"subject": _subject_digest(subject), _OWNER_TOLD_FIELD: "1" if owner_told else ""},
        max_age=_CODE_ACCEPTED_COOKIE_MAX_AGE,
        path=request.path,
        resp=resp,
    )


def _load_code_accepted_cookie() -> dict[str, str] | None:
    return _load_signed_cookie(
        name=_CODE_ACCEPTED_COOKIE_NAME,
        serializer=_code_accepted_serializer(),
        max_age=_CODE_ACCEPTED_COOKIE_MAX_AGE,
    )


def code_accepted_cookie_matches(subject: str) -> bool:
    return _cookie_names_subject(_load_code_accepted_cookie(), subject)


def code_accepted_cookie_owner_told() -> bool:
    return (_load_code_accepted_cookie() or {}).get(_OWNER_TOLD_FIELD) == "1"


def clear_code_accepted_cookie(resp: Response) -> None:
    _clear_signed_cookie(name=_CODE_ACCEPTED_COOKIE_NAME, path=request.path, resp=resp)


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


def started_now() -> dict[str, str]:
    """A cookie field with the time: the person can prove who they are any time after it."""
    return {_STARTED_AT_FIELD: utc_now().isoformat()}


def zitadel_web_started_at(payload: dict[str, str]) -> datetime:
    """When the provider sign-in started. A cookie from before this field counts from now."""
    value = payload.get(_STARTED_AT_FIELD)
    return datetime.fromisoformat(value) if value else utc_now()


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
        path=_OAUTH_AUTHORIZE_PATH,
        resp=resp,
    )


def _oauth_request_digest(client_id: str, redirect_uri: str) -> str:
    # A redirect URI can be too long for a cookie.
    return hashlib.sha256(f"{client_id}\n{redirect_uri}".encode()).hexdigest()


def set_oauth_consent_cookie(resp: Response, *, client_id: str, redirect_uri: str) -> None:
    """Remember that this browser was sent to the consent screen for this request."""
    _set_signed_cookie(
        name=_OAUTH_CONSENT_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_OAUTH_CONSENT_COOKIE_SALT),
        payload={"request": _oauth_request_digest(client_id, redirect_uri)},
        max_age=_OAUTH_CONSENT_COOKIE_MAX_AGE,
        path=_OAUTH_AUTHORIZE_PATH,
        resp=resp,
    )


def oauth_consent_cookie_matches(*, client_id: str, redirect_uri: str) -> bool:
    payload = _load_signed_cookie(
        name=_OAUTH_CONSENT_COOKIE_NAME,
        serializer=_signed_cookie_serializer(_OAUTH_CONSENT_COOKIE_SALT),
        max_age=_OAUTH_CONSENT_COOKIE_MAX_AGE,
    )
    return payload is not None and payload.get("request") == _oauth_request_digest(client_id, redirect_uri)
