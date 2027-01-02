"""The start of a ZITADEL browser sign-in, and the answer when its token is refused."""

from __future__ import annotations

import secrets
from collections.abc import Callable
from typing import NoReturn
from urllib.parse import urlencode

from flask import Response, abort

from backend.auth.mcp_runtime import McpAuthError, UnsupportedIdentityProviderError
from backend.core.deps import AuthDeps
from backend.core.responses import no_store_json
from backend.routes.auth.zitadel_config import (
    _add_zitadel_resource_audience,
    _build_pkce_challenge,
    _zitadel_authorization_endpoint,
    _zitadel_client_id,
    _zitadel_scopes,
)


def _abort_for_external_identity_error(exc: Exception) -> NoReturn:
    """Map a failed external access-token check to the route's HTTP error."""
    if isinstance(exc, UnsupportedIdentityProviderError):
        abort(400, description="Unsupported external identity provider.")
    if isinstance(exc, McpAuthError):
        if exc.status_code >= 500:
            abort(503, description="External identity provider is unavailable right now.")
        abort(400, description="External access token is invalid or expired.")
    abort(503, description="External identity provider is unavailable right now.")


def _zitadel_authorize_start(
    deps: AuthDeps,
    *,
    redirect_uri: Callable[[AuthDeps], str],
    cookie_fields: dict[str, str],
    set_cookie: Callable[[Response, dict[str, str]], None],
    leading_params: dict[str, str] | None = None,
    trailing_params: dict[str, str] | None = None,
) -> Response:
    """Start a ZITADEL PKCE sign-in: return the authorize URL and set the state cookie.

    ``leading_params`` go before resource and audience, ``trailing_params``
    after them, so each start route keeps its parameter order.
    """
    state = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = _build_pkce_challenge(code_verifier)
    cookie_payload = {"state": state, "code_verifier": code_verifier, **cookie_fields}
    params = {
        "client_id": _zitadel_client_id(),
        "redirect_uri": redirect_uri(deps),
        "response_type": "code",
        "scope": _zitadel_scopes(),
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        **(leading_params or {}),
    }
    _add_zitadel_resource_audience(params)
    params.update(trailing_params or {})

    resp = no_store_json({"authorize_url": f"{_zitadel_authorization_endpoint()}?{urlencode(params)}"})
    set_cookie(resp, cookie_payload)
    return resp
