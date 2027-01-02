"""Routes that list, link and unlink the external identities of an account."""

from __future__ import annotations

from functools import partial

from flask import Blueprint, abort, current_app, request
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import HTTPException

from backend.auth import identity_links
from backend.core.deps import AuthDeps
from backend.core.responses import no_store, no_store_json
from backend.core.runtime_utils import constant_time_equal, utc_isoformat, utc_now
from backend.routes.auth.cookies import (
    _clear_zitadel_link_cookie,
    _load_zitadel_link_cookie,
    _set_zitadel_link_cookie,
)
from backend.routes.auth.website_auth import WebsiteAuthService
from backend.routes.auth.zitadel_authorize import _abort_for_external_identity_error, _zitadel_authorize_start
from backend.routes.auth.zitadel_config import (
    _add_zitadel_resource_audience,
    _zitadel_client_id,
    _zitadel_redirect_uri,
    _zitadel_token_endpoint,
)


def register_external_subject_routes(
    auth_blp: Blueprint, *, deps: AuthDeps, website_auth: WebsiteAuthService
) -> None:
    _external_link_payload = identity_links.external_link_payload
    _link_external_identity_for_user = partial(identity_links.link_external_identity_for_user, deps)

    @auth_blp.route("/external-subjects", methods=["GET"])
    def auth_list_external_subjects():
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        try:
            links = (
                deps.AuthExternalSubject.query.filter_by(user_id=user.id)
                .order_by(deps.AuthExternalSubject.created_at.desc())
                .all()
            )
        except SQLAlchemyError:
            abort(503, description="Auth backend is unavailable right now.")
        return no_store_json(
            {
                "links": [
                    {
                        "id": link.id,
                        "issuer": link.issuer,
                        "subject": link.subject,
                        "created_at": utc_isoformat(link.created_at),
                    }
                    for link in links
                ]
            }
        )

    @auth_blp.route("/external-subjects", methods=["POST"])
    def auth_link_external_subject():
        request_started_at = utc_now()
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        data = deps._load_json(deps.AuthExternalSubjectLinkSchema())
        access_token = data.get("access_token")
        provider = data.get("provider")
        if not isinstance(access_token, str) or not access_token.strip():
            abort(400, description="External access token is required.")
        if provider is not None and not isinstance(provider, str):
            abort(400, description="Provider must be a string.")
        provider_name = deps._resolve_mcp_identity_provider_name(
            provider if isinstance(provider, str) else None
        )
        try:
            external_identity = deps._authenticate_external_identity(
                access_token=access_token.strip(),
                provider_name=provider_name,
            )
        except Exception as exc:
            _abort_for_external_identity_error(exc)

        try:
            website_auth.refuse_sign_in_older_than_sign_out(
                user=user, proven_since=request_started_at
            )
            status, link, code = _link_external_identity_for_user(
                user=user,
                provider_name=provider_name,
                external_identity=external_identity,
            )
        except HTTPException:
            deps.db.session.rollback()
            raise
        except SQLAlchemyError:
            deps.db.session.rollback()
            abort(503, description="Auth backend is unavailable right now.")

        return no_store_json(
            {
                "status": status,
                "link": _external_link_payload(link=link, provider_name=provider_name),
            },
            status=code,
        )

    @auth_blp.route("/external-subjects/<int:link_id>", methods=["DELETE"])
    def auth_unlink_external_subject(link_id: int):
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        try:
            link = deps.AuthExternalSubject.query.filter_by(id=link_id, user_id=user.id).first()
            if link is None:
                abort(404)
            deps.db.session.delete(link)
            deps.db.session.commit()
        except HTTPException:
            deps.db.session.rollback()
            raise
        except SQLAlchemyError:
            deps.db.session.rollback()
            abort(503, description="Auth backend is unavailable right now.")

        return no_store(deps._status_response("unlinked"))

    @auth_blp.route("/external-subjects/zitadel/start", methods=["GET"])
    def auth_zitadel_link_start():
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        _ = user

        next_path = deps._safe_next_path(request.args.get("next")) or "/account"
        return _zitadel_authorize_start(
            deps,
            redirect_uri=_zitadel_redirect_uri,
            cookie_fields={"next": next_path, "provider": "zitadel"},
            set_cookie=_set_zitadel_link_cookie,
        )

    @auth_blp.route("/external-subjects/zitadel/complete", methods=["POST"])
    def auth_zitadel_link_complete():
        request_started_at = utc_now()
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            abort(400, description="Invalid callback payload.")
        code = data.get("code")
        state = data.get("state")
        if not isinstance(code, str) or not code.strip():
            abort(400, description="Missing authorization code.")
        if not isinstance(state, str) or not state.strip():
            abort(400, description="Missing authorization state.")

        cookie_payload = _load_zitadel_link_cookie()
        if not cookie_payload:
            abort(400, description="Invalid ZITADEL authorization state.")
        expected_state = cookie_payload.get("state")
        code_verifier = cookie_payload.get("code_verifier")
        next_path = deps._safe_next_path(cookie_payload.get("next")) or "/account"
        provider_name = deps._resolve_mcp_identity_provider_name(cookie_payload.get("provider"))
        if (
            not isinstance(expected_state, str)
            or not expected_state.strip()
            or not constant_time_equal(expected_state, state.strip())
            or not isinstance(code_verifier, str)
            or not code_verifier.strip()
        ):
            resp = no_store_json({"message": "Invalid ZITADEL authorization state."}, status=400)
            _clear_zitadel_link_cookie(resp)
            return resp

        token_data = {
            "grant_type": "authorization_code",
            "client_id": _zitadel_client_id(),
            "code": code.strip(),
            "code_verifier": code_verifier,
            "redirect_uri": _zitadel_redirect_uri(deps),
        }
        _add_zitadel_resource_audience(token_data)

        try:
            token_payload = deps._oidc_fetch_json(_zitadel_token_endpoint(), data=token_data)
            access_token = token_payload.get("access_token")
            if not isinstance(access_token, str) or not access_token.strip():
                abort(502, description="ZITADEL token response did not include an access token.")
            external_identity = deps._authenticate_external_identity(
                access_token=access_token.strip(),
                provider_name=provider_name,
            )
            website_auth.refuse_sign_in_older_than_sign_out(
                user=user, proven_since=request_started_at
            )
            status, link, code = _link_external_identity_for_user(
                user=user,
                provider_name=provider_name,
                external_identity=external_identity,
            )
        except HTTPException:
            deps.db.session.rollback()
            raise
        except SQLAlchemyError:
            deps.db.session.rollback()
            current_app.logger.exception("ZITADEL link completion failed due to auth DB error.")
            abort(503, description="Auth backend is unavailable right now.")
        except Exception as exc:
            deps.db.session.rollback()
            current_app.logger.exception("ZITADEL link completion failed.")
            _abort_for_external_identity_error(exc)

        resp = no_store_json(
            {
                "status": status,
                "link": _external_link_payload(link=link, provider_name=provider_name),
                "return_to": next_path,
            },
            status=code,
        )
        _clear_zitadel_link_cookie(resp)
        return resp
