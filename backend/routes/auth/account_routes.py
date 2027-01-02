"""Routes for a signed-in account: API keys, usage, deletion and reports of wrong data."""

from __future__ import annotations

from datetime import timedelta

from flask import Blueprint, abort, request
from sqlalchemy.exc import SQLAlchemyError

from backend.auth import account
from backend.auth.account import AccountInputError
from backend.auth.api_keys import TooManyApiKeys, check_api_key_limits
from backend.core.deps import AuthDeps
from backend.core.responses import no_store, no_store_json
from backend.routes.auth.website_auth import WebsiteAuthService

# Nobody needs an email for each of many keys, and an intruder's first one sends one.
_API_KEY_NOTICES_PER_DAY = 5


def register_account_routes(
    auth_blp: Blueprint, *, deps: AuthDeps, website_auth: WebsiteAuthService
) -> None:
    @auth_blp.route("/api-keys", methods=["GET"])
    def auth_list_api_keys():
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        try:
            keys = account.list_api_keys(deps, user_id=user.id)
        except SQLAlchemyError:
            abort(503, description="Auth backend is unavailable right now.")
        return no_store_json({"keys": keys})

    @auth_blp.route("/api-keys", methods=["POST"])
    def auth_create_api_key():
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        data = deps._load_json(deps.AuthApiKeySchema())
        try:
            name = account.normalize_api_key_name(data.get("name"))
        except AccountInputError as exc:
            abort(400, description=exc.message)
        try:
            made_today = check_api_key_limits(user.id)
            key, plaintext = deps._create_api_key(user_id=user.id, name=name)
            owner_email = user.email
        except TooManyApiKeys as exc:
            abort(409, description=str(exc))
        except SQLAlchemyError:
            abort(503, description="Auth backend is unavailable right now.")
        if made_today < _API_KEY_NOTICES_PER_DAY:
            deps._send_api_key_created_email(to_email=owner_email)
        return no_store_json(account.created_api_key_payload(key, plaintext))

    @auth_blp.route("/api-keys/<string:key_id>", methods=["DELETE"])
    def auth_revoke_api_key(key_id: str):
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        if not deps._UUID_RE.match(key_id):
            abort(404)
        try:
            revoked = account.revoke_api_key(deps, user_id=user.id, key_id=key_id)
        except SQLAlchemyError:
            abort(503, description="Auth backend is unavailable right now.")
        if not revoked:
            abort(404)
        return no_store(deps._status_response("revoked"))

    @auth_blp.route("/api-keys/<string:key_id>/permanent", methods=["DELETE"])
    def auth_permanently_delete_api_key(key_id: str):
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        if not deps._UUID_RE.match(key_id):
            abort(404)
        try:
            deleted = account.permanently_delete_api_key(deps, user_id=user.id, key_id=key_id)
        except SQLAlchemyError:
            abort(503, description="Auth backend is unavailable right now.")
        if not deleted:
            abort(404)
        return no_store(deps._status_response("deleted"))

    @auth_blp.route("/usage", methods=["GET"])
    def auth_usage():
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        period = (request.args.get("period") or "1m").strip().lower()
        if period not in account.USAGE_PERIOD_CUTOFF_DAYS:
            abort(400, description="period must be one of: 1w, 1m, 1y, all.")
        cutoff_days = account.USAGE_PERIOD_CUTOFF_DAYS[period]
        cutoff = deps._utc_today() - timedelta(days=cutoff_days) if cutoff_days is not None else None
        raw_api_key_id = (request.args.get("api_key_id") or "").strip()
        api_key_id = raw_api_key_id or None
        if api_key_id is not None and not deps._UUID_RE.match(api_key_id):
            abort(400, description="api_key_id must be a UUID.")
        try:
            usage = account.usage_by_day(
                deps,
                user_id=user.id,
                period=period,
                cutoff=cutoff,
                api_key_id=api_key_id,
            )
        except SQLAlchemyError:
            abort(503, description="Auth backend is unavailable right now.")
        if usage is None:
            abort(404)
        return no_store_json(usage)

    @auth_blp.route("/account/delete", methods=["POST"])
    def auth_delete_account():
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        data = deps._load_json(deps.AuthDeleteAccountSchema())
        confirm = data.get("confirm")
        if confirm != "Delete":
            abort(400, description='Type "Delete" to confirm.')

        website_auth.delete_account(user=user)

        resp = no_store(deps._status_response("deleted"))
        deps._clear_auth_cookies(resp)
        return resp

    @auth_blp.route("/flag-inaccurate", methods=["POST"])
    def auth_flag_inaccurate():
        deps._require_auth_db()
        user, _ctx = deps._require_verified_user()
        data = deps._load_json(deps.AuthFlagInaccurateSchema())
        try:
            report = account.parse_flag_report(data)
        except AccountInputError as exc:
            abort(400, description=exc.message)
        if not deps._is_agreement_section_eligible(report.agreement_uuid, report.section_uuid):
            abort(
                400,
                description="Agreement or section not found or not eligible for flagging.",
            )
        accepted = deps._send_flag_notification_email(
            user_email=user.email,
            submitted_at=deps._utc_now(),
            source=report.source,
            agreement_uuid=report.agreement_uuid,
            section_uuid=report.section_uuid,
            message=report.message,
            request_follow_up=report.request_follow_up,
            issue_types=report.issue_types,
        )
        if not accepted:
            abort(503, description="We couldn’t confirm your report was sent. Please try again.")
        return no_store_json({"status": "ok"})
