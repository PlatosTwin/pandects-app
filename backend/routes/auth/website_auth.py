"""Website (first-party) ZITADEL auth flows behind the /v1/auth routes.

The route handlers in ``backend.routes.auth`` parse and validate requests; the
account work they share (resolving identities, pending signups, email
verification, legal gating, account deletion) lives here so each handler stays
short. Behavior is unchanged from when these were closures in
``register_auth_routes``: every ``abort`` keeps its status code and message.
"""

from __future__ import annotations

import secrets
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta
from hashlib import sha256
from typing import Any, cast

from flask import Response, abort, after_this_request, current_app
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash

from backend.auth import account, identity_links
from backend.auth.email_runtime import is_deleted_account_email
from backend.auth.legal_runtime import forget_legal_acceptances, record_signup_attribution
from backend.auth.mcp_runtime import ExternalIdentity, mcp_oidc_issuer
from backend.auth.provider_calls import ProviderBusy, hold_answer
from backend.auth.sign_outs import (
    PASSWORD_RESET_ACTION,
    SIGN_OUT_EVERYWHERE_ACTION,
    last_sign_out,
)
from backend.routes.auth.cookies import (
    _cookie_names_subject,
    _set_zitadel_pending_cookie,
    _subject_digest,
    clear_code_accepted_cookie,
    clear_signup_cookie,
    clear_verification_return,
    code_accepted_cookie_matches,
    code_accepted_cookie_owner_told,
    set_code_accepted_cookie,
    set_signup_cookie,
    set_verification_return,
    signup_cookie_matches,
    signup_user_id,
    verification_return,
)
from backend.routes.auth.zitadel_api import (
    AccountSetupError,
    ZitadelApiClient,
    ZitadelEmailVerificationRequiredError,
    abort_service_account_refused,
    service_account_is_refused,
    user_already_exists,
    user_is_missing,
)
from backend.routes.auth.zitadel_config import (
    _add_zitadel_resource_audience,
    _decode_zitadel_id_token,
    _website_zitadel_redirect_uri,
    _zitadel_client_id,
    _zitadel_token_endpoint,
)
from backend.core.deps import AuthDeps
from backend.core.errors import json_error
from backend.core.rate_limit import CODE_FAILURE_STATUSES
from backend.core.responses import no_store, no_store_json
from backend.core.runtime_utils import utc_now
from backend.models.auth import AuthSignonEvent


def website_auth_error_response(message: str, *, code: int = 400) -> Response:
    return no_store_json({"message": message, "error": "auth_failed"}, status=code)


def terms_prompt_expired_response() -> Response:
    """This browser holds no terms prompt that it can still answer."""
    return no_store(
        json_error(
            400,
            error="terms_prompt_expired",
            message="This page expired. Please sign in again.",
        )
    )


def _verification_link_invalid_response() -> Response:
    """One answer for an expired, used, replaced or unknown emailed link, so it says nothing about the account."""
    return no_store(
        json_error(
            400,
            error="verification_link_invalid",
            message=(
                "This link expired, or it was already used or replaced. Get a new email, or sign in."
            ),
        )
    )


# The provider name of a terms prompt that a live session started.
TERMS_PROVIDER_SESSION = "session"
# Pending-cookie field, set only when the caller proved who they are before
# the terms prompt.
_PENDING_IDENTITY_PROVEN_FIELD = "identity_proven"
_PENDING_PROVEN_AT_FIELD = "proven_at"
# How many "You already have an account" emails one account can get in a period.
# The sign-on events count them, so the limit holds across workers and machines.
_ACCOUNT_EXISTS_EMAIL_ACTION = "account_exists_email"
_ACCOUNT_EXISTS_EMAIL_LIMIT = 3
_ACCOUNT_EXISTS_EMAIL_PERIOD = timedelta(hours=24)


def pending_identity_proven(pending: dict[str, str]) -> bool:
    return pending.get(_PENDING_IDENTITY_PROVEN_FIELD) == "1"


def pending_proven_since(pending: dict[str, str]) -> datetime | None:
    value = pending.get(_PENDING_PROVEN_AT_FIELD)
    return datetime.fromisoformat(value) if value else None


def set_terms_prompt_cookie(
    resp: Response, *, user_id: str, next_path: str, action: str, provider_name: str,
    proven_since: datetime,
) -> None:
    """Let this browser answer the terms prompt for ``user_id`` at /zitadel/finalize.

    ``proven_since`` is the time just before the caller proved who they are.
    """
    _set_zitadel_pending_cookie(
        resp,
        {
            "user_id": user_id,
            "next": next_path,
            "action": action,
            "provider": provider_name,
            _PENDING_IDENTITY_PROVEN_FIELD: "1",
            _PENDING_PROVEN_AT_FIELD: proven_since.isoformat(),
        },
    )


def _unknown_password() -> str:
    """A random password for a provider user whose owner must choose one.

    The fixed end holds one character of each kind, because a random token can
    lack a digit or a symbol and then fail a password policy.
    """
    return secrets.token_urlsafe(24) + "aA1-"


def _user_payload(user: Any) -> dict[str, object]:
    return {"id": user.id, "email": user.email}


def _password_required_response(*, next_path: str) -> Response:
    """Ask for a new password before the emailed code is used up. Says nothing about the account."""
    return no_store_json({"status": "password_required", "next_path": next_path})


def _signup_user_payload(email: str) -> dict[str, object]:
    return {"id": signup_user_id(email), "email": email}


def _signup_response(*, email: str, next_path: str, subject: str | None) -> Response:
    """The one answer to the sign-up form, which must not show whether ``email`` had an account.

    The form proves nothing, so the prompt that starts here can lead to an email
    and never to a session. The cookie names the email, which the caller typed,
    and not the account. ``subject`` is the provider user that this sign-up
    created, if any. Both cookies name it.
    """
    subject = subject or str(uuid.uuid4())
    resp = no_store_json(
        {
            "status": "legal_required",
            "next_path": next_path,
            "user": _signup_user_payload(email),
        }
    )
    _set_zitadel_pending_cookie(
        resp,
        {
            "email": email,
            "next": next_path,
            "action": "register",
            "provider": "zitadel",
            "subject": _subject_digest(subject),
        },
    )
    set_signup_cookie(resp, subject=subject)
    return resp


class WebsiteAuthService:
    def __init__(self, deps: AuthDeps, zitadel_api: ZitadelApiClient) -> None:
        self.deps = deps
        self.zitadel_api = zitadel_api

    # -- identity lookups -------------------------------------------------

    def _local_user_by_email(self, *, email: str) -> Any:
        return identity_links.local_user_by_email(self.deps, email=email)

    def user_of_terms_prompt(self, pending: dict[str, str]) -> Any:
        """The account of a pending cookie. A sign-up names it by email, a proven sign-in by id."""
        user_id = pending.get("user_id")
        if user_id:
            return self.deps.db.session.get(self.deps.AuthUser, user_id)
        return self._local_user_by_email(email=pending.get("email", ""))

    def _zitadel_link_for_user(self, *, user: Any) -> Any:
        return (
            self.deps.AuthExternalSubject.query.filter_by(user_id=user.id, issuer=mcp_oidc_issuer())
            .order_by(self.deps.AuthExternalSubject.id.asc())
            .first()
        )

    def is_latest_signup(self, pending: dict[str, str], *, user: Any) -> bool:
        """Whether the terms prompt comes from the sign-up that made the account's provider user."""
        link = self._zitadel_link_for_user(user=user)
        return link is not None and _cookie_names_subject(pending, link.subject)

    def _set_zitadel_link_subject(self, *, user: Any, subject: str) -> None:
        """Make ``subject`` the only provider user of ``user``."""
        links = self.deps.AuthExternalSubject.query.filter_by(
            user_id=user.id, issuer=mcp_oidc_issuer()
        ).all()
        if any(link.subject == subject for link in links):
            stale = [link for link in links if link.subject != subject]
        else:
            stale = links
            self.deps.db.session.add(
                self.deps.AuthExternalSubject(
                    user_id=user.id,
                    issuer=mcp_oidc_issuer(),
                    subject=subject,
                )
            )
        for link in stale:
            self.deps.db.session.delete(link)
        self.deps.db.session.flush()

    def _create_remote_user(
        self, *, email: str, create: Callable[[], str], email_proven: bool = False
    ) -> tuple[str, bool]:
        """Create a provider user for ``email``: ``(subject, created)``.

        Another provider user can already have this login name. One whose
        verified email is ``email`` is kept and returned, unless this request
        proved who owns the email (``email_proven``) and wants a clean start.
        Any other is replaced: whoever made it may know its password. The
        provider user of another local account is never touched, and the one of
        an open account only when the request proved who owns the email.
        """
        try:
            return create(), True
        except HTTPException as exc:
            holder = (
                self.zitadel_api.search_user_id_by_login_name(login_name=email)
                if user_already_exists(exc)
                else None
            )
            if holder is None:
                raise
        owner = identity_links.linked_user_for_subject(
            self.deps, issuer=mcp_oidc_issuer(), subject=holder
        )
        if owner is not None and owner.email != email:
            current_app.logger.error(
                "zitadel_login_name_belongs_to_another_account zitadel_subject=%s", holder
            )
            raise AccountSetupError()
        if not email_proven and self.zitadel_api.user_email(user_id=holder) == (email, True):
            return holder, False
        if owner is not None and owner.email_verified_at is not None and not email_proven:
            # Its email at the provider was changed or is not verified there. It may
            # still be the owner's only way in, and anyone can ask for a reset.
            current_app.logger.error(
                "zitadel_user_of_open_account_has_another_email zitadel_subject=%s", holder
            )
            raise AccountSetupError()
        self.zitadel_api.delete_user(user_id=holder)
        return create(), True

    def _ensure_zitadel_user_for_local_password_user(self, *, user: Any, password: str):
        existing_link = self._zitadel_link_for_user(user=user)
        if existing_link is not None:
            return self.zitadel_api.build_external_identity(
                subject=existing_link.subject, email=user.email
            )
        # The provider refuses an old password that is too long for it. The person
        # then keeps signing in with the local one.
        return self.zitadel_api.create_human_user(
            email=user.email,
            password=password if account.fits_password_hash(password) else _unknown_password(),
            email_is_verified=True,
        )

    def _maybe_migrate_local_password_user(self, *, email: str, password: str):
        user = self._local_user_by_email(email=email)
        if user is None or user.email_verified_at is None:
            return None
        if not isinstance(user.password_hash, str) or not user.password_hash.strip():
            return None
        if not check_password_hash(user.password_hash, password):
            return None
        return self._ensure_zitadel_user_for_local_password_user(user=user, password=password)

    def linked_zitadel_subject_for_email(self, *, email: str):
        user = self._local_user_by_email(email=email)
        if user is None or user.email_verified_at is None:
            return None
        existing_link = self._zitadel_link_for_user(user=user)
        if existing_link is not None:
            return existing_link.subject
        if isinstance(user.password_hash, str) and user.password_hash.strip():
            subject, _created = self._create_remote_user(
                email=user.email,
                create=lambda: self.zitadel_api.create_human_user(
                    email=user.email,
                    password=_unknown_password(),
                    email_is_verified=True,
                ).subject,
            )
            self._set_zitadel_link_subject(user=user, subject=subject)
            self.deps.db.session.commit()
            return subject
        return None

    def password_reset_subject(self, *, email: str) -> str | None:
        """The provider user that gets a password reset email for ``email``, if any.

        It must have the account's address. The account can also have a link to
        a provider user with another address, which someone with a stolen session
        may have added, and the reset email must not go there. When no linked
        user has the address, a new one gets a password that nobody knows.
        """
        deps = self.deps
        user = self._local_user_by_email(email=email)
        if user is None or is_deleted_account_email(user.email):
            self._take_the_time_of_provider_calls(email=email)
            return None
        subjects = self._collect_zitadel_subjects_for_user(user=user)
        for subject in subjects:
            if self._has_address_of_account(subject=subject, user=user):
                return subject
        if not subjects and not (user.password_hash or "").strip():
            return None
        # Two requests at the same time must not both make one.
        user = identity_links.lock_user(deps, user)
        verified = user.email_verified_at is not None
        try:
            subject, _created = self._create_remote_user(
                email=user.email,
                create=lambda: self.zitadel_api.create_human_user(
                    email=user.email,
                    password=_unknown_password(),
                    email_is_verified=verified,
                ).subject,
            )
        except AccountSetupError:
            # Logged for us. An error here would tell a stranger about the account.
            return None
        # A link only names the provider user. It says nothing about who owns the
        # email, so it must not verify a pending account. Anyone can ask for a
        # reset, so the other links stay until the emailed code comes back.
        if subject not in self._collect_zitadel_subjects_for_user(user=user):
            deps.db.session.add(
                deps.AuthExternalSubject(
                    user_id=user.id, issuer=mcp_oidc_issuer(), subject=subject
                )
            )
        deps.db.session.commit()
        return subject

    def _has_address_of_account(self, *, subject: str, user: Any) -> bool:
        """Whether the provider user has the account's email, verified if the account is."""
        address, address_verified = self.zitadel_api.user_email(user_id=subject)
        return address == user.email and (address_verified or user.email_verified_at is None)

    def ensure_linked_zitadel_subject_for_user(self, *, user: Any) -> str | None:
        existing_link = self._zitadel_link_for_user(user=user)
        if (
            existing_link is not None
            and isinstance(existing_link.subject, str)
            and existing_link.subject.strip()
        ):
            return existing_link.subject.strip()
        resolved_user_id = self.zitadel_api.search_user_id_by_login_name(login_name=user.email)
        # Without a verified email there, anyone can have made the user.
        if resolved_user_id is not None and self.zitadel_api.user_email(
            user_id=resolved_user_id
        ) == (user.email, True):
            self.deps.db.session.add(
                self.deps.AuthExternalSubject(
                    user_id=user.id,
                    issuer=mcp_oidc_issuer(),
                    subject=resolved_user_id,
                )
            )
            self.deps.db.session.flush()
            return resolved_user_id
        return None

    def _user_created_at_or_now(self, *, user: Any) -> datetime:
        created_at = getattr(user, "created_at", None)
        if isinstance(created_at, datetime):
            return created_at
        return self.deps._utc_now()

    def _send_signup_notification(
        self, *, user: Any, provider: str, full_name: str | None
    ) -> None:
        self.deps._send_signup_notification_email(
            new_user_email=user.email,
            provider=provider,
            full_name=full_name,
            signed_up_at=self._user_created_at_or_now(user=user),
        )

    # -- responses ----------------------------------------------------------

    def auth_success_response(self, *, user: Any, next_path: str, resp_code: int = 200) -> Response:
        """Create the session. This commits everything the caller has pending, in one
        transaction with the session, so a lock on the user covers both."""
        token = self.deps._issue_session_token(user.id)
        payload: dict[str, object] = {
            "status": "authenticated",
            "next_path": next_path,
            "user": _user_payload(user),
        }
        if self.deps._auth_session_transport() == "bearer":
            payload["session_token"] = token
        resp = no_store_json(payload, status=resp_code)
        if self.deps._auth_session_transport() == "cookie":
            self.deps._set_auth_cookies(resp, session_token=token)
        return resp

    def pending_website_auth_response(
        self,
        *,
        user: Any,
        next_path: str,
        action: str,
        provider_name: str,
        proven_since: datetime,
    ) -> Response:
        """Ask a caller who proved who they are (password, provider callback, emailed
        code) for the terms. /zitadel/finalize then gives a session. The sign-up form
        proves nothing and has its own answer, ``_signup_response``."""
        pending = self.deps._pending_legal_documents(user_id=user.id)
        earlier_acceptance = self.deps.LegalAcceptance.query.filter_by(user_id=user.id).first()
        payload: dict[str, object] = {
            "status": "legal_required",
            "next_path": next_path,
            "user": _user_payload(user),
            "legal_documents_changed": earlier_acceptance is not None,
            "legal_pending_documents": pending,
        }
        resp = no_store_json(payload)
        set_terms_prompt_cookie(
            resp,
            user_id=user.id,
            next_path=next_path,
            action=action,
            provider_name=provider_name,
            proven_since=proven_since,
        )
        return resp

    def verification_required_response(self, *, user: Any, next_path: str) -> Response:
        """Ask the caller to check their email. The same answer for a pending and a verified account."""
        resp = no_store_json(
            {
                "status": "verification_required",
                "next_path": next_path,
                "user": _signup_user_payload(user.email),
            }
        )
        set_verification_return(resp, user.id, next_path)
        return resp

    def mcp_access_token_response(
        self,
        *,
        access_token: str,
        next_path: str,
        token_payload: dict[str, object],
    ) -> Response:
        payload: dict[str, object] = {
            "status": "mcp_token",
            "next_path": next_path,
            "access_token": access_token,
        }
        token_type = token_payload.get("token_type")
        if isinstance(token_type, str) and token_type.strip():
            payload["token_type"] = token_type.strip()
        expires_in = token_payload.get("expires_in")
        if isinstance(expires_in, int):
            payload["expires_in"] = expires_in
        elif isinstance(expires_in, float) and expires_in.is_integer():
            payload["expires_in"] = int(expires_in)
        scope = token_payload.get("scope")
        if isinstance(scope, str) and scope.strip():
            payload["scope"] = scope.strip()
        return no_store_json(payload)

    # -- shared completion ----------------------------------------------------

    def complete_website_auth_for_identity(
        self,
        *,
        external_identity: Any,
        proof_started_at: datetime,
        next_path: str,
        provider_name: str,
        notification_provider: str | None = None,
        email_verification: bool = False,
        email_proven: bool = False,
        signed_up_here: bool = False,
    ) -> Response:
        """Sign the person in, or ask for the terms.

        ``proof_started_at`` is a time before the password, the code or the
        provider's answer was checked. A password reset after it wins.
        ``signed_up_here`` says that this browser sent the sign-up that the proof
        finishes, so its acceptance of the terms counts.
        """
        deps = self.deps
        action, user, opened, added_method = identity_links.resolve_user_from_external_identity(
            deps,
            external_identity=external_identity,
            email_proven=email_proven,
            signed_up_here=signed_up_here,
        )
        # A sign-up with a password makes the account before its email is proven.
        event_action = "register" if opened else action
        self.refuse_sign_in_older_than_sign_out(user=user, proven_since=proof_started_at)
        if email_verification and next_path == "/account":
            next_path = verification_return(user.id) or next_path
        claims = getattr(external_identity, "claims", None)
        signup_first_name = claims.get("given_name") if isinstance(claims, dict) else None
        signup_last_name = claims.get("family_name") if isinstance(claims, dict) else None
        signup_full_name = identity_links.full_name_from_parts(signup_first_name, signup_last_name)
        signup_provider = notification_provider or provider_name

        def _send_emails() -> None:
            if action == "register":
                self._send_signup_notification(
                    user=user, provider=signup_provider, full_name=signup_full_name
                )
            if opened:
                deps._send_welcome_email(to_email=user.email, full_name=signup_full_name)
            if added_method:
                deps._send_sign_in_method_added_email(to_email=user.email)

        if not deps._user_has_current_legal_acceptances(user_id=user.id):
            deps.db.session.commit()
            _send_emails()
            return self.pending_website_auth_response(
                user=user,
                next_path=next_path,
                action=event_action,
                provider_name=provider_name,
                proven_since=proof_started_at,
            )

        deps._record_signon_event(user_id=user.id, provider=provider_name, action=event_action)
        resp = self.auth_success_response(user=user, next_path=next_path)
        _send_emails()
        return resp

    # -- email verification ---------------------------------------------------

    def _email_verify_url_template(self) -> str:
        return (
            f"{self.deps._frontend_base_url()}/verify-email"
            "?user_id={{.UserID}}&code={{.Code}}&org_id={{.OrgID}}"
        )

    def send_email_verification_for_user(self, *, user: Any) -> bool:
        """Send the link for an unverified account. False when the provider cannot send it."""
        subject = self._remote_user_for_verification(user=user)
        try:
            self.zitadel_api.send_email_verification(
                user_id=subject, url_template=self._email_verify_url_template()
            )
        except HTTPException as exc:
            if exc.code not in {400, 404}:
                raise
            return False
        return True

    def _remote_user_for_verification(self, *, user: Any) -> str:
        """The provider user that gets the emailed link for an unverified account.

        A linked user counts only if its address is the account's: the link
        must not go anywhere else. A failed sign-up or password step can leave
        no user at all. Then a new one gets a password that nobody knows, and
        the emailed link asks for one.
        """
        for subject in self._collect_zitadel_subjects_for_user(user=user):
            address, _verified = self.zitadel_api.user_email(user_id=subject)
            if address == user.email:
                return subject
            if address is not None:
                self.zitadel_api.delete_user(user_id=subject)
        subject, _created = self._create_remote_user(
            email=user.email,
            create=lambda: self.zitadel_api.create_human_user(
                email=user.email,
                password=_unknown_password(),
                email_is_verified=False,
            ).subject,
        )
        self._set_zitadel_link_subject(user=user, subject=subject)
        return subject

    def confirm_email_verification(
        self, *, user_id: str, code: str, password: str | None, next_path: str
    ) -> Response:
        """Finish an emailed link for the provider user ``user_id``.

        The password of a pending account counts only in the browser whose
        sign-up set it. Any other browser must send a new password with the
        code. That password goes to a new provider user, and the old one is
        deleted with everything that an earlier party could hold there.

        Only a pending account gets such a link from Pandects. The code of any
        other provider user is refused: a person can have Zitadel send one for
        their own user, to give another browser their session, or for a user
        that they gave the address of someone else's account.

        The local account stays unverified, and so closed to every sign-in,
        until the last step. A failure on the way leaves it closed, and this
        browser may repeat the request without a new code.
        """
        deps = self.deps
        proof_started_at = utc_now()
        try:
            user = identity_links.linked_user_for_subject(
                deps, issuer=mcp_oidc_issuer(), subject=user_id
            )
            if user is not None:
                user = identity_links.lock_user(deps, user)
            if user is not None and user.email_verified_at is not None:
                abort(_verification_link_invalid_response())
            if password is None and not signup_cookie_matches(user_id):
                deps.db.session.rollback()
                if user is None and self.zitadel_api.user_email(user_id=user_id)[0] is None:
                    # A newer sign-up replaced this link's provider user. No
                    # password can make the link work.
                    abort(_verification_link_invalid_response())
                return _password_required_response(next_path=next_path)
            code_accepted = user is not None and code_accepted_cookie_matches(user_id)
            if not code_accepted:
                if user is None:
                    self._refuse_address_of_open_account(user_id=user_id)
                self._check_email_code(user_id=user_id, code=code)
            if password is None:
                external_identity = self.zitadel_api.user_identity(user_id=user_id)
            else:
                external_identity = self._replace_remote_user_of_proven_email(
                    user=user, subject=user_id, password=password, may_be_gone=code_accepted
                )
            resp = self.complete_website_auth_for_identity(
                external_identity=external_identity,
                proof_started_at=proof_started_at,
                next_path=next_path,
                provider_name="zitadel",
                email_verification=True,
                email_proven=True,
                signed_up_here=signup_cookie_matches(user_id),
            )
            clear_verification_return(resp)
            clear_signup_cookie(resp)
            clear_code_accepted_cookie(resp)
            return resp
        except HTTPException:
            deps.db.session.rollback()
            raise
        except SQLAlchemyError:
            deps.db.session.rollback()
            abort(503, description="Auth backend is unavailable right now.")
        except Exception:
            deps.db.session.rollback()
            current_app.logger.exception("Email verification completion failed.")
            abort(503, description="Remote auth provider is unavailable right now.")

    def _refuse_address_of_open_account(self, *, user_id: str) -> None:
        """Stop before the code makes an account's address the verified email of a stranger's user.

        The answer, the time and the count of failures are those of a wrong
        code, so they do not show that the address has an account.
        """
        address, _verified = self.zitadel_api.user_email(user_id=user_id)
        holder = self._local_user_by_email(email=address) if address is not None else None
        if holder is None or holder.email_verified_at is None:
            return
        try:
            with self.deps._account_code_attempt(user_id):
                self.deps._auth_enumeration_delay()
                abort(400)
        except HTTPException as exc:
            if exc.code in CODE_FAILURE_STATUSES:
                abort(_verification_link_invalid_response())
            raise

    def _check_email_code(self, *, user_id: str, code: str) -> None:
        # The service token is fetched outside the limiter, so a failure of
        # the backend's own credentials never counts against the user id.
        token = self.zitadel_api.access_token()
        try:
            with self.deps._account_code_attempt(user_id):
                _ = self.zitadel_api.request_with_token(
                    path=f"/v2/users/{user_id}/email/verify",
                    method="POST",
                    json_body={"verificationCode": code},
                    token=token,
                )
        except HTTPException as exc:
            if exc.code in CODE_FAILURE_STATUSES:
                abort(_verification_link_invalid_response())
            raise

        @after_this_request
        def _allow_retry(resp: Response) -> Response:
            if resp.status_code >= 400:
                set_code_accepted_cookie(resp, subject=user_id)
            return resp

    def _replace_remote_user_of_proven_email(
        self, *, user: Any, subject: str, password: str, may_be_gone: bool
    ) -> ExternalIdentity:
        """Give the owner of a proven email a new provider user with ``password``.

        ``may_be_gone`` is set on a retry: the first try can have deleted the
        old provider user already.
        """
        deps = self.deps
        email = user.email if user is not None else None
        first_name: str | None = None
        last_name: str | None = None
        try:
            proven = self.zitadel_api.user_identity(user_id=subject)
        except HTTPException as exc:
            if not (may_be_gone and user_is_missing(exc)):
                raise
        else:
            proven_email = identity_links.external_identity_verified_email(deps, proven)
            if proven_email is None or (email is not None and proven_email != email):
                abort(
                    400,
                    description="The verified email does not match this account. Please sign up again.",
                )
            email = proven_email
            given_name, family_name = proven.claims.get("given_name"), proven.claims.get("family_name")
            first_name = given_name if isinstance(given_name, str) else None
            last_name = family_name if isinstance(family_name, str) else None
        proven_address = cast(str, email)
        if user is None:
            user = self._local_user_by_email(email=proven_address)
            if user is not None:
                user = identity_links.lock_user(deps, user)

        self.zitadel_api.delete_user(user_id=subject)
        new_subject, _created = self._create_remote_user(
            email=proven_address,
            create=lambda: self.zitadel_api.create_human_user(
                email=proven_address,
                password=password,
                first_name=first_name,
                last_name=last_name,
                email_is_verified=True,
            ).subject,
            email_proven=True,
        )
        if user is not None:
            self._set_zitadel_link_subject(user=user, subject=new_subject)
        return self.zitadel_api.build_external_identity(
            subject=new_subject,
            email=proven_address,
            given_name=first_name,
            family_name=last_name,
        )

    def resend_email_verification(self, *, email: str) -> None:
        """Best effort: a failure for one account never raises, so the answer cannot reveal its state."""
        deps = self.deps
        user = self._local_user_by_email(email=email)
        try:
            if user is not None:
                user = identity_links.lock_user(deps, user)
            if user is None or is_deleted_account_email(user.email):
                deps.db.session.rollback()
                self._take_the_time_of_provider_calls(email=email)
            elif user.email_verified_at is not None:
                self.tell_owner_account_exists(user=user)
            elif self.send_email_verification_for_user(user=user):
                deps.db.session.commit()
            else:
                deps.db.session.rollback()
        except (HTTPException, SQLAlchemyError) as error:
            deps.db.session.rollback()
            current_app.logger.warning("Email verification resend failed: %s", type(error).__name__)
        except Exception:
            deps.db.session.rollback()
            current_app.logger.exception("Email verification resend failed.")

    # -- sign-up with the address of a verified account --------------------------

    def tell_owner_account_exists(self, *, user: Any) -> None:
        """Email the owner of a verified account that a sign-up used its address.

        The caller holds the lock on ``user``, so requests at the same time cannot
        pass the limit together. Over the limit no email goes out, and the
        caller's answer stays the same. This commits.
        """
        deps = self.deps
        email = user.email
        self._take_the_time_of_provider_calls(email=email)
        sent = AuthSignonEvent.query.filter(
            AuthSignonEvent.user_id == user.id,
            AuthSignonEvent.action == _ACCOUNT_EXISTS_EMAIL_ACTION,
            AuthSignonEvent.occurred_at > deps._utc_now() - _ACCOUNT_EXISTS_EMAIL_PERIOD,
        ).count()
        allowed = sent < _ACCOUNT_EXISTS_EMAIL_LIMIT
        if allowed:
            deps._record_signon_event(
                user_id=user.id, provider="zitadel", action=_ACCOUNT_EXISTS_EMAIL_ACTION
            )
        deps.db.session.commit()
        if allowed:
            deps._send_account_exists_email(to_email=email)

    def _take_the_time_of_provider_calls(self, *, email: str) -> None:
        """Do what comes closest to the provider work for a pending account.

        That work sends a code, which must not happen here. One lookup and a delay
        take about as long. A sign-up creates a user, which takes longer, so
        ``password_signup`` also holds its answer. When the provider is down, the
        caller fails as it does for a pending account, and sends no email.
        """
        _ = self.zitadel_api.search_user_id_by_login_name(login_name=email)
        self.deps._auth_enumeration_delay()

    # -- password login -------------------------------------------------------

    def _password_identity(self, *, email: str, password: str):
        deps = self.deps
        started = time.monotonic()
        self.zitadel_api.require_access_token()
        try:
            return self.zitadel_api.session_identity(email=email, password=password)
        except ZitadelEmailVerificationRequiredError:
            # The password is correct, so this may say that the account exists.
            # Like a code that is accepted but cannot be used, it does not
            # count as a failure and does not clear the earlier ones.
            raise
        except HTTPException as exc:
            if service_account_is_refused(exc):
                abort_service_account_refused(exc)
            if exc.code not in {400, 404, 409}:
                raise
        migrated = self._maybe_migrate_local_password_user(email=email, password=password)
        if migrated is None:
            # "No such user" (fast at Zitadel) and "wrong password" (slow) both
            # reach this abort, also for an account whose email is not verified.
            # They take the same time, so one try does not show whether the email
            # has an account. Zitadel slows down an account after several failures,
            # and that still shows.
            deps._record_account_login_failure(email)
            hold_answer(started=started)
            abort(401, description="Invalid email or password.")
        return migrated

    def password_login(self, *, email: str, password: str, next_path: str) -> Response:
        deps = self.deps
        # Per-account throttle layered on top of the per-IP endpoint limit.
        # Prevents credential stuffing where attempts are spread across many
        # source IPs against the same email. Aborts 429 if backed off. A password
        # reset ends the back-off.
        deps._check_account_login_rate_limit(email, lambda: self._last_password_reset(email=email))

        proof_started_at = utc_now()
        try:
            external_identity = self._password_identity(email=email, password=password)
            resp = self.complete_website_auth_for_identity(
                external_identity=external_identity,
                proof_started_at=proof_started_at,
                next_path=next_path,
                provider_name="zitadel",
            )
            deps._record_account_login_success(email)
        except HTTPException:
            deps.db.session.rollback()
            raise
        except SQLAlchemyError:
            deps.db.session.rollback()
            abort(503, description="Auth backend is unavailable right now.")
        except Exception:
            deps.db.session.rollback()
            current_app.logger.exception("Custom password login failed.")
            abort(503, description="Remote auth provider is unavailable right now.")
        return resp

    # -- password signup ------------------------------------------------------

    def _new_remote_user_for_signup(
        self,
        *,
        user: Any,
        password: str,
        first_name: str | None,
        last_name: str | None,
    ) -> str | None:
        """Give a pending account a new provider user that has only this sign-up's password.

        Returns its id, or None when the provider has a user whose verified
        email is the account's. A sign-up form proves nothing, so that user
        stays, and the emailed link asks for a password.
        """
        for subject in self._collect_zitadel_subjects_for_user(user=user):
            if self.zitadel_api.user_email(user_id=subject) == (user.email, True):
                self._set_zitadel_link_subject(user=user, subject=subject)
                return None
            self.zitadel_api.delete_user(user_id=subject)
        subject, created = self._create_remote_user(
            email=user.email,
            create=lambda: self.zitadel_api.create_human_user(
                email=user.email,
                password=password,
                first_name=first_name,
                last_name=last_name,
                email_is_verified=False,
            ).subject,
        )
        self._set_zitadel_link_subject(user=user, subject=subject)
        # The earlier sign-up can have been someone else's.
        forget_legal_acceptances(user_id=user.id)
        return subject if created else None

    def _signup_for_existing_user(
        self,
        *,
        user: Any,
        email: str,
        password: str,
        first_name: str | None,
        last_name: str | None,
    ) -> str | None:
        """Return the id of the provider user that this sign-up created, if any."""
        deps = self.deps
        user = identity_links.lock_user(deps, user)
        if is_deleted_account_email(user.email):
            # The account was deleted while this request waited for the lock. The
            # next attempt starts a new one.
            abort(503, description="Your account was not created. Please try again.")
        if user.email_verified_at is None:
            subject = self._new_remote_user_for_signup(
                user=user, password=password, first_name=first_name, last_name=last_name
            )
            deps.db.session.commit()
            return subject
        # A verified account stays as it is, and the submitted password is never
        # checked against it. The caller gets the answer of a new sign-up. After
        # the terms step, the owner gets an email that the account exists.
        # Log the hashed email rather than the raw address — the log line is
        # the enumeration signal the response is supposed to mask, so anyone
        # with log access shouldn't be able to read which addresses already
        # had accounts.
        deps.db.session.rollback()
        current_app.logger.info(
            "signup_password_existing_account_masked email_sha256=%s",
            sha256(email.encode("utf-8")).hexdigest()[:16],
        )
        self._take_the_time_of_provider_calls(email=email)
        return None

    def _signup_new_user(
        self,
        *,
        email: str,
        password: str,
        first_name: str | None,
        last_name: str | None,
    ) -> str | None:
        """Return the id of the provider user that this sign-up created, if any.

        Raises IntegrityError when another sign-up made the account in the meantime.
        """
        deps = self.deps
        # An earlier try can have stopped after it made the provider user.
        subject, created = self._create_remote_user(
            email=email,
            create=lambda: self.zitadel_api.create_human_user(
                email=email,
                password=password,
                first_name=first_name,
                last_name=last_name,
                email_is_verified=False,
            ).subject,
        )
        user = deps.AuthUser(email=email, password_hash=None, email_verified_at=None)
        deps.db.session.add(user)
        deps.db.session.flush()
        self._set_zitadel_link_subject(user=user, subject=subject)
        # The emailed link can be opened in a browser without this one's cookie.
        record_signup_attribution(user_id=user.id)
        deps.db.session.commit()
        self._send_signup_notification(
            user=user,
            provider="password",
            full_name=identity_links.full_name_from_parts(first_name, last_name),
        )
        return subject if created else None

    def _remote_user_from_signup(
        self, *, email: str, password: str, first_name: str | None, last_name: str | None
    ) -> str | None:
        user = self._local_user_by_email(email=email)
        if user is None:
            try:
                return self._signup_new_user(
                    email=email, password=password, first_name=first_name, last_name=last_name
                )
            except IntegrityError:
                self.deps.db.session.rollback()
                user = self._local_user_by_email(email=email)
                if user is None:
                    raise AccountSetupError()
        return self._signup_for_existing_user(
            user=user, email=email, password=password, first_name=first_name, last_name=last_name
        )

    def password_signup(
        self,
        *,
        email: str,
        password: str,
        first_name: str | None,
        last_name: str | None,
        next_path: str,
    ) -> Response:
        """Start a sign-up. The answer is the same for a new, a pending and a verified account."""
        deps = self.deps
        started = time.monotonic()
        try:
            subject = self._remote_user_from_signup(
                email=email, password=password, first_name=first_name, last_name=last_name
            )
        except HTTPException:
            deps.db.session.rollback()
            raise
        except SQLAlchemyError:
            deps.db.session.rollback()
            abort(503, description="Auth backend is unavailable right now.")
        except Exception:
            deps.db.session.rollback()
            current_app.logger.exception("Custom signup failed.")
            abort(503, description="Remote auth provider is unavailable right now.")
        hold_answer(started=started)
        return _signup_response(email=email, next_path=next_path, subject=subject)

    # -- ZITADEL callbacks ------------------------------------------------------

    def identity_from_authorization_code(
        self, *, code: str, code_verifier: str, provider_name: str
    ) -> tuple[Any, str, dict[str, object]]:
        """Exchange a website authorization code; returns (identity, access_token, token_payload)."""
        deps = self.deps
        token_data = {
            "grant_type": "authorization_code",
            "client_id": _zitadel_client_id(),
            "code": code,
            "code_verifier": code_verifier,
            "redirect_uri": _website_zitadel_redirect_uri(deps),
        }
        _add_zitadel_resource_audience(token_data)

        token_payload = deps._oidc_fetch_json(_zitadel_token_endpoint(), data=token_data)
        access_token = token_payload.get("access_token")
        if not isinstance(access_token, str) or not access_token.strip():
            abort(502, description="ZITADEL token response did not include an access token.")
        external_identity = deps._authenticate_external_identity(
            access_token=access_token.strip(),
            provider_name=provider_name,
        )
        if identity_links.external_identity_verified_email(deps, external_identity) is None:
            id_token = token_payload.get("id_token")
            if isinstance(id_token, str) and id_token.strip():
                id_claims = _decode_zitadel_id_token(id_token.strip())
                if id_claims is not None:
                    merged_claims = dict(getattr(external_identity, "claims", {}))
                    merged_claims.update(id_claims)
                    scopes = getattr(external_identity, "scopes", frozenset())
                    audiences = getattr(external_identity, "audiences", frozenset())
                    external_identity = ExternalIdentity(
                        issuer=external_identity.issuer,
                        subject=external_identity.subject,
                        scopes=scopes if isinstance(scopes, frozenset) else frozenset(),
                        audiences=audiences if isinstance(audiences, frozenset) else frozenset(),
                        claims=merged_claims,
                    )
        return external_identity, access_token.strip(), token_payload

    def google_identity_from_intent(
        self, *, payload: dict[str, object], user_id: str | None
    ) -> ExternalIdentity:
        idp_information = payload.get("idpInformation")
        if not isinstance(idp_information, dict):
            abort(502, description="ZITADEL did not return identity provider information.")
        raw_information = idp_information.get("rawInformation")
        raw_user = raw_information.get("User") if isinstance(raw_information, dict) else None
        if not isinstance(raw_user, dict):
            abort(502, description="ZITADEL did not return Google profile information.")
        external_subject = raw_user.get("sub")
        if not isinstance(external_subject, str) or not external_subject.strip():
            abort(502, description="Google did not return a stable user identifier.")
        idp_id = idp_information.get("idpId")
        if not isinstance(idp_id, str) or not idp_id.strip():
            abort(502, description="ZITADEL did not return the Google provider identifier.")

        # The account comes from ZITADEL's answer for the intent: it carries
        # ``userId`` only when ZITADEL already links this Google identity to
        # one of its users. A ``user_id`` from the request must match it.
        linked_user_id = payload.get("userId")
        resolved_user_id = (
            linked_user_id.strip()
            if isinstance(linked_user_id, str) and linked_user_id.strip()
            else None
        )
        requested_user_id = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
        if requested_user_id is not None and requested_user_id != resolved_user_id:
            abort(400, description="Invalid authorization state.")
        raw_email = raw_user.get("email")
        verified_email = (
            self.deps._normalize_email(raw_email)
            if isinstance(raw_email, str)
            and raw_email.strip()
            and raw_user.get("email_verified") is True
            else None
        )
        pending_user = self._pending_user_for_google(
            subject=resolved_user_id, verified_email=verified_email
        )
        if resolved_user_id is None:
            if verified_email is None:
                abort(400, description="Google did not return a verified email address.")
            if pending_user is None:
                resolved_user_id = self.linked_zitadel_subject_for_email(email=verified_email)
        if pending_user is not None:
            if verified_email != pending_user.email:
                abort(400, description="Google did not return a verified email address.")
            # Someone else can have started this sign-up. Google proves who
            # owns the email, so the owner gets a new provider user.
            subjects = set(self._collect_zitadel_subjects_for_user(user=pending_user))
            for subject in subjects | ({resolved_user_id} if resolved_user_id else set()):
                self.zitadel_api.delete_user(user_id=subject)
            resolved_user_id = None
        if resolved_user_id is None:
            resolved_user_id = self._create_google_zitadel_user(
                email=cast(str, verified_email),
                raw_user=raw_user,
                idp_id=idp_id,
                external_subject=external_subject.strip(),
                email_proven=pending_user is not None,
            )
        if pending_user is not None:
            self._set_zitadel_link_subject(user=pending_user, subject=resolved_user_id)

        claims: dict[str, object] = {
            "email": raw_user.get("email"),
            "email_verified": raw_user.get("email_verified"),
            "name": raw_user.get("name"),
            "given_name": raw_user.get("given_name"),
            "family_name": raw_user.get("family_name"),
            "picture": raw_user.get("picture"),
        }
        return ExternalIdentity(
            issuer=mcp_oidc_issuer(),
            subject=resolved_user_id,
            scopes=frozenset(),
            audiences=frozenset(),
            claims=claims,
        )

    def _pending_user_for_google(self, *, subject: str | None, verified_email: str | None) -> Any:
        """The local account this Google sign-in would open for the first time, if any."""
        user = None
        if subject is not None:
            user = identity_links.linked_user_for_subject(
                self.deps, issuer=mcp_oidc_issuer(), subject=subject
            )
        if user is None and verified_email is not None:
            user = self._local_user_by_email(email=verified_email)
        if user is None or user.email_verified_at is not None:
            return None
        user = identity_links.lock_user(self.deps, user)
        return user if user.email_verified_at is None else None

    def _create_google_zitadel_user(
        self,
        *,
        email: str,
        raw_user: dict[Any, Any],
        idp_id: str,
        external_subject: str,
        email_proven: bool,
    ) -> str:
        display_name = raw_user.get("name")
        if not isinstance(display_name, str) or not display_name.strip():
            display_name = email
        given_name = raw_user.get("given_name")
        family_name = raw_user.get("family_name")
        profile: dict[str, object] = {"displayName": display_name}
        if isinstance(given_name, str) and given_name.strip():
            profile["givenName"] = given_name.strip()
        if isinstance(family_name, str) and family_name.strip():
            profile["familyName"] = family_name.strip()
        create_payload: dict[str, object] = {
            "username": email,
            "profile": profile,
            "email": {
                "email": email,
                "isVerified": True,
            },
            "idpLinks": [
                {
                    "idpId": idp_id,
                    "userId": external_subject,
                    "userName": display_name,
                }
            ],
        }

        def create() -> str:
            created = self.zitadel_api.json(path="/v2/users/human", json_body=create_payload)
            user_id_candidate = created.get("userId") or created.get("user_id")
            if not isinstance(user_id_candidate, str) or not user_id_candidate.strip():
                abort(502, description="ZITADEL did not return a user identifier for the Google login.")
            self.zitadel_api.ensure_default_user_grant(user_id=user_id_candidate.strip())
            return user_id_candidate.strip()

        subject, _created = self._create_remote_user(
            email=email, create=create, email_proven=email_proven
        )
        return subject

    # -- password reset ---------------------------------------------------------

    def confirm_password_reset(
        self, *, user_id: str, code: str, password: str, sign_out_only: bool
    ) -> Response:
        """Set a new password, then sign out every browser and disconnect every MCP app.

        API keys keep working. The provider changes the password first. When
        a later step fails, the answer says so, and ``sign_out_only`` lets
        the same browser repeat those steps without a new code.
        """
        deps = self.deps
        try:
            # Read before the code is used: if the auth database is down, the
            # reset link must stay good.
            user = identity_links.linked_user_for_subject(
                deps, issuer=mcp_oidc_issuer(), subject=user_id
            )
            # The code went to the address of this provider user. It proves who
            # owns the account only if the account has the same address.
            owner_proven = user is not None and self._has_address_of_account(
                subject=user_id, user=user
            )
        except SQLAlchemyError:
            deps.db.session.rollback()
            abort(503, description="Auth backend is unavailable right now.")

        if sign_out_only:
            if not code_accepted_cookie_matches(user_id):
                abort(
                    400,
                    description=(
                        "This page can no longer finish the reset. Request a new password reset email."
                    ),
                )
            owner_told = code_accepted_cookie_owner_told()
        else:
            if user is None:
                self._refuse_reset_of_unlinked_user(user_id=user_id)
            self._set_remote_password_with_code(user_id=user_id, code=code, password=password)
            owner_told = False

        # Before the sign-out, so that it also ends a session from a removed link.
        finished = not owner_proven or self._remove_provider_links(subject=user_id)
        notice_email = None
        try:
            if user is not None:
                # Read now: after the commit, a read would need the database again.
                notice_email = user.email
                # This takes the lock, so it comes before any write to the user. A write
                # takes a weaker lock, and raising that one can deadlock with a sign-in.
                self._sign_out_and_disconnect_apps(user=user, now=deps._utc_now())
                if owner_proven:
                    # Whoever had the old password can have linked an identity of their
                    # own, which would still sign in. An identity with the account's
                    # verified email links again at its next sign-in.
                    deps.AuthExternalSubject.query.filter(
                        deps.AuthExternalSubject.user_id == user.id,
                        deps.AuthExternalSubject.subject != user_id,
                    ).delete(synchronize_session=False)
                    # An old local password would still sign in and move to the provider.
                    user.password_hash = None
                deps._record_signon_event(
                    user_id=user.id, provider="zitadel", action=PASSWORD_RESET_ACTION
                )
                deps.db.session.commit()
        except SQLAlchemyError:
            deps.db.session.rollback()
            current_app.logger.exception("Password was reset, but the sign-out failed.")
            finished = False
        else:
            # Also when the links stayed: that failure can last, and the owner must know.
            if notice_email is not None and not owner_told:
                deps._send_password_changed_email(to_email=notice_email)
                owner_told = True
        if not finished:
            resp = no_store(
                json_error(
                    503,
                    error="sign_out_incomplete",
                    message=(
                        "Your password was changed, but we could not finish securing your "
                        "account. Try again."
                    ),
                )
            )
            set_code_accepted_cookie(resp, subject=user_id, owner_told=owner_told)
            return resp

        resp = no_store(deps._status_response("updated"))
        clear_code_accepted_cookie(resp)
        return resp

    def _remove_provider_links(self, *, subject: str) -> bool:
        """Remove the identities linked inside the provider. False when that failed.

        Whoever had the old password can have linked one on the provider's own
        page. The provider does not say which email a link has, so all of them
        go. A Google account with the account's email still signs in: Pandects
        finds the account by the email.
        """
        try:
            self.zitadel_api.delete_identity_links(user_id=subject)
        except Exception:
            current_app.logger.exception(
                "Password was reset, but the provider kept linked identities. zitadel_subject=%s",
                subject,
            )
            return False
        return True

    def _refuse_reset_of_unlinked_user(self, *, user_id: str) -> None:
        """Pandects sends reset links only for provider users that an account is linked to.

        Anyone can give their own provider user the address of someone else and
        have a code sent there, so a code for any other user must not count.
        """
        with self.deps._account_code_attempt(user_id):
            abort(400, description="This reset link is no longer valid. Request a new one.")

    def _set_remote_password_with_code(self, *, user_id: str, code: str, password: str) -> None:
        token = None
        try:
            # The service token is fetched outside the limiter, so a failure of
            # the backend's own credentials never counts against the user id.
            token = self.zitadel_api.access_token()
            with self.deps._account_code_attempt(user_id):
                _ = self.zitadel_api.request_with_token(
                    path=f"/v2/users/{user_id}/password",
                    method="POST",
                    token=token,
                    json_body={
                        "verificationCode": code,
                        "newPassword": {"password": password, "changeRequired": False},
                    },
                )
        except ProviderBusy:
            raise  # The provider did not get the code.
        except HTTPException as exc:
            if exc.code is None or exc.code < 500 or token is None:
                raise
            # The password can be the new one already, and the code is then used. No
            # browser is signed out, because nothing proved that the code was right.
            abort(
                503,
                description=(
                    "We could not confirm the change. Your password may already be the new one. "
                    "Request a new password reset email and use it to finish the reset."
                ),
            )
        except Exception:
            current_app.logger.exception("Password reset confirmation failed.")
            abort(503, description="Remote auth provider is unavailable right now.")

    def _sign_out_and_disconnect_apps(self, *, user: Any, now: datetime) -> None:
        """End every session, MCP consent, refresh token and unused MCP code. The caller commits.

        The lock waits for a sign-in or an MCP token that is under way, so the
        updates end it too. One that starts later finds the reset or the ended
        consent.

        MCP access tokens are not stored. They end by themselves within
        ``mcp_oauth_access_token_ttl_seconds``.
        """
        deps = self.deps
        user_id = identity_links.lock_user(deps, user, exclusive=True).id
        for model in (deps.AuthSession, deps.AuthOAuthUserGrant, deps.AuthOAuthRefreshToken):
            model.query.filter_by(user_id=user_id, revoked_at=None).update(
                {"revoked_at": now}, synchronize_session=False
            )
        # Consume outstanding codes using the same flag as the atomic exchange.
        deps.AuthOAuthAuthorizationCode.query.filter_by(user_id=user_id, used_at=None).update(
            {"used_at": now}, synchronize_session=False
        )

    def sign_out_everywhere(self, *, user: Any) -> None:
        deps = self.deps
        try:
            self._sign_out_and_disconnect_apps(user=user, now=deps._utc_now())
            deps._record_signon_event(
                user_id=user.id, provider="session", action=SIGN_OUT_EVERYWHERE_ACTION
            )
            deps.db.session.commit()
        except SQLAlchemyError:
            # "Signed out" must be true: the cookie stays, so the person can try again.
            deps.db.session.rollback()
            abort(503, description="Auth backend is unavailable right now.")

    def _last_password_reset(self, *, email: str) -> datetime | None:
        user = self.deps.AuthUser
        last_reset = (
            AuthSignonEvent.query.join(user, user.id == AuthSignonEvent.user_id)
            .filter(user.email == email, AuthSignonEvent.action == PASSWORD_RESET_ACTION)
            .order_by(AuthSignonEvent.id.desc())
            .first()
        )
        return None if last_reset is None else last_reset.occurred_at

    def refuse_sign_in_older_than_sign_out(self, *, user: Any, proven_since: datetime | None) -> None:
        """Lock the user, and stop if the password was reset or every browser was
        signed out after ``proven_since``, or the account was deleted.

        The caller creates the session in the same transaction. A reset or a
        sign-out that comes later waits for the lock and then ends that session.
        """
        user = identity_links.lock_user(self.deps, user)
        if is_deleted_account_email(user.email):
            abort(401, description="This account no longer exists.")
        last = last_sign_out(user_id=user.id)
        if last is None or (proven_since is not None and proven_since > last.occurred_at):
            return
        if last.action == SIGN_OUT_EVERYWHERE_ACTION:
            abort(400, description="You signed out everywhere. Please sign in again.")
        abort(400, description="Your password was reset. Please sign in again.")

    # -- account deletion -------------------------------------------------------

    def _collect_zitadel_subjects_for_user(self, *, user: Any) -> list[str]:
        links = (
            self.deps.AuthExternalSubject.query.filter_by(user_id=user.id, issuer=mcp_oidc_issuer())
            .order_by(self.deps.AuthExternalSubject.id.asc())
            .all()
        )
        return [
            link.subject
            for link in links
            if isinstance(link.subject, str) and link.subject.strip()
        ]

    def _delete_zitadel_subjects_best_effort(self, subjects: list[str]) -> None:
        # Called AFTER the local tombstone is committed. A failure here
        # leaves a Zitadel orphan but does not roll back the local-side
        # privacy guarantee — losing the local row is the part the user
        # is asking for. delete_user logs the orphan so it can be cleaned
        # up out of band.
        for subject in subjects:
            try:
                self.zitadel_api.delete_user(user_id=subject)
            except HTTPException:
                continue
            except Exception:
                current_app.logger.exception(
                    "zitadel_user_delete_failed zitadel_subject=%s", subject
                )

    def delete_account(self, *, user: Any) -> None:
        deps = self.deps
        # Capture the Zitadel subjects BEFORE the local commit. We delete
        # them from Zitadel only after the local tombstone has committed —
        # otherwise a failed local commit would leave the Zitadel account
        # gone but the local row active, producing an "I'm deleted but
        # can't sign in" state that's impossible to recover from on the
        # next attempt.
        try:
            now = deps._utc_now()
            # This takes the lock, so it comes before the links are read and before any
            # write. A write takes a weaker lock, and raising that one can deadlock with
            # a sign-in.
            self._sign_out_and_disconnect_apps(user=user, now=now)
            zitadel_subjects = self._collect_zitadel_subjects_for_user(user=user)
            deps.AuthExternalSubject.query.filter_by(user_id=user.id).delete(
                synchronize_session=False
            )
            user.email = f"deleted+{uuid.uuid4().hex}@deleted.invalid"
            user.email_verified_at = None
            user.password_hash = None
            deps.ApiKey.query.filter_by(user_id=user.id, revoked_at=None).update(
                {"revoked_at": now}, synchronize_session=False
            )
            deps.db.session.commit()
        except SQLAlchemyError:
            deps.db.session.rollback()
            abort(503, description="Auth backend is unavailable right now.")

        self._delete_zitadel_subjects_best_effort(zitadel_subjects)
