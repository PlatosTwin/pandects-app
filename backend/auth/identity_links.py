"""Linking external (Zitadel / OIDC) identities to local auth users.

Functions take the explicit ``AuthDeps``; ``backend/routes/auth`` binds them
once per app. Also holds the pure parsers for Zitadel notification webhooks.
"""

from __future__ import annotations

from typing import Any, cast

from flask import abort

from backend.auth.email_runtime import is_deleted_account_email
from backend.auth.legal_runtime import forget_legal_acceptances
from backend.core.deps import AuthDeps
from backend.core.runtime_utils import utc_isoformat


def _first_dict(obj: object, *keys: str) -> dict[str, object] | None:
    if not isinstance(obj, dict):
        return None
    mapping = cast(dict[str, object], obj)
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, dict):
            return cast(dict[str, object], value)
    return None


def _first_string(obj: object, *keys: str) -> str | None:
    if not isinstance(obj, dict):
        return None
    mapping = cast(dict[str, object], obj)
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def parse_auth_notification(
    payload: dict[str, object], *, site_url: str
) -> tuple[str, str, str] | None:
    """Zitadel email notification -> ``(kind, recipient, action_url)``.

    ``kind`` is ``"verify-email"`` or ``"reset-password"``; anything else is
    not ours to deliver and yields None. So does a link that is not on
    ``site_url``: Zitadel lets a user have a code for any address sent in a link
    of their choice, and Pandects must not send such a link in its own email.
    """
    template_data = _first_dict(payload, "templateData", "template_data")
    context_info = _first_dict(payload, "contextInfo", "context_info")

    action_url = _first_string(template_data, "url", "link")
    recipient = _first_string(
        payload,
        "recipientEmail",
        "recipient_email",
        "recipient",
    ) or _first_string(context_info, "recipientEmailAddress", "recipient_email_address")

    if action_url is None or recipient is None:
        return None
    if action_url.startswith(f"{site_url}/verify-email?"):
        return ("verify-email", recipient, action_url)
    if action_url.startswith(f"{site_url}/reset-password/confirm?"):
        return ("reset-password", recipient, action_url)
    return None


def full_name_from_parts(*parts: object) -> str | None:
    full_name = " ".join(part.strip() for part in parts if isinstance(part, str) and part.strip())
    return full_name or None


def external_link_payload(*, link: Any, provider_name: str) -> dict[str, object]:
    return {
        "id": link.id,
        "provider": provider_name,
        "issuer": link.issuer,
        "subject": link.subject,
        "created_at": utc_isoformat(link.created_at),
    }


def local_user_by_email(deps: AuthDeps, *, email: str) -> Any:
    return deps.AuthUser.query.filter_by(email=email).first()


def linked_user_for_subject(deps: AuthDeps, *, issuer: str, subject: str) -> Any:
    existing_link = deps.AuthExternalSubject.query.filter_by(
        issuer=issuer,
        subject=subject,
    ).first()
    if existing_link is None:
        return None
    return deps.db.session.get(deps.AuthUser, existing_link.user_id)


def link_external_identity_for_user(
    deps: AuthDeps, *, user: Any, provider_name: str, external_identity: Any
) -> tuple[str, Any, int]:
    """Attach an external identity to ``user``: ``(status, link, http_status)``.

    409 when the identity already belongs to a different account. The caller
    holds the lock on ``user``, so a password reset cannot miss the new link.
    The owner gets an email: the identity opens the account from now on.
    """
    existing = deps.AuthExternalSubject.query.filter_by(
        issuer=external_identity.issuer,
        subject=external_identity.subject,
    ).first()
    if existing is not None:
        if existing.user_id != user.id:
            abort(409, description="External identity is already linked to another account.")
        return ("already_linked", existing, 200)

    link = deps.AuthExternalSubject(
        user_id=user.id,
        issuer=external_identity.issuer,
        subject=external_identity.subject,
    )
    deps.db.session.add(link)
    deps._record_signon_event(user_id=user.id, provider=provider_name, action="link")
    owner_email = user.email
    deps.db.session.commit()
    deps._send_sign_in_method_added_email(to_email=owner_email)
    return ("linked", link, 201)


def external_identity_verified_email(deps: AuthDeps, external_identity: Any) -> str | None:
    """The identity's email when the provider marked it verified, else None."""
    claims = cast(object, getattr(external_identity, "claims", None))
    if not isinstance(claims, dict):
        return None
    claims_map = cast(dict[str, object], claims)
    email = claims_map.get("email")
    if not isinstance(email, str) or not email.strip():
        return None
    if claims_map.get("email_verified") is not True:
        return None
    normalized = deps._normalize_email(email)
    if not deps._is_email_like(normalized):
        return None
    return normalized


# How long a request waits for another request on the same account. The holder
# can be waiting for the identity provider, and each waiting request takes one
# of the few server threads.
_LOCK_WAIT_SECONDS = 5


def lock_user(deps: AuthDeps, user: Any, *, exclusive: bool = False) -> Any:
    """Re-read ``user`` and hold its row until the transaction ends.

    Requests that replace the provider user of a pending account, that create a
    session or an MCP token, or that end them all take this lock. They run one
    after the other, so none acts on what another changed. ``exclusive`` also
    waits for every insert that points at the user and is not committed yet.
    SQLite ignores the lock.

    On PostgreSQL a request that waits longer than ``_LOCK_WAIT_SECONDS`` gets
    a database error, which the routes answer with a 503. A password reset and
    an account deletion (``exclusive``) wait longer, up to the limit for the whole
    connection in ``core/config.py``: a sign-in in flight should not stop them.
    """
    connection = deps.db.session.connection(bind_arguments={"mapper": deps.AuthUser})
    limited = not exclusive and connection.dialect.name == "postgresql"
    if limited:
        _ = connection.exec_driver_sql(f"SET LOCAL lock_timeout = '{_LOCK_WAIT_SECONDS}s'")
    locked = (
        deps.AuthUser.query.filter_by(id=user.id)
        .populate_existing()
        .with_for_update(key_share=not exclusive)
        .one()
    )
    if limited:
        # The limit is for this row only, not for the writes that follow.
        _ = connection.exec_driver_sql("SET LOCAL lock_timeout = DEFAULT")
    return locked


def _open_pending_account(
    deps: AuthDeps, *, user: Any, external_identity: Any, email_proven: bool, signed_up_here: bool
) -> None:
    """Mark a pending account verified, and end every earlier way into it.

    Anyone can start a sign-up with any email, so an earlier password or
    provider user can belong to someone else. So can an acceptance of the terms,
    unless ``signed_up_here`` says that this browser gave it.
    """
    if not email_proven:
        abort(400, description="Verify your email before signing in.")
    if external_identity_verified_email(deps, external_identity) != user.email:
        abort(400, description="The verified email does not match this account. Please sign up again.")
    user.email_verified_at = deps._utc_now()
    user.password_hash = None
    if not signed_up_here:
        forget_legal_acceptances(user_id=user.id)
    _ = deps.AuthExternalSubject.query.filter(
        deps.AuthExternalSubject.user_id == user.id,
        deps.AuthExternalSubject.issuer == external_identity.issuer,
        deps.AuthExternalSubject.subject != external_identity.subject,
    ).delete(synchronize_session=False)


def resolve_user_from_external_identity(
    deps: AuthDeps,
    *,
    external_identity: Any,
    email_proven: bool = False,
    signed_up_here: bool = False,
) -> tuple[str, Any, bool, bool]:
    """Find or create the local user for an external identity.

    Returns ``(action, user, opened, added_method)``.

    ``action`` is ``"login"`` or ``"register"``. ``opened`` says that the
    account got its verified email in this request, which happens once. Adds
    the subject link when missing; the caller commits. ``added_method`` says that
    the account was open already and had another sign-in. ``email_proven`` says
    that this request proved who owns the email (an emailed code, or Google).
    Only then does a pending account open. A password check does not prove it.
    ``signed_up_here`` says that this browser sent the sign-up that it opens.
    """
    existing_link = deps.AuthExternalSubject.query.filter_by(
        issuer=external_identity.issuer,
        subject=external_identity.subject,
    ).first()
    if existing_link is not None:
        user = deps.db.session.get(deps.AuthUser, existing_link.user_id)
        if user is None or is_deleted_account_email(user.email):
            abort(401, description="Linked account no longer exists.")
        opened = user.email_verified_at is None
        if opened:
            _open_pending_account(
                deps,
                user=user,
                external_identity=external_identity,
                email_proven=email_proven,
                signed_up_here=signed_up_here,
            )
        return ("login", user, opened, False)

    email = external_identity_verified_email(deps, external_identity)
    if email is None:
        abort(400, description="Auth provider did not return a verified email address.")

    user = deps.AuthUser.query.filter_by(email=email).first()
    action = "login"
    opened = user is None or user.email_verified_at is None
    if user is None:
        user = deps.AuthUser(
            email=email,
            password_hash=None,
            email_verified_at=deps._utc_now(),
        )
        deps.db.session.add(user)
        deps.db.session.flush()
        action = "register"
    elif user.email_verified_at is None:
        _open_pending_account(
            deps,
            user=user,
            external_identity=external_identity,
            email_proven=email_proven,
            signed_up_here=signed_up_here,
        )

    # No account has a link to this identity: the query at the top found none.
    added_method = (
        not opened
        and deps.AuthExternalSubject.query.filter_by(
            user_id=user.id, issuer=external_identity.issuer
        ).first()
        is not None
    )
    deps.db.session.add(
        deps.AuthExternalSubject(
            user_id=user.id,
            issuer=external_identity.issuer,
            subject=external_identity.subject,
        )
    )
    return (action, user, opened, added_method)


__all__ = [
    "external_identity_verified_email",
    "external_link_payload",
    "full_name_from_parts",
    "link_external_identity_for_user",
    "linked_user_for_subject",
    "local_user_by_email",
    "lock_user",
    "parse_auth_notification",
    "resolve_user_from_external_identity",
]
