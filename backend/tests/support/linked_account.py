"""A pending account that is linked to a provider user, for tests with a small fake provider."""

from __future__ import annotations

from urllib.parse import urlparse


def link_pending_account(user_id: str, *, issuer: str) -> None:
    """Make the account ``<user_id>@example.com``. Call this in an app context."""
    from backend.extensions import db
    from backend.models.auth import AuthExternalSubject, AuthUser

    user = AuthUser()
    user.email = f"{user_id}@example.com"
    db.session.add(user)
    db.session.flush()
    link = AuthExternalSubject()
    link.user_id, link.issuer, link.subject = user.id, issuer, user_id
    db.session.add(link)
    db.session.commit()


def user_lookup_answer(url: str) -> dict[str, object] | None:
    """The provider's answer for a read of one user, or None for any other address."""
    path = urlparse(url).path
    user_id = path.removeprefix("/v2/users/")
    if user_id == path or "/" in user_id:
        return None
    return {
        "user": {
            "human": {"profile": {}, "email": {"email": f"{user_id}@example.com", "isVerified": True}}
        }
    }
