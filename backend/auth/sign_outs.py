"""The last time that an account was signed out everywhere."""

from __future__ import annotations

from backend.models.auth import AuthSignonEvent

PASSWORD_RESET_ACTION = "password_reset"
SIGN_OUT_EVERYWHERE_ACTION = "logout_everywhere"


def last_sign_out(*, user_id: str) -> AuthSignonEvent | None:
    """The last password reset or "sign out everywhere" of the user."""
    return (
        AuthSignonEvent.query.filter_by(user_id=user_id)
        .filter(AuthSignonEvent.action.in_((PASSWORD_RESET_ACTION, SIGN_OUT_EVERYWHERE_ACTION)))
        .order_by(AuthSignonEvent.id.desc())
        .first()
    )
