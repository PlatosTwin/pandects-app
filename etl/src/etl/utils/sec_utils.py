"""Shared SEC request settings."""

import os
from typing import Final

SEC_CONTACT_EMAIL_ENV: Final[str] = "SEC_CONTACT_EMAIL"
_FORBIDDEN_CHARS: Final[frozenset[str]] = frozenset(',;<>"')


class SecContactMissing(RuntimeError):
    """SEC_CONTACT_EMAIL is missing or is not one plain email address."""


def _is_one_address(value: str) -> bool:
    if not value.isascii() or not value.isprintable():
        return False
    if any(ch.isspace() or ch in _FORBIDDEN_CHARS for ch in value):
        return False
    if value.count("@") != 1:
        return False
    local, domain = value.split("@")
    return bool(local) and "." in domain.strip(".")


def sec_user_agent() -> str:
    """The User-Agent that SEC EDGAR requires: a name and a contact email.

    Reads SEC_CONTACT_EMAIL. Call it before the first request, so a missing
    setting stops the job before anything is sent to sec.gov.
    """
    email = os.environ.get(SEC_CONTACT_EMAIL_ENV, "").strip()
    if not email:
        raise SecContactMissing(
            f"{SEC_CONTACT_EMAIL_ENV} is not set. SEC EDGAR requires a contact email in the "
            + f"User-Agent of every request. Set {SEC_CONTACT_EMAIL_ENV} in the environment "
            + "(for example in etl/.env for tools that load it) to the email the SEC may "
            + "contact about this traffic."
        )
    if not _is_one_address(email):
        raise SecContactMissing(
            f"{SEC_CONTACT_EMAIL_ENV} must be one plain email address (ASCII, one @, "
            + 'a domain with a dot, no spaces and none of , ; < > ").'
        )
    return f"Pandects {email}"
