"""Shared SEC request settings."""

import os
from typing import Final

SEC_CONTACT_EMAIL_ENV: Final[str] = "SEC_CONTACT_EMAIL"


def sec_user_agent() -> str:
    """The User-Agent that SEC EDGAR requires: a name and a contact email.

    Reads SEC_CONTACT_EMAIL. Call it before the first request, so a missing
    setting stops the job before anything is sent to sec.gov.
    """
    email = os.environ.get(SEC_CONTACT_EMAIL_ENV, "").strip()
    if not email:
        raise RuntimeError(
            f"{SEC_CONTACT_EMAIL_ENV} is not set. SEC EDGAR requires a contact email in the "
            + f"User-Agent of every request. Set {SEC_CONTACT_EMAIL_ENV} in etl/.env or the "
            + "environment to the email the SEC may contact about this traffic."
        )
    if "@" not in email or any(ch.isspace() for ch in email):
        raise RuntimeError(f"{SEC_CONTACT_EMAIL_ENV} must be one email address.")
    return f"Pandects {email}"
