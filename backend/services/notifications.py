"""Emails that the backend sends by itself: sign-up notices, existing-account notices,
security notices, welcomes and issue reports.

Sign-up notices and issue reports go to ``admin_notification_email()``. All but
the issue reports are best effort. For issue reports the email is the only copy,
so check acceptance.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import datetime
from typing import Any, cast

from flask import current_app

from backend.core.ids import SECTION_ID_RE, UUID_RE
from backend.auth import email_runtime
from backend.extensions import db
from backend.models.main_db import (
    XML,
    Agreements,
    Sections,
    agreement_latest_xml_join_condition,
    section_latest_xml_join_condition,
)
from backend.services.filtering import agreement_is_public_eligible_expr
from backend.services.side_effects import async_task_runner

# Recipient of sign-up and issue-report notifications. Defaults to the
# maintainer address that was hardcoded here before it became configurable.
_DEFAULT_ADMIN_NOTIFICATION_EMAIL = "nmbogdan@alumni.stanford.edu"


def admin_notification_email() -> str:
    configured = os.environ.get("ADMIN_NOTIFICATION_EMAIL", "").strip()
    return configured or _DEFAULT_ADMIN_NOTIFICATION_EMAIL


def _run_in_background(send: Callable[[], None]) -> None:
    """Use the async side-effect queue when it is enabled and has room."""
    runner = async_task_runner()
    if runner is None or not runner.enqueue(send):
        send()


def send_signup_notification_email(
    *,
    new_user_email: str,
    provider: str,
    signed_up_at: datetime,
    full_name: str | None = None,
) -> None:
    """Notify the maintainer of a sign-up."""
    # One line: a name with a line break could add lines that look like ours.
    display_name = " ".join((full_name or "").split())[:200] or "Not provided"
    text = "\n".join(
        [
            "A new user just signed up on Pandects.",
            "",
            f"Full name: {display_name}",
            f"Email: {new_user_email}",
            f"Provider: {provider}",
            f"Signup date: {signed_up_at:%Y-%m-%d}",
            f"Signup time: {signed_up_at:%H:%M:%S} UTC",
        ]
    )
    recipient = admin_notification_email()

    def _send() -> None:
        email_runtime.send_resend_text_email(
            to_email=recipient,
            subject="New Pandects signup",
            text=text,
        )

    _run_in_background(_send)


def send_welcome_email(*, to_email: str, full_name: str | None = None) -> None:
    """Welcome a person whose account just got its verified email.

    The account is already open, so a failure is logged and never raised.
    """

    def _send() -> None:
        try:
            email_runtime.send_welcome_email(to_email=to_email, name=full_name)
        except Exception:
            current_app.logger.exception("Welcome email failed.")

    _run_in_background(_send)


def send_account_exists_email(*, to_email: str) -> None:
    """Tell the owner of a verified account that a sign-up used its address.

    The sign-up answer must not show whether an account exists, so a failure is
    logged and never raised.
    """

    def _send() -> None:
        try:
            email_runtime.send_account_exists_email(to_email=to_email)
        except Exception:
            current_app.logger.exception("Existing-account email failed.")

    _run_in_background(_send)


def _send_security_notice(*, to_email: str, title: str, message: str) -> None:
    """The change is already made, so a failure is logged and never raised."""

    def _send() -> None:
        try:
            email_runtime.send_security_notice_email(
                to_email=to_email, title=title, message=message
            )
        except Exception:
            current_app.logger.exception("Security notice email failed.")

    _run_in_background(_send)


def send_password_changed_email(*, to_email: str) -> None:
    _send_security_notice(
        to_email=to_email,
        title="Your password was changed",
        message=(
            "The password of your Pandects account was just changed. "
            "This signed out every browser and disconnected every AI app."
        ),
    )


def send_api_key_created_email(*, to_email: str) -> None:
    _send_security_notice(
        to_email=to_email,
        title="New API key on your account",
        message="A new API key was just created on your Pandects account.",
    )


def send_sign_in_method_added_email(*, to_email: str) -> None:
    _send_security_notice(
        to_email=to_email,
        title="New sign-in method on your account",
        message=(
            "Another sign-in was just linked to your Pandects account. "
            "It can now open your account. Resetting your password removes it."
        ),
    )


def send_flag_notification_email(
    *,
    user_email: str,
    submitted_at: datetime,
    source: str,
    agreement_uuid: str,
    section_uuid: str | None,
    message: str | None,
    request_follow_up: bool,
    issue_types: list[str],
) -> bool:
    lines = [
        "Pandects issue report",
        "",
        f"User: {user_email}",
        f"Date/time (UTC): {submitted_at.strftime('%Y-%m-%d %H:%M:%S')} UTC",
        f"Context: {source}",
        f"Agreement UUID: {agreement_uuid}",
    ]
    if section_uuid:
        lines.append(f"Section UUID: {section_uuid}")
    if issue_types:
        lines.extend(["", "Issue categories:", ", ".join(issue_types)])
    if message:
        lines.extend(["", "Report details:", message])
    else:
        lines.extend(["", "Report details: (none provided)"])
    lines.append(f"Request follow-up: {'Yes' if request_follow_up else 'No'}")
    return email_runtime.send_resend_text_email(
        to_email=admin_notification_email(),
        subject="Pandects: Issue report",
        text="\n".join(lines),
    )


def is_agreement_section_eligible(agreement_uuid: str, section_uuid: str | None) -> bool:
    """True when an issue report targets a served agreement (and section)."""
    if not UUID_RE.fullmatch(agreement_uuid):
        return False
    if section_uuid is not None and not SECTION_ID_RE.fullmatch(section_uuid):
        return False
    q = (
        db.session.query(Agreements.agreement_uuid)
        .join(XML, agreement_latest_xml_join_condition())
        .filter(
            Agreements.agreement_uuid == agreement_uuid,
            agreement_is_public_eligible_expr(cast(Any, Agreements)),
        )
    )
    if section_uuid is not None:
        q = q.join(Sections, section_latest_xml_join_condition()).filter(Sections.section_uuid == section_uuid)
    return q.first() is not None


__all__ = [
    "admin_notification_email",
    "is_agreement_section_eligible",
    "send_account_exists_email",
    "send_api_key_created_email",
    "send_sign_in_method_added_email",
    "send_flag_notification_email",
    "send_password_changed_email",
    "send_signup_notification_email",
    "send_welcome_email",
]
