from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import signal
import subprocess
import time
import unicodedata
import uuid
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from threading import Lock
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request

from flask import abort, current_app

from backend.core.config import SUPPORT_CONTACT_EMAIL
from backend.core.runtime_utils import (
    constant_time_equal,
    http_error_body,
    urlopen_read_bytes as _urlopen_read_bytes,
)


def is_deleted_account_email(email: object) -> bool:
    return (
        isinstance(email, str)
        and email.startswith("deleted+")
        and email.endswith("@deleted.invalid")
    )


def is_email_like(value: str) -> bool:
    if not value or value.strip() != value:
        return False
    if is_deleted_account_email(value) or any(ch.isspace() for ch in value):
        return False
    if value.count("@") != 1:
        return False
    local, domain = value.split("@", 1)
    if not local or not domain:
        return False
    if "." not in domain:
        return False
    if domain.startswith(".") or domain.endswith("."):
        return False
    return True


def normalize_email(email: str) -> str:
    return email.strip().lower()


def configured_frontend_base_url() -> str | None:
    """The web app's base URL without a trailing slash, or None when it is not set."""
    base = os.environ.get("PUBLIC_FRONTEND_BASE_URL", "").strip().rstrip("/")
    if base:
        return base
    return "http://localhost:8080" if current_app.debug else None


def frontend_base_url() -> str:
    base = configured_frontend_base_url()
    if base:
        return base
    abort(503, description="This server is not configured (missing PUBLIC_FRONTEND_BASE_URL).")


def public_api_base_url() -> str:
    base = os.environ.get("PUBLIC_API_BASE_URL", "").strip().rstrip("/")
    if base:
        return base
    if current_app.debug:
        return "http://127.0.0.1:5113"
    abort(503, description="Google auth is not configured (missing PUBLIC_API_BASE_URL).")


def resend_api_key() -> str | None:
    key = os.environ.get("RESEND_API_KEY")
    key = key.strip() if isinstance(key, str) else ""
    return key or None


def resend_from_email() -> str | None:
    sender = os.environ.get("RESEND_FROM_EMAIL")
    sender = sender.strip() if isinstance(sender, str) else ""
    if not sender:
        return None
    return sender


def resend_from_name() -> str:
    sender_name = os.environ.get("RESEND_FROM_NAME")
    sender_name = sender_name.strip() if isinstance(sender_name, str) else ""
    return sender_name or "Pandects"


def resend_sender() -> str | None:
    sender = resend_from_email()
    if sender is None:
        return None
    if "<" in sender and ">" in sender:
        return sender
    return f"{resend_from_name()} <{sender}>"


def zitadel_notification_signing_key() -> str | None:
    key = os.environ.get("AUTH_ZITADEL_NOTIFICATION_SIGNING_KEY")
    key = key.strip() if isinstance(key, str) else ""
    return key or None


def assert_zitadel_notification_signing_key_configured() -> None:
    # On Fly (production) we must have the signing key — otherwise
    # verify_zitadel_signature() rejects every incoming notification and
    # email delivery silently breaks. Fail fast at startup instead of
    # discovering this via user reports.
    from backend.auth.session_runtime import is_running_on_fly

    if not is_running_on_fly():
        return
    if zitadel_notification_signing_key() is None:
        raise RuntimeError(
            "AUTH_ZITADEL_NOTIFICATION_SIGNING_KEY is required on Fly: "
            "without it ZITADEL email notifications are rejected and "
            "verification / password-reset mails stop being delivered."
        )


def verify_zitadel_signature(*, raw_body: bytes, signature_header: str | None) -> bool:
    signing_key = zitadel_notification_signing_key()
    if signing_key is None:
        current_app.logger.warning(
            "ZITADEL notification signature verification is unavailable (missing AUTH_ZITADEL_NOTIFICATION_SIGNING_KEY)."
        )
        return False
    if not isinstance(signature_header, str) or not signature_header.strip():
        return False

    parts: dict[str, str] = {}
    for piece in signature_header.split(","):
        key, sep, value = piece.strip().partition("=")
        if not sep or not key or not value:
            continue
        parts[key] = value

    timestamp = parts.get("t")
    signature = parts.get("v1")
    if not isinstance(timestamp, str) or not isinstance(signature, str):
        return False

    try:
        timestamp_int = int(timestamp)
    except ValueError:
        return False

    max_age_raw = os.environ.get("AUTH_ZITADEL_NOTIFICATION_MAX_AGE_SECONDS", "").strip()
    try:
        max_age_seconds = int(max_age_raw) if max_age_raw else 300
    except ValueError:
        max_age_seconds = 300

    now = int(time.time())
    if abs(now - timestamp_int) > max_age_seconds:
        return False

    signed_payload = timestamp.encode("utf-8") + b"." + raw_body
    computed = hmac.new(
        signing_key.encode("utf-8"),
        signed_payload,
        hashlib.sha256,
    ).hexdigest()
    return constant_time_equal(computed, signature)


# Well under gunicorn's 60 s worker timeout, so a hung render frees its thread
# with a 503 before the worker is killed.
EMAIL_RENDER_TIMEOUT_SECONDS = 20
# One render takes about 100 MB and several seconds of the machine's only CPU.
_EMAIL_RENDER_WAIT_SECONDS = 10
_render_turn = Lock()
# The latest renders, with markers for links and names, by template and other values.
_RENDERED_EMAILS_KEPT = 32
_rendered_emails: dict[
    tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], tuple[str, str]
] = {}


def _prop_marker(name: str) -> str | None:
    """The stand-in for a value that differs in every message, or None for other props."""
    if name.endswith("_URL"):
        return f"https://email-link.invalid/{name}"
    return "EMAILNAMEMARKER" if name == "NAME" else None


def _emails_workspace_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "emails"


def render_react_email_template(
    *, template_name: str, props: dict[str, str]
) -> tuple[str, str]:
    """Return the template's (html, plain text). Adds the ``YEAR`` prop.

    Links and names differ in every message and the other values rarely do. So the
    process keeps each render with a marker in place of each of those, and starts
    Node only once.
    """
    props = {**props, "YEAR": str(datetime.now(timezone.utc).year)}
    markers = {name: marker for name in props if (marker := _prop_marker(name)) is not None}
    fixed = {name: value for name, value in props.items() if name not in markers}
    key = (template_name, tuple(sorted(markers)), tuple(sorted(fixed.items())))
    rendered = _rendered_emails.get(key)
    if rendered is None:
        if not _render_turn.acquire(timeout=_EMAIL_RENDER_WAIT_SECONDS):
            abort(503, description="Email rendering is busy right now.")
        try:
            rendered = _rendered_emails.get(key)
            if rendered is None:
                rendered = _run_email_render(template_name, {**fixed, **markers})
                missing = [
                    name
                    for name, marker in markers.items()
                    if any(marker not in part for part in rendered)
                ]
                if missing:
                    # The template does not use the prop, so its button would lead nowhere.
                    current_app.logger.error(
                        "Email template %s does not show %s.", template_name, ", ".join(missing)
                    )
                    abort(503, description="Email rendering is unavailable right now.")
                while len(_rendered_emails) >= _RENDERED_EMAILS_KEPT:
                    del _rendered_emails[next(iter(_rendered_emails))]
                _rendered_emails[key] = rendered
        finally:
            _render_turn.release()
    html, text = rendered
    for name, marker in markers.items():
        # React writes the same five characters as entities.
        html = html.replace(marker, escape(props[name], quote=True))
        text = text.replace(marker, props[name])
    return html, text


def _run_email_render(template_name: str, props: dict[str, str]) -> tuple[str, str]:
    emails_dir = _emails_workspace_dir()
    tsx_bin = emails_dir / "node_modules" / ".bin" / "tsx"
    script_path = emails_dir / "scripts" / "render-template.ts"
    if not tsx_bin.exists() or not script_path.exists():
        abort(503, description="Email rendering is not configured on this server.")

    try:
        # tsx starts node, which starts an esbuild service. A new session puts
        # them all in one process group, so a timeout can kill every one.
        proc = subprocess.Popen(
            [str(tsx_bin), str(script_path), template_name],
            cwd=str(emails_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError:
        current_app.logger.exception("React Email render failed to start.")
        abort(503, description="Email rendering is unavailable right now.")

    try:
        stdout, stderr = proc.communicate(
            input=json.dumps(props), timeout=EMAIL_RENDER_TIMEOUT_SECONDS
        )
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _ = proc.communicate()
        current_app.logger.error(
            "React Email render timed out after %ss for %s.",
            EMAIL_RENDER_TIMEOUT_SECONDS,
            template_name,
        )
        abort(503, description="Email rendering is unavailable right now.")

    if proc.returncode != 0:
        current_app.logger.error(
            "React Email render failed for %s: %s",
            template_name,
            stderr.strip(),
        )
        abort(503, description="Email rendering is unavailable right now.")
    try:
        rendered = json.loads(stdout)
    except ValueError:
        rendered = None
    html = rendered.get("html") if isinstance(rendered, dict) else None
    text = rendered.get("text") if isinstance(rendered, dict) else None
    if not isinstance(html, str) or not html.strip() or not isinstance(text, str):
        current_app.logger.error("React Email render for %s returned unexpected output.", template_name)
        abort(503, description="Email rendering is unavailable right now.")
    return html.strip(), text.strip()


# Together with a render these stay under gunicorn's 60 s worker timeout.
_RESEND_TIMEOUT_SECONDS = 15
_RESEND_RETRY_TIMEOUT_SECONDS = 5
_RESEND_RETRY_WAIT_SECONDS = 1.0


def _send_resend_email(
    *,
    to_email: str,
    subject: str,
    text: str | None = None,
    html: str | None = None,
    reply_to: str | None = None,
    scheduled_at: str | None = None,
    idempotency_key: str | None = None,
    retry: bool = False,
    raise_on_error: bool,
) -> bool:
    """Return whether the provider accepted the message. Background sends may ignore it.

    Resend sends one message for each ``idempotency_key``, so a second try after a
    lost answer makes no second copy. Without a key, each call is its own message.
    ``retry`` is for background sends, which nobody else repeats.
    """
    api_key = resend_api_key()
    sender = resend_sender()
    if api_key is None or sender is None:
        current_app.logger.warning(
            "Email send skipped (missing RESEND_API_KEY/RESEND_FROM_EMAIL)."
        )
        return False

    message_key = idempotency_key or uuid.uuid4().hex
    payload: dict[str, object] = {
        "from": sender,
        "to": [to_email],
        "subject": subject,
        "headers": {"X-Entity-Ref-ID": message_key},
    }
    if isinstance(reply_to, str) and reply_to.strip():
        payload["reply_to"] = [reply_to]
    if isinstance(scheduled_at, str) and scheduled_at.strip():
        payload["scheduled_at"] = scheduled_at
    if isinstance(text, str) and text.strip():
        payload["text"] = text
    if isinstance(html, str) and html.strip():
        payload["html"] = html

    body = json.dumps(payload).encode("utf-8")
    req = Request(
        "https://api.resend.com/emails",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Idempotency-Key": message_key,
            "User-Agent": "PandectsBackend/1.0 (+https://pandects.org)",
        },
        method="POST",
    )
    try:
        try:
            _ = _urlopen_read_bytes(req, timeout=_RESEND_TIMEOUT_SECONDS)
        except (OSError, HTTPException) as e:
            # An HTTPError is an OSError. Other 4xx answers would be the same again.
            if not retry or (isinstance(e, HTTPError) and e.code != 429 and e.code < 500):
                raise
            current_app.logger.warning("Resend email delivery failed, trying again: %s", e)
            time.sleep(_RESEND_RETRY_WAIT_SECONDS)
            _ = _urlopen_read_bytes(req, timeout=_RESEND_RETRY_TIMEOUT_SECONDS)
        return True
    except HTTPError as e:
        current_app.logger.error(
            "Resend email delivery failed (HTTP %s): %s", e.code, http_error_body(e)
        )
        if raise_on_error:
            raise
    except (OSError, HTTPException) as e:
        current_app.logger.error("Resend email delivery failed (network error): %s", e)
        if raise_on_error:
            raise
    return False


def send_resend_text_email(
    *,
    to_email: str,
    subject: str,
    text: str,
    reply_to: str | None = None,
    retry: bool = False,
) -> bool:
    return _send_resend_email(
        to_email=to_email,
        subject=subject,
        text=text,
        reply_to=reply_to,
        retry=retry,
        raise_on_error=False,
    )


def send_resend_html_email(
    *,
    to_email: str,
    subject: str,
    html: str,
    text: str | None = None,
    scheduled_at: str | None = None,
    idempotency_key: str | None = None,
    retry: bool = False,
) -> bool:
    """Send an email whose replies go to the support address. Raises when it fails,
    and returns False when this server has no Resend settings."""
    return _send_resend_email(
        to_email=to_email,
        subject=subject,
        html=html,
        text=text,
        reply_to=SUPPORT_CONTACT_EMAIL,
        scheduled_at=scheduled_at,
        idempotency_key=idempotency_key,
        retry=retry,
        raise_on_error=True,
    )


def send_pandects_auth_email(*, notification_type: str, to_email: str, action_url: str) -> None:
    if notification_type == "verify-email":
        subject = "Verify your email"
        url_prop = "VERIFY_URL"
    elif notification_type == "reset-password":
        subject = "Reset your password"
        url_prop = "RESET_URL"
    else:
        abort(400, description="Unsupported auth email notification.")

    html, text = render_react_email_template(
        template_name=notification_type, props={url_prop: action_url}
    )
    # The link holds a one-time code, so a repeated notification is the same message.
    message = "\n".join((notification_type, to_email, action_url))
    if not send_resend_html_email(
        to_email=to_email,
        subject=subject,
        html=html,
        text=text,
        idempotency_key=hashlib.sha256(message.encode("utf-8")).hexdigest(),
    ):
        abort(503, description="Email delivery is not configured on this server.")


def send_account_exists_email(*, to_email: str) -> None:
    """Tell the owner of a verified account that a sign-up used its address."""
    site = frontend_base_url()
    html, text = render_react_email_template(
        template_name="account-exists",
        props={"LOGIN_URL": f"{site}/login", "RESET_URL": f"{site}/reset-password"},
    )
    send_resend_html_email(
        to_email=to_email, subject="You already have an account", html=html, text=text, retry=True
    )


def send_security_notice_email(*, to_email: str, title: str, message: str) -> None:
    """Tell the owner of an account about a change that an intruder would make."""
    html, text = render_react_email_template(
        template_name="security-notice",
        props={
            "TITLE": title,
            "MESSAGE": message,
            "RESET_URL": f"{frontend_base_url()}/reset-password",
        },
    )
    send_resend_html_email(to_email=to_email, subject=title, html=html, text=text, retry=True)


_WELCOME_DELAY_MINUTES = 7
_MAX_GREETING_NAME_LENGTH = 40


# Apostrophes, hyphens, middle dots, and the two joiners of Persian and Indic text.
_NAME_JOINERS = "'\u2018\u2019-\u2010\u2011\u00b7\u30fb\u200c\u200d"
# A degree such as LL.M. or Ph.D. has one letter on a side of each dot.
_ADDRESS = re.compile(r"[@/:]|[^\W_]{2}[.\u3002\uff0e\uff61][^\W_]{2}")


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LM"


def _is_first_name(word: str) -> bool:
    """Letters, with joiners between them. A dot only ends the word or an initial."""
    core = word.rstrip(".,")
    if "." in core and any(len(part) != 1 for part in core.split(".")):
        return False
    if not core or not _is_letter(core[-1]) or core[0] in "\u200c\u200d":
        return False
    return all(_is_letter(ch) or ch == "." or ch in _NAME_JOINERS for ch in core)


def _greeting_name(full_name: str | None) -> str | None:
    """The first name, or None when the text is no plain name, such as a web address.

    Anyone can type any text as a name at sign-up. The email prints only the first
    word, so the other words, such as a degree or a nickname, need no strict check.
    """
    words = full_name.split() if full_name else []
    if not words or len(words[0]) > _MAX_GREETING_NAME_LENGTH or not _is_first_name(words[0]):
        return None
    return None if any(_ADDRESS.search(word) for word in words) else words[0].rstrip(",")


def send_welcome_email(*, to_email: str, name: str | None) -> None:
    display_name = _greeting_name(name) or "there"
    html, text = render_react_email_template(
        template_name="welcome",
        props={"NAME": display_name},
    )
    scheduled_at = (
        datetime.now(timezone.utc) + timedelta(minutes=_WELCOME_DELAY_MINUTES)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    send_resend_html_email(
        to_email=to_email,
        subject="Thanks for trying Pandects",
        html=html,
        text=text,
        scheduled_at=scheduled_at,
        retry=True,
    )
