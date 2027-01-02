"""Refuse a new password that is in a known data leak.

People reuse passwords, and attackers try leaked ones first. Have I Been Pwned
lists leaked passwords. It gets only the first five characters of the SHA-1 hash
and answers with every hash that starts with them, so it never learns the
password.
"""

from __future__ import annotations

import os
from hashlib import sha1
from urllib.error import URLError
from urllib.request import Request

from flask import abort, current_app

from backend.auth.session_runtime import is_running_on_fly
from backend.core.runtime_utils import urlopen_read_bytes

_RANGE_URL = "https://api.pwnedpasswords.com/range/"
_PREFIX_LENGTH = 5
_TIMEOUT_SECONDS = 2
_MESSAGE = "This password was in a data leak at another site. Choose a different one."


def _check_enabled() -> bool:
    raw = os.environ.get("LEAKED_PASSWORD_CHECK_ENABLED", "").strip()
    return raw == "1" or (raw != "0" and is_running_on_fly())


def _is_leaked(password: str) -> bool:
    # The list is keyed by SHA-1. This hash is never stored.
    digest = sha1(
        password.encode("utf-8", "surrogatepass"), usedforsecurity=False
    ).hexdigest().upper()
    request = Request(
        _RANGE_URL + digest[:_PREFIX_LENGTH],
        # Padding hides the size of the answer. The added lines have a count of 0.
        headers={"Add-Padding": "true", "User-Agent": "pandects-api/1.0"},
    )
    answer = urlopen_read_bytes(request, timeout=_TIMEOUT_SECONDS).decode("ascii", "replace")
    for line in answer.splitlines():
        suffix, _, count = line.strip().partition(":")
        if suffix.upper() == digest[_PREFIX_LENGTH:]:
            return count.strip() != "0"
    return False


def refuse_leaked_password(password: str) -> None:
    """Stop with 400 if ``password`` is in a known leak.

    When the list cannot be reached, the password is accepted. A sign-up or a
    reset must not depend on another company's uptime.
    """
    if not _check_enabled():
        return
    try:
        leaked = _is_leaked(password)
    except URLError as exc:
        # The URL holds a part of the hash, so it stays out of the log.
        current_app.logger.warning("leaked_password_check_failed error=%s", type(exc).__name__)
        return
    if leaked:
        abort(400, description=_MESSAGE)
