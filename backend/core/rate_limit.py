"""In-process rate limiting for the ``/v1`` routes and ``/mcp``.

Three layers, all fixed one-minute windows held in process memory:

- a per-caller bucket keyed by access tier (API key, user, or anonymous IP);
  paginated search reads get their own higher-ceiling bucket, and so do the
  reads that a visit to a page makes, and a member's saved work and changes;
- per-endpoint, per-IP limits for abuse-prone POSTs (sign-up, login, ...);
- a per-account failure throttle with a back-off window, for password login
  (keyed on the email) and for the emailed-code confirm endpoints (keyed on
  the identity-provider user id); requests that can send a verification or a
  password reset email use the same throttle, keyed on the email.

``/mcp`` has a limit per account, counted once the token is known
(``count_mcp_request``), and a limit per IP address on tokens that Pandects did
not issue and that fail (``external_token_wait``).

Where a limit is for an IP address, an IPv6 caller counts by its /64 network
(see ``caller_address``). Where it is for an email, one caller reaches a low
limit of its own, and all callers together reach a higher one, so one person
cannot lock another out.

Counts are local to each process: on a horizontally scaled deployment the
effective limit is N times the per-process threshold. A password reset ends the
sign-in back-off of its account in every process, because each one compares its
last failure with the time of the reset in the auth database.

CORS preflights are not counted (see ``answer_cors_preflight``).
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import os
import re
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Lock

from flask import Response, abort, current_app, g, has_request_context, request
from werkzeug.exceptions import HTTPException

from backend.auth.session_runtime import AccessContext, request_ip_address
from backend.core.errors import json_error, remote_error_id

RATE_LIMIT_WINDOW_SECONDS = 60.0
RATE_LIMIT_MAX_KEYS = int(os.environ.get("RATE_LIMIT_MAX_KEYS", "50000"))
RATE_LIMIT_PRUNE_INTERVAL_SECONDS = float(
    os.environ.get("RATE_LIMIT_PRUNE_INTERVAL_SECONDS", "30")
)

rate_limit_lock = Lock()
rate_limit_state: dict[str, dict[str, float | int]] = {}
endpoint_rate_limit_state: dict[str, dict[str, float | int]] = {}
# Read and written by prune_rate_limit_state; tests reset it through this module.
rate_limit_last_prune_at = 0.0

# Read-only search endpoints are paginated, so a single user session legitimately
# fans out into many GETs. Give those reads their own higher-ceiling bucket
# (separate key prefix) so deep pagination is not throttled by — and does not
# starve — the general per-tier limit shared by all other /v1 traffic.
SEARCH_READ_RATE_LIMIT_PATHS = frozenset(
    {
        "/v1/sections",
        "/v1/search/agreements",
        "/v1/tax-clauses",
    }
)
SEARCH_READ_RATE_LIMITS_BY_TIER = {
    "anonymous": 300,
    "user": 600,
    "api_key": 1200,
}
# A visit to a page makes several of these cheap reads, and signed-out people in
# a class or an office share one address. 40 of them who each open the front page
# and then an agreement in a new tab make 240. None returns agreement text. No
# caller's general limit is higher, so a key or an account gets at least as many.
PAGE_READ_RATE_LIMIT_PATHS = frozenset(
    {
        "/v1/agreement-trends",
        "/v1/agreements-deal-types-summary",
        "/v1/agreements-status-summary",
        "/v1/agreements-summary",
        "/v1/auth/me",
        "/v1/changelog",
        "/v1/counsel-leaderboards",
        "/v1/dumps",
        "/v1/taxonomy",
        "/v1/taxonomy/counts",
        "/v1/taxonomy/tax-clauses",
        "/v1/taxonomy/tax-clauses/counts",
    }
)
PAGE_READ_RATE_LIMIT = 300
# The reader makes one of each for an agreement. Each kind has its own bucket at
# the caller's general limit, so an address can open 60 agreements a minute. That
# is as many of these texts as when all reads shared one bucket.
READER_READ_PATTERN = re.compile(r"/v1/agreements/[^/]+(/sections|/reader-index)?")
# The web server asks for these when it builds a page, so every visitor's
# request comes from its one address. It keeps the answers for a while.
AGREEMENT_PAGES_PATH = "/v1/agreement-pages"
AGREEMENT_PAGES_RATE_LIMIT = 300

# An agreement's page makes about 4 reads of what a member saved, and the press of
# a star makes one more. They must not use up the general limit.
SAVED_READ_PREFIX = "/v1/me/"
SAVED_READ_RATE_LIMIT = 300
# Sent as POST because of their size. Every other request of a member that is not
# a read counts as a change.
READ_BY_POST_PATHS = frozenset(
    {
        "/v1/me/favorites/agreement-metadata",
        "/v1/me/favorites/section-details",
    }
)

PAGE_VIEWS_PATH = "/v1/page-views"
ENDPOINT_RATE_LIMITS: dict[tuple[str, str], int] = {
    ("POST", PAGE_VIEWS_PATH): 60,
    ("POST", "/v1/auth/flag-inaccurate"): 10,
    ("POST", "/v1/auth/signup/password"): 5,
    ("POST", "/v1/auth/login/password"): 10,
    ("POST", "/v1/auth/password-reset/request"): 3,
    ("POST", "/v1/auth/password-reset/confirm"): 10,
    ("POST", "/v1/auth/email/verify/confirm"): 10,
    ("POST", "/v1/auth/email/verify/resend"): 5,
    ("POST", "/v1/auth/zitadel/finalize"): 10,
    ("POST", "/v1/auth/oauth/register"): 10,
}

# Per account, over all its MCP apps. The search tools have lower limits of their
# own (backend/mcp/tools/handlers/common.py).
MCP_RATE_LIMIT = 300
# A token that Pandects did not issue can take a call to the identity provider, so
# an address gets only this many wrong ones a minute. Apps of many people share
# the address of their vendor, so neither a good token nor one from Pandects counts.
EXTERNAL_TOKEN_FAILURE_LIMIT = 30

# Per-account failure throttle. Layers on top of the per-IP endpoint limit so
# an attacker can't spread guesses across many IPs against one account.
# Password login keys on SHA-256(email), so plaintext addresses never sit in
# process memory or logs. The code-confirm endpoints (email verification,
# password reset) key on "code:<user id>". Requests that can send a
# verification email key on "mail:<SHA-256(email)>", and those for a password
# reset email on "reset:<SHA-256(email)>". All but the codes count with and
# without the caller's IP. All share the same state, window and back-off.
account_login_failure_lock = Lock()
account_login_failure_state: dict[str, dict[str, float | int]] = {}
ACCOUNT_LOGIN_FAILURE_WINDOW_SECONDS = 15 * 60
ACCOUNT_LOGIN_FAILURE_LIMIT = 8
# One caller gets the limit above for an email. This cap bounds the mail that
# many callers together can send to it. It is higher, so that one caller cannot
# block another person's sign-up.
VERIFICATION_MAIL_LIMIT_PER_EMAIL = 24
# The same for failed sign-ins. With one limit for all callers, anyone could
# keep the owner out with 8 wrong passwords every 15 minutes.
ACCOUNT_LOGIN_FAILURE_LIMIT_ALL_CALLERS = 24
PASSWORD_RESET_MAIL_LIMIT = 5
PASSWORD_RESET_MAIL_LIMIT_PER_EMAIL = 12
ACCOUNT_LOGIN_BACKOFF_SECONDS = 15 * 60
ACCOUNT_LOGIN_STATE_MAX_KEYS = int(os.environ.get("ACCOUNT_LOGIN_STATE_MAX_KEYS", "50000"))

# ZITADEL answers to a code check that mean "this code or this user id is
# wrong". Wrong code: InvalidArgument (CODE-woT0xc, COMMAND-eis9R). Expired
# code: FailedPrecondition (CODE-QvUQ4P). Unknown user: NotFound (COMMAND-ieJ2e,
# email verify) or FailedPrecondition (COMMAND-G8dh3, set password). ZITADEL's
# HTTP layer sends InvalidArgument and FailedPrecondition as 400 and NotFound
# as 404. 401, 403 and 429 are about the backend's own access and never count.
CODE_FAILURE_STATUSES = frozenset({400, 404})
# Errors ZITADEL raises only after it accepted the code: the new password fails
# the complexity policy, or equals the old one. They are not a wrong code.
CODE_ACCEPTED_ERROR_IDS = frozenset(
    {
        "DOMAIN-HuJf6",
        "DOMAIN-co3Xw",
        "DOMAIN-VoaRj",
        "DOMAIN-ZBv4H",
        "DOMAIN-ZDLwA",
        "COMMAND-Aesh5",
    }
)


def _whole_seconds(wait: float) -> int:
    """Round up: a client that waits exactly Retry-After seconds must get through."""
    return math.ceil(wait)


def _abort_rate_limited(message: str, *, retry_after: int) -> None:
    abort(
        json_error(
            429,
            error="rate_limited",
            message=message,
            headers={"Retry-After": str(retry_after)},
        )
    )


def answer_cors_preflight() -> Response | None:
    """before_request hook: answer a CORS preflight and skip the other hooks.

    A preflight carries no cookie, so it would count as a signed-out request
    from the address, and people who share the address could lose signed-in
    saves. The answer needs no lookup of any kind, so a flood of preflights
    costs less than counting them. Every other OPTIONS request is counted.
    """
    if (
        request.method != "OPTIONS"
        or not request.path.startswith("/v1/")
        or request.routing_exception is not None
        or "Origin" not in request.headers
        or "Access-Control-Request-Method" not in request.headers
    ):
        return None
    # The after_request usage hook reads the caller. Do not look one up for it.
    g.access_ctx = AccessContext(tier="anonymous")
    return current_app.make_default_options_response()


def caller_address() -> str:
    """The network address that per-IP limits count.

    One IPv6 customer holds at least a /64 network and can send each request
    from a new address in it, so the whole /64 counts as one caller.
    """
    raw = request_ip_address() if has_request_context() else None
    if not raw:
        return "unknown"
    try:
        address = ipaddress.ip_address(raw)
    except ValueError:
        return raw
    if isinstance(address, ipaddress.IPv4Address):
        return str(address)
    if address.ipv4_mapped is not None:
        return str(address.ipv4_mapped)
    return str(ipaddress.ip_network((int(address), 64), strict=False))


def rate_limit_key(ctx: AccessContext) -> tuple[str, int]:
    # An account can make any number of keys, so they share one limit.
    if ctx.tier == "api_key" and (ctx.user_id or ctx.api_key_id):
        return f"api_key:{ctx.user_id or ctx.api_key_id}", 300
    if ctx.tier == "user" and ctx.user_id:
        return f"user:{ctx.user_id}", 120
    return f"anon:{caller_address()}", 60


def is_search_read_request() -> bool:
    if request.method != "GET":
        return False
    path = request.path
    return (
        path in SEARCH_READ_RATE_LIMIT_PATHS
        or path == "/v1/filter-options"
        or path.startswith("/v1/filter-options/")
    )


def apply_search_read_rate_limit(
    ctx: AccessContext, key: str, per_minute: int
) -> tuple[str, int]:
    path = request.path
    if request.method == "GET" and (
        path == AGREEMENT_PAGES_PATH or path.startswith(f"{AGREEMENT_PAGES_PATH}/")
    ):
        return f"pages:{key}", AGREEMENT_PAGES_RATE_LIMIT
    if is_search_read_request():
        return f"search:{key}", SEARCH_READ_RATE_LIMITS_BY_TIER.get(ctx.tier, per_minute)
    if request.method == "GET":
        if path in PAGE_READ_RATE_LIMIT_PATHS:
            return f"page:{key}", PAGE_READ_RATE_LIMIT
        reader_read = READER_READ_PATTERN.fullmatch(path)
        if reader_read:
            return f"reader{reader_read[1] or ''}:{key}", per_minute
    # Only a signed-in person has saved work: an API key cannot read or change it.
    if ctx.tier == "user":
        if path in READ_BY_POST_PATHS or (
            request.method == "GET" and path.startswith(SAVED_READ_PREFIX)
        ):
            return f"saved:{key}", SAVED_READ_RATE_LIMIT
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            return f"change:{key}", per_minute
    return key, per_minute


def endpoint_rate_limit_key(method: str, path: str) -> tuple[str, int] | None:
    limit = ENDPOINT_RATE_LIMITS.get((method, path))
    if limit is None:
        return None
    return f"endpoint:{method}:{path}:ip:{caller_address()}", limit


def prune_rate_limit_state(now: float) -> None:
    """Drop expired windows and cap key cardinality. Caller holds rate_limit_lock."""
    global rate_limit_last_prune_at
    if (now - rate_limit_last_prune_at) < RATE_LIMIT_PRUNE_INTERVAL_SECONDS:
        return

    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    for state in (rate_limit_state, endpoint_rate_limit_state):
        stale_keys = [key for key, payload in state.items() if float(payload["ts"]) < cutoff]
        for key in stale_keys:
            _ = state.pop(key, None)
        overflow = len(state) - RATE_LIMIT_MAX_KEYS
        if overflow > 0:
            oldest_keys = [
                key
                for key, _payload in sorted(
                    state.items(),
                    key=lambda item: float(item[1]["ts"]),
                )[:overflow]
            ]
            for key in oldest_keys:
                _ = state.pop(key, None)

    rate_limit_last_prune_at = now


def _consume(state: dict[str, dict[str, float | int]], key: str, per_minute: int) -> int | None:
    """Count one request against ``key``; return Retry-After seconds when over."""
    now = time.time()
    window = RATE_LIMIT_WINDOW_SECONDS
    with rate_limit_lock:
        prune_rate_limit_state(now)
        current = state.get(key)
        if current is None or (now - float(current["ts"])) >= window:
            state[key] = {"ts": now, "count": 1}
            return None

        count = int(current["count"]) + 1
        current["count"] = count
        if count <= per_minute:
            return None
        return _whole_seconds(window - (now - float(current["ts"])))


def check_rate_limit(ctx: AccessContext) -> None:
    if not request.path.startswith("/v1/"):
        return
    # The site sends one per page. Its own limit in ENDPOINT_RATE_LIMITS counts it.
    if request.method == "POST" and request.path == PAGE_VIEWS_PATH:
        return
    key, per_minute = rate_limit_key(ctx)
    key, per_minute = apply_search_read_rate_limit(ctx, key, per_minute)
    retry_after = _consume(rate_limit_state, key, per_minute)
    if retry_after is not None:
        _abort_rate_limited("Too many requests. Please retry shortly.", retry_after=retry_after)


def check_endpoint_rate_limit() -> None:
    if not request.path.startswith("/v1/"):
        return
    key_limit = endpoint_rate_limit_key(request.method, request.path)
    if key_limit is None:
        return
    key, per_minute = key_limit
    retry_after = _consume(endpoint_rate_limit_state, key, per_minute)
    if retry_after is not None:
        _abort_rate_limited("Too many requests. Please retry shortly.", retry_after=retry_after)


def count_mcp_request(user_id: str) -> int | None:
    """Count one MCP request of an account; return Retry-After seconds when over."""
    return _consume(rate_limit_state, f"mcp:{user_id}", MCP_RATE_LIMIT)


def external_token_wait() -> int | None:
    """Retry-After seconds while the address has used up its wrong external tokens."""
    now = time.time()
    with rate_limit_lock:
        current = endpoint_rate_limit_state.get(_external_token_key())
        if current is None or int(current["count"]) < EXTERNAL_TOKEN_FAILURE_LIMIT:
            return None
        wait = RATE_LIMIT_WINDOW_SECONDS - (now - float(current["ts"]))
    return _whole_seconds(wait) if wait > 0 else None


def record_external_token_failure() -> None:
    _ = _consume(endpoint_rate_limit_state, _external_token_key(), EXTERNAL_TOKEN_FAILURE_LIMIT)


def _external_token_key() -> str:
    return f"mcp-token:ip:{caller_address()}"


def account_login_key(email_normalized: str) -> str:
    return hashlib.sha256(email_normalized.encode("utf-8")).hexdigest()


def _prune_account_login_state_locked(now: float) -> None:
    cutoff = now - ACCOUNT_LOGIN_FAILURE_WINDOW_SECONDS
    stale_keys = [
        key
        for key, payload in account_login_failure_state.items()
        if float(payload["ts"]) < cutoff and float(payload.get("blocked_until", 0)) <= now
    ]
    for key in stale_keys:
        _ = account_login_failure_state.pop(key, None)
    overflow = len(account_login_failure_state) - ACCOUNT_LOGIN_STATE_MAX_KEYS
    if overflow > 0:
        oldest_keys = [
            existing_key
            for existing_key, _payload in sorted(
                account_login_failure_state.items(),
                key=lambda item: float(item[1]["ts"]),
            )[:overflow]
        ]
        for existing_key in oldest_keys:
            _ = account_login_failure_state.pop(existing_key, None)


def _caller_and_total_limits(key: str, *, caller: int, total: int) -> dict[str, int]:
    """The limits on what one caller, and all callers together, can do to ``key``."""
    return {f"{key}:{caller_address()}": caller, key: total}


def _login_limits(email_normalized: str) -> dict[str, int]:
    return _caller_and_total_limits(
        account_login_key(email_normalized),
        caller=ACCOUNT_LOGIN_FAILURE_LIMIT,
        total=ACCOUNT_LOGIN_FAILURE_LIMIT_ALL_CALLERS,
    )


def account_code_key(user_id: str) -> str:
    return f"code:{user_id}"


def _account_backoff_retry_after(key: str) -> int | None:
    """Return Retry-After seconds while ``key`` is backed off, else None."""
    now = time.time()
    with account_login_failure_lock:
        _prune_account_login_state_locked(now)
        state = account_login_failure_state.get(key)
        if state is None:
            return None
        blocked_until = float(state.get("blocked_until", 0))
        if blocked_until <= now:
            return None
        return _whole_seconds(blocked_until - now)


def _record_account_failure(key: str, *, limit: int = ACCOUNT_LOGIN_FAILURE_LIMIT) -> None:
    now = time.time()
    with account_login_failure_lock:
        state = account_login_failure_state.get(key)
        if state is None or (
            now - float(state["ts"]) >= ACCOUNT_LOGIN_FAILURE_WINDOW_SECONDS
            and float(state.get("blocked_until", 0)) <= now
        ):
            account_login_failure_state[key] = {
                "ts": now,
                "count": 1,
                "blocked_until": 0.0,
            }
            return
        new_count = int(state["count"]) + 1
        state["count"] = new_count
        state["ts"] = now
        if new_count >= limit:
            state["blocked_until"] = now + ACCOUNT_LOGIN_BACKOFF_SECONDS


def _clear_account_failures(key: str) -> None:
    with account_login_failure_lock:
        _ = account_login_failure_state.pop(key, None)


def _forget_failures_before(keys: Iterable[str], read_time: Callable[[], datetime | None]) -> None:
    """Drop the failures of each key if all came before ``read_time()``, a naive UTC time.

    ``read_time`` can ask the database, so it runs only when there are failures,
    and outside the lock.
    """
    with account_login_failure_lock:
        known = [key for key in keys if key in account_login_failure_state]
    if not known:
        return
    moment = read_time()
    if moment is None:
        return
    with account_login_failure_lock:
        for key in known:
            state = account_login_failure_state.get(key)
            if state is not None and float(state["ts"]) < moment.replace(tzinfo=timezone.utc).timestamp():
                del account_login_failure_state[key]


def check_account_login_rate_limit(
    email_normalized: str, last_password_reset: Callable[[], datetime | None]
) -> None:
    """Refuse a sign-in with 429 while the account is backed off.

    A completed password reset ends the back-off and the count of failures
    before it. The failures are local to this process, but the time of the
    reset is in the auth database, so a reset in any process counts here.
    """
    keys = _login_limits(email_normalized)
    _forget_failures_before(keys, last_password_reset)
    waits = [wait for wait in map(_account_backoff_retry_after, keys) if wait is not None]
    if not waits:
        return
    _abort_account_backoff(
        "Too many failed sign-in attempts for this account.", retry_after=max(waits)
    )


def record_account_login_failure(email_normalized: str) -> None:
    for key, limit in _login_limits(email_normalized).items():
        _record_account_failure(key, limit=limit)


def record_account_login_success(email_normalized: str) -> None:
    for key in _login_limits(email_normalized):
        _clear_account_failures(key)


def _abort_account_backoff(message: str, *, retry_after: int) -> None:
    minutes = -(-retry_after // 60)
    unit = "minute" if minutes == 1 else "minutes"
    _abort_rate_limited(
        f"{message} Please try again in {minutes} {unit}.", retry_after=retry_after
    )


def count_verification_mail_request(email_normalized: str) -> None:
    """Count one request that can send a verification email, or refuse it with 429.

    Callers that take an email from the request count every address, so a
    refusal does not reveal whether an account exists.
    """
    _count_mail_request(
        _caller_and_total_limits(
            f"mail:{account_login_key(email_normalized)}",
            caller=ACCOUNT_LOGIN_FAILURE_LIMIT,
            total=VERIFICATION_MAIL_LIMIT_PER_EMAIL,
        )
    )


def count_password_reset_request(email_normalized: str) -> None:
    """Count one request for a password reset email, or refuse it with 429.

    It counts every address, so a refusal does not reveal whether an account
    exists. The count is apart from the one for verification emails, so that
    sign-ups with an address cannot block its owner's reset.
    """
    _count_mail_request(
        _caller_and_total_limits(
            f"reset:{account_login_key(email_normalized)}",
            caller=PASSWORD_RESET_MAIL_LIMIT,
            total=PASSWORD_RESET_MAIL_LIMIT_PER_EMAIL,
        )
    )


def _count_mail_request(limits: dict[str, int]) -> None:
    for key in limits:
        retry_after = _account_backoff_retry_after(key)
        if retry_after is not None:
            _abort_account_backoff("Too many attempts for this email.", retry_after=retry_after)
    for key, limit in limits.items():
        _record_account_failure(key, limit=limit)


@contextmanager
def account_code_attempt(user_id: str) -> Generator[None]:
    """Guard one emailed-code check against the identity provider for ``user_id``.

    Refuses with 429 while the id is backed off. An answer in
    CODE_FAILURE_STATUSES (wrong or expired code, unknown id) counts as a
    failure, unless its error id is in CODE_ACCEPTED_ERROR_IDS; a normal exit
    clears the count. Other errors (401, 403, 429, 5xx, network) do not count.
    The block guards only the code-check call: the caller fetches its service
    token before entering. Unknown ids count like known ones, so a block does
    not reveal whether an id exists.
    """
    key = account_code_key(user_id)
    retry_after = _account_backoff_retry_after(key)
    if retry_after is not None:
        _abort_account_backoff("Too many failed attempts.", retry_after=retry_after)
    try:
        yield
    except HTTPException as exc:
        if (
            exc.code in CODE_FAILURE_STATUSES
            and remote_error_id(exc) not in CODE_ACCEPTED_ERROR_IDS
        ):
            _record_account_failure(key)
        raise
    _clear_account_failures(key)


def reset_rate_limit_state() -> None:
    """Clear every bucket (tests)."""
    global rate_limit_last_prune_at
    with rate_limit_lock:
        rate_limit_state.clear()
        endpoint_rate_limit_state.clear()
        rate_limit_last_prune_at = 0.0
    with account_login_failure_lock:
        account_login_failure_state.clear()
