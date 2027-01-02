"""API key issuance, lookup, and last-used bookkeeping.

Keys look like ``pdcts_<64 hex>``; only a werkzeug hash and the first 18
characters (the lookup prefix) are stored.

The hash is a fast one on purpose. A slow hash protects a password that people
can guess, but a key is random (244 bits), so nobody can find one by trying.
A lookup runs for every request with a key, before the rate limit knows who
calls. With a slow hash, a few made-up keys a second used up the server's CPU.
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import timedelta
from threading import Lock
from typing import cast

from flask import g
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.security import check_password_hash, generate_password_hash

from backend.auth.session_runtime import auth_is_mocked
from backend.core.runtime_utils import utc_now
from backend.extensions import db
from backend.models import ApiKey

API_KEY_PREFIX = "pdcts_"
_PREFIX_LENGTH = len(API_KEY_PREFIX) + 12
_KEY_MAX_LENGTH = 128
_FAST_HASH_METHOD = "pbkdf2:sha256:1"
MAX_ACTIVE_API_KEYS = 25
MAX_NEW_API_KEYS_PER_DAY = 50


def _hash_api_key(raw_key: str) -> str:
    return generate_password_hash(raw_key, method=_FAST_HASH_METHOD)


# Replaces the hash of a deleted key. No key matches it.
DUMMY_API_KEY_HASH = _hash_api_key(f"deleted:{uuid.uuid4().hex}")

API_KEY_LAST_USED_TOUCH_SECONDS = int(os.environ.get("API_KEY_LAST_USED_TOUCH_SECONDS", "300"))
API_KEY_LAST_USED_MAX_KEYS = int(os.environ.get("API_KEY_LAST_USED_MAX_KEYS", "50000"))
api_key_last_used_touch_lock = Lock()
api_key_last_used_touch_state: dict[str, float] = {}


def should_touch_api_key_last_used(key_id: str) -> bool:
    """Throttle ``last_used_at`` writes to one per key per touch interval."""
    interval_seconds = float(max(0, API_KEY_LAST_USED_TOUCH_SECONDS))
    now = time.time()
    with api_key_last_used_touch_lock:
        if interval_seconds > 0:
            cutoff = now - (interval_seconds * 2.0)
            stale_keys = [
                existing_key
                for existing_key, touched_at in api_key_last_used_touch_state.items()
                if touched_at < cutoff
            ]
            for stale_key in stale_keys:
                _ = api_key_last_used_touch_state.pop(stale_key, None)
        overflow = len(api_key_last_used_touch_state) - API_KEY_LAST_USED_MAX_KEYS
        if overflow > 0:
            oldest_keys = [
                existing_key
                for existing_key, _touched_at in sorted(
                    api_key_last_used_touch_state.items(),
                    key=lambda item: item[1],
                )[:overflow]
            ]
            for oldest_key in oldest_keys:
                _ = api_key_last_used_touch_state.pop(oldest_key, None)
        last_touched_at = api_key_last_used_touch_state.get(key_id)
        if interval_seconds > 0 and last_touched_at is not None:
            if (now - last_touched_at) < interval_seconds:
                return False
        api_key_last_used_touch_state[key_id] = now
        return True


def touch_api_key_last_used_if_needed() -> None:
    """after_request: persist ``last_used_at`` for a mock-auth key seen on this request."""
    candidate_id = cast(object, getattr(g, "api_key_last_used_candidate_id", None))
    if not isinstance(candidate_id, str) or not candidate_id:
        return
    if not should_touch_api_key_last_used(candidate_id):
        return
    try:
        _ = ApiKey.query.filter_by(id=candidate_id, revoked_at=None).update(
            {"last_used_at": utc_now()},
            synchronize_session=False,
        )
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()


def lookup_api_key(raw_key: str) -> ApiKey | None:
    if auth_is_mocked():
        return None
    raw_key = raw_key.strip()
    if not raw_key.startswith(API_KEY_PREFIX) or len(raw_key) > _KEY_MAX_LENGTH:
        return None
    prefix = raw_key[:_PREFIX_LENGTH]
    candidates = cast(
        list[ApiKey],
        ApiKey.query.filter_by(prefix=prefix, revoked_at=None, deleted_at=None).limit(25).all(),
    )
    for candidate in candidates:
        key_hash = cast(object, candidate.key_hash)
        if isinstance(key_hash, str) and check_password_hash(key_hash, raw_key):
            candidate_id = cast(object, candidate.id)
            if candidate_id is not None:
                # A key from before the fast hash moves to it at its first use.
                slow_hash = not key_hash.startswith(f"{_FAST_HASH_METHOD}$")
                touch = should_touch_api_key_last_used(str(candidate_id))
                if slow_hash or touch:
                    try:
                        if slow_hash:
                            candidate.key_hash = _hash_api_key(raw_key)
                        if touch:
                            candidate.last_used_at = utc_now()
                        db.session.commit()
                    except SQLAlchemyError:
                        db.session.rollback()
            return candidate
    return None


class TooManyApiKeys(Exception):
    """The account has as many keys as it can hold, or made too many in a day."""


def check_api_key_limits(user_id: str) -> int:
    """How many keys the account made in the last 24 hours. Raises ``TooManyApiKeys`` at a limit."""
    keys = ApiKey.query.filter_by(user_id=user_id)
    if keys.filter(ApiKey.revoked_at.is_(None)).count() >= MAX_ACTIVE_API_KEYS:
        raise TooManyApiKeys(
            f"An account can have at most {MAX_ACTIVE_API_KEYS} API keys. Delete one first."
        )
    # A deleted key keeps its row, so this also limits how many rows an account adds.
    made_today = keys.filter(ApiKey.created_at > utc_now() - timedelta(days=1)).count()
    if made_today >= MAX_NEW_API_KEYS_PER_DAY:
        raise TooManyApiKeys("You made too many API keys today. Try again tomorrow.")
    return made_today


def create_api_key(*, user_id: str, name: str | None) -> tuple[ApiKey, str]:
    token = f"{API_KEY_PREFIX}{uuid.uuid4().hex}{uuid.uuid4().hex}"
    key = ApiKey()
    key.user_id = user_id
    key.name = name.strip() if isinstance(name, str) and name.strip() else None
    key.prefix = token[:_PREFIX_LENGTH]
    key.key_hash = _hash_api_key(token)
    db.session.add(key)
    db.session.commit()
    return key, token


def permanently_delete_api_key(*, user_id: str, key_id: str) -> bool:
    """Tombstone an API key while retaining usage rows that reference it."""
    try:
        key = ApiKey.query.filter_by(id=key_id, user_id=user_id).first()
        if key is None:
            return False
        if key.deleted_at is not None:
            return True
        now = utc_now()
        key.deleted_at = now
        if key.revoked_at is None:
            key.revoked_at = now
        key.key_hash = DUMMY_API_KEY_HASH
        key.name = None
        db.session.commit()
        return True
    except SQLAlchemyError:
        db.session.rollback()
        raise


__all__ = [
    "API_KEY_LAST_USED_MAX_KEYS",
    "API_KEY_LAST_USED_TOUCH_SECONDS",
    "API_KEY_PREFIX",
    "TooManyApiKeys",
    "check_api_key_limits",
    "DUMMY_API_KEY_HASH",
    "api_key_last_used_touch_state",
    "create_api_key",
    "lookup_api_key",
    "permanently_delete_api_key",
    "should_touch_api_key_last_used",
    "touch_api_key_last_used_if_needed",
]
