"""Small HTTP response builders shared by route modules."""

from __future__ import annotations

from collections.abc import Mapping

from flask import Response, jsonify

from backend.core.caching import unverified_dump_request


def public_cached_json(payload: Mapping[str, object], *, max_age: int) -> Response:
    """Only let clients cache a database response from a verified release."""
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = "no-store" if unverified_dump_request() else f"public, max-age={max_age}"
    return resp


__all__ = ["public_cached_json"]
