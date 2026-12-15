"""Small HTTP response builders shared by route modules."""

from __future__ import annotations

from collections.abc import Mapping

from flask import Response, jsonify


def public_cached_json(payload: Mapping[str, object], *, max_age: int) -> Response:
    """A JSON response that shared caches may keep for ``max_age`` seconds."""
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = f"public, max-age={max_age}"
    return resp


__all__ = ["public_cached_json"]
