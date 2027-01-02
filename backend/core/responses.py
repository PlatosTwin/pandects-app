"""Small HTTP response builders shared by route modules."""

from __future__ import annotations

from collections.abc import Mapping

from flask import Response, jsonify, make_response

from backend.core.caching import unverified_dump_request


def public_cache_control(max_age: int) -> str:
    """Only let clients cache a response while the data release is verified."""
    return "no-store" if unverified_dump_request() else f"public, max-age={max_age}"


def public_cached_json(payload: Mapping[str, object], *, max_age: int) -> Response:
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = public_cache_control(max_age)
    return resp


def no_store(resp: Response) -> Response:
    resp.headers["Cache-Control"] = "no-store"
    return resp


def no_store_json(payload: object, *, status: int = 200) -> Response:
    return no_store(make_response(jsonify(payload), status))


__all__ = ["no_store", "no_store_json", "public_cache_control", "public_cached_json"]
