"""HTTP-level helpers for the agreements blueprint.

Query logic lives in ``backend.services.agreements_service`` and the shared
filter/eligibility builders in ``backend.filtering``.
"""

from __future__ import annotations

from collections.abc import Mapping

from flask import Response, jsonify


def _cacheable_json_response(
    payload: Mapping[str, object],
    *,
    max_age: int,
) -> tuple[Response, int]:
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = f"public, max-age={max_age}"
    return resp, 200


__all__ = ["_cacheable_json_response"]
