"""First-party telemetry routes.

POST /v1/page-views records SPA route changes into the ``page_views`` table
the usage-analytics dashboard reads. Fire-and-forget by design: the endpoint
always returns 204 so a telemetry hiccup can never surface in the UI, and it
is CSRF-exempt (see ``backend.auth.session_runtime.csrf_required``) because
it performs no security-relevant state change and keeping it header-free
lets the client fall back to ``navigator.sendBeacon`` on page unload.

Stored values are display strings the analytics dashboard will render, so
only printable ASCII is kept and the referrer must be an http(s) URL —
but any dashboard rendering ``path``/``referrer`` must still HTML-escape.

Anyone can call this, and nothing deletes the rows. ``_DailyLimit`` bounds what one
process stores in a day, so that a flood cannot fill the accounts database.
"""

from __future__ import annotations

import logging
import time
from threading import Lock

from flask import Blueprint, Response, g, make_response, request
from sqlalchemy.exc import SQLAlchemyError

from backend.auth.session_runtime import auth_is_mocked
from backend.core.runtime_utils import utc_now
from backend.extensions import db
from backend.models import PageView
from backend.services.side_effects import page_view_runner
from backend.services.usage import request_country

logger = logging.getLogger(__name__)

_MAX_PATH_LENGTH = 512
_MAX_REFERRER_LENGTH = 512
# Many times the traffic of the site.
MAX_PAGE_VIEWS_PER_DAY = 5_000


def _clean_display_string(value: str) -> str:
    """Keep printable ASCII. A browser sends nothing else in an address, and a NUL or
    half of a surrogate pair would break the insert."""
    return "".join(ch for ch in value if 32 <= ord(ch) < 127).strip()


class _DailyLimit:
    def __init__(self) -> None:
        self._lock = Lock()
        self._day = 0
        self._count = 0

    def take(self) -> bool:
        day = int(time.time() // 86_400)
        with self._lock:
            if day != self._day:
                self._day, self._count = day, 0
            self._count += 1
            if self._count == MAX_PAGE_VIEWS_PER_DAY + 1:
                logger.warning("page_view_daily_limit_reached")
            return self._count <= MAX_PAGE_VIEWS_PER_DAY


daily_page_views = _DailyLimit()


def _store_page_view(values: dict[str, object]) -> None:
    try:
        db.session.add(PageView(**values))
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        logger.warning("page_view_insert_failed", exc_info=True)


def register_telemetry_routes() -> Blueprint:
    blp = Blueprint("telemetry", __name__)

    @blp.route("/v1/page-views", methods=["POST"])
    def record_page_view() -> Response:
        no_content = make_response("", 204)
        no_content.headers["Cache-Control"] = "no-store"
        if auth_is_mocked():
            return no_content
        payload = request.get_json(silent=True, force=True)
        if not isinstance(payload, dict):
            return no_content
        raw_path = payload.get("path")
        if not isinstance(raw_path, str):
            return no_content
        path = _clean_display_string(raw_path)[:_MAX_PATH_LENGTH]
        if not path.startswith("/") or path.startswith("//"):
            return no_content
        raw_referrer = payload.get("referrer")
        referrer = None
        if isinstance(raw_referrer, str):
            cleaned = _clean_display_string(raw_referrer)[:_MAX_REFERRER_LENGTH]
            if cleaned.startswith("http://") or cleaned.startswith("https://"):
                referrer = cleaned
        ctx = getattr(g, "access_ctx", None)
        user_id = getattr(ctx, "user_id", None)
        if not daily_page_views.take():
            return no_content
        values: dict[str, object] = {
            "occurred_at": utc_now(),
            "path": path,
            "user_id": user_id if isinstance(user_id, str) and user_id else None,
            "referrer": referrer,
            "country": request_country(),
        }
        # Every visitor sends these, so none of them may wait for the database.
        runner = page_view_runner()
        if runner is None:
            _store_page_view(values)
        else:
            _ = runner.enqueue(lambda: _store_page_view(values))
        return no_content

    return blp
