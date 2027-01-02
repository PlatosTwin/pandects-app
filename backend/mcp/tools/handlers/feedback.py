"""The submit_feedback tool."""

from __future__ import annotations

import json
import re
from datetime import (
    datetime,
    timedelta,
    timezone,
)
from typing import cast

from sqlalchemy import func

from backend.auth.mcp_runtime import McpPrincipal
from backend.extensions import db
from backend.mcp.tools.args_schemas import McpSubmitFeedbackArgsSchema
from backend.mcp.tools.dispatch import (
    McpMissingScopeError,
    McpToolResult,
    _validate_payload,
)
from backend.mcp.tools.shared import _abort_invalid_argument
from backend.models import McpFeedback
from backend.core.runtime_utils import (
    STORABLE_TEXT_RE,
    utc_isoformat,
)


_FEEDBACK_RATE_LIMIT_PER_HOUR = 20
_FEEDBACK_CONTEXT_MAX_CHARS = 2000
_FEEDBACK_XML_RE = re.compile(r"<\s*/?\s*(document|article|section)\b", re.IGNORECASE)


def _feedback_contains_document_text(value: object) -> bool:
    """Return whether a feedback payload appears to embed agreement XML/document bodies."""
    if isinstance(value, str):
        return bool(_FEEDBACK_XML_RE.search(value))
    if isinstance(value, dict):
        return any(_feedback_contains_document_text(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_feedback_contains_document_text(item) for item in value)
    return False


def _submit_feedback(
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
    known_tool_names: frozenset[str],
) -> McpToolResult:
    # Any authenticated scope suffices (same policy as get_server_capabilities):
    # the channel must be open to every existing token or it collects nothing.
    if not principal.scopes:
        raise McpMissingScopeError("agreements:search")
    parsed_args = _validate_payload(McpSubmitFeedbackArgsSchema(), payload)
    summary = cast(str, parsed_args["summary"]).strip()
    detail = cast(str, parsed_args["detail"]).strip()
    if not summary:
        _abort_invalid_argument("summary must contain non-whitespace text.")
    if not detail:
        _abort_invalid_argument("detail must contain non-whitespace text.")
    suggestions = cast("str | None", parsed_args.get("suggestions"))
    for field, value in (("summary", summary), ("detail", detail), ("suggestions", suggestions)):
        if value is not None and STORABLE_TEXT_RE.match(value) is None:
            _abort_invalid_argument(f"{field} has an invalid character.")

    tool_name = cast("str | None", parsed_args.get("tool_name"))
    if tool_name is not None and tool_name not in known_tool_names:
        _abort_invalid_argument(
            f"Unknown tool_name: {tool_name}. Pass a tool name from this server's tools/list, or omit tool_name."
        )

    context = cast("dict[str, object] | None", parsed_args.get("context"))
    if context is not None:
        try:
            serialized_context = json.dumps(context, separators=(",", ":"), default=str, allow_nan=False)
        except ValueError:
            # JSON allows 1e999, but it reads as infinity, which JSON cannot store.
            _abort_invalid_argument("context has a number that is too large.")
        if len(serialized_context) > _FEEDBACK_CONTEXT_MAX_CHARS:
            _abort_invalid_argument(
                f"context exceeds {_FEEDBACK_CONTEXT_MAX_CHARS} characters when serialized; trim it to the arguments that reproduce the issue."
            )
    for candidate in (summary, detail, suggestions, context):
        if _feedback_contains_document_text(candidate):
            _abort_invalid_argument(
                "Feedback must not include agreement XML or document body text. "
                "Describe the issue briefly and reference the tool, arguments, and UUIDs instead."
            )

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    recent_count = cast(
        int,
        db.session.query(func.count(McpFeedback.id))
        .filter(
            McpFeedback.user_id == principal.user_id,
            McpFeedback.created_at >= now - timedelta(hours=1),
        )
        .scalar(),
    )
    if recent_count >= _FEEDBACK_RATE_LIMIT_PER_HOUR:
        _abort_invalid_argument(
            f"Feedback rate limit reached ({_FEEDBACK_RATE_LIMIT_PER_HOUR} submissions per hour). "
            "Consolidate remaining observations into one submission later in the session."
        )

    row = McpFeedback()
    row.user_id = principal.user_id
    row.client_id = principal.client_id or ""
    row.scopes = " ".join(sorted(principal.scopes))
    row.category = cast(str, parsed_args["category"])
    row.severity = cast("str | None", parsed_args.get("severity"))
    row.tool_name = tool_name
    row.summary = summary
    row.detail = detail
    row.suggestions = suggestions
    row.context = context
    row.created_at = now
    db.session.add(row)
    db.session.commit()

    return McpToolResult(
        text=f"Feedback recorded ({row.id}).",
        structured_content={
            "feedback_id": row.id,
            "recorded_at": utc_isoformat(row.created_at),
            "category": row.category,
            "message": (
                "Feedback recorded — thank you. Keep filing observations as you hit "
                "them; a short wrap-up submission at the end of a session is also welcome."
            ),
        },
    )
