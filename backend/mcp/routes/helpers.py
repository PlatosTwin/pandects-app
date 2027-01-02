"""Module-level helpers for the MCP routes blueprint.

JSON-RPC envelopes, SSE streaming, prompt/resource definitions, request
parsing, and structured logging. Pulled out of ``__init__`` so the main
file can focus on ``register_mcp_routes``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import cast
from uuid import uuid4

from flask import Response, g, jsonify, make_response, request, stream_with_context
from marshmallow import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import BadRequest, HTTPException
from werkzeug.http import parse_list_header

from backend.auth.mcp_runtime import (
    McpAuthError,
    McpPrincipal,
    insufficient_scope_challenge,
    mcp_protocol_version,
)
from backend.core.errors import MCP_DATABASE_ERROR
from backend.extensions import db
from backend.mcp.metrics import get_mcp_metrics_registry
from backend.mcp.routes.deps import McpDeps
from backend.mcp.tools import McpOutputValidationError, McpToolResult, call_tool, tool_definitions
from backend.mcp.tools.dispatch import McpMissingScopeError
from backend.mcp.tools.shared import AgentVisibleBadRequest, _json_compatible_structure
from backend.schemas.sections import MAX_TEXT_SEARCH_PAGE
from backend.services.usage import record_mcp_tool_usage


logger = logging.getLogger(__name__)
metrics_registry = get_mcp_metrics_registry()

PROTECTED_RESOURCE_UNAVAILABLE_MESSAGE = "Protected resource metadata is unavailable right now."
INVALID_JSON_RPC_PAYLOAD_MESSAGE = "Request body must be a JSON object."
AUTHORIZATION_ERROR_MESSAGE = "You do not have permission to call this tool."
BAD_TOOL_REQUEST_MESSAGE = "Tool request was invalid."
NOT_FOUND_MESSAGE = (
    "The requested resource was not found. Verify the identifier (e.g. UUID) with a "
    "search or list tool before retrying; this is a bad-request condition, not a "
    "transient server error."
)
# JSON-RPC application error code for a tool that ran but found no matching resource.
# Distinct from -32004 (a genuine tool failure) so callers can tell a fixable request
# from a server-side fault. Stays clear of -32001/-32003 (auth) and -32602 (bad args).
NOT_FOUND_ERROR_CODE = -32002


def _summarize_validation_error(messages: object, *, max_len: int = 320) -> str:
    """Fold a marshmallow error tree into a one-line, field-scoped summary.

    marshmallow already returns which field failed and why under
    ``ValidationError.messages``, but that detail only rides along in the
    JSON-RPC ``data`` payload — which many MCP clients drop, surfacing just the
    top-level ``message``. Flattening it into the message string lets an agent
    self-correct (e.g. "metadata: Must be one of: ...") instead of blindly
    retrying "Invalid tool arguments."
    """
    def _walk(node: object, prefix: str) -> list[str]:
        if isinstance(node, dict):
            parts: list[str] = []
            for key, value in cast("dict[object, object]", node).items():
                child_prefix = f"{prefix}.{key}" if prefix else str(key)
                parts.extend(_walk(value, child_prefix))
            return parts
        if isinstance(node, (list, tuple)):
            joined = "; ".join(str(item) for item in cast("list[object]", node))
            return [f"{prefix}: {joined}" if prefix else joined]
        return [f"{prefix}: {node}" if prefix else str(node)]

    summary = "Invalid tool arguments"
    details = "; ".join(_walk(messages, ""))
    if details:
        summary = f"{summary}: {details}"
    if len(summary) > max_len:
        summary = summary[: max_len - 1].rstrip() + "…"
    return f"{summary}." if not summary.endswith(".") else summary


def _bad_request_message(exc: HTTPException, *, max_len: int = 320) -> str:
    """Surface a handler's own 400 reason instead of the bare generic message.

    Tool handlers reject bad arguments with specific descriptions ("Invalid
    section_uuid: <x>"), so an agent can tell which argument was wrong. Only
    descriptions explicitly marked agent-visible are echoed: a plain BadRequest raised
    anywhere else in the stack may carry internal detail and must stay opaque.
    """
    if not isinstance(exc, AgentVisibleBadRequest):
        return BAD_TOOL_REQUEST_MESSAGE
    description = exc.description
    detail = description.strip() if isinstance(description, str) else ""
    if not detail or detail == BadRequest.description:
        return BAD_TOOL_REQUEST_MESSAGE
    if len(detail) > max_len:
        detail = detail[: max_len - 1].rstrip() + "…"
    return f"{BAD_TOOL_REQUEST_MESSAGE} {detail}"


def _tool_http_exception_response(
    exc: HTTPException,
) -> tuple[int, str, dict[str, object] | None]:
    """Map a tool HTTPException to a (jsonrpc_code, message, data) triple.

    Distinguishes invalid-argument (400) and not-found (404) so an agent can tell a
    fixable request from a genuine server failure. Other statuses stay opaque. Used by
    both the JSON and SSE dispatch paths to keep their error contracts identical.
    """
    if exc.code == 400:
        data = exc.data if isinstance(exc, AgentVisibleBadRequest) else None
        return -32602, _bad_request_message(exc), data
    if exc.code == 404:
        return NOT_FOUND_ERROR_CODE, NOT_FOUND_MESSAGE, {"category": "not_found", "status_code": 404}
    if exc.code == 503 and getattr(exc, "retryable", False) is True:
        # A transient condition with a fixed, agent-safe message (keyword search busy):
        # tell the agent to retry rather than give up.
        message = exc.description or "Service temporarily unavailable."
        return -32004, message, {"category": "unavailable", "status_code": 503, "retryable": True}
    return -32004, "Tool request failed.", None


def _tool_http_exception_category(exc: HTTPException) -> str:
    """Metrics error category for a tool HTTPException.

    A 404 is a client mistake (bad identifier), not a server fault, so it gets its own
    bucket instead of being lumped under the generic ``http_exception`` category. Mirrors
    the code mapping in ``_tool_http_exception_response``.
    """
    if exc.code == 400:
        return "validation"
    if exc.code == 404:
        return "not_found"
    return "http_exception"


def _client_prefers_sse() -> bool:
    # A wildcard alone requests JSON. Werkzeug sorts by specificity, so
    # consult the original order only to break ties between equal weights.
    offers = parse_list_header(request.headers.get("Accept", ""))
    types = [item.partition(";")[0].strip().lower() for item in offers]
    stream = "text/event-stream"
    if stream not in types:
        return False
    accepted = request.accept_mimetypes
    event_quality = accepted.quality(stream)
    json_quality = accepted.quality("application/json")
    if not event_quality or event_quality != json_quality:
        return event_quality > json_quality
    return next(name for name in types if name in (stream, "application/json", "*/*")) == stream


def _negotiated_version(requested: object) -> str:
    if isinstance(requested, str) and requested in ("2025-03-26", "2025-06-18"):
        return requested
    return mcp_protocol_version()


def _apply_protocol_headers(response: Response) -> Response:
    try:
        version = _negotiated_version(request.headers.get("MCP-Protocol-Version"))
        response.headers.setdefault("MCP-Protocol-Version", version)
    except Exception:  # pragma: no cover - defensive
        pass
    return response


# Above this many characters the JSON mirror is dropped. Full-text XML pages
# (list_agreements with include_xml, uncapped get_sections_batch) run to several MB,
# and a second copy in content would raise peak memory on the 512 MB serving VM by a
# third or more. Results that large are unusable in a model context anyway.
_CONTENT_MIRROR_MAX_CHARS = 250_000


# Advice for a result that is too large, by the argument that makes it smaller.
_NARROWER_ARGUMENTS = (
    ("page_size", "a smaller page_size"),
    ("fields", "fewer fields"),
    ("include_xml", "no include_xml"),
    ("agreement_uuids", "fewer agreement_uuids"),
    ("section_uuids", "fewer section_uuids"),
    ("max_xml_chars", "a smaller max_xml_chars"),
    ("sections", "fewer sections"),
)
_NARROWER_TOOLS = {
    "get_section": "Use get_section_snippet for an excerpt.",
    "list_filter_options": (
        "Request fewer fields. For one company, use search_agreements(query=...), and for a law firm, "
        "get_counsel_catalog(query=...)."
    ),
    "get_counsel_catalog": "Pass query with a part of the firm name.",
}


def _narrower_request(tool_name: str) -> str:
    if tool_name in _NARROWER_TOOLS:
        return f" {_NARROWER_TOOLS[tool_name]}"
    schema = next((tool["inputSchema"] for tool in tool_definitions() if tool["name"] == tool_name), {})
    arguments = cast(dict[str, dict[str, object]], schema).get("properties", {})
    advice = [text for argument, text in _NARROWER_ARGUMENTS if argument in arguments]
    return f" Narrow the request to get it inline: {' or '.join(advice)}." if advice else ""


def _tool_call_result(result: McpToolResult, *, tool_name: str) -> dict[str, object]:
    # Clients disagree on which half of a tool result reaches the model. Claude Code
    # and Codex send the model the serialized structuredContent in place of content,
    # while content-only clients (the Anthropic API MCP connector among them) never
    # show structuredContent. Per the spec, the JSON is therefore mirrored into a
    # text block after the one-line summary, so every client delivers the data once.
    # call_tool has already normalized structured_content to JSON types.
    mirror = json.dumps(
        result.structured_content, separators=(",", ":"), ensure_ascii=False, default=str
    )
    if len(mirror) > _CONTENT_MIRROR_MAX_CHARS:
        mirror = (
            f"Result is {len(mirror):,} characters, too large to repeat here; the full data "
            f"is in structuredContent.{_narrower_request(tool_name)}"
        )
    return {
        "content": [
            {"type": "text", "text": result.text},
            {"type": "text", "text": mirror},
        ],
        "structuredContent": result.structured_content,
    }


def _json_response(payload: dict[str, object], status_code: int) -> Response:
    return make_response(jsonify(_json_compatible_structure(payload)), status_code)


def _sse_body(payload: dict[str, object]) -> str:
    event_id = uuid4().hex
    try:
        data = json.dumps(_json_compatible_structure(payload), separators=(",", ":"))
    except TypeError:
        logger.exception("mcp_sse_payload_serialization_failed")
        raise
    return f"id: {event_id}\nevent: message\ndata: {data}\n\n"


def _sse_envelope(payload: dict[str, object]) -> Response:
    response = make_response(_sse_body(payload), 200)
    response.headers["Content-Type"] = "text/event-stream; charset=utf-8"
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Accel-Buffering"] = "no"
    return response


def _json_rpc_error(
    *,
    request_id: object,
    code: int,
    message: str,
    data: object | None = None,
    status_code: int = 200,
    www_authenticate: str | None = None,
) -> Response:
    error_payload: dict[str, object] = {"code": code, "message": message}
    if data is not None:
        error_payload["data"] = data
    payload: dict[str, object] = {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": error_payload,
    }
    if status_code == 200 and _client_prefers_sse():
        response = _sse_envelope(payload)
    else:
        response = _json_response(payload, status_code)
    if www_authenticate is not None:
        response.headers["WWW-Authenticate"] = www_authenticate
    return _apply_protocol_headers(response)


def _json_rpc_result(
    *,
    request_id: object,
    result: dict[str, object],
    extra_headers: dict[str, str] | None = None,
) -> Response:
    payload: dict[str, object] = {"jsonrpc": "2.0", "id": request_id, "result": result}
    if _client_prefers_sse():
        response = _sse_envelope(payload)
    else:
        response = _json_response(payload, 200)
    if extra_headers:
        for key, value in extra_headers.items():
            response.headers[key] = value
    return _apply_protocol_headers(response)


def _sse_retry_probe_response() -> Response:
    event_id = uuid4().hex
    response = make_response(
        f"id: {event_id}\nretry: 1000\ndata:\n\n",
        200,
    )
    response.headers["Content-Type"] = "text/event-stream; charset=utf-8"
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Accel-Buffering"] = "no"
    return _apply_protocol_headers(response)


def _issue_session_id() -> str:
    return uuid4().hex


def _extract_progress_token(params: dict[str, object]) -> object | None:
    meta = params.get("_meta")
    if not isinstance(meta, dict):
        return None
    token = meta.get("progressToken")
    if isinstance(token, (str, int, float)) and str(token).strip():
        return token
    return None


def _encode_sse_event(payload: dict[str, object]) -> str:
    return _sse_body(payload)


@dataclass(frozen=True)
class ToolCallError:
    """A failed tools/call, as the JSON-RPC error both dispatch paths send."""

    code: int
    message: str
    data: object | None = None
    # Used by the JSON path only: an SSE stream has already sent its 200 status.
    status_code: int = 200
    www_authenticate: str | None = None

    def error_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {"code": self.code, "message": self.message}
        if self.data is not None:
            payload["data"] = self.data
        return payload


def _auth_error_response(exc: McpAuthError, *, request_id: object) -> Response:
    metrics_registry.record_auth_failure(status_code=exc.status_code)
    if exc.status_code in (429, 503):
        # The token was not judged, so do not send the client to sign in again.
        data: dict[str, object] = {
            "category": "rate_limited" if exc.status_code == 429 else "authentication",
            "status_code": exc.status_code,
            "retryable": True,
            "reason": exc.reason,
            "action": exc.action,
            "client_message": exc.client_message,
        }
        if exc.retry_after is not None:
            data["retry_after_seconds"] = exc.retry_after
        response = _json_rpc_error(
            request_id=request_id,
            code=-32004,
            message=exc.message,
            data=data,
            status_code=exc.status_code,
        )
        if exc.retry_after is not None:
            response.headers["Retry-After"] = str(exc.retry_after)
        return response
    return _json_rpc_error(
        request_id=request_id,
        code=-32001 if exc.status_code == 401 else -32003,
        message=exc.message,
        data={
            "category": "authentication",
            "status_code": exc.status_code,
            "reason": exc.reason,
            "action": exc.action,
            "client_message": exc.client_message,
        },
        status_code=exc.status_code,
        www_authenticate=exc.www_authenticate,
    )


def _dispatch_tool_call(
    invoke: Callable[[], McpToolResult],
    *,
    tool_name: str,
    request_id: object,
    principal: McpPrincipal,
) -> McpToolResult | ToolCallError:
    """Run one tool call and map its failures to the shared JSON-RPC error contract.

    The JSON and SSE paths both dispatch through here, so their error codes,
    messages, logs and metrics are the same. ``invoke`` runs the tool; each path
    passes its own so a test can patch the ``call_tool`` it imports.
    """
    started_at = time.perf_counter()
    scope_count = len(principal.scopes)

    def _log(outcome: str, error_category: str | None = None, *, logged_name: str = tool_name) -> None:
        _log_mcp_tool_event(
            tool_name=logged_name,
            outcome=outcome,
            latency_ms=max(0, int((time.perf_counter() - started_at) * 1000)),
            request_id=request_id,
            scope_count=scope_count,
            error_category=error_category,
        )

    try:
        result = invoke()
    except SQLAlchemyError:
        # Once the first progress event is sent, Flask cannot replace the response.
        db.session.rollback()
        logger.exception("mcp_tool_database_error")
        _log("error", "database")
        return ToolCallError(**MCP_DATABASE_ERROR, status_code=503)
    except KeyError:
        # Every account can read the metrics, and they keep each name, so they must not
        # take a name that the caller made up.
        known = any(tool["name"] == tool_name for tool in tool_definitions())
        _log("error", "unknown_tool", logged_name=tool_name if known else "unknown_tool")
        return ToolCallError(code=-32601, message=f"Unknown tool: {tool_name[:128]}")
    except ValidationError as exc:
        _log("error", "validation")
        return ToolCallError(
            code=-32602,
            message=_summarize_validation_error(exc.messages),
            data=exc.messages,
        )
    except PermissionError as exc:
        logger.warning(
            "mcp_tool_permission_denied",
            extra={
                "event": "mcp_tool_permission_denied",
                "tool_name": tool_name,
                "request_id": request_id,
                "scope_count": scope_count,
            },
            exc_info=exc,
        )
        _log("error", "authorization")
        data: dict[str, object] = {"category": "authorization", "status_code": 403}
        if not isinstance(exc, McpMissingScopeError):
            return ToolCallError(
                code=-32003,
                message=AUTHORIZATION_ERROR_MESSAGE,
                data=data,
                status_code=403,
                www_authenticate='Bearer realm="pandects-mcp"',
            )
        return ToolCallError(
            code=-32003,
            message=(
                f"{AUTHORIZATION_ERROR_MESSAGE} It needs the permission {exc.scope}, which your sign-in does "
                "not include. Sign in again and allow it."
            ),
            data={**data, "required_scope": exc.scope},
            status_code=403,
            www_authenticate=insufficient_scope_challenge(principal, missing_scope=exc.scope),
        )
    except McpOutputValidationError as exc:
        logger.exception(
            "mcp_tool_output_validation_failed",
            extra={
                "event": "mcp_tool_output_validation_failed",
                "tool_name": tool_name,
                "request_id": request_id,
                "scope_count": scope_count,
            },
        )
        _log("error", "output_validation")
        return ToolCallError(
            code=-32603,
            message="Tool result violated the advertised output contract.",
            data=exc.messages,
        )
    except HTTPException as exc:
        _log("error", _tool_http_exception_category(exc))
        error_code, error_message, error_data = _tool_http_exception_response(exc)
        return ToolCallError(code=error_code, message=error_message, data=error_data)
    except Exception:
        db.session.rollback()
        logger.exception("mcp_tool_internal_error")
        _log("error", "internal_error")
        return ToolCallError(code=-32603, message="Internal server error.")
    _log("ok")
    # The metrics tool reports the registry as of the end of its own call.
    if tool_name == "get_server_metrics" and isinstance(result.structured_content, dict):
        result = result.__class__(
            text=result.text,
            structured_content=metrics_registry.snapshot(),
        )
    return result


def _stream_tool_call_response(
    *,
    request_id: object,
    tool_name: str,
    arguments: dict[str, object],
    principal: McpPrincipal,
    deps: McpDeps,
    progress_token: object,
) -> Response:
    def _progress_event(progress: float, total: float, message: str) -> dict[str, object]:
        return {
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {
                "progressToken": progress_token,
                "progress": progress,
                "total": total,
                "message": message,
            },
        }

    def _invoke() -> McpToolResult:
        return call_tool(
            tool_name,
            arguments=arguments,
            principal=principal,
            sections_service_deps=deps.sections_service_deps,
            agreements_deps=deps.agreements_deps,
            reference_data_deps=deps.reference_data_deps,
            tax_clauses_service_deps=deps.tax_clauses_service_deps,
        )

    def generator() -> Iterator[str]:
        yield _encode_sse_event(
            _progress_event(0.0, 1.0, f"Starting {tool_name}")
        )
        outcome = _dispatch_tool_call(
            _invoke, tool_name=tool_name, request_id=request_id, principal=principal
        )
        if isinstance(outcome, ToolCallError):
            yield _encode_sse_event(
                {"jsonrpc": "2.0", "id": request_id, "error": outcome.error_payload()}
            )
            return
        yield _encode_sse_event(
            _progress_event(1.0, 1.0, f"{tool_name} complete")
        )
        yield _encode_sse_event(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": _tool_call_result(outcome, tool_name=tool_name),
            }
        )

    response = Response(stream_with_context(generator()), status=200)
    response.headers["Content-Type"] = "text/event-stream; charset=utf-8"
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Accel-Buffering"] = "no"
    return _apply_protocol_headers(response)


_PROMPT_TEMPLATES: tuple[dict[str, object], ...] = (
    {
        "name": "compare_agreements",
        "title": "Compare two M&A agreements",
        "description": (
            "Side-by-side comparison of two merger agreements on structure, "
            "deal economics, and negotiated risk allocation. Pulls sections, "
            "key clauses, and metadata via the MCP tools."
        ),
        "arguments": [
            {"name": "agreement_a", "description": "Agreement UUID or party name for deal A.", "required": True},
            {"name": "agreement_b", "description": "Agreement UUID or party name for deal B.", "required": True},
            {"name": "focus", "description": "Optional focus area (e.g. 'MAE', 'closing conditions', 'termination fees').", "required": False},
        ],
        "template": (
            "Compare two M&A agreements.\n\n"
            "Agreement A: {agreement_a}\n"
            "Agreement B: {agreement_b}\n"
            "Focus: {focus}\n\n"
            "1. For a name, pass the party name as `query` to `search_agreements`.\n"
            "   Check the parties and filing date. If given an SEC link, verify the returned `url` against it.\n"
            "   The tools have no URL filter. Ask for a UUID or party name if needed.\n"
            "   Call `get_agreement` with the confirmed `agreement_uuid`.\n"
            "   Leave out `include_xml` to keep the response small.\n"
            "2. Use `suggest_clause_families` to identify relevant labels. Check `coverage` and `fit`.\n"
            "   For each agreement, call `search_sections` with `agreement_uuid`, the selected `standard_id`\n"
            "   array, and `include_snippet=true`. For literal wording, use `text_query`. If a label misses,\n"
            "   repeat the text search without `standard_id` and keep the agreement filter.\n"
            "   Use `list_agreement_sections` to browse headings and `get_section` to verify quotations.\n"
            "3. For tax structure, call `get_agreement_tax_clauses` with `agreement_uuid`. Check\n"
            "   `extraction_status` and follow `next_num` while `has_next` is true. If coverage is unknown,\n"
            "   check the document before drawing conclusions.\n"
            "4. Compare structure, consideration, conditions, covenants, remedies, and the focus area\n"
            "   in a table. Link each section you cite to its `pandects_url`. Distinguish facts\n"
            "   from possible explanations."
        ),
    },
    {
        "name": "clause_family_survey",
        "title": "Survey a clause family across a filter",
        "description": (
            "Survey how an M&A clause is drafted across "
            "a filtered subset of agreements (by year, industry, deal type, etc.)."
        ),
        "arguments": [
            {"name": "concept", "description": "Clause concept in plain language (e.g. 'material adverse effect carveouts').", "required": True},
            {"name": "filters", "description": "Free-form filter hints (year range, industry, deal type, counsel).", "required": False},
        ],
        "template": (
            "Survey how '{concept}' is drafted across the filter '{filters}'.\n\n"
            "1. Confirm the agreement filters with `list_filter_options`. Use filters shared by both searches.\n"
            "   Use `suggest_clause_families` to find M&A labels. Check `coverage` and `fit`.\n"
            "   Select by `standard_id` because labels can repeat. If no label fits, skip to step 5.\n"
            "2. For the denominator, call `search_agreements` with the agreement filters and a `standard_id`\n"
            "   array containing every top-level `id` from `get_clause_taxonomy`. Use the agreement search\n"
            "   `total_count` for agreements with any M&A label. If zero, report no labeled matches and skip to step 5.\n"
            "3. Call `search_sections` with the same agreement filters, the selected `standard_id` array,\n"
            "   `include_snippet=true`, and `count_mode=exact`. For literal wording, add `text_query`.\n"
            "   Check `count_metadata.mode` and `total_count_is_approximate`. The section count can be an\n"
            "   estimate. The distinct agreement count, `total_agreement_count`, can be missing.\n"
            "4. Read all pages using `next_num` while `has_next` is true. If a text search has more results\n"
            f"   after page {MAX_TEXT_SEARCH_PAGE}, split it by filing date. Group snippets by wording and verify with `get_section`.\n"
            "   Count each `agreement_uuid` once per variant across all pages. Report each count over the\n"
            "   labeled denominator, with the filters. Link each section you cite to its `pandects_url`.\n"
            "   If you cannot review all matches or `dump_version.hash` changes, withhold percentages\n"
            "   and describe the sample.\n"
            "5. If no label fits or the label search finds nothing, search with `text_query` and the same\n"
            "   agreement filters. Omitting `standard_id` can include unlabeled agreements.\n"
            "   Use this search for examples only. Exclude these hits from prevalence."
        ),
    },
    {
        "name": "deal_trend_brief",
        "title": "Brief on deal trends for a slice",
        "description": (
            "Summarize agreement filings for a given slice "
            "(industry, year range, deal type). Combines summary counts, filters, and trend data."
        ),
        "arguments": [
            {"name": "slice", "description": "Describe the slice (e.g. 'US tech M&A 2018-2024').", "required": True},
        ],
        "template": (
            "Summarize filings for {slice}.\n\n"
            "1. Use `get_agreements_summary` and `get_agreement_trends` for background. Their totals\n"
            "   do not isolate this slice. Confirm filter values with `list_filter_options`.\n"
            "2. Call `search_agreements` with the slice filters. Report `total_count` as the number\n"
            "   of agreements. One deal can have multiple agreements. Use filing years for time trends.\n"
            "3. Call `list_agreements` with the same filters. Pass `next_cursor` back as `cursor` while\n"
            "   `has_next` is true. Count each `agreement_uuid` once. Report consideration mix, missing\n"
            "   values, and counsel by side. If you review only a sample, state the sample size and limit\n"
            "   conclusions to it. Restart if the release changes between pages.\n"
            "4. Use `search_sections` with the applicable filters to check examples across filing years.\n"
            "   Link each section you cite to its `pandects_url`. Distinguish examples from measured trends.\n"
            "   Keep the brief to one page."
        ),
    },
)


def _prompt_definitions() -> list[dict[str, object]]:
    definitions: list[dict[str, object]] = []
    for prompt in _PROMPT_TEMPLATES:
        definitions.append(
            {
                "name": prompt["name"],
                "title": prompt["title"],
                "description": prompt["description"],
                "arguments": prompt["arguments"],
            }
        )
    return definitions


def _missing_prompt_arguments(name: str, arguments: dict[str, object]) -> list[str]:
    """The required arguments of a prompt that are absent or blank."""
    return [
        cast(str, argument["name"])
        for prompt in _PROMPT_TEMPLATES
        if prompt["name"] == name
        for argument in cast(list[dict[str, object]], prompt["arguments"])
        if argument["required"] and not str(arguments.get(cast(str, argument["name"])) or "").strip()
    ]


def _render_prompt(name: str, arguments: dict[str, object]) -> dict[str, object] | None:
    for prompt in _PROMPT_TEMPLATES:
        if prompt["name"] != name:
            continue
        template = cast(str, prompt["template"])
        rendered = template
        for arg_def in cast(list[dict[str, object]], prompt["arguments"]):
            arg_name = cast(str, arg_def["name"])
            value = arguments.get(arg_name, "")
            if not isinstance(value, str):
                value = json.dumps(value)
            rendered = rendered.replace("{" + arg_name + "}", value or "(unspecified)")
        return {
            "description": prompt["description"],
            "messages": [
                {
                    "role": "user",
                    "content": {"type": "text", "text": rendered},
                }
            ],
        }
    return None


_RESOURCE_DEFINITIONS: tuple[dict[str, object], ...] = (
    {
        "uri": "pandects://capabilities",
        "name": "Pandects MCP capabilities",
        "description": (
            "Compact server index (the default get_server_capabilities payload): server info, "
            "auth help, changelog summary, one-line tool index, research workflows, and the "
            "names of the larger reference sections that tool can return on request."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "pandects://auth-help",
        "name": "Authentication help",
        "description": "How to obtain and refresh bearer tokens for Pandects MCP.",
        "mimeType": "application/json",
    },
    {
        "uri": "pandects://tools-manifest",
        "name": "Tools manifest",
        "description": (
            "Lightweight index of every tool: name, one-line description, required scopes, "
            "and top-level parameter names with their types. Cheaper than tools/list; "
            "read this first to orient before loading individual tool schemas."
        ),
        "mimeType": "application/json",
    },
)


def _resource_definitions() -> list[dict[str, object]]:
    return [dict(resource) for resource in _RESOURCE_DEFINITIONS]


def _tools_manifest_payload() -> list[dict[str, object]]:
    from backend.mcp.tools import _tool_specs

    entries: list[dict[str, object]] = []
    for spec in _tool_specs():
        raw_params = spec.input_schema.get("properties", {})
        params = raw_params if isinstance(raw_params, dict) else {}
        param_summaries: list[dict[str, object]] = [
            {"name": k, "type": v["type"] if isinstance(v, dict) and "type" in v else "any"}
            for k, v in params.items()
        ]
        entries.append(
            {
                "name": spec.name,
                "description": spec.description,
                "scopes": list(spec.scopes),
                "selection_hint": spec.selection_hint,
                "parameters": param_summaries,
                "pagination": spec.pagination,
            }
        )
    return entries


def _read_resource(uri: str) -> list[dict[str, object]] | None:
    from backend.mcp.tools import _server_capabilities_payload

    if uri == "pandects://capabilities":
        payload = _server_capabilities_payload()
        return [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(payload, separators=(",", ":"), default=str),
            }
        ]
    if uri == "pandects://auth-help":
        payload = _server_capabilities_payload().get("auth_help", {})
        return [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(payload, separators=(",", ":"), default=str),
            }
        ]
    if uri == "pandects://tools-manifest":
        return [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(_tools_manifest_payload(), separators=(",", ":"), default=str),
            }
        ]
    return None


def _ensure_object_payload() -> dict[str, object]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValueError(INVALID_JSON_RPC_PAYLOAD_MESSAGE)
    return cast(dict[str, object], body)


def _request_id_from_json_body() -> object:
    body = request.get_json(silent=True)
    if isinstance(body, dict):
        return body.get("id")
    return None


def _log_mcp_tool_event(
    *,
    tool_name: str,
    outcome: str,
    latency_ms: int,
    request_id: object,
    scope_count: int,
    error_category: str | None = None,
) -> None:
    logger.info(
        "mcp_tool_call",
        extra={
            "event": "mcp_tool_call",
            "tool_name": tool_name,
            "outcome": outcome,
            "latency_ms": latency_ms,
            "request_id": request_id,
            "scope_count": scope_count,
            "error_category": error_category,
        },
    )
    metrics_registry.record_tool_call(
        tool_name=tool_name,
        latency_ms=latency_ms,
        outcome=outcome,
        error_category=error_category,
    )
    # Durable per-user rollup (mcp_usage_hourly); the in-memory registry above
    # resets on every deploy. The principal is stashed on g by the dispatcher.
    principal = getattr(g, "mcp_principal", None)
    user_id = getattr(principal, "user_id", None)
    if isinstance(user_id, str) and user_id:
        record_mcp_tool_usage(
            user_id=user_id,
            client_id=getattr(principal, "client_id", None),
            tool_name=tool_name,
            outcome=outcome,
            error_category=error_category,
            latency_ms=latency_ms,
            request_bytes=int(request.content_length or 0),
        )
