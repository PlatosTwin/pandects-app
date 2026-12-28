"""Read message text and usage from response objects without loading an API client."""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false
from __future__ import annotations

from typing import Any


def extract_output_text_from_batch_body(body: dict[str, Any]) -> str:
    """Pull assistant message text from a Responses API body payload."""
    output = body.get("output")
    if not isinstance(output, list):
        raise ValueError(f"Expected body.output to be a list, got {type(output).__name__}")

    msg_blocks = [o for o in output if o.get("type") == "message"]
    if not msg_blocks:
        raise ValueError("No assistant message block in output.")

    contents = msg_blocks[0].get("content")
    if not isinstance(contents, list):
        raise ValueError(
            f"Expected message content to be a list, got {type(contents).__name__}"
        )

    text_items = [c for c in contents if isinstance(c, dict) and "text" in c]
    if not text_items:
        raise ValueError("Assistant message has no text content.")

    raw_text = text_items[0]["text"]
    if not isinstance(raw_text, str):
        raise ValueError(f"Expected text to be a string, got {type(raw_text).__name__}")
    return raw_text


def extract_response_usage(resp: object) -> dict[str, int]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        raise ValueError("web-search response missing usage.")
    if hasattr(usage, "model_dump"):
        usage_obj = usage.model_dump()
    elif isinstance(usage, dict):
        usage_obj = usage
    else:
        raise TypeError("web-search response usage must be a dict-like object.")

    extracted: dict[str, int] = {}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        value = usage_obj.get(key)
        if not isinstance(value, int):
            raise TypeError(f"web-search response usage.{key} must be an integer.")
        extracted[key] = value
    return extracted


def extract_web_search_count(resp: object) -> int:
    output = getattr(resp, "output", None)
    if output is None:
        return 0
    if not isinstance(output, list):
        raise TypeError("web-search response output must be a list when present.")

    search_count = 0
    for item in output:
        item_type = getattr(item, "type", None)
        if item_type != "web_search_call":
            continue
        action = getattr(item, "action", None)
        if getattr(action, "type", None) == "search":
            search_count += 1
    return search_count
