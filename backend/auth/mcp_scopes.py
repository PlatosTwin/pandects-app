from __future__ import annotations

import os


DEFAULT_MCP_SCOPES = (
    "sections:search",
    "agreements:search",
    "agreements:read",
    "agreements:read_fulltext",
)


def mcp_supported_scopes() -> tuple[str, ...]:
    raw = os.environ.get("MCP_SUPPORTED_SCOPES", "").strip()
    if not raw:
        return DEFAULT_MCP_SCOPES
    return tuple(part.strip() for part in raw.split(",") if part.strip())
