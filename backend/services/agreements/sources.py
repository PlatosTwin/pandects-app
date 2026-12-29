"""The sources behind an agreement's deal details, as stored by the ETL."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, cast

from backend.core.deps import AgreementsDeps

SOURCE_COLUMNS: tuple[str, ...] = ("metadata_sources", "metadata_uncited_fields")

# The ETL cites its own field names. Callers get the names the payload uses.
_PAYLOAD_FIELDS: dict[str, str] = {
    "consideration_type": "transaction_consideration",
    "target_public": "target_type",
    "acquirer_public": "acquirer_type",
    "purchase_price.total": "transaction_price_total",
    "purchase_price.stock": "transaction_price_stock",
    "purchase_price.cash": "transaction_price_cash",
    "purchase_price.assets": "transaction_price_assets",
    "purchase_price.rollover": "transaction_price_rollover",
    "purchase_price.buyer_owned": "transaction_price_buyer_owned",
}


def source_columns(deps: AgreementsDeps) -> list[Any]:
    """Labeled select columns for ``agreement_sources``."""
    return [getattr(deps.Agreements, name).label(name) for name in SOURCE_COLUMNS]


def _load(value: object) -> object:
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        # Blank, or prose: one early agreement holds a paragraph of notes here.
        return None


def _citations(stored: object) -> list[dict[str, object]]:
    """Every stored citation. Older rows hold some, or all, of them at the top level."""
    found: list[dict[str, object]] = []
    if isinstance(stored, dict):
        blob = cast(dict[str, object], stored)
        for holder in (blob.get("metadata_sources"), blob):
            if isinstance(holder, dict):
                citations = cast(dict[str, object], holder).get("citations")
                if isinstance(citations, list):
                    found += [cast(dict[str, object], c) for c in cast(list[object], citations) if isinstance(c, dict)]
    return found


def _text(citation: Mapping[str, object], key: str) -> str | None:
    value = citation.get(key)
    return value.strip() or None if isinstance(value, str) else None


def agreement_sources(row_map: Mapping[str, object]) -> dict[str, object]:
    """``sources`` and ``uncited_fields`` for a row selected with ``source_columns``."""
    sources: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    for citation in _citations(_load(row_map.get("metadata_sources"))):
        url = _text(citation, "url")
        if url is None or not url.startswith(("https://", "http://")):
            continue
        # The oldest citations name several fields at once and hold no quote.
        names = citation.get("fields") or [citation.get("field")]
        for name in cast(list[object], names) if isinstance(names, list) else []:
            if not isinstance(name, str):
                continue
            source: dict[str, object] = {
                "field": _PAYLOAD_FIELDS.get(name, name),
                "url": url,
                "source_type": _text(citation, "source_type"),
                "published_at": _text(citation, "published_at"),
                "locator": _text(citation, "locator"),
                "quote": _text(citation, "excerpt"),
                "model": _text(citation, "model"),
            }
            key = (source["field"], url, source["quote"])
            if key not in seen:
                seen.add(key)
                sources.append(source)
    uncited = _load(row_map.get("metadata_uncited_fields"))
    return {
        "sources": sources,
        "uncited_fields": [
            _PAYLOAD_FIELDS.get(name, name)
            for name in (cast(list[object], uncited) if isinstance(uncited, list) else [])
            if isinstance(name, str)
        ],
    }
