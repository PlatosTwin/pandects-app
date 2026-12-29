"""The sources behind an agreement's deal details, as stored by the ETL."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, cast

from backend.core.deps import AgreementsDeps

# The deal details that the ETL looks up and cites: its own field name, then the payload's.
_PAYLOAD_FIELDS: dict[str, str] = {
    "purchase_price.total": "transaction_price_total",
    "purchase_price.stock": "transaction_price_stock",
    "purchase_price.cash": "transaction_price_cash",
    "purchase_price.assets": "transaction_price_assets",
    "purchase_price.rollover": "transaction_price_rollover",
    "purchase_price.buyer_owned": "transaction_price_buyer_owned",
    "consideration_type": "transaction_consideration",
    "target_public": "target_type",
    "acquirer_public": "acquirer_type",
    "target_pe": "target_pe",
    "acquirer_pe": "acquirer_pe",
    "target_industry": "target_industry",
    "acquirer_industry": "acquirer_industry",
    "announce_date": "announce_date",
    "close_date": "close_date",
    "deal_status": "deal_status",
    "attitude": "attitude",
    "deal_type": "deal_type",
    "purpose": "purpose",
}
# Refuses the few stored links that have a note after the address, two addresses, or a broken host.
_LINK = re.compile(r"https?://[\w-]+(\.[\w-]+)+(:\d+)?([/?#]\S*)?")


def sources_column(deps: AgreementsDeps) -> Any:
    """Labeled select column for ``agreement_sources``."""
    return deps.Agreements.metadata_sources.label("metadata_sources")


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


def agreement_sources(stored: object, payload: Mapping[str, object]) -> dict[str, object]:
    """``sources`` from a ``metadata_sources`` value, and the ``payload`` values that have none.

    The stored source type is left out: it is free text that also holds internal notes.
    """
    sources: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    for citation in _citations(_load(stored)):
        url = _text(citation, "url")
        if url is None or not _LINK.fullmatch(url):
            continue
        # The oldest citations name several fields at once and hold no quote.
        names = citation.get("fields") or [citation.get("field")]
        for name in cast(list[object], names) if isinstance(names, list) else []:
            if not isinstance(name, str) or name not in _PAYLOAD_FIELDS:
                continue
            source: dict[str, object] = {
                "field": _PAYLOAD_FIELDS[name],
                "url": url,
                "published_at": _text(citation, "published_at"),
                "locator": _text(citation, "locator"),
                "quote": _text(citation, "excerpt"),
                "model": _text(citation, "model"),
            }
            key = tuple(source.values())
            if key not in seen:
                seen.add(key)
                sources.append(source)
    cited = {source["field"] for source in sources}
    return {
        "sources": sources,
        "uncited_fields": [
            field for field in _PAYLOAD_FIELDS.values() if field not in cited and payload.get(field) is not None
        ],
    }
