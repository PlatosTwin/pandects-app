"""Field lists, JSON response schemas, prompt text and the shared enum validator for transaction metadata."""

from __future__ import annotations

import copy
from typing import Any, TypeVar

# A JSON-shaped dict: a JSON schema for a model response.
_JsonDict = dict[str, Any]  # pyright: ignore[reportExplicitAny]
_T = TypeVar("_T")


DEAL_TYPE_ALLOWED = (
    "merger",
    "stock_acquisition",
    "asset_acquisition",
    "tender_offer",
    "membership_interest_purchase",
)

WEB_SEARCH_CITABLE_FIELDS = (
    "consideration_type",
    "purchase_price.cash",
    "purchase_price.stock",
    "purchase_price.assets",
    "purchase_price.rollover",
    "purchase_price.buyer_owned",
    "target_public",
    "acquirer_public",
    "target_pe",
    "acquirer_pe",
    "target_industry",
    "acquirer_industry",
    "announce_date",
    "close_date",
    "deal_status",
    "attitude",
    "purpose",
)

CITABLE_FIELDS_WITH_DEAL_TYPE = WEB_SEARCH_CITABLE_FIELDS + ("deal_type",)

NON_CORE_CITATION_OPTIONAL_FIELDS = (
    "announce_date",
    "close_date",
    "target_pe",
    "acquirer_pe",
    "target_industry",
    "acquirer_industry",
    "deal_status",
    "attitude",
    "purpose",
    # A stored rollover may predate the citation rule; a missing citation is logged,
    # not fatal, so retries of such rows do not fail.
    "purchase_price.rollover",
    # The buyer-owned stake is new too; the same rule keeps retries of older rows safe.
    "purchase_price.buyer_owned",
)

# A 0 or negative answer for these fields means "no value": it is stored as null and a
# retry treats it as no answer, so it never replaces a stored value.
NON_POSITIVE_MEANS_NO_ANSWER_FIELDS = (
    "purchase_price.rollover",
    "purchase_price.buyer_owned",
)


def _no_answer_if_non_positive(value: _T) -> _T | None:  # pyright: ignore[reportUnusedFunction]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value <= 0:
        return None
    return value


TOKEN_USAGE_REQUIRED_FIELDS = ("input_tokens", "output_tokens", "total_tokens")
RETRY_FOCUS_FIELD_ORDER = (
    "consideration_type",
    "purchase_price.cash",
    "purchase_price.stock",
    "purchase_price.assets",
    "purchase_price.rollover",
    "purchase_price.buyer_owned",
    "target_public",
    "acquirer_public",
    "announce_date",
    "close_date",
    "deal_status",
    "target_pe",
    "acquirer_pe",
    "target_industry",
    "acquirer_industry",
    "attitude",
    "purpose",
)


def json_schema_transaction_metadata() -> _JsonDict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "consideration_type": {
                "type": "string",
                "enum": ["all_cash", "all_stock", "mixed", "unknown"],
            },
            "purchase_price": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    # USD amounts. Use 0 only when confidently absent; use null when unknown.
                    "cash": {"type": ["number", "null"], "minimum": 0},
                    "stock": {"type": ["number", "null"], "minimum": 0},
                    "assets": {"type": ["number", "null"], "minimum": 0},
                    "rollover": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Value in USD at the deal price of target equity that sellers, management or other "
                            "holders exchange for equity of the buyer or its parent instead of selling it; "
                            "it is not part of cash, stock or assets, and is null when the deal has no rollover "
                            "or no source states its size."
                        ),
                    },
                    "buyer_owned": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Value in USD at the deal price of target shares that the acquirer, or the holder "
                            "that controls the acquirer, already holds before the deal (a parent that buys the "
                            "minority of its subsidiary, a controlling holder that takes its company private, "
                            "a bidder's prior stake); it is not part of cash, stock, assets or the total, and is "
                            "null when there is no prior stake, no source states its size, or the deal is a "
                            "SPAC business combination."
                        ),
                    },
                },
                "required": ["cash", "stock", "assets", "rollover", "buyer_owned"],
            },
            "target_public": {"type": ["boolean", "null"]},
            "acquirer_public": {"type": ["boolean", "null"]},
            "target_pe": {"type": ["boolean", "null"]},
            "acquirer_pe": {"type": ["boolean", "null"]},
            "target_industry": {"type": ["string", "null"]},
            "acquirer_industry": {"type": ["string", "null"]},
            # Deal timeline
            "announce_date": {
                "type": ["string", "null"],
                "pattern": r"^\d{4}-\d{2}-\d{2}$",
            },
            "close_date": {
                "type": ["string", "null"],
                "pattern": r"^\d{4}-\d{2}-\d{2}$",
            },
            "deal_status": {
                "anyOf": [
                    {"type": "string", "enum": ["pending", "complete", "cancelled", "unknown"]},
                    {"type": "null"},
                ]
            },
            # Deal characteristics
            "attitude": {
                "anyOf": [
                    {"type": "string", "enum": ["friendly", "hostile", "unsolicited"]},
                    {"type": "null"},
                ]
            },
            "deal_type": {
                "anyOf": [
                    {
                        "type": "string",
                        "enum": list(DEAL_TYPE_ALLOWED),
                    },
                    {"type": "null"},
                ]
            },
            "purpose": {
                "anyOf": [
                    {"type": "string", "enum": ["strategic", "financial"]},
                    {"type": "null"},
                ]
            },
            "metadata_sources": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "field": {
                                    "type": "string",
                                    "enum": list(CITABLE_FIELDS_WITH_DEAL_TYPE),
                                },
                                "url": {"type": "string"},
                                "source_type": {"type": "string", "minLength": 1},
                                "published_at": {
                                    "type": ["string", "null"],
                                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                                },
                                "locator": {"type": ["string", "null"]},
                                "excerpt": {"type": "string", "minLength": 1},
                            },
                            "required": ["field", "url", "source_type", "published_at", "locator", "excerpt"],
                        },
                    },
                    "notes": {"type": ["string", "null"]},
                },
                "required": ["citations", "notes"],
            },
        },
        "required": [
            "consideration_type",
            "purchase_price",
            "target_public",
            "acquirer_public",
            "target_pe",
            "acquirer_pe",
            "target_industry",
            "acquirer_industry",
            "announce_date",
            "close_date",
            "deal_status",
            "attitude",
            "deal_type",
            "purpose",
            "metadata_sources",
        ],
    }


def json_schema_transaction_metadata_web_search_only() -> _JsonDict:
    """Schema for web-search mode: same as full but omit deal_type (collected offline)."""
    full = copy.deepcopy(json_schema_transaction_metadata())
    props = {k: v for k, v in full["properties"].items() if k not in ("deal_type",)}  # pyright: ignore[reportAny]
    required = [k for k in full["required"] if k != "deal_type"]  # pyright: ignore[reportAny]
    # Remove deal_type from metadata_sources.citations.field enum if present
    if "metadata_sources" in props and "properties" in props["metadata_sources"]:
        cites = props["metadata_sources"]["properties"].get("citations", {})  # pyright: ignore[reportAny]
        if "items" in cites and "properties" in cites["items"]:
            field_prop = cites["items"]["properties"].get("field", {})  # pyright: ignore[reportAny]
            if "enum" in field_prop:
                field_prop["enum"] = [x for x in field_prop["enum"] if x != "deal_type"]  # pyright: ignore[reportAny]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": props,
        "required": required,
    }


TX_METADATA_INSTRUCTIONS_WEB_SEARCH = (
    "You are an expert M&A research analyst. For the provided transaction details, "
    "and using trusted sources only (via the websearch tool), find: "
    "1) consideration_type using EXACTLY one of: 'all_cash', 'all_stock', 'mixed', 'unknown'. "
    "If any asset/non-cash/non-stock component is present, classify as 'mixed'. "
    "Cash paid only in lieu of fractional shares does not make a deal mixed; such a deal is 'all_stock'. "
    "Rolled-over equity never changes consideration_type: a cash buyout with a management rollover is 'all_cash'. "
    "2) the purchase price components (USD), without accounting for any assumed debt, notes, etc. "
    "(i.e., equity value / consideration paid to sellers, not enterprise value). "
    "Return full USD amounts (e.g., $4.18 billion -> 4180000000), not shorthand units; "
    "Never convert non-USD prices into USD yourself. "
    "If the deal value is stated only in a non-USD currency, set all purchase_price fields to null and explain that briefly in `metadata_sources.notes`. "
    "If sources only provide enterprise value / transaction value including assumed debt and you cannot isolate equity consideration, use null for purchase price. "
    "Report the consideration agreed at signing/announcement as stated in the merger agreement or announcement press release, "
    "not acquisition-date fair values, purchase-accounting totals from later 10-K/10-Q filings, or closing statements with adjustments. "
    "Exclude debt payoff, transaction expenses, deposits and expense reimbursements from the price. "
    "Contingent consideration (earn-outs, milestone payments, CVRs) is not part of the price; count only fixed consideration. "
    "Value the stock component as the shares issued to the target's holders times the acquirer share price used in the announcement; "
    "never value all post-merger shares. "
    "Target equity that sellers, management or other holders exchange for equity of the buyer or its parent "
    "instead of selling it (rolled-over equity) goes only in purchase_price.rollover, valued in USD at the deal price; "
    "it is never part of cash, stock or assets. Use null for rollover when the deal has none or no source states its size. "
    "Target shares that the acquirer, or the holder that controls the acquirer, already holds before the deal "
    "(a parent that buys the minority of its subsidiary, a controlling holder that takes its company private, "
    "a bidder's prior stake) go only in purchase_price.buyer_owned, valued in USD at the deal price; "
    "they are never part of cash, stock, assets or the price, which covers only what is acquired. "
    "A buyer-owned stake never changes consideration_type. "
    "Use null for buyer_owned when there is no prior stake, no source states its size, "
    "or the deal is a SPAC business combination. "
    "3) whether the target was public or private at announcement. Public means the target itself is publicly traded (listed or OTC) or is an SEC reporting issuer; "
    "if the target is a privately held subsidiary of a public parent, treat the target as private unless the target itself is publicly traded/SEC-reporting. "
    "If you cannot determine, use null. "
    "4) whether the acquirer was public or private at announcement. Public means the acquirer itself is publicly traded (listed or OTC) or is an SEC reporting issuer; "
    "if the acquirer is a privately held acquisition vehicle controlled by a public/PE parent, treat the acquirer as private unless it is itself publicly traded/SEC-reporting. "
    "A SPAC or blank-check company listed on an exchange is public. "
    "If you cannot determine, use null. "
    "5) whether the target was owned by a private equity shop; "
    "6) whether the acquirer was a private equity shop; "
    "7) the target industry using the NAICS 2017 subsector code as digits only (prefer 3-digit subsector; if only 2-digit sector is available, return that; otherwise null); "
    "8) the acquirer industry using the NAICS 2017 subsector code as digits only (prefer 3-digit subsector; if only 2-digit sector is available, return that; otherwise null). "
    "In NAICS 2017, software and publishing are 511 and broadcasting is 515, not the 2022 codes 513 and 516; "
    "9) announce_date: the date the deal was publicly announced (YYYY-MM-DD); "
    "10) close_date: the date the deal closed (YYYY-MM-DD), or null if not completed; "
    "11) deal_status: 'pending', 'complete', or 'cancelled' (use 'unknown' if unclear); "
    "for a deal announced more than 6 months ago, look for completion or termination news before answering 'pending'; "
    "12) attitude: 'friendly', 'hostile', or 'unsolicited' (use null if unclear); "
    "13) purpose: 'strategic' or 'financial' (use null if unclear). "
    "Do not extract or return target, acquirer, or deal_type (those are provided separately). "
    "For fields where you don't know the answer, use null. "
    "Do a sanity check before completing, and dig deeper if need be—e.g., "
    "if you think total consideration is $19, that is probably wrong, as it's too small; "
    "if you think consideration_type is mixed, at least one purchase_price component should be non-zero unless price is unknown; "
    "etc. "
    "Always start from the provided SEC filing URL when available, then expand web search as needed. "
    "Prefer primary sources in this order: SEC filing pages/documents, company/investor press releases, "
    "then reputable financial wires; avoid tertiary aggregators when a primary source is available. "
    "Use no more than 12 web searches for this transaction. "
    "Stop searching once every non-null output field has citation coverage and no unresolved source conflicts remain. "
    "Avoid redundant lookups; do not re-run materially identical searches unless needed to resolve a conflict. "
    "For sources, populate `metadata_sources.citations` with one evidence record per supported field. "
    "Each evidence record must include the field name, URL, source_type, published_at when available, locator when available, and a short supporting excerpt. "
    "Every non-null output field must appear in at least one citation record's `field`. "
    "When sources conflict, prefer SEC/company-primary sources and explain conflict resolution in notes. "
    "If you couldn't find a field, do not guess; say why briefly in `metadata_sources.notes`."
)

TX_METADATA_RETRY_INSTRUCTIONS_WEB_SEARCH = (
    "This is a retry for partially-complete metadata. "
    "Prioritize the explicitly listed focus fields first. "
    "Treat the listed known trusted metadata as locked context and do not spend search budget re-finding it. "
    "If you find stronger contradictory evidence for a locked field, you may revise it, but only if you cite that stronger evidence. "
    "If you do not find stronger contradictory evidence, echo the locked value back unchanged in the JSON output. "
    "Do not return null for a locked field unless you have stronger evidence that the prior value is wrong and you explain that in notes."
)


# --- Offline mode: target, acquirer, deal_type from document only ---

def json_schema_offline_metadata() -> _JsonDict:
    """JSON schema for offline extraction: target, acquirer, deal_type only."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "target": {"type": ["string", "null"]},
            "acquirer": {"type": ["string", "null"]},
            "deal_type": {
                "anyOf": [
                    {"type": "string", "enum": list(DEAL_TYPE_ALLOWED)},
                    {"type": "null"},
                ]
            },
        },
        "required": ["target", "acquirer", "deal_type"],
    }


TX_METADATA_OFFLINE_INSTRUCTIONS = (
    "You are an expert at reading M&A agreement documents. "
    "Using ONLY the provided document text (no external knowledge or web search), extract: "
    "1) target: the full legal or customary name of the company being acquired (the target). Use null if not clearly stated. "
    "2) acquirer: the full legal or customary name of the company acquiring (the acquirer/buyer). Use null if not clearly stated. "
    "For SPAC / de-SPAC business combination agreements with multiple parties (a SPAC, a new holding company "
    "often defined as 'Pubco' or 'Holdco', and one or more Merger Subs), the acquirer is the SPAC itself — "
    "the party with the trust account, usually defined as the 'Purchaser' or 'SPAC' and typically named "
    "'... Acquisition Corp.' — NOT the new holding company that survives the combination and NOT a Merger Sub. "
    "3) deal_type: exactly one of 'merger', 'stock_acquisition', 'asset_acquisition', 'tender_offer', 'membership_interest_purchase', or null if unclear. "
    "Be precise: use names as they appear in the document (e.g. in the introductory recitals or header). "
    "Return only valid JSON matching the schema; no commentary."
)


def _validate_nullable_enum_standalone(  # pyright: ignore[reportUnusedFunction]
    v: object | None, *, field_name: str, allowed: tuple[str, ...]
) -> str | None:
    if v is None:
        return None
    if not isinstance(v, str):
        raise TypeError(f"{field_name} must be a string or null.")
    if v not in allowed:
        raise TypeError(f"{field_name} must be one of {allowed} or null.")
    return v


def json_schema_offline_counsel() -> _JsonDict:
    """JSON schema for offline counsel extraction."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "target_counsel": {"type": ["string", "null"]},
            "acquirer_counsel": {"type": ["string", "null"]},
        },
        "required": ["target_counsel", "acquirer_counsel"],
    }


TX_METADATA_OFFLINE_COUNSEL_INSTRUCTIONS = (
    "You are an expert at reading M&A agreement documents. "
    "Using ONLY the provided section text plus the provided target and acquirer party names, "
    "extract the law firm serving as counsel to each side. "
    "Return two fields: "
    "1) target_counsel: the law firm representing the target/seller/company being acquired. "
    "2) acquirer_counsel: the law firm representing the acquirer/buyer/parent. "
    "If either side is unclear, return null for that field. "
    "Return the firm name only, not individual lawyers, addresses, or extra commentary. "
    "Return only valid JSON matching the schema; no commentary."
)
