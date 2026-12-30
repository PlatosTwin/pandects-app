# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false
"""Turn a web-search metadata response into database update params."""

from __future__ import annotations

import copy
import json
import re
from datetime import date, datetime
from typing import Any, TypedDict, cast

from etl.domain.i_tx_metadata_schema import (
    CITABLE_FIELDS_WITH_DEAL_TYPE,
    DEAL_TYPE_ALLOWED,
    NON_CORE_CITATION_OPTIONAL_FIELDS,
    TOKEN_USAGE_REQUIRED_FIELDS,
    _no_answer_if_non_positive,  # pyright: ignore[reportPrivateUsage]
    _validate_nullable_enum_standalone,  # pyright: ignore[reportPrivateUsage]
)


# Owner ruling; do not change without the owner. A deal still "pending" with a filing
# date this many years ago or more gets no deal_status.
PENDING_MAX_AGE_YEARS = 3

# The codes that a new answer can use. They are the codes of `naics_sectors` and
# `naics_sub_sectors`, the public catalog, which holds NAICS 2017 codes. The site
# leaves another code out of its subsector's name, filter, and trend. The catalog
# also has 516, an old code for internet publishing. NAICS 2022 uses 516 for
# broadcasting, so a new answer must say 515 (broadcasting) or 519 (internet
# publishing). Change this set together with those tables.
NAICS_CATALOG_CODES = frozenset(
    (
        "11 21 22 23 31 32 33 42 44 45 48 49 51 52 53 54 55 56 61 62 71 72 81 92 "
        "111 112 113 114 115 211 212 213 221 236 237 238 311 312 313 314 315 316 "
        "321 322 323 324 325 326 327 331 332 333 334 335 336 337 339 423 424 425 "
        "441 442 443 444 445 446 447 448 451 452 453 454 481 482 483 484 485 486 "
        "487 488 491 492 493 511 512 515 517 518 519 521 522 523 524 525 531 "
        "532 533 541 551 561 562 611 621 622 623 624 711 712 713 721 722 811 812 "
        "813 814 921"
    ).split()
)


class TxMetadataUpdateParams(TypedDict):
    """Bind params for the web-search tx metadata UPDATE; keys match its SQL bind names."""

    consideration: str | None
    price_cash: float | None
    price_stock: float | None
    price_assets: float | None
    price_rollover: float | None
    price_buyer_owned: float | None
    price_total: float | None
    target_type: str | None
    acquirer_type: str | None
    target_pe: bool | None
    acquirer_pe: bool | None
    target_industry: str | None
    acquirer_industry: str | None
    announce_date: str | None
    close_date: str | None
    deal_status: str | None
    attitude: str | None
    purpose: str | None
    metadata_sources: str
    metadata_uncited_fields: str
    uuid: str


class TxMetadataUpdateParamsWithDealType(TxMetadataUpdateParams):
    """The full builder's params: the web-search params plus deal_type."""

    deal_type: str | None


def build_web_search_runtime_metadata(
    *,
    response_usage: dict[str, Any],
    search_count: int = 0,
) -> dict[str, Any]:
    token_usage: dict[str, int] = {}
    for key in TOKEN_USAGE_REQUIRED_FIELDS:
        value = response_usage.get(key)
        if not isinstance(value, int):
            raise TypeError(f"response_usage.{key} must be an integer.")
        if value < 0:
            raise ValueError(f"response_usage.{key} must be >= 0.")
        token_usage[key] = value
    if search_count < 0:
        raise ValueError("search_count must be >= 0.")
    return {"token_usage": token_usage, "search_count": search_count}


def _parse_optional_date_like(value: object | None, *, field_name: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        s = value.strip()
        m = re.match(r"^(\d{4}-\d{2}-\d{2})$", s)
        if not m:
            raise TypeError(f"{field_name} must be a YYYY-MM-DD string/date/datetime or null.")
        try:
            return datetime.strptime(m.group(1), "%Y-%m-%d").date()
        except ValueError as exc:
            raise TypeError(
                f"{field_name} must be a valid calendar date in YYYY-MM-DD format."
            ) from exc
    raise TypeError(f"{field_name} must be a YYYY-MM-DD string/date/datetime or null.")


def _date_years_ago(anchor: date, years: int) -> date:
    if years < 0:
        raise ValueError("years must be non-negative.")
    try:
        return anchor.replace(year=anchor.year - years)
    except ValueError:
        # Handle leap day edge case.
        return anchor.replace(year=anchor.year - years, month=2, day=28)


def _sanitize_web_search_metadata_obj(
    tx_metadata_obj: dict[str, Any],
    *,
    filing_date: object | None,
    pending_max_age_years: int,
    today: date | None = None,
) -> dict[str, Any]:
    sanitized = copy.deepcopy(tx_metadata_obj)
    metadata_sources = sanitized.get("metadata_sources")
    if isinstance(metadata_sources, dict):
        citations = metadata_sources.get("citations")
        if isinstance(citations, list):
            for citation in citations:
                if not isinstance(citation, dict):
                    continue
                published_at = citation.get("published_at")
                if published_at is None:
                    continue
                try:
                    _ = _parse_optional_date_like(
                        published_at,
                        field_name="metadata_sources.citations[].published_at",
                    )
                except (TypeError, ValueError):
                    citation["published_at"] = None

    def _safe_date_string(field_name: str) -> str | None:
        raw_value = sanitized.get(field_name)
        if raw_value is None:
            return None
        try:
            parsed = _parse_optional_date_like(raw_value, field_name=field_name)
        except (TypeError, ValueError):
            sanitized[field_name] = None
            return None
        return parsed.isoformat() if parsed is not None else None

    announce_date = _safe_date_string("announce_date")
    close_date = _safe_date_string("close_date")
    deal_status = sanitized.get("deal_status")
    if not isinstance(deal_status, str):
        return sanitized

    if (
        announce_date is not None
        and close_date is not None
        and close_date < announce_date
        and not _close_before_announce_allowed_for_target(sanitized)
    ):
        sanitized["close_date"] = None
        close_date = None
    if deal_status == "complete" and close_date is None:
        sanitized["deal_status"] = None
        return sanitized
    if deal_status == "pending" and close_date is not None:
        sanitized["close_date"] = None
        return sanitized
    if deal_status == "pending":
        try:
            filing_date_obj = _parse_optional_date_like(filing_date, field_name="filing_date")
        except (TypeError, ValueError):
            filing_date_obj = None
        if filing_date_obj is not None:
            cutoff = _date_years_ago(today or date.today(), pending_max_age_years)
            if filing_date_obj <= cutoff:
                sanitized["deal_status"] = None
    return sanitized


def map_consideration_type_to_db(value: str | None) -> str | None:
    if value is None:
        return None
    if value == "all_cash":
        return "cash"
    if value == "all_stock":
        return "stock"
    if value == "mixed":
        return "mixed"
    # Owner ruling; do not change without the owner: "unknown" is stored as NULL.
    if value == "unknown":
        return None
    raise ValueError(f"Unexpected consideration_type: {value}")


def map_public_flag_to_type(value: object | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError("Public flag must be a boolean or null.")
    return "public" if value else "private"


def _close_before_announce_allowed_for_target(tx_metadata_obj: dict[str, Any]) -> bool:
    """Owner ruling; do not change without the owner: a private target may close before
    the announce date. A public or unknown target may not."""
    target_public = tx_metadata_obj.get("target_public")
    if target_public is None:
        return False
    if not isinstance(target_public, bool):
        raise TypeError("target_public must be a boolean or null.")
    return not target_public


def _to_float_or_none(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    raise TypeError("Price component must be a number or null.")


def _validate_naics(code: object | None, *, field_name: str) -> str | None:
    if code is None:
        return None
    if not isinstance(code, str):
        raise TypeError(f"{field_name} must be a string or null.")
    c = code.strip()
    if not re.fullmatch(r"\d{2}|\d{3}", c):
        raise TypeError(f"{field_name} must be a 2- or 3-digit NAICS code string or null.")
    if c not in NAICS_CATALOG_CODES:
        raise TypeError(
            f"{field_name} {c} is not a code of the Pandects industry catalog (NAICS 2017). Use the matching "
            + "code there: 511 for software and publishing, 515 for broadcasting, 519 for internet publishing. "
            + "If there is none, use the 2-digit sector."
        )
    return c


def _validate_date_str(v: object | None, *, field_name: str) -> str | None:
    # Stricter than _parse_optional_date_like: only a string is accepted, and the
    # error messages differ, so the two are kept apart.
    if v is None:
        return None
    if not isinstance(v, str):
        raise TypeError(f"{field_name} must be a string or null.")
    s = v.strip()
    m = re.match(r"^(\d{4}-\d{2}-\d{2})$", s)
    if not m:
        raise TypeError(f"{field_name} must be a YYYY-MM-DD string or null.")
    try:
        _ = datetime.strptime(m.group(1), "%Y-%m-%d")
    except ValueError as exc:
        raise TypeError(f"{field_name} must be a valid calendar date in YYYY-MM-DD format.") from exc
    return m.group(1)


def _price_params(
    tx_metadata_obj: dict[str, Any],
) -> tuple[
    str | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """Consideration, the cash, stock, assets, rollover and buyer-owned legs, and the total."""
    consideration = map_consideration_type_to_db(tx_metadata_obj.get("consideration_type"))
    price = tx_metadata_obj.get("purchase_price")
    if not isinstance(price, dict):
        raise TypeError("purchase_price must be an object.")

    price_cash = _to_float_or_none(price.get("cash"))
    price_stock = _to_float_or_none(price.get("stock"))
    price_assets = _to_float_or_none(price.get("assets"))
    # Rolled-over equity is part of the total but is not a consideration leg.
    # A model may answer 0 for "no rollover"; store null, which needs no citation.
    # A negative answer is invalid and is treated the same way.
    price_rollover = _no_answer_if_non_positive(_to_float_or_none(price.get("rollover")))
    # The buyer's prior stake is not acquired: it is in no leg and never in the total.
    # A 0 ("no prior stake") or negative answer is stored as null, which needs no citation.
    price_buyer_owned = _no_answer_if_non_positive(_to_float_or_none(price.get("buyer_owned")))
    if consideration == "cash" and ((price_stock or 0.0) > 0.0 or (price_assets or 0.0) > 0.0):
        raise ValueError(
            "consideration_type='all_cash' is inconsistent with non-zero stock/assets values."
        )
    if consideration == "stock" and ((price_cash or 0.0) > 0.0 or (price_assets or 0.0) > 0.0):
        raise ValueError(
            "consideration_type='all_stock' is inconsistent with non-zero cash/assets values."
        )

    if consideration == "cash":
        price_total = price_cash
    elif consideration == "stock":
        price_total = price_stock
    else:
        components = (price_cash, price_stock, price_assets)
        known = [value for value in components if value is not None]
        # Zero confirms an absent leg. With an unknown leg, require two positive amounts.
        enough = len(known) == len(components) or sum(value > 0 for value in known) >= 2
        price_total = sum(known) if enough else None
    if price_total is not None and price_total > 0.0 and price_rollover is not None:
        price_total = float(price_total + price_rollover)
    return (
        consideration,
        price_cash,
        price_stock,
        price_assets,
        price_rollover,
        price_buyer_owned,
        price_total,
    )


def _cited_fields(tx_metadata_obj: dict[str, Any]) -> tuple[dict[str, Any], str | None, set[str]]:
    """Check metadata_sources; return it, its notes and the fields its citations cover.

    A stored citation can have no `excerpt`: a text that was no quotation was removed, and the
    link still supports the value. `require_excerpts` refuses such a citation in a new answer.
    """
    sources_obj = tx_metadata_obj.get("metadata_sources")
    if not isinstance(sources_obj, dict):
        raise TypeError("metadata_sources must be an object.")
    citations = sources_obj.get("citations")
    notes = sources_obj.get("notes")
    if not isinstance(citations, list):
        raise TypeError("metadata_sources.citations must be an array.")
    if notes is not None and not isinstance(notes, str):
        raise TypeError("metadata_sources.notes must be a string or null.")
    citation_fields_supported = set(CITABLE_FIELDS_WITH_DEAL_TYPE)
    cited_fields: set[str] = set()
    for c in citations:
        if not isinstance(c, dict):
            raise TypeError("metadata_sources.citations items must be objects.")
        field_name = c.get("field")
        url = c.get("url")
        source_type = c.get("source_type")
        published_at = c.get("published_at")
        locator = c.get("locator")
        excerpt = c.get("excerpt")
        if not isinstance(field_name, str) or field_name not in citation_fields_supported:
            raise TypeError("metadata_sources.citations[].field contains an unsupported value.")
        if not isinstance(url, str) or not url:
            raise TypeError("metadata_sources.citations[].url must be a non-empty string.")
        if not re.match(r"^https?://", url):
            raise TypeError("metadata_sources.citations[].url must start with http:// or https://.")
        if not isinstance(source_type, str) or not source_type.strip():
            raise TypeError("metadata_sources.citations[].source_type must be a non-empty string.")
        if published_at is not None:
            _ = _parse_optional_date_like(published_at, field_name="metadata_sources.citations[].published_at")
        if locator is not None and not isinstance(locator, str):
            raise TypeError("metadata_sources.citations[].locator must be a string or null.")
        if "excerpt" in c and (not isinstance(excerpt, str) or not excerpt.strip()):
            raise TypeError("metadata_sources.citations[].excerpt must be a non-empty string.")
        # Absent on citations stored before the pipeline recorded models.
        if "model" in c and (not isinstance(c["model"], str) or not c["model"].strip()):
            raise TypeError("metadata_sources.citations[].model must be a non-empty string when present.")
        cited_fields.add(field_name)
    return sources_obj, notes, cited_fields


def _deal_status(
    tx_metadata_obj: dict[str, Any],
    *,
    announce_date: str | None,
    close_date: str | None,
    filing_date: object | None,
    pending_max_age_years: int,
    today: date | None,
) -> str | None:
    """Check deal_status against the dates. A pending deal filed too long ago gets no status."""
    deal_status_raw = tx_metadata_obj.get("deal_status")
    deal_status = None
    if deal_status_raw is not None:
        if not isinstance(deal_status_raw, str):
            raise TypeError("deal_status must be a string or null.")
        # Owner ruling; do not change without the owner: "unknown" is stored as NULL.
        if deal_status_raw == "unknown":
            deal_status = None
        else:
            deal_status = _validate_nullable_enum_standalone(
                deal_status_raw,
                field_name="deal_status",
                allowed=("pending", "complete", "cancelled"),
            )
    if (
        announce_date is not None
        and close_date is not None
        and close_date < announce_date
        and not _close_before_announce_allowed_for_target(tx_metadata_obj)
    ):
        raise ValueError("close_date cannot be earlier than announce_date.")
    if deal_status == "complete" and close_date is None:
        raise ValueError("deal_status='complete' requires a non-null close_date.")
    if deal_status == "pending" and close_date is not None:
        raise ValueError("deal_status='pending' requires close_date to be null.")
    filing_date_obj = _parse_optional_date_like(filing_date, field_name="filing_date")
    if deal_status == "pending" and filing_date_obj is not None:
        cutoff = _date_years_ago(today or date.today(), pending_max_age_years)
        if filing_date_obj <= cutoff:
            deal_status = None
    return deal_status


def build_tx_metadata_update_params(
    *,
    agreement_uuid: str,
    tx_metadata_obj: dict[str, Any],
    filing_date: object | None = None,
    pending_max_age_years: int = PENDING_MAX_AGE_YEARS,
    today: date | None = None,
) -> TxMetadataUpdateParamsWithDealType:
    if pending_max_age_years < 0:
        raise ValueError("pending_max_age_years must be >= 0.")

    (
        consideration,
        price_cash,
        price_stock,
        price_assets,
        price_rollover,
        price_buyer_owned,
        price_total,
    ) = _price_params(tx_metadata_obj)

    target_type = map_public_flag_to_type(tx_metadata_obj.get("target_public"))
    acquirer_type = map_public_flag_to_type(tx_metadata_obj.get("acquirer_public"))

    target_pe = tx_metadata_obj.get("target_pe")
    if target_pe is not None and not isinstance(target_pe, bool):
        raise TypeError("target_pe must be a boolean or null.")
    acquirer_pe = tx_metadata_obj.get("acquirer_pe")
    if acquirer_pe is not None and not isinstance(acquirer_pe, bool):
        raise TypeError("acquirer_pe must be a boolean or null.")

    sources_obj, notes, cited_fields = _cited_fields(tx_metadata_obj)

    target_industry = _validate_naics(
        tx_metadata_obj.get("target_industry"), field_name="target_industry"
    )
    acquirer_industry = _validate_naics(
        tx_metadata_obj.get("acquirer_industry"), field_name="acquirer_industry"
    )

    announce_date = _validate_date_str(tx_metadata_obj.get("announce_date"), field_name="announce_date")
    close_date = _validate_date_str(tx_metadata_obj.get("close_date"), field_name="close_date")

    deal_status = _deal_status(
        tx_metadata_obj,
        announce_date=announce_date,
        close_date=close_date,
        filing_date=filing_date,
        pending_max_age_years=pending_max_age_years,
        today=today,
    )

    attitude = _validate_nullable_enum_standalone(
        tx_metadata_obj.get("attitude"),
        field_name="attitude",
        allowed=("friendly", "hostile", "unsolicited"),
    )
    deal_type = _validate_nullable_enum_standalone(
        tx_metadata_obj.get("deal_type"),
        field_name="deal_type",
        allowed=DEAL_TYPE_ALLOWED,
    )
    purpose = _validate_nullable_enum_standalone(
        tx_metadata_obj.get("purpose"),
        field_name="purpose",
        allowed=("strategic", "financial"),
    )

    required_cited_fields: set[str] = set()

    def _require(field_name: str, value: object | None) -> None:
        if value is not None:
            required_cited_fields.add(field_name)

    _require("consideration_type", tx_metadata_obj.get("consideration_type"))
    _require("purchase_price.cash", price_cash)
    _require("purchase_price.stock", price_stock)
    _require("purchase_price.assets", price_assets)
    _require("purchase_price.rollover", price_rollover)
    _require("purchase_price.buyer_owned", price_buyer_owned)
    _require("target_public", tx_metadata_obj.get("target_public"))
    _require("acquirer_public", tx_metadata_obj.get("acquirer_public"))
    _require("target_pe", target_pe)
    _require("acquirer_pe", acquirer_pe)
    _require("target_industry", target_industry)
    _require("acquirer_industry", acquirer_industry)
    _require("announce_date", announce_date)
    _require("close_date", close_date)
    if deal_status is not None:
        required_cited_fields.add("deal_status")
    _require("attitude", attitude)
    _require("deal_type", deal_type)
    _require("purpose", purpose)

    missing_citations = sorted(required_cited_fields - cited_fields)
    blocking_missing_citations = sorted(
        field_name for field_name in missing_citations if field_name not in NON_CORE_CITATION_OPTIONAL_FIELDS
    )
    if blocking_missing_citations:
        raise ValueError(
            "metadata_sources.citations must cover every non-null output field. Missing: "
            + ", ".join(blocking_missing_citations)
        )
    uncited_non_core_fields = sorted(
        field_name for field_name in missing_citations if field_name in NON_CORE_CITATION_OPTIONAL_FIELDS
    )
    metadata_uncited_fields = json.dumps(uncited_non_core_fields, ensure_ascii=False, separators=(",", ":"))

    runtime_metadata = tx_metadata_obj.get("metadata_run_stats")
    if runtime_metadata is not None:
        if not isinstance(runtime_metadata, dict):
            raise TypeError("metadata_run_stats must be an object or null.")
        token_usage_obj = runtime_metadata.get("token_usage")
        if not isinstance(token_usage_obj, dict):
            raise TypeError("metadata_run_stats.token_usage must be an object.")
        raw_search_count = runtime_metadata.get("search_count", 0)
        if not isinstance(raw_search_count, int):
            raise TypeError("metadata_run_stats.search_count must be an integer.")
        runtime_metadata = build_web_search_runtime_metadata(
            response_usage=token_usage_obj,
            search_count=raw_search_count,
        )

    notes_normalized = notes.strip().lower() if isinstance(notes, str) else ""
    has_non_usd_note = "not stated in usd" in notes_normalized or "non-usd" in notes_normalized or "non usd" in notes_normalized
    if has_non_usd_note and any(
        value is not None
        for value in (price_cash, price_stock, price_assets, price_rollover, price_buyer_owned)
    ):
        raise ValueError("Non-USD price notes require all purchase_price fields to be null.")

    metadata_payload = {
        "metadata_sources": sources_obj,
        "metadata_run_stats": runtime_metadata,
    }
    metadata_sources = json.dumps(metadata_payload, ensure_ascii=False, separators=(",", ":"))

    return {
        "consideration": consideration,
        "price_cash": price_cash,
        "price_stock": price_stock,
        "price_assets": price_assets,
        "price_rollover": price_rollover,
        "price_buyer_owned": price_buyer_owned,
        "price_total": price_total,
        "target_type": target_type,
        "acquirer_type": acquirer_type,
        "target_pe": target_pe,
        "acquirer_pe": acquirer_pe,
        "target_industry": target_industry,
        "acquirer_industry": acquirer_industry,
        "announce_date": announce_date,
        "close_date": close_date,
        "deal_status": deal_status,
        "attitude": attitude,
        "deal_type": deal_type,
        "purpose": purpose,
        "metadata_sources": metadata_sources,
        "metadata_uncited_fields": metadata_uncited_fields,
        "uuid": agreement_uuid,
    }


def build_tx_metadata_update_params_web_search_only(
    *,
    agreement_uuid: str,
    tx_metadata_obj: dict[str, Any],
    response_usage: dict[str, Any],
    search_count: int = 0,
    filing_date: object | None = None,
    pending_max_age_years: int = PENDING_MAX_AGE_YEARS,
    today: date | None = None,
) -> TxMetadataUpdateParams:
    """Build UPDATE params for web-search mode: same as full but omit target, acquirer, deal_type.

    ``today`` anchors the pending-deal age cutoff; it defaults to the current date.
    """
    sanitized_obj = _sanitize_web_search_metadata_obj(
        tx_metadata_obj,
        filing_date=filing_date,
        pending_max_age_years=pending_max_age_years,
        today=today,
    )
    obj_with_deal_type = {
        **sanitized_obj,
        "deal_type": tx_metadata_obj.get("deal_type", None),
        "metadata_run_stats": build_web_search_runtime_metadata(
            response_usage=response_usage,
            search_count=search_count,
        ),
    }
    params = build_tx_metadata_update_params(
        agreement_uuid=agreement_uuid,
        tx_metadata_obj=obj_with_deal_type,
        filing_date=filing_date,
        pending_max_age_years=pending_max_age_years,
        today=today,
    )
    # A TypedDict is a plain dict at runtime; the comprehension drops deal_type.
    return cast(
        TxMetadataUpdateParams,
        cast(object, {k: v for k, v in params.items() if k not in ("target", "acquirer", "deal_type")}),
    )
