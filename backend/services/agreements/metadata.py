"""The agreement metadata row every agreement-level payload returns."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Any

from backend.core.deps import AgreementsDeps
from backend.models.main_db import agreement_year_expr


# ---------------------------------------------------------------------------
# Agreement metadata projection
# ---------------------------------------------------------------------------

# The agreement metadata row every agreement-level payload (REST and MCP) returns.
# ``year`` is derived from ``filing_date``; every other name is an ``agreements`` column.
AGREEMENT_METADATA_COLUMNS: tuple[str, ...] = (
    "agreement_uuid",
    "year",
    "target",
    "acquirer",
    "filing_date",
    "prob_filing",
    "filing_company_name",
    "filing_company_cik",
    "form_type",
    "exhibit_type",
    "transaction_price_total",
    "transaction_price_stock",
    "transaction_price_cash",
    "transaction_price_assets",
    "transaction_price_rollover",
    "transaction_price_buyer_owned",
    "transaction_consideration",
    "target_type",
    "acquirer_type",
    "target_industry",
    "acquirer_industry",
    "announce_date",
    "close_date",
    "deal_status",
    "attitude",
    "deal_type",
    "purpose",
    "target_pe",
    "acquirer_pe",
    "url",
)


def agreement_metadata_columns(deps: AgreementsDeps) -> list[Any]:
    """Labeled select columns for ``AGREEMENT_METADATA_COLUMNS``."""
    agreements = deps.Agreements
    columns: list[Any] = []
    for name in AGREEMENT_METADATA_COLUMNS:
        if name == "year":
            columns.append(agreement_year_expr().label("year"))
        else:
            columns.append(getattr(agreements, name).label(name))
    return columns


def row_to_agreement_metadata(
    row_map: Mapping[str, object],
    *,
    convert: Callable[[object], object] | None = None,
) -> dict[str, object]:
    """Project a row selected with ``agreement_metadata_columns`` into a payload dict.

    ``convert`` maps each value (MCP passes its JSON coercion); REST passes nothing and
    lets the response schema serialize.
    """
    if convert is None:
        return {name: row_map.get(name) for name in AGREEMENT_METADATA_COLUMNS}
    return {name: convert(row_map.get(name)) for name in AGREEMENT_METADATA_COLUMNS}


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def to_float_or_none(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float, Decimal, str)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
