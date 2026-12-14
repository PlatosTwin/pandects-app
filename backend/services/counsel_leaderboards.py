from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, TypedDict


@dataclass
class _FirmAggregate:
    display_candidates: Counter[str] = field(default_factory=Counter)
    deal_count: int = 0
    total_transaction_value: Decimal = field(default_factory=lambda: Decimal("0"))
    yearly: dict[int, dict[str, Decimal | int]] = field(default_factory=dict)


def _sorted_year_payload(yearly: dict[int, dict[str, Decimal | int]]) -> list[dict[str, object]]:
    return [
        {
            "year": year,
            "deal_count": int(bucket["deal_count"]),
            "total_transaction_value": float(
                _decimal_from_value(bucket["total_transaction_value"])
            ),
        }
        for year, bucket in sorted(yearly.items())
    ]


def _build_ranked_rows(
    side_aggregates: dict[str, _FirmAggregate],
    *,
    limit: int,
    year: int | None = None,
) -> dict[str, object]:
    rows: list[_RankedCounselRow] = []
    for aggregate in side_aggregates.values():
        display_name = min(
            aggregate.display_candidates.items(),
            key=lambda item: (-item[1], len(item[0]), item[0].lower()),
        )[0]
        if year is None:
            deal_count = aggregate.deal_count
            total_transaction_value = float(aggregate.total_transaction_value)
            years = _sorted_year_payload(aggregate.yearly)
        else:
            year_bucket = aggregate.yearly.get(year)
            if year_bucket is None:
                continue
            deal_count = int(year_bucket["deal_count"])
            total_transaction_value = float(
                _decimal_from_value(year_bucket["total_transaction_value"])
            )
            years = _sorted_year_payload({year: year_bucket})

        rows.append(
            {
                "counsel": display_name,
                "deal_count": deal_count,
                "total_transaction_value": total_transaction_value,
                "years": years,
            }
        )

    top_by_count = sorted(
        rows,
        key=lambda item: (
            -int(item["deal_count"]),
            -float(item["total_transaction_value"]),
            str(item["counsel"]).lower(),
        ),
    )[:limit]
    top_by_value = sorted(
        rows,
        key=lambda item: (
            -float(item["total_transaction_value"]),
            -int(item["deal_count"]),
            str(item["counsel"]).lower(),
        ),
    )[:limit]
    return {
        "top_by_count": top_by_count,
        "top_by_value": top_by_value,
    }


def _decimal_from_value(value: object | None) -> Decimal:
    if value is None:
        return Decimal("0")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, float, str)):
        try:
            return Decimal(str(value))
        except (InvalidOperation, ValueError):
            return Decimal("0")
    return Decimal("0")


def _year_from_value(value: object | None) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, datetime):
        return value.year
    if isinstance(value, date):
        return value.year
    if isinstance(value, str):
        stripped = value.strip()
        if len(stripped) >= 4 and stripped[:4].isdigit():
            return int(stripped[:4])
    return None


def build_counsel_leaderboards_from_summary_rows(
    rows: list[dict[str, Any]],
    *,
    limit: int = 15,
) -> dict[str, object]:
    sides: dict[str, dict[str, _FirmAggregate]] = {
        "buy_side": {},
        "sell_side": {},
    }

    for row in rows:
        side = str(row.get("side") or "").strip()
        if side not in sides:
            continue
        year = _year_from_value(row.get("year"))
        if year is None:
            continue
        counsel_key = str(row.get("counsel_key") or row.get("counsel") or "").strip()
        counsel_name = str(row.get("counsel") or "").strip()
        if not counsel_key or not counsel_name:
            continue
        deal_count = int(row.get("deal_count") or 0)
        if deal_count <= 0:
            continue
        transaction_value = _decimal_from_value(row.get("total_transaction_value"))
        aggregate = sides[side].setdefault(counsel_key, _FirmAggregate())
        aggregate.display_candidates[counsel_name] += deal_count
        aggregate.deal_count += deal_count
        aggregate.total_transaction_value += transaction_value
        year_bucket = aggregate.yearly.setdefault(
            year,
            {
                "deal_count": 0,
                "total_transaction_value": Decimal("0"),
            },
        )
        year_bucket["deal_count"] = int(year_bucket["deal_count"]) + deal_count
        year_bucket["total_transaction_value"] = (
            _decimal_from_value(year_bucket["total_transaction_value"])
            + transaction_value
        )

    def to_payload(side_aggregates: dict[str, _FirmAggregate]) -> dict[str, object]:
        all_years = sorted(
            {
                year
                for aggregate in side_aggregates.values()
                for year in aggregate.yearly.keys()
            },
            reverse=True,
        )
        annual = [
            {
                "year": year,
                **_build_ranked_rows(side_aggregates, limit=limit, year=year),
            }
            for year in all_years
        ]
        return {
            **_build_ranked_rows(side_aggregates, limit=limit),
            "annual": annual,
        }

    return {
        "buy_side": to_payload(sides["buy_side"]),
        "sell_side": to_payload(sides["sell_side"]),
    }


class _RankedCounselRow(TypedDict):
    counsel: str
    deal_count: int
    total_transaction_value: float
    years: list[dict[str, object]]
