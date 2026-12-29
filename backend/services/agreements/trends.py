"""Agreement trend payloads for REST and MCP."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import text
from sqlalchemy.engine import RowMapping

from backend.core.deps import AgreementsDeps
from backend.services.agreements.metadata import to_float_or_none
from backend.services.reference_labels import naics_label_by_code, resolve_naics_label
from backend.core.runtime_utils import to_int


def normalize_industry_label(raw_value: object, *, label_by_code: dict[str, str]) -> str:
    raw_text = str(raw_value or "").strip()
    return resolve_naics_label(raw_text, label_by_code) or raw_text


# ---------------------------------------------------------------------------
# Agreement trends (REST /v1/agreement-trends and MCP get_agreement_trends)
# ---------------------------------------------------------------------------


def ownership_trends(deps: AgreementsDeps) -> dict[str, list[dict[str, object]]]:
    """Public/private target mix and deal size by year, plus the buyer-type matrix."""
    db = deps.db
    schema_prefix = deps._schema_prefix()
    mix_rows = db.session.execute(
        text(
            f"""
            SELECT year, target_bucket, deal_count, total_transaction_value
            FROM {schema_prefix}agreement_ownership_mix_summary
            ORDER BY year ASC, target_bucket ASC
            """
        )
    ).mappings().all()
    deal_size_rows = db.session.execute(
        text(
            f"""
            SELECT year, target_bucket, deal_count, p25_transaction_value, median_transaction_value, p75_transaction_value
            FROM {schema_prefix}agreement_ownership_deal_size_summary
            ORDER BY year ASC, target_bucket ASC
            """
        )
    ).mappings().all()
    buyer_matrix_rows = db.session.execute(
        text(
            f"""
            SELECT target_bucket, buyer_bucket, deal_count, median_transaction_value
            FROM {schema_prefix}agreement_buyer_type_matrix_summary
            ORDER BY target_bucket ASC, buyer_bucket ASC
            """
        )
    ).mappings().all()

    mix_by_year: dict[int, dict[str, object]] = {}
    for row in mix_rows:
        year = to_int(row.get("year"))
        year_row = mix_by_year.setdefault(
            year,
            {
                "year": year,
                "public_deal_count": 0,
                "private_deal_count": 0,
                "public_total_transaction_value": 0.0,
                "private_total_transaction_value": 0.0,
            },
        )
        bucket = str(row.get("target_bucket") or "")
        if bucket in ("public", "private"):
            year_row[f"{bucket}_deal_count"] = to_int(row.get("deal_count"))
            year_row[f"{bucket}_total_transaction_value"] = (
                to_float_or_none(row.get("total_transaction_value")) or 0.0
            )

    deal_size_by_year: dict[int, dict[str, object]] = {}
    for row in deal_size_rows:
        year = to_int(row.get("year"))
        year_row = deal_size_by_year.setdefault(
            year,
            {
                "year": year,
                "public_deal_count": 0,
                "private_deal_count": 0,
                "public_p25_transaction_value": None,
                "public_median_transaction_value": None,
                "public_p75_transaction_value": None,
                "private_p25_transaction_value": None,
                "private_median_transaction_value": None,
                "private_p75_transaction_value": None,
            },
        )
        bucket = str(row.get("target_bucket") or "")
        if bucket in ("public", "private"):
            year_row[f"{bucket}_deal_count"] = to_int(row.get("deal_count"))
            for stat in ("p25", "median", "p75"):
                year_row[f"{bucket}_{stat}_transaction_value"] = to_float_or_none(
                    row.get(f"{stat}_transaction_value")
                )

    buyer_matrix_lookup = {
        (str(row.get("target_bucket") or ""), str(row.get("buyer_bucket") or "")): row
        for row in buyer_matrix_rows
    }
    buyer_matrix: list[dict[str, object]] = []
    for target_bucket in ("public", "private"):
        for buyer_bucket in ("public_buyer", "private_strategic", "private_equity", "other"):
            row = buyer_matrix_lookup.get((target_bucket, buyer_bucket))
            buyer_matrix.append(
                {
                    "target_bucket": target_bucket,
                    "buyer_bucket": buyer_bucket,
                    "deal_count": to_int(row.get("deal_count")) if row else 0,
                    "median_transaction_value": (
                        to_float_or_none(row.get("median_transaction_value")) if row else None
                    ),
                }
            )

    return {
        "mix_by_year": [mix_by_year[year] for year in sorted(mix_by_year)],
        "deal_size_by_year": [deal_size_by_year[year] for year in sorted(deal_size_by_year)],
        "buyer_type_matrix": buyer_matrix,
    }


@dataclass
class _IndustryTotals:
    """A sector and a subsector can share a name. Both contribute to one chart entry."""

    count: int = 0
    value: Decimal = Decimal(0)

    def add(self, row: RowMapping) -> None:
        self.count += to_int(row["deal_count"])
        self.value += Decimal(str(row["total_transaction_value"]))

    def payload(self) -> dict[str, int | float]:
        return {"deal_count": self.count, "total_transaction_value": float(self.value)}


def target_industries_by_year(
    deps: AgreementsDeps, *, label_by_code: dict[str, str]
) -> list[dict[str, object]]:
    rows = deps.db.session.execute(
        text(
            f"""
            SELECT year, industry, deal_count, total_transaction_value
            FROM {deps._schema_prefix()}agreement_target_industry_summary
            ORDER BY year ASC, industry ASC
            """
        )
    ).mappings().all()
    totals: dict[tuple[int, str], _IndustryTotals] = defaultdict(_IndustryTotals)
    for row in rows:
        industry = normalize_industry_label(row["industry"], label_by_code=label_by_code)
        totals[to_int(row["year"]), industry].add(row)
    return [
        {"year": year, "industry": industry, **total.payload()}
        for (year, industry), total in totals.items()
    ]


def industry_pairings(
    deps: AgreementsDeps, *, label_by_code: dict[str, str]
) -> list[dict[str, object]]:
    rows = deps.db.session.execute(
        text(
            f"""
            SELECT target_industry, acquirer_industry, deal_count, total_transaction_value
            FROM {deps._schema_prefix()}agreement_industry_pairing_summary
            ORDER BY target_industry ASC, acquirer_industry ASC
            """
        )
    ).mappings().all()
    totals: dict[tuple[str, str], _IndustryTotals] = defaultdict(_IndustryTotals)
    for row in rows:
        target = normalize_industry_label(row["target_industry"], label_by_code=label_by_code)
        acquirer = normalize_industry_label(row["acquirer_industry"], label_by_code=label_by_code)
        totals[target, acquirer].add(row)
    ranked = sorted(totals.items(), key=lambda item: (item[1].count, item[1].value), reverse=True)
    return [
        {"target_industry": target, "acquirer_industry": acquirer, **total.payload()}
        for (target, acquirer), total in ranked
    ]


def agreement_trends_payload(deps: AgreementsDeps) -> dict[str, object]:
    label_by_code = naics_label_by_code()
    return {
        "ownership": ownership_trends(deps),
        "industries": {
            "target_industries_by_year": target_industries_by_year(deps, label_by_code=label_by_code),
            "pairings": industry_pairings(deps, label_by_code=label_by_code),
        },
    }
