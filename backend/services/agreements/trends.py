"""Agreement trend payloads for REST and MCP."""

from __future__ import annotations

from sqlalchemy import text

from backend.core.deps import AgreementsDeps
from backend.services.agreements.metadata import to_float_or_none


def normalize_industry_label(raw_value: object, *, label_by_code: dict[str, str]) -> str:
    raw_text = str(raw_value or "").strip()
    if not raw_text:
        return ""
    return label_by_code.get(raw_text, raw_text)


# ---------------------------------------------------------------------------
# Agreement trends (REST /v1/agreement-trends and MCP get_agreement_trends)
# ---------------------------------------------------------------------------


def naics_label_by_code(deps: AgreementsDeps) -> dict[str, str]:
    schema_prefix = deps._schema_prefix()
    label_by_code: dict[str, str] = {}
    for table, code_col, desc_col in (
        ("naics_sectors", "sector_code", "sector_desc"),
        ("naics_sub_sectors", "sub_sector_code", "sub_sector_desc"),
    ):
        rows = deps.db.session.execute(
            text(f"SELECT {code_col}, {desc_col} FROM {schema_prefix}{table}")
        ).mappings().all()
        for row in rows:
            code = row.get(code_col)
            label = row.get(desc_col)
            if code is None or not isinstance(label, str):
                continue
            label_by_code[str(code)] = label
    return label_by_code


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
        year = deps._to_int(row.get("year"))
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
            year_row[f"{bucket}_deal_count"] = deps._to_int(row.get("deal_count"))
            year_row[f"{bucket}_total_transaction_value"] = (
                to_float_or_none(row.get("total_transaction_value")) or 0.0
            )

    deal_size_by_year: dict[int, dict[str, object]] = {}
    for row in deal_size_rows:
        year = deps._to_int(row.get("year"))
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
            year_row[f"{bucket}_deal_count"] = deps._to_int(row.get("deal_count"))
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
                    "deal_count": deps._to_int(row.get("deal_count")) if row else 0,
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
    return [
        {
            "year": deps._to_int(row.get("year")),
            "industry": normalize_industry_label(row.get("industry"), label_by_code=label_by_code),
            "deal_count": deps._to_int(row.get("deal_count")),
            "total_transaction_value": to_float_or_none(row.get("total_transaction_value")) or 0.0,
        }
        for row in rows
    ]


def industry_pairings(
    deps: AgreementsDeps, *, label_by_code: dict[str, str]
) -> list[dict[str, object]]:
    rows = deps.db.session.execute(
        text(
            f"""
            SELECT target_industry, acquirer_industry, deal_count, total_transaction_value
            FROM {deps._schema_prefix()}agreement_industry_pairing_summary
            ORDER BY deal_count DESC, total_transaction_value DESC, target_industry ASC, acquirer_industry ASC
            """
        )
    ).mappings().all()
    return [
        {
            "target_industry": normalize_industry_label(
                row.get("target_industry"), label_by_code=label_by_code
            ),
            "acquirer_industry": normalize_industry_label(
                row.get("acquirer_industry"), label_by_code=label_by_code
            ),
            "deal_count": deps._to_int(row.get("deal_count")),
            "total_transaction_value": to_float_or_none(row.get("total_transaction_value")) or 0.0,
        }
        for row in rows
    ]


def agreement_trends_payload(deps: AgreementsDeps) -> dict[str, object]:
    label_by_code = naics_label_by_code(deps)
    return {
        "ownership": ownership_trends(deps),
        "industries": {
            "target_industries_by_year": target_industries_by_year(deps, label_by_code=label_by_code),
            "pairings": industry_pairings(deps, label_by_code=label_by_code),
        },
    }
