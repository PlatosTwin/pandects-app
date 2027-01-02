"""Transaction selection and update statements shared by the asset and review commands."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.sql.elements import TextClause


def _has_text_sql(column_sql: str) -> str:
    return f"{column_sql} IS NOT NULL AND TRIM({column_sql}) <> ''"


def web_search_missing_core_metadata_sql(*, alias: str = "a") -> str:
    consideration_sql = f"{alias}.transaction_consideration"
    price_total_sql = f"{alias}.transaction_price_total"
    price_cash_sql = f"{alias}.transaction_price_cash"
    price_stock_sql = f"{alias}.transaction_price_stock"
    price_assets_sql = f"{alias}.transaction_price_assets"
    target_type_sql = f"{alias}.target_type"
    acquirer_type_sql = f"{alias}.acquirer_type"

    has_consideration = _has_text_sql(consideration_sql)
    has_total = _has_text_sql(price_total_sql)
    has_cash = _has_text_sql(price_cash_sql)
    has_stock = _has_text_sql(price_stock_sql)
    has_assets = _has_text_sql(price_assets_sql)
    has_target_type = _has_text_sql(target_type_sql)
    has_acquirer_type = _has_text_sql(acquirer_type_sql)

    mixed_component_count = (
        f"(CASE WHEN {has_cash} THEN 1 ELSE 0 END + "
        f"CASE WHEN {has_stock} THEN 1 ELSE 0 END + "
        f"CASE WHEN {has_assets} THEN 1 ELSE 0 END)"
    )

    return (
        f"NOT ({has_consideration})\n"
        f"            OR NOT ({has_target_type})\n"
        f"            OR NOT ({has_acquirer_type})\n"
        f"            OR (\n"
        f"                COALESCE({consideration_sql}, '') = 'cash'\n"
        f"                AND (\n"
        f"                    NOT ({has_cash})\n"
        f"                    OR NOT ({has_total})\n"
        f"                )\n"
        f"            )\n"
        f"            OR (\n"
        f"                COALESCE({consideration_sql}, '') = 'stock'\n"
        f"                AND (\n"
        f"                    NOT ({has_stock})\n"
        f"                    OR NOT ({has_total})\n"
        f"                )\n"
        f"            )\n"
        f"            OR (\n"
        f"                COALESCE({consideration_sql}, '') = 'mixed'\n"
        f"                AND (\n"
        f"                    {mixed_component_count} < 2\n"
        f"                    OR NOT ({has_total})\n"
        f"                )\n"
        f"            )"
    )


# The key an agent's deal-details review (`python -m etl.agent review deal-details`) writes
# into the stored `metadata_sources` JSON: field -> why it stays empty. Its presence means
# the remaining empty fields were researched and have no public answer, so the web-search
# step does not select the agreement again. It needs no column of its own.
NULL_REASONS_KEY = "null_reasons"


def null_reasons_recorded_sql(*, alias: str = "a") -> str:
    """True when an agent recorded why the agreement's remaining web-search fields are empty."""
    return (
        f"COALESCE(JSON_EXISTS({alias}.metadata_sources, '$.metadata_sources.{NULL_REASONS_KEY}'), 0) = 1"
    )


def web_search_candidate_sql(*, alias: str = "a") -> str:
    """The web-search step's default selection: never searched, or searched with core fields still open."""
    return (
        f"COALESCE({alias}.metadata, 0) = 0\n"
        f"            OR (\n"
        f"                COALESCE({alias}.metadata, 0) = 1\n"
        f"                AND (\n"
        f"                    {web_search_missing_core_metadata_sql(alias=alias)}\n"
        f"                )\n"
        f"                AND NOT ({null_reasons_recorded_sql(alias=alias)})\n"
        f"            )"
    )


def web_search_has_context_sql(*, alias: str = "a") -> str:
    """The web-search step needs both party names, or the filing URL."""
    return (
        f"(\n"
        f"              {alias}.target IS NOT NULL AND TRIM({alias}.target) <> ''\n"
        f"              AND {alias}.acquirer IS NOT NULL AND TRIM({alias}.acquirer) <> ''\n"
        f"            )\n"
        f"            OR ({alias}.url IS NOT NULL AND TRIM({alias}.url) <> '')"
    )


def web_search_update_sql(agreements_table: str) -> TextClause:
    """The web-search write: every web-sourced column, the sources, and `metadata = 1`.

    Writes only when a value differs, so a rerun with the same params changes no row.
    """
    return text(
        f"""
        UPDATE {agreements_table}
        SET
            transaction_consideration = :consideration,
            transaction_price_cash = :price_cash,
            transaction_price_stock = :price_stock,
            transaction_price_assets = :price_assets,
            transaction_price_rollover = :price_rollover,
            transaction_price_buyer_owned = :price_buyer_owned,
            transaction_price_total = :price_total,
            target_type = :target_type,
            acquirer_type = :acquirer_type,
            target_pe = :target_pe,
            acquirer_pe = :acquirer_pe,
            target_industry = :target_industry,
            acquirer_industry = :acquirer_industry,
            announce_date = :announce_date,
            close_date = :close_date,
            deal_status = :deal_status,
            attitude = :attitude,
            purpose = :purpose,
            metadata_sources = :metadata_sources,
            metadata_uncited_fields = :metadata_uncited_fields,
            metadata = 1
        WHERE agreement_uuid = :uuid
          AND (
            NOT (transaction_consideration <=> :consideration)
            OR NOT (transaction_price_cash <=> :price_cash)
            OR NOT (transaction_price_stock <=> :price_stock)
            OR NOT (transaction_price_assets <=> :price_assets)
            OR NOT (transaction_price_rollover <=> :price_rollover)
            OR NOT (transaction_price_buyer_owned <=> :price_buyer_owned)
            OR NOT (transaction_price_total <=> :price_total)
            OR NOT (target_type <=> :target_type)
            OR NOT (acquirer_type <=> :acquirer_type)
            OR NOT (target_pe <=> :target_pe)
            OR NOT (acquirer_pe <=> :acquirer_pe)
            OR NOT (target_industry <=> :target_industry)
            OR NOT (acquirer_industry <=> :acquirer_industry)
            OR NOT (announce_date <=> :announce_date)
            OR NOT (close_date <=> :close_date)
            OR NOT (deal_status <=> :deal_status)
            OR NOT (attitude <=> :attitude)
            OR NOT (purpose <=> :purpose)
            OR NOT (metadata_sources <=> :metadata_sources)
            OR NOT (metadata_uncited_fields <=> :metadata_uncited_fields)
            OR NOT (metadata <=> 1)
          )
        """
    )


def metadata_offline_update_sql(agreements_table: str) -> TextClause:
    return text(
        f"""
        UPDATE {agreements_table}
        SET
            target = COALESCE(target, :target),
            acquirer = COALESCE(acquirer, :acquirer),
            deal_type = COALESCE(deal_type, :deal_type)
        WHERE agreement_uuid = :uuid
          AND (
            NOT (target <=> COALESCE(target, :target))
            OR NOT (acquirer <=> COALESCE(acquirer, :acquirer))
            OR NOT (deal_type <=> COALESCE(deal_type, :deal_type))
          )
        """
    )


def counsel_offline_update_sql(agreements_table: str) -> TextClause:
    return text(
        f"""
        UPDATE {agreements_table}
        SET
            target_counsel = COALESCE(target_counsel, :target_counsel),
            acquirer_counsel = COALESCE(acquirer_counsel, :acquirer_counsel)
        WHERE agreement_uuid = :uuid
          AND (
            NOT (target_counsel <=> COALESCE(target_counsel, :target_counsel))
            OR NOT (acquirer_counsel <=> COALESCE(acquirer_counsel, :acquirer_counsel))
          )
        """
    )
