"""The main-DB rows that the route tests start from."""

from sqlalchemy import Connection, text

from backend.core.caching import clear_all_ttl_caches
from backend.tests.support.app_case import MainDbTestCase


def create_summary_tables(conn: Connection) -> None:
    """Summary tables the ETL builds, filled once per class."""
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_deal_type_summary ("
            "year INTEGER NOT NULL, deal_type TEXT NOT NULL, count INTEGER NOT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_overview_summary ("
            "singleton_key INTEGER NOT NULL PRIMARY KEY, "
            "metadata_covered_agreements INTEGER NULL, "
            "metadata_coverage_pct REAL NULL, "
            "taxonomy_covered_sections INTEGER NULL, "
            "taxonomy_coverage_pct REAL NULL, "
            "latest_filing_date TEXT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_ownership_mix_summary ("
            "year INTEGER NOT NULL, "
            "target_bucket TEXT NOT NULL, "
            "deal_count INTEGER NOT NULL, "
            "total_transaction_value REAL NOT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_ownership_deal_size_summary ("
            "year INTEGER NOT NULL, "
            "target_bucket TEXT NOT NULL, "
            "deal_count INTEGER NOT NULL, "
            "p25_transaction_value REAL NULL, "
            "median_transaction_value REAL NULL, "
            "p75_transaction_value REAL NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_buyer_type_matrix_summary ("
            "target_bucket TEXT NOT NULL, "
            "buyer_bucket TEXT NOT NULL, "
            "deal_count INTEGER NOT NULL, "
            "median_transaction_value REAL NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_target_industry_summary ("
            "year INTEGER NOT NULL, "
            "industry TEXT NOT NULL, "
            "deal_count INTEGER NOT NULL, "
            "total_transaction_value REAL NOT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_industry_pairing_summary ("
            "target_industry TEXT NOT NULL, "
            "acquirer_industry TEXT NOT NULL, "
            "deal_count INTEGER NOT NULL, "
            "total_transaction_value REAL NOT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_filter_option_summary ("
            "field_name TEXT NOT NULL, "
            "option_value TEXT NOT NULL, "
            "agreement_count INTEGER NOT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_metadata_field_coverage_summary ("
            "field_name TEXT NOT NULL PRIMARY KEY, "
            "label TEXT NOT NULL, "
            "ingested_eligible_agreements INTEGER NOT NULL, "
            "ingested_covered_agreements INTEGER NOT NULL, "
            "ingested_coverage_pct REAL NULL, "
            "processed_eligible_agreements INTEGER NOT NULL, "
            "processed_covered_agreements INTEGER NOT NULL, "
            "processed_coverage_pct REAL NULL, "
            "note TEXT NOT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_counsel_leaderboard_summary ("
            "side TEXT NOT NULL, "
            "counsel_key TEXT NOT NULL, "
            "counsel TEXT NOT NULL, "
            "year INTEGER NOT NULL, "
            "deal_count INTEGER NOT NULL, "
            "total_transaction_value REAL NOT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS agreement_index_summary ("
            "agreement_uuid TEXT NOT NULL PRIMARY KEY, "
            "year INTEGER NULL, "
            "target TEXT NULL, "
            "acquirer TEXT NULL, "
            "verified INTEGER NOT NULL)"
        )
    )
    conn.execute(
        text(
            "CREATE TABLE IF NOT EXISTS summary_data ("
            "count_agreements INTEGER NOT NULL, "
            "count_sections INTEGER NOT NULL, "
            "count_pages INTEGER NOT NULL)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO summary_data (count_agreements, count_sections, count_pages) "
            "VALUES (4, 3, 12)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_deal_type_summary (year, deal_type, count) VALUES "
            "(2020, 'merger', 1), "
            "(2021, 'stock_acquisition', 2)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_overview_summary "
            "(singleton_key, metadata_covered_agreements, metadata_coverage_pct, taxonomy_covered_sections, taxonomy_coverage_pct, latest_filing_date) VALUES "
            "(1, 123, 61.5, 4567, 87.2, '2023-04-01')"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_ownership_mix_summary (year, target_bucket, deal_count, total_transaction_value) VALUES "
            "(2020, 'public', 1, 50000000), "
            "(2021, 'private', 1, 150000000), "
            "(2022, 'private', 1, 300000000)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_ownership_deal_size_summary "
            "(year, target_bucket, deal_count, p25_transaction_value, median_transaction_value, p75_transaction_value) VALUES "
            "(2020, 'public', 1, 50000000, 50000000, 50000000), "
            "(2021, 'private', 1, 150000000, 150000000, 150000000), "
            "(2022, 'private', 1, 300000000, 300000000, 300000000)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_buyer_type_matrix_summary "
            "(target_bucket, buyer_bucket, deal_count, median_transaction_value) VALUES "
            "('public', 'public_buyer', 1, 50000000), "
            "('private', 'public_buyer', 1, 150000000), "
            "('private', 'private_equity', 1, 300000000)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_target_industry_summary "
            "(year, industry, deal_count, total_transaction_value) VALUES "
            "(2020, '111', 1, 50000000), "
            "(2021, '21', 1, 150000000), "
            "(2022, '211', 1, 300000000)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_industry_pairing_summary "
            "(target_industry, acquirer_industry, deal_count, total_transaction_value) VALUES "
            "('211', '21', 1, 300000000), "
            "('21', '111', 1, 150000000), "
            "('111', '111', 1, 50000000)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO naics_sectors (super_sector, sector_group, sector_desc, sector_code) VALUES "
            "('Goods-Producing Industries', 'Natural Resources and Mining', "
            "'Agriculture, Forestry, Fishing and Hunting', 11), "
            "('Goods-Producing Industries', 'Natural Resources and Mining', "
            "'Mining, Quarrying, and Oil and Gas Extraction', 21)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO naics_sub_sectors (sub_sector_desc, sub_sector_code, sector_code) VALUES "
            "('Crop Production', 111, 11), "
            "('Animal Production', 112, 11), "
            "('Oil and Gas Extraction', 211, 21)"
        )
    )


def restore_base_dataset(conn: Connection) -> None:
    """Replace the rows that tests may change with the base dataset."""
    conn.execute(text("DELETE FROM tax_clause_assignments"))
    conn.execute(text("DELETE FROM clauses"))
    conn.execute(text("DELETE FROM tax_clause_taxonomy_l3"))
    conn.execute(text("DELETE FROM tax_clause_taxonomy_l2"))
    conn.execute(text("DELETE FROM tax_clause_taxonomy_l1"))
    conn.execute(text("DELETE FROM latest_sections_search_standard_ids"))
    conn.execute(text("DELETE FROM latest_sections_search"))
    conn.execute(text("DELETE FROM sections"))
    conn.execute(text("DELETE FROM agreement_company"))
    conn.execute(text("DELETE FROM company"))
    conn.execute(text("DELETE FROM agreement_counsel"))
    conn.execute(text("DELETE FROM counsel"))
    conn.execute(text("DELETE FROM reader_index"))
    conn.execute(text("DELETE FROM xml"))
    conn.execute(text("DELETE FROM agreements"))
    conn.execute(text("DELETE FROM agreement_filter_option_summary"))
    conn.execute(text("DELETE FROM agreement_metadata_field_coverage_summary"))
    conn.execute(text("DELETE FROM agreement_counsel_leaderboard_summary"))
    conn.execute(text("DELETE FROM agreement_index_summary"))
    conn.execute(
        text(
            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, url, deal_type, "
            "target_counsel, acquirer_counsel, "
            "transaction_price_total, transaction_price_stock, transaction_price_cash, transaction_price_assets, "
            "transaction_consideration, target_type, acquirer_type, target_industry, acquirer_industry, "
            "deal_status, attitude, purpose, target_pe, acquirer_pe) "
            "VALUES "
            "('a1', '2020-01-01', 'Target A', 'Acquirer A', 1, 'http://example.com/a1', 'merger', "
            "'Wilson Sonsini Goodrich & Rosati, P.C.; Goodwin Procter LLP', 'Wiggin and Dana LLP', "
            "'50000000', NULL, '50000000', NULL, 'cash', 'public', 'public', 'tech', 'tech', 'complete', 'friendly', 'strategic', 0, 0), "
            "('a2', '2021-02-01', 'Target B', 'Acquirer B', 0, 'http://example.com/a2', 'stock_acquisition', "
            "'Wilson Sonsini Goodrich & Rosati Professional Corporation', 'Wiggin & Dana, LLP', "
            "'150000000', '150000000', NULL, NULL, 'stock', 'private', 'public', 'healthcare', 'tech', 'pending', 'hostile', 'financial', 1, 0), "
            "('a3', '2022-03-01', 'Target C', 'Acquirer C', 1, 'http://example.com/a3', 'asset_purchase', "
            "'Wachtell, Lipton, Rosen & Katz', 'Skadden, Arps, Slate, Meagher & Flom LLP', "
            "'300000000', NULL, NULL, '300000000', 'assets', 'private', 'private', 'energy', 'industrial', 'cancelled', 'friendly', 'strategic', 0, 1), "
            "('a4', '2023-04-01', 'Target D', 'Acquirer D', 1, 'http://example.com/a4', 'merger', "
            "'Sullivan & Cromwell LLP', 'Simpson Thacher & Bartlett LLP', "
            "'12000000000', NULL, '12000000000', NULL, 'cash', 'public', 'public', 'finance', 'finance', 'pending', 'friendly', 'strategic', 0, 0)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
            "('a1', '<document><article>"
            "<section uuid=\"00000000-0000-0000-0000-000000000002\"><text>STALE</text></section>"
            "</article></document>', 1, 'verified', 0), "
            "('a1', '<document><article>"
            "<section uuid=\"00000000-0000-0000-0000-000000000001\"><text>KEEP</text></section>"
            "<section uuid=\"00000000-0000-0000-0000-000000000003\"><text>HIDE</text></section>"
            "</article></document>', 2, 'verified', 1), "
            "('a2', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000011\"><text>A2</text></section></article></document>', 1, 'verified', 1), "
            "('a3', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000021\"><text>A3</text></section></article></document>', 1, 'verified', 1), "
            "('a4', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000041\"><text>OLD VERIFIED</text></section></article></document>', 1, 'verified', 0), "
            "('a4', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000042\"><text>LATEST INVALID</text></section></article></document>', 2, 'invalid', 1)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO counsel (counsel_id, canonical_name, canonical_name_normalized) VALUES "
            "(1, 'Wilson Sonsini Goodrich & Rosati', 'wilson sonsini goodrich rosati'), "
            "(2, 'Goodwin Procter', 'goodwin procter'), "
            "(3, 'Wiggin & Dana', 'wiggin dana'), "
            "(4, 'Skadden, Arps, Slate, Meagher & Flom', 'skadden arps slate meagher flom'), "
            "(5, 'Wachtell, Lipton, Rosen & Katz', 'wachtell lipton rosen katz'), "
            "(6, 'Sullivan & Cromwell', 'sullivan cromwell'), "
            "(7, 'Simpson Thacher & Bartlett', 'simpson thacher bartlett')"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_counsel (agreement_uuid, side, position, raw_name, counsel_id) VALUES "
            "('a1', 'target', 1, 'Wilson Sonsini Goodrich & Rosati, P.C.', 1), "
            "('a1', 'target', 2, 'Goodwin Procter LLP', 2), "
            "('a1', 'acquirer', 1, 'Wiggin and Dana LLP', 3), "
            "('a2', 'target', 1, 'Wilson Sonsini Goodrich & Rosati Professional Corporation', 1), "
            "('a2', 'acquirer', 1, 'Wiggin & Dana, LLP', 3), "
            "('a3', 'target', 1, 'Wachtell, Lipton, Rosen & Katz', 5), "
            "('a3', 'acquirer', 1, 'Skadden, Arps, Slate, Meagher & Flom LLP', 4), "
            "('a4', 'target', 1, 'Sullivan & Cromwell LLP', 6), "
            "('a4', 'acquirer', 1, 'Simpson Thacher & Bartlett LLP', 7)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
            "xml_content, section_standard_id, xml_version) VALUES "
            "('a1', '00000000-0000-0000-0000-000000000001', "
            "'ARTICLE I', 'Section 1', '<section>TEXT</section>', '[\"s1\"]', 2), "
            "('a1', '00000000-0000-0000-0000-000000000002', "
            "'ARTICLE I', 'Old Section', '<section>STALE</section>', '[\"s-old\"]', 1), "
            "('a4', '00000000-0000-0000-0000-000000000041', "
            "'ARTICLE I', 'Old Verified Section', '<section>OLD VERIFIED</section>', '[\"s4-old\"]', 1)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO latest_sections_search ("
            "section_uuid, agreement_uuid, filing_date, prob_filing, filing_company_name, "
            "filing_company_cik, form_type, exhibit_type, target, acquirer, "
            "transaction_price_total, transaction_price_stock, transaction_price_cash, "
            "transaction_price_assets, transaction_consideration, target_type, acquirer_type, "
            "target_counsel, acquirer_counsel, target_industry, acquirer_industry, announce_date, close_date, deal_status, "
            "attitude, deal_type, purpose, target_pe, acquirer_pe, verified, url, "
            "section_standard_ids, article_title, section_title"
            ") VALUES ("
            "'00000000-0000-0000-0000-000000000001', 'a1', '2020-01-01', NULL, NULL, NULL, "
            "NULL, NULL, 'Target A', 'Acquirer A', '50000000', NULL, '50000000', NULL, 'cash', 'public', "
            "'public', 'Wilson Sonsini Goodrich & Rosati, P.C.; Goodwin Procter LLP', 'Wiggin and Dana LLP', 'tech', 'tech', NULL, NULL, 'complete', 'friendly', 'merger', "
            "'strategic', 0, 0, 1, 'http://example.com/a1', '[\"s1\"]', 'ARTICLE I', 'Section 1'"
            ")"
        )
    )
    conn.execute(
        text(
            "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
            "VALUES ('s1', '00000000-0000-0000-0000-000000000001', 'a1')"
        )
    )
    conn.execute(text("DROP TABLE IF EXISTS agreement_status_summary"))
    conn.execute(text("DROP TABLE IF EXISTS agreement_overview_summary"))
    conn.execute(
        text(
            "INSERT INTO tax_clause_taxonomy_l1 (standard_id, label) VALUES "
            "('tax_root', 'Tax')"
        )
    )
    conn.execute(
        text(
            "INSERT INTO tax_clause_taxonomy_l2 (standard_id, label, parent_id) VALUES "
            "('tax_operational', 'Operational Tax Matters', 'tax_root')"
        )
    )
    conn.execute(
        text(
            "INSERT INTO tax_clause_taxonomy_l3 (standard_id, label, parent_id) VALUES "
            "('tax_transfer', 'Transfer Taxes', 'tax_operational'), "
            "('tax_treatment', 'Tax Treatment of the Transaction', 'tax_operational')"
        )
    )
    conn.execute(
        text(
            "INSERT INTO clauses ("
            "clause_uuid, agreement_uuid, section_uuid, xml_version, module, clause_order, "
            "anchor_label, start_char, end_char, clause_text, source_method, context_type"
            ") VALUES ("
            "'clause-a1-1', 'a1', '00000000-0000-0000-0000-000000000001', 2, 'tax', 1, "
            "'(a)', 0, 55, 'Parent shall bear all transfer taxes.', 'enumerated_split', 'operative'"
            "), ("
            "'clause-a1-2', 'a1', '00000000-0000-0000-0000-000000000001', 2, 'tax', 2, "
            "'(b)', 56, 120, 'Company and Parent intend the merger to qualify as tax-free.', 'enumerated_split', 'rep_warranty'"
            ")"
        )
    )
    conn.execute(
        text(
            "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label, model_name, assigned_at) VALUES "
            "('clause-a1-1', 'tax_transfer', 1, 'gpt-5-mini', '2026-04-02T00:00:00Z'), "
            "('clause-a1-2', 'tax_treatment', 1, 'gpt-5-mini', '2026-04-02T00:00:00Z')"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_filter_option_summary (field_name, option_value, agreement_count) VALUES "
            "('targets', 'Target A', 1), "
            "('targets', 'Target B', 1), "
            "('targets', 'Target C', 1), "
            "('acquirers', 'Acquirer A', 1), "
            "('acquirers', 'Acquirer B', 1), "
            "('acquirers', 'Acquirer C', 1), "
            "('target_counsels', 'Goodwin Procter', 1), "
            "('target_counsels', 'Wachtell, Lipton, Rosen & Katz', 1), "
            "('target_counsels', 'Wilson Sonsini Goodrich & Rosati', 2), "
            "('acquirer_counsels', 'Skadden, Arps, Slate, Meagher & Flom', 1), "
            "('acquirer_counsels', 'Wiggin & Dana', 2), "
            "('target_industries', 'energy', 1), "
            "('target_industries', 'healthcare', 1), "
            "('target_industries', 'tech', 1), "
            "('acquirer_industries', 'industrial', 1), "
            "('acquirer_industries', 'tech', 2)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_metadata_field_coverage_summary ("
            "field_name, label, ingested_eligible_agreements, ingested_covered_agreements, "
            "ingested_coverage_pct, processed_eligible_agreements, processed_covered_agreements, "
            "processed_coverage_pct, note"
            ") VALUES "
            "('deal_type', 'Deal type', 3, 3, 100.0, 2, 2, 100.0, 'Expected for all eligible agreements.'), "
            "('target_industry', 'Target industry', 3, 3, 100.0, 2, 2, 100.0, 'Optional in sourcing, but counted when present.')"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_counsel_leaderboard_summary ("
            "side, counsel_key, counsel, year, deal_count, total_transaction_value"
            ") VALUES "
            "('buy_side', 'wiggin dana', 'Wiggin & Dana', 2020, 1, 50000000), "
            "('buy_side', 'wiggin dana', 'Wiggin & Dana', 2021, 1, 150000000), "
            "('buy_side', 'skadden arps slate meagher flom', 'Skadden, Arps, Slate, Meagher & Flom', 2022, 1, 300000000), "
            "('sell_side', 'wilson sonsini goodrich rosati', 'Wilson Sonsini Goodrich & Rosati', 2020, 1, 50000000), "
            "('sell_side', 'wilson sonsini goodrich rosati', 'Wilson Sonsini Goodrich & Rosati', 2021, 1, 150000000), "
            "('sell_side', 'goodwin procter', 'Goodwin Procter', 2020, 1, 50000000), "
            "('sell_side', 'wachtell lipton rosen katz', 'Wachtell, Lipton, Rosen & Katz', 2022, 1, 300000000)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO agreement_index_summary (agreement_uuid, year, target, acquirer, verified) VALUES "
            "('a2', 2021, 'Target B', 'Acquirer B', 0), "
            "('a3', 2022, 'Target C', 'Acquirer C', 1)"
        )
    )


class MainRoutesTestCase(MainDbTestCase):
    """Main-DB route tests: summary tables once, the base dataset before each test."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        with cls.app.app_context():
            with cls.app_module.db.engine.begin() as conn:
                create_summary_tables(conn)

    def setUp(self) -> None:
        super().setUp()
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                restore_base_dataset(conn)
            clear_all_ttl_caches()
