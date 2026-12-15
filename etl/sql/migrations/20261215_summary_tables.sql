-- Summary tables that etl/src/etl/utils/summary_data.py refreshes. Idempotent;
-- the maintainer runs it by hand against the pdx schema.
--
-- refresh_summary_data used to run these statements on every refresh. It now
-- runs no DDL: it checks that all thirteen summary tables exist and that
-- agreement_overview_summary has the two columns added below. When one is
-- missing it stops with an error before it changes any row; the error names
-- the missing table or column, and for a missing column also this file.
-- The other six summary tables (summary_data, agreement_status_summary,
-- agreement_filter_option_summary, agreement_metadata_field_coverage_summary,
-- agreement_counsel_leaderboard_summary, agreement_index_summary) were never
-- created by the ETL and are not created here.

CREATE TABLE IF NOT EXISTS agreement_deal_type_summary (
    year INT NOT NULL,
    deal_type VARCHAR(64) NOT NULL,
    `count` BIGINT NOT NULL,
    PRIMARY KEY (year, deal_type)
);

CREATE TABLE IF NOT EXISTS agreement_overview_summary (
    singleton_key TINYINT NOT NULL,
    metadata_covered_agreements BIGINT NULL,
    metadata_coverage_pct DECIMAL(5, 1) NULL,
    taxonomy_covered_sections BIGINT NULL,
    taxonomy_coverage_pct DECIMAL(5, 1) NULL,
    latest_filing_date DATE NULL,
    PRIMARY KEY (singleton_key)
);

ALTER TABLE agreement_overview_summary
    ADD COLUMN IF NOT EXISTS metadata_covered_agreements BIGINT NULL;

ALTER TABLE agreement_overview_summary
    ADD COLUMN IF NOT EXISTS taxonomy_covered_sections BIGINT NULL;

CREATE TABLE IF NOT EXISTS agreement_ownership_mix_summary (
    year INT NOT NULL,
    target_bucket VARCHAR(32) NOT NULL,
    deal_count BIGINT NOT NULL,
    total_transaction_value DECIMAL(24, 2) NOT NULL,
    PRIMARY KEY (year, target_bucket)
);

CREATE TABLE IF NOT EXISTS agreement_ownership_deal_size_summary (
    year INT NOT NULL,
    target_bucket VARCHAR(32) NOT NULL,
    deal_count BIGINT NOT NULL,
    p25_transaction_value DECIMAL(24, 2) NULL,
    median_transaction_value DECIMAL(24, 2) NULL,
    p75_transaction_value DECIMAL(24, 2) NULL,
    PRIMARY KEY (year, target_bucket)
);

CREATE TABLE IF NOT EXISTS agreement_buyer_type_matrix_summary (
    target_bucket VARCHAR(32) NOT NULL,
    buyer_bucket VARCHAR(32) NOT NULL,
    deal_count BIGINT NOT NULL,
    median_transaction_value DECIMAL(24, 2) NULL,
    PRIMARY KEY (target_bucket, buyer_bucket)
);

CREATE TABLE IF NOT EXISTS agreement_target_industry_summary (
    year INT NOT NULL,
    industry VARCHAR(255) NOT NULL,
    deal_count BIGINT NOT NULL,
    total_transaction_value DECIMAL(24, 2) NOT NULL,
    PRIMARY KEY (year, industry)
);

CREATE TABLE IF NOT EXISTS agreement_industry_pairing_summary (
    target_industry VARCHAR(255) NOT NULL,
    acquirer_industry VARCHAR(255) NOT NULL,
    deal_count BIGINT NOT NULL,
    total_transaction_value DECIMAL(24, 2) NOT NULL,
    PRIMARY KEY (target_industry, acquirer_industry)
);
