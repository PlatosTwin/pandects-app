-- Standard company entities: one row per company that is a target or acquirer,
-- and one row per party of each agreement that links it to its company.
-- Idempotent; the maintainer applies it by hand to the pdx schema.
-- `python -m etl.agent companies load --apply` fills both tables and never
-- issues DDL. Law firms already have the same pair: counsel and
-- agreement_counsel.
--
-- The tables are private serving tables: they are in
-- bulk/private_restore_tables.txt, so a production push carries them, and they
-- are not in the public dump.
--
-- 1. company: identity_key is 'cik:<number>' when an SEC registrant number is
--    known, 'name:<name key>' when only the printed name is, and
--    'shared:<name key>' for the parties that carry a name two companies use
--    and have no registrant number of their own. A shared row
--    (is_shared_name = 1) is not one company and must never be shown as one.
-- 2. agreement_company: `position` is the party's place in the target or
--    acquirer field, which ";" separates. raw_name is that part as printed,
--    with a sold business ("Acme /Widget Business/"). `method` says how the
--    link was made:
--      filer          the filing's filer name equals this party's name
--      filer_variant  the same after removing a state tag such as /DE/ and
--                     joining single letters (F.N.B. = FNB)
--      name_of_filer  the name has exactly one registrant number in other filings
--      name           the printed name only
--      shared_name    two companies use the name
--    filer_cik is the registrant number behind the first three, and filer_name
--    is the filer name that matched, for the first two.

CREATE TABLE IF NOT EXISTS company (
    company_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    identity_key VARCHAR(600) NOT NULL,
    name VARCHAR(1024) NOT NULL,
    cik INT UNSIGNED NULL,
    is_shared_name TINYINT(1) NOT NULL DEFAULT 0,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (company_id),
    UNIQUE KEY uq_company_identity (identity_key),
    KEY idx_company_cik (cik)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS agreement_company (
    agreement_uuid CHAR(36) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
    side ENUM('target', 'acquirer') NOT NULL,
    position INT NOT NULL,
    raw_name VARCHAR(1024) NOT NULL,
    company_id BIGINT UNSIGNED NOT NULL,
    method VARCHAR(16) NOT NULL,
    filer_cik INT UNSIGNED NULL,
    filer_name VARCHAR(1024) NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (agreement_uuid, side, position),
    KEY idx_agreement_company_company (company_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
