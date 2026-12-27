-- Make room for the ids of the taxonomy packs in the tables that the site reads.
-- Idempotent. `python -m etl.agent taxonomy publish --apply` runs this file by
-- itself when a column is still narrow; it can also be applied by hand.
--
-- 1. taxonomy_l1..l3: standard_id and parent_id go from CHAR(16) (the legacy
--    ids) to CHAR(64). The longest pack id is 48 characters. The type stays CHAR
--    and the PRIMARY KEY stays: the backend reflects these tables at boot and
--    cannot start without a PRIMARY KEY on each.
-- 2. latest_sections_search.section_standard_ids goes from VARCHAR(512) to
--    VARCHAR(2048): the longest JSON list of ids in one section is about 1,200
--    characters. An index key holds at most 3,072 bytes, so the index now covers
--    a prefix of the column.
--
-- The tax_clause_* tables (VARCHAR(64)) and
-- latest_sections_search_standard_ids.standard_id (VARCHAR(255)) are wide enough.

ALTER TABLE taxonomy_l1
    MODIFY COLUMN standard_id CHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
    MODIFY COLUMN parent_id CHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL;

ALTER TABLE taxonomy_l2
    MODIFY COLUMN standard_id CHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
    MODIFY COLUMN parent_id CHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL;

ALTER TABLE taxonomy_l3
    MODIFY COLUMN standard_id CHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
    MODIFY COLUMN parent_id CHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL;

ALTER TABLE latest_sections_search
    DROP INDEX IF EXISTS idx_lss_standard_id,
    MODIFY COLUMN section_standard_ids VARCHAR(2048) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL,
    ADD INDEX idx_lss_standard_id (section_standard_ids(191));
