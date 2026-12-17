-- The taxonomy (etl/taxonomy/ma and etl/taxonomy/tax, release 2026.1) and its
-- section labels. Idempotent; the maintainer applies it by hand to the pdx
-- schema. ETL-only for now: the tables are not in bulk/public_tables.txt and
-- the backend does not read them yet. The site keeps reading the frozen
-- legacy taxonomy labels until a later cutover.
--
-- 1. taxonomy_nodes: one row per node of the packs. `python -m etl.agent
--    taxonomy load --apply` syncs it from the YAML files. A node id never
--    changes after release, so the loader never deletes a row.
-- 2. section_taxonomy_labels: one row per label instance of a section. A
--    section can hold several rows for the same (section, concept, party),
--    one per quote, so count sections, agreements or concepts with
--    COUNT(DISTINCT ...), never COUNT(*). The key is a surrogate id; (agreement_uuid, label_seq) is the label's
--    position in its file. A superseded label (a group label replaced by its
--    wave 2 concept, or a tax branch replaced by a tax node) is kept, with
--    `superseded_by` set; a current label has `superseded_by` NULL.
-- 3. taxonomy_labeled_agreements: one row per agreement whose labels are
--    loaded, with the run that made them and a hash of the served section
--    uuids at load time. When the served sections no longer hash the same,
--    the labels are out of date and the agreement is owed a new labeling run.
--
-- The loader checks that all three tables exist and never issues DDL.
-- Collation and types match sections.section_uuid (CHAR(36), utf8mb4_unicode_ci).

CREATE TABLE IF NOT EXISTS taxonomy_nodes (
    node_id VARCHAR(128) NOT NULL,
    pack VARCHAR(8) NOT NULL,
    label VARCHAR(255) NOT NULL,
    kind VARCHAR(16) NOT NULL,
    description TEXT NULL,
    nav_parent VARCHAR(128) NULL,
    concept_parent VARCHAR(128) NULL,
    wave TINYINT NULL,
    assignable TINYINT(1) NOT NULL,
    party_role VARCHAR(16) NULL,
    tier VARCHAR(8) NULL,
    derived TINYINT(1) NOT NULL DEFAULT 0,
    sort_order INT NOT NULL,
    also_listed_under LONGTEXT NULL,
    introduced_in VARCHAR(16) NULL,
    deprecated_in VARCHAR(16) NULL,
    replaced_by LONGTEXT NULL,
    `release` VARCHAR(16) NOT NULL,
    synced_at DATETIME NOT NULL,
    PRIMARY KEY (node_id),
    KEY idx_taxonomy_nodes_nav_parent (nav_parent, sort_order),
    KEY idx_taxonomy_nodes_concept_parent (concept_parent),
    KEY idx_taxonomy_nodes_pack_kind (pack, kind)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS section_taxonomy_labels (
    label_id BIGINT NOT NULL AUTO_INCREMENT,
    agreement_uuid CHAR(36) NOT NULL,
    section_uuid CHAR(36) NOT NULL,
    label_seq INT NOT NULL,
    concept_id VARCHAR(128) NOT NULL,
    party VARCHAR(16) NULL,
    quote TEXT NULL,
    quote_ok TINYINT(1) NULL,
    confidence VARCHAR(8) NULL,
    source VARCHAR(32) NOT NULL,
    superseded_by VARCHAR(32) NULL,
    PRIMARY KEY (label_id),
    UNIQUE KEY uq_section_taxonomy_labels_seq (agreement_uuid, label_seq),
    KEY idx_section_taxonomy_labels_concept (concept_id, superseded_by, agreement_uuid, section_uuid),
    KEY idx_section_taxonomy_labels_section (section_uuid, concept_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS taxonomy_labeled_agreements (
    agreement_uuid CHAR(36) NOT NULL,
    taxonomy_release VARCHAR(16) NOT NULL,
    taxonomy_sha CHAR(40) NOT NULL,
    run_set VARCHAR(32) NOT NULL,
    built_at DATETIME NULL,
    loaded_at DATETIME NOT NULL,
    xml_version INT NOT NULL,
    section_count INT NOT NULL,
    label_count INT NOT NULL,
    sections_sha256 CHAR(64) NOT NULL,
    file_sha256 CHAR(64) NOT NULL,
    PRIMARY KEY (agreement_uuid),
    KEY idx_taxonomy_labeled_agreements_run (run_set)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
