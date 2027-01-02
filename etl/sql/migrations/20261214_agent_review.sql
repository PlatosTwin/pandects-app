-- Agent review contracts (etl/src/etl/agent/review/). Idempotent; apply to the
-- pdx schema.
--
-- 1. sections.gold_label_model gains the value 'agent': a section taxonomy
--    label written by an agent through the `taxonomy` review contract. The
--    other values name the billed model that wrote the label.
--    The statement restates the whole value list: before applying it to another
--    database, check that its column has exactly the first five values
--    (information_schema.columns.COLUMN_TYPE). ALGORITHM=INSTANT makes the
--    statement fail at once if the change would copy the table.
-- 2. agent_review_log records every row a review contract's apply step
--    changes, with the old values (the backup) and the new values. ETL-only
--    table: it is not in bulk/public_tables.txt and the backend does not read
--    it. The apply step asserts this table exists and never issues DDL.

ALTER TABLE sections
    MODIFY COLUMN gold_label_model
    ENUM('gpt-5.1', 'gpt-5-mini', 'gpt-5.4', 'gpt-5.4-mini', 'deepseek-v4-pro', 'agent') NULL DEFAULT NULL,
    ALGORITHM=INSTANT;

CREATE TABLE IF NOT EXISTS agent_review_log (
    id BIGINT NOT NULL AUTO_INCREMENT,
    contract VARCHAR(32) NOT NULL,
    provider VARCHAR(64) NOT NULL,
    run_tag VARCHAR(64) NOT NULL,
    agreement_uuid CHAR(36) NOT NULL,
    target_table VARCHAR(64) NOT NULL,
    target_key VARCHAR(128) NOT NULL,
    action VARCHAR(32) NOT NULL,
    before_json LONGTEXT NULL,
    after_json LONGTEXT NULL,
    source_dir VARCHAR(512) NULL,
    applied_at DATETIME NOT NULL,
    PRIMARY KEY (id),
    KEY idx_agent_review_log_agreement (agreement_uuid),
    KEY idx_agent_review_log_run (contract, run_tag),
    KEY idx_agent_review_log_target (target_table, target_key)
);
