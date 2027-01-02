-- Tax module request log (etl/src/etl/defs/k_tax_module_asset.py). Idempotent;
-- the maintainer runs it by hand against the pdx schema. ETL-only table: it is
-- not in bulk/public_tables.txt and the backend does not read it.
--
-- One row for each agreement that a tax batch sends, written in the same
-- transaction as the batch's tax_module_llm_batches row. The tax run checks
-- that this table exists before it does any work and never issues DDL.
--
-- attempt: 1 for a first send. A send right after a failed one counts on
--   (2, 3, ...). The run stops sending an agreement after 3 attempts.
-- status:
--   pending     the batch is not applied yet.
--   applied     the batch was applied and the agreement is not counted as
--               failed. Its requests reached the model, or a request failed
--               but the agreement had no tax clause row with that clause
--               uuid any more (another apply removed or replaced the rows),
--               or the batch's input file could not be read.
--   failed      a request did not reach the model; the agreement's tax clause
--               rows were deleted so the next run sends it again.
--   exhausted   a request did not reach the model on the last allowed
--               attempt; the clause rows stay and the run does not send the
--               agreement again.
--   superseded  a request did not reach the model, but a newer request for
--               the agreement exists, so the clause rows stay for that one.
--   closed      the batch was closed out because none of its clauses had a
--               clause row any more.

CREATE TABLE IF NOT EXISTS tax_module_llm_requests (
    id BIGINT NOT NULL AUTO_INCREMENT,
    batch_id VARCHAR(255) NOT NULL,
    agreement_uuid CHAR(36) NOT NULL,
    attempt INT NOT NULL,
    status VARCHAR(16) NOT NULL,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    PRIMARY KEY (id),
    UNIQUE KEY uq_tax_module_llm_requests_batch_agreement (batch_id, agreement_uuid),
    KEY idx_tax_module_llm_requests_agreement (agreement_uuid, id)
);
