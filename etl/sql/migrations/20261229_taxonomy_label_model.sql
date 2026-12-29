-- Record which AI model made each taxonomy label. Idempotent; the maintainer
-- applies it by hand to the pdx schema.
--
-- 1. model: the exact ID of the model that made the label (for example
--    claude-sonnet-5-6), or `script` when a script made it. NULL when the
--    labeling run did not record it.
-- 2. fixed_by: the model whose review changed or added the label. `model` still
--    names the first reader, so for a label whose concept the review changed,
--    `fixed_by` names the model that chose the concept. A few values hold two
--    IDs joined by `|`. NULL when no review changed the label, or when the run
--    did not record the reviewer.
--
-- Apply this file before the next `python -m etl.agent taxonomy load --apply`:
-- the loader writes both columns, checks that they exist, and never issues DDL.
--
-- Labels that are already loaded: run the normal load again on the folder of
-- label files, from etl/:
--
--    .venv/bin/python -m etl.agent taxonomy load --dir LABEL_FILES
--    .venv/bin/python -m etl.agent taxonomy load --dir LABEL_FILES --apply
--
-- LABEL_FILES is ma_validation_review/taxonomy_corpus_run/final, which holds
-- every set. An unchanged file is not loaded again. The loader compares it with
-- its rows that have no model, and updates only these two columns. label_id, loaded_at
-- and every other value stay, so `taxonomy publish` need not run again. The dry
-- run gives the counts in `would_fill_models`; after the fill they are 0.
--
-- section_taxonomy_labels is in the public dump. Document both columns in
-- bulk/schema_docs/table_docs.yml and regenerate the schema docs after this file
-- is applied and before the next push: the push stops on an undocumented column.

ALTER TABLE section_taxonomy_labels
    ADD COLUMN IF NOT EXISTS model VARCHAR(64) NULL AFTER superseded_by,
    ADD COLUMN IF NOT EXISTS fixed_by VARCHAR(64) NULL AFTER model;
