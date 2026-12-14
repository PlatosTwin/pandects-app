# ETL Architecture

The ETL is a Dagster project (`etl/src/etl/`). It reads filings from SEC EDGAR and writes the main MariaDB dataset that the backend serves. The backend reads the tables the ETL writes, and `bulk/` publishes them.

## Layers

```
definitions.py      Dagster entry point (re-exports defs)
defs/               assets, jobs, resources (Dagster code)
  domain/           stage logic, no Dagster
  models/           model code and inference
  utils/            DB, SEC, batch and run-state helpers
```

| Layer | Owns | Import rules |
|---|---|---|
| `defs/` | Assets (one module per stage), `jobs.py` (jobs and `defs`), `resources.py` (`DBResource`, `PipelineConfig`, the model resources) | May import everything below it. |
| `domain/` | The logic of each stage: parsing, rules, prompt building, output parsing | Does not import `dagster`. Imports `models/` and `utils/`. One exception today: `domain/a_staging.py` imports `PipelineConfig` from `defs/resources.py`. |
| `models/` | Model code, training scripts and inference wrappers | Does not import `defs/`. |
| `utils/` | Shared helpers and operator tools | Some operator tools import `defs/` (for example `post_asset_refresh.py`, `run_config.py`). |

Put logic that a test can call without Dagster in `domain/`. Keep `defs/` to database reads and writes, batching, run state and Dagster wiring.

## Stages

Asset modules carry a letter that gives the stage order. Most assets also have numbered Dagster names (`01_staging_asset`, ...). Most stages have several assets: a main one plus `regular_ingest_*` and `ingestion_cleanup_*` copies for those jobs.

| Module in `defs/` | Stage | Paid API |
|---|---|---|
| `a_staging_asset.py` | Find new filings, stage them, guard against duplicate agreements | no |
| `b_pre_processing_asset.py` | Split agreements into pages, classify page types, format text | TypeSafe (page classifier) |
| `c_tagging_asset.py` | NER tagging of pages | no |
| `d_ai_repair_asset.py` | Repair uncertain NER tags with OpenAI batches | OpenAI |
| `e_reconcile_tags.py` | Merge repaired tags back into the tagged output | no |
| `f_xml_asset.py` | Build agreement XML from tagged pages and verify it | OpenAI when LLM verification is on (`xml_enable_llm_verification`) |
| `f_xml_repair_cycle_asset.py` | Rebuild and verify XML after repair | OpenAI |
| `g_sections_asset.py` | Split verified XML into sections | no |
| `h_taxonomy_asset.py` | Assign taxonomy ids to sections | OpenAI in `llm` mode |
| `i_tx_metadata_asset.py` | Transaction metadata (offline or web-search mode) | OpenAI |
| `j_embed_sections_asset.py` | Section embeddings | Voyage |
| `k_tax_module_asset.py` | Extract and classify tax clauses from sections | OpenAI |
| `l_reader_index_asset.py` | Reader index: outline, defined terms, cross-references | no |
| `gating_asset.py` | Manual maintenance: gating rules and summary refresh (`99_gating`) | no |

Never materialize an asset with a paid API without the maintainer.

Jobs are defined in `defs/jobs.py`: `regular_ingest`, `xml_fresh_pipeline`, `xml_repair_cycle_pipeline`, and `ingestion_cleanup_a` through `ingestion_cleanup_d`. Default run config is in `etl/configs/pipeline_config.yaml`.

## Models

| Folder | Contents | Used by the pipeline |
|---|---|---|
| `models/page_classifier_revamp/` | CRF page classifier, review model, TypeSafe page judgments | yes (`ClassifierModel`, `ReviewModel`) |
| `models/ner/` | NER tagger. The pipeline loads `NERInference` from `ner_inference.py`. `ner.py` (with `ner_trainer.py` and `ner_datasets.py`) is the training CLI only. | yes (`TaggingModel`) |
| `models/taxonomy/ml/` | Section taxonomy classifier. The pipeline loads `TaxonomyInference` from `inference.py`. `taxonomy.py` is the trainer and its CLI. | yes (`TaxonomyModel`) |
| `models/exhibit_classifier/` | Exhibit classifier used in staging | yes |
| `models/taxonomy/deepseek/` | Offline taxonomy experiment scripts | no |

Saved model files are loaded by path from the `*_constants.py` modules (`NER_CKPT_PATH`, `CLASSIFIER_CRF_PATH`, `TAXONOMY_CKPT_PATH`, and others). A pickle or checkpoint can name a class by its module path. Do not move or rename a class or function in `models/` before you check how each saved file is loaded.

## Largest modules

| Module | Owns |
|---|---|
| `domain/page_furniture.py` | Removal of running page headers and footers |
| `defs/d_ai_repair_asset.py` | AI repair batch assets |
| `domain/reader_index.py` | Reader index builder |
| `domain/f_xml.py` | XML assembly logic |
| `defs/i_tx_metadata_asset.py` | Transaction metadata assets |
| `models/taxonomy/ml/taxonomy.py` | Taxonomy classifier training and its CLI |
| `defs/f_xml_repair_cycle_asset.py`, `defs/f_xml_asset.py` | XML build, verify and repair-cycle assets |
| `domain/b_pre_processing.py` | Page splitting and text formatting |
| `models/ner/ner_classes.py` | NER model, loss and constrained CRF decoder |
| `models/page_classifier_revamp/crf_pipeline.py` | CRF page classifier pipeline |
| `domain/xml_hard_rules.py` | Hard rules that decide whether an agreement XML tree is valid |

## Contracts

- The tables and columns the backend reads, and the tables in `bulk/public_tables.txt`. A change to a public table needs a `bulk/changelog/changelog.yml` entry and updated `bulk/schema_docs/table_docs.yml`.
- The data shape rules in `etl/README.md` (`section_standard_id` can hold a JSON list).
- Schema changes go through `etl/sql/migrations/`. Asset code runs no DDL for new tables.
- The reader index output offsets, pinned by `etl/tests/test_reader_offset_contract.py`.

## How to add an asset

1. Put the logic in a `domain/` module and test it in `etl/tests/`.
2. Add the asset to the stage's module in `defs/`. Use `DBResource` and `PipelineConfig` from `defs/resources.py`. Check the tables you need with `assert_tables_exist`.
3. Add the asset to a job's selection in `defs/jobs.py` if a job runs it.
4. Run the unit tests and `etl/.venv/bin/basedpyright etl/src`.
