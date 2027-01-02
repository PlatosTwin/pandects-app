# ETL Architecture

The ETL is a Dagster project (`etl/src/etl/`). It reads filings from SEC EDGAR and writes the main MariaDB dataset that the backend serves. The backend reads the tables the ETL writes, and `bulk/` publishes them.

## Layers

```
definitions.py    Dagster entry point (re-exports defs)
defs/             assets, jobs, resources (Dagster code)
agent/            plain commands that run one step on a uuid list
domain/           stage logic, no Dagster
models/           model code and inference
utils/            DB, SEC, batch and run-state helpers
tools/            hand-run operator tools (python -m etl.tools.<name>)
```

| Layer | Owns | Import rules |
|---|---|---|
| `defs/` | Assets (one module per stage), `jobs.py` (jobs and `defs`), `resources.py` (`DBResource`, `PipelineConfig`, the model resources) | May import everything below it. |
| `agent/` | `python -m etl.agent`: one command per step, scoped to a list of agreement uuids. See "Agent commands" below. | Imports `defs/` and everything below it. Only `tools/row_fixes.py` imports `agent/`, for the review log (`agent/review/base.py`) and the writer lock (`agent/runtime.py`). |
| `domain/` | The logic of each stage: parsing, rules, prompt building, output parsing | Does not import `dagster`. Imports `models/` and `utils/`. |
| `models/` | Model code, training scripts and inference wrappers | Does not import `defs/`. |
| `utils/` | Shared helpers and operator tools | Some operator tools import `defs/` (for example `post_asset_refresh.py`, `logical_job_runs/`). |
| `tools/` | Hand-run tools for backfills, audits and evaluations. None runs in a Dagster job. | May import everything. Only `row_fixes.py` imports `agent/`. No pipeline code imports them. |

Put logic that a test can call without Dagster in `domain/`. Keep `defs/` to database reads and writes, batching, run state and Dagster wiring.

## Stages

Asset modules carry a letter. The letter names the module; it is not the run order. The managed jobs run their stages in the order of `MANAGED_JOB_STAGE_SEQUENCE` in `utils/logical_job_runs/stages.py`, which is the source of truth. For example, `regular_ingest` builds and verifies XML (f) before AI repair (d) and reconcile (e). Embeddings (j) and the reader index (l) are in no managed job. Most assets also have numbered Dagster names (`01_staging_asset`, ...). Most stages have several assets: a main one plus `regular_ingest_*` and `ingestion_cleanup_*` copies for those jobs.

| Module in `defs/` | Stage | Paid API |
|---|---|---|
| `a_staging_asset.py` | Find new filings, stage them, guard against duplicate agreements | no |
| `b_pre_processing_asset.py` | Split agreements into pages, classify page types, format text | TypeSafe (page classifier) |
| `c_tagging_asset.py` | NER tagging of pages | no |
| `d_ai_repair_asset.py` | Repair uncertain NER tags with OpenAI batches. `d_ai_repair_candidates.py` selects the pages and agreements to send. | OpenAI |
| `e_reconcile_tags.py` | Merge repaired tags back into the tagged output | no |
| `f_xml_asset.py` | Build agreement XML from tagged pages and verify it | OpenAI when LLM verification is on (`xml_enable_llm_verification`) |
| `f_xml_repair_cycle_asset.py` | Rebuild and verify XML after repair | OpenAI when LLM verification is on (`xml_enable_llm_verification`) |
| `g_sections_asset.py` | Split verified XML into sections | no |
| `i_tx_metadata_asset.py` | Transaction metadata (offline or web-search mode) | OpenAI |
| `j_embed_sections_asset.py` | Section embeddings | Voyage |
| `l_reader_index_asset.py` | Reader index: outline, defined terms, cross-references | no |
| `gating_asset.py` | Manual maintenance: gating rules and summary refresh (`99_gating`) | no |

The letters h and k are free. The legacy section taxonomy stage (`h_taxonomy`, assets `07_*`) and the legacy tax clause stage (`k_tax_module`, assets `08_*`) were retired on 2026-12-16. Their tables now hold the taxonomy packs (see "Taxonomy labels").

XML verification runs the hard rules (`domain/xml_hard_rules.py`) on every new XML version, fresh or rebuilt after repair. A version that fails them is `invalid`. With `xml_enable_llm_verification` off (the committed config), a version that passes them is `verified` with no model call. With it on, each passing version goes to an OpenAI batch, and the model's answer sets the status. A batch that expires or is cancelled still gives the answers it finished, and those are applied. A version stays `status IS NULL` when its batch fails or its answer is missing or unparseable. With the setting off, a managed post-repair verify stage marks its own run's leftover verify batch pulled without applying it. Sections and the served dataset use only `latest = 1 AND status = 'verified'`.

Never materialize an asset with a paid API without the maintainer.

`ingestion_cleanup_b` also re-queues repaired XML that verification left with `status IS NULL` (its batch failed, or its answer was missing or unparseable). It adds such an agreement to a new run's scope once per XML version, and its post-repair verify stage verifies the XML again. When that stage uses the model, this costs one more OpenAI verify request per row. A `verify_requeued` row in `xml_status_reasons` records the re-queue, and setting the status removes it. It re-queues nothing while a repair verify batch made in the last 30 hours (the 24-hour batch window plus a 6-hour margin) is unpulled, or while resume mode will continue an unfinished `ingestion_cleanup_b` run.

Jobs are defined in `defs/jobs.py`: `regular_ingest`, `xml_fresh_pipeline`, `xml_repair_cycle_pipeline`, and `ingestion_cleanup_a` through `ingestion_cleanup_d`. Default run config is in `etl/configs/pipeline_config.yaml`.

## Agent commands

`etl/src/etl/agent/` lets an agent run the pipeline one step at a time with no Dagster run, no logical run and no config file. A step calls the same helper as the Dagster asset of that stage, always with an explicit list of agreement uuids.

```bash
cd etl
.venv/bin/python -m etl.agent steps
.venv/bin/python -m etl.agent step tagging --uuids-file run.txt
.venv/bin/python -m etl.agent step tagging --uuids-file run.txt --apply
```

| Rule | Detail |
|---|---|
| Scope | `--uuids`, `--uuids-file` or `--since YYYY-MM-DD` (by `ingested_date`). A step takes old backlog only with `--all-queued`. |
| Dry run | The default. It reports which agreements the step would take and gives a reason for every other one. `--apply` runs the step. |
| Output | stdout: `PROGRESS <step> n/total` lines and one final `RESULT <json>` line. stderr: the log. `--result PATH` writes the full JSON. |
| Result | Every requested uuid is in exactly one of `done`, `skipped` (with the reason) or `failed`. For a stage with a queue, `done` means the agreement left that queue. |
| Exit code | 0 clean, 1 some agreements failed, 2 usage or setup error, 3 another step holds the writer lock, 4 the step stopped early (lost writer lock; the result says what did not run). |
| One writer | A step holds a MariaDB named lock while it writes. A second step is refused, because two writers at once end in lock wait timeouts. The step checks the lock before each chunk and stops if it is gone. The lock only keeps agent commands apart: a Dagster run never takes it, so do not run a Dagster job and an agent step at the same time. |
| Settings | `--env-file`, else `PANDECTS_ETL_ENV_FILE`, else `etl/.env`. A git worktree has no `etl/.env` and no model files, so run from the main checkout. |

`status` is read-only. It gives every agreement in scope one position (`gate:validity`, `gate:pagination`, `waiting:pre_processing`, `gate:page_review`, `waiting:tagging`, `waiting:xml_build`, `waiting:xml_verify`, `waiting:post_repair_verify`, `gate:invalid_xml`, `retired_xml`, `waiting:sections`, `processed` or `invalid_agreement`), so the counts add up to the scope. For each gate it lists the agreements held, the reason for each, and what clears the gate. It also lists the open duplicate-review pairs, the processed agreements whose deal details are still open (the `deal_details` gate: the web-search step of `i_tx_metadata` would still select them), and the staging cursor. Notes on the positions: `processed` means the agreement has sections, and the later stages (taxonomy labels, metadata, reader index) are not positions; only the open deal details are reported, as a gate that holds nothing back; `retired_xml` is an XML a person set invalid (`status_source = manual`, for example a duplicate or a superseded version), which no build or repair may bring back, even when its body tags change later; `waiting:post_repair_verify` is an XML the model repair cycle rebuilt, which only the Dagster post-repair verify asset takes; the page gate is reported as two gates, `page_review` (labels to review) and `few_body_pages` (fewer than 5 body pages); a duplicate pair is marked `moot` when one side no longer exists or both sides are invalid. A `STATUS taxonomy owed N` line counts the `processed` agreements with no current taxonomy labels, or whose served sections changed after the load; `--out-of-scope-file FILE` names agreements (non-US) that owe none. The command prints `PROGRESS status n/3`, then `STATUS` summary lines, then the `RESULT` line.

```bash
.venv/bin/python -m etl.agent status --since 2026-12-13
.venv/bin/python -m etl.agent status --all --result status.json
```

Steps: `pre_processing`, `tagging`, `xml_build`, `xml_verify` (hard rules only), `sections`, `reader_index`. `refresh` recomputes the gating flags, the clause search rows that differ from `agreements` and `sections`, and the summary data for the whole table, and fails while a served agreement has an industry code that is not in the public catalog. To add a step, add a `StepSpec` to `STEPS` in `agent/steps.py`: the queue SQL that says which uuids the stage takes, the helper call, and the reason function in `agent/state.py`.

`scan` is read-only. It looks in the latest XML and the page text for defects that pass the hard rules: a skipped article number (`article_gaps`), an untagged section heading after the last section of an article (`last_section`) and a section heading on a signature page (`sig_swallow`). Run it after `sections` on every new agreement; a real defect is repaired with `review xml-repair prepare --reopen`. `scan --list` names the scans. `AGENT_RUNBOOK.md` gives the order of commands for a full ingest.

### Company entities

`companies load` links each agreement's target and acquirer to a standard company, as `counsel` and `agreement_counsel` do for law firms:

```bash
.venv/bin/python -m etl.agent companies load
.venv/bin/python -m etl.agent companies load --apply
```

| Rule | Detail |
|---|---|
| Tables | `company` and `agreement_company`, from `etl/sql/migrations/20261229_company_entities.sql`. A dry run without them reports the migration; `--apply` stops with exit code 2. |
| Identity | The filing's SEC CIK, when the filer's name is a party's name. A parent or a merger vehicle that filed gives no party its number. A party without a number joins the one number that other filings confirm for its name, or else is grouped by name. The legal form counts, so "Acme Inc." and "Acme Corp." stay apart. |
| Former names | A party under a reviewed former name of its deal's filer is that filer (`filer_former`, `FORMER_NAMES`). SEC's name list is not read: it has no dates, so it matches subsidiaries with their parents, and it gives several numbers to names such as Pfizer's. |
| Going public | A private business and the public company it became through a SPAC or reverse merger are one company (`successor`): the business takes the number the deal was filed under. The shell, or the old public company that did not carry on, stays a separate party under its own name, with its earlier and abandoned deals. A SPAC is a filing acquirer with "Acquisition" or "Merger Corp" in its name, or in `OTHER_SHELLS`; a reverse merger is joined only when listed in `REVERSE_MERGERS` (`domain/going_public.py`). Two operating companies that merged stay apart, and so do two businesses bought by one shell. A seller of assets or of one business takes no number. Where the public company is a new holding company and no filing shows its number, the business can carry the shell's number; it groups nothing else. |
| Listed joins | Rows that the rules kept apart and a reading showed to be one company (`joined`): another spelling, a rename or a new filer number, listed in pairs in `domain/same_company.py`. The group keeps a member with an SEC number where there is one, and shows the name on its latest filing. A group is exactly its listed pairs: a listed name that later files under its own number leaves the group, and the load names it in `unmatched_joins` for someone to read. A parent and its subsidiary stay apart, and so does a pair in doubt. |
| Unsafe names | A name joins nothing when it has two CIKs, is in `SHARED_NAME_KEYS` (`domain/company_entities.py`), was sold as a whole company and then appears in a different deal over a year later (unless it is in `CONTINUING_NAME_KEYS`), is on both sides of one deal, or is a bank-like name on a target (also unless it is in that list). A buyer group ("/Management/", "/Private Group/") never joins another deal, and neither does a party whose own filer has a close name and another CIK. So does a party listed in `_OWN_ROW_PARTIES` after reading its deal. Each such party with no CIK of its own gets its own `party:` row with `is_shared_name = 1`. This misses true merges on purpose. |
| Evidence | Each link keeps `method`, the CIK and the matched filer name from its own filing, so a wrong link can be traced. A `joined` link keeps them as the filing shows them, so its number can differ from that of the company. |
| Writes | Under the writer lock, one transaction. Only rows that differ change, so a company keeps its `company_id` while its identity is the same, and a second run changes nothing. |
| Production | Local only for now. The change that first reads the tables in production adds them to `bulk/private_restore_tables.txt`, the backup tests, and `r2_publish.py`'s table checks. |
| Ids | A company keeps its `company_id` while its identity stays the same. A name-only company that later files under its own CIK gets a new id, so do not put ids in public links. |

### Taxonomy labels

Claude agents label the sections of each agreement with the taxonomy packs in `etl/taxonomy/` (harness and rules: `ma_validation_review/taxonomy_corpus_run/RUNBOOK.md`). Each agreement gets one file in the format `pandects.taxonomy_labels/1`. `taxonomy load` stores them:

```bash
.venv/bin/python -m etl.agent taxonomy load --dir RUN_FOLDER
.venv/bin/python -m etl.agent taxonomy load --dir RUN_FOLDER --apply
```

| Rule | Detail |
|---|---|
| Tables | `taxonomy_nodes` (the packs), `section_taxonomy_labels` (one row per label), `taxonomy_labeled_agreements` (one row per loaded agreement). They come from `etl/sql/migrations/20261216_taxonomy_labels.sql`, and the columns `model` and `fixed_by` from `20261229_taxonomy_label_model.sql`. A dry run without them reports the migration; `--apply` stops with exit code 2. |
| Checks | Each file: schema, release, sha, run set, the file name is the agreement, each concept is in the packs and assignable, party, confidence, that each label states its `model` (null is allowed), and that each value fits its column (quote, source, superseded, model, fixed_by, run set, built_at). The agreement must exist, and its file `sections` must equal its served sections (`latest = 1 AND status = 'verified'`). A file that fails a check is `rejected`; an agreement that is missing or whose sections differ is `skipped` with the reason. |
| Writes | Under the writer lock: the nodes first (insert or update, never delete), then one transaction per agreement that replaces its labels and records the file hash, the section hash and the XML version. An agreement whose file and sections did not change is `unchanged`. |
| Models | `model` is the exact ID of the model that made the label, or `script`. `fixed_by` is the model whose review changed or added it; when the review changed the concept, `fixed_by` chose it. Rows loaded before these columns existed have neither: a load of the same file fills the two columns and changes nothing else (`would_fill_models`, `filled_models`). |
| Kept as given | Superseded labels are stored with `superseded_by` set. `fixes.removed` in a file is ignored. A section can hold several rows for the same concept and party, one per quote. Count sections, agreements or concepts with `COUNT(DISTINCT ...)`, never with `COUNT(*)`. |
| Reading | A current label has `superseded_by IS NULL`. Join to served sections to use it. |

The site, the API and the MCP tools read older tables, which kept their names. `taxonomy publish` (`agent/taxonomy_publish.py`) fills them from the labels for every agreement:

| Step | What it does |
|---|---|
| `backup` | On the first run, copies the legacy values into `legacy_taxonomy_bak_20261226_*`. A copy gets its final name only when it is complete, and it is never written again. |
| `columns` | Runs `etl/sql/migrations/20261226_served_taxonomy_columns.sql` when a column is too narrow. |
| `levels` | Refills `taxonomy_l1`..`l3` (pack `ma`) and `tax_clause_taxonomy_l1`..`l3` (pack `tax`) in one transaction, by depth in the browse tree. The PRIMARY KEYs stay: the backend cannot start without them. |
| `sections` | In batches of 100 agreements, one transaction each: `sections.section_standard_id`, both `latest_sections_search*` tables, `clauses` and `tax_clause_assignments`. |
| `xml` | The `standardId` attributes of the latest XML, in 6 processes. The text and `sections.xml_content` do not change, so the reader index and `section_text_search` stay valid. |
| `summary`, `verify` | Rebuilds the summary tables, then counts rows that are still legacy or do not agree. |

A tax clause is the paragraph that holds the quote of a `tax.*` label (`domain/tax_clauses.py`).

The sections step derives the same values for the agreements it rebuilds, with the same functions (`utils/served_taxonomy.py`), so a rebuild keeps the ids and an old id cannot come back. A section uuid is a hash of the agreement, the titles and the order numbers. When a rebuild fixes a heading or a number, the section gets a new uuid. Before the old row is deleted, the step moves its rows in `section_taxonomy_labels` to the new section when the match is safe: the same unique title, or the same position and nearly the same body. With no safe match, the new section has no labels until the agreement is labeled again. The uuid of an article's own text has no order number, and the first of several articles with the same heading has the uuid that they once shared. Before the upsert, the step therefore moves the labels of such a row to the article that now has its text, or deletes them if no article does. `status` reports the agreement as owed labels in all these cases.

### Review contracts

A judgment step is a review contract in `etl/src/etl/agent/review/`: one file format in, one file format out, and one apply step, whoever judges. An agent and a billed model are two providers of the same contract.

```bash
.venv/bin/python -m etl.agent review list
.venv/bin/python -m etl.agent review metadata prepare --dir RUN --since 2026-12-13 --apply
.venv/bin/python -m etl.agent review metadata validate --dir RUN
.venv/bin/python -m etl.agent review metadata apply --dir RUN --apply
```

Staging compares full fingerprints before using similarity scores. For two different filings with the same agreement date, a score alone cannot distinguish a second copy from a similar purchase. An in-memory comparison can verify the complete text of a shorter agreement inside a larger filing. Persisted signatures have no comparison text, so corpus reconciliation sends these nonidentical pairs to `duplicates` for review. A confirmed amendment and restatement with its own date has a separate rule.

| Contract | Gate or step | What apply writes |
|---|---|---|
| `validity` | `agreements.status` is NULL | `agreements.status` (verified or invalid), high-confidence verdicts only |
| `duplicates` | open `agreement_dedupe_review` pairs | `resolved = 1`; a new copy with no pages is set invalid; anything else is named for the owner. It never deletes. |
| `page-labels` | page review | `pages.gold_label` for every page |
| `xml-repair` | invalid XML; with `prepare --reopen`, a verified XML with a defect that `scan` reported | label and tag-text fixes that pass a simulated rebuild, or a hand-accept (`status_source = manual`). It never takes an XML a person set invalid. `prepare --reopen --uuids-file F` takes the listed agreements also when their latest XML is verified; their case file lists the scan findings, and a hand-accept is refused. No fix may change a `<pageUUID>` marker, add or move an invisible character, or leave a heading title over 300 characters or with a page marker in it. Validate and apply build the XML before and after the fixes and compare, word by word, the text outside heading titles and page markers: every deleted, replaced or inserted character counts, with no credit for gains, and body text a label fix moves in or out of the body counts in full. A repair over a limit is written only after a second reviewer approves it. The limits: a text fix changes only the heading tags `<section>`, `</section>`, `<article>`, `</article>` and a few characters (400 in the agreement), and leaves no heading tag without its partner on the page; the body text changes by at most 600 characters around one page (the page and its two neighbors) and 3,000 in the agreement (earlier applies count, from the `body_text_change` log row each apply writes); no new `<page>` marker holds more than 20 characters; the current pages build an XML that parses. |
| `metadata` | empty deal fields or counsel | the pipeline's own offline metadata and counsel updates (fills empty fields only). Counsel is read from the notices section that `utils/notices_sections.py` finds: the `ma.notices` taxonomy label, else a section titled as notices. It does not wait for labels. |
| `deal-details` | details the web-search step of `i_tx_metadata` would select (price, consideration, public status, private equity, industries, dates, status, attitude, purpose) | the web-search step's own update, fills empty fields only; a judge is a Claude agent with web search, and every value needs a source and every null a reason. The answer must also give the exact ID of the judge's model, which validate records as `model` on each new citation. The billed step records the model that its API response names. Citations stored before 2026-12-29 have no `model`, and a later answer that repeats one leaves it as it is. Every new citation needs an `excerpt`, a quote copied word for word. Validate compares a quote from the agreement's own filing with the saved pages (`domain/citation_quotes.py`), rejects one that is not there, and records `quote_check` on the citation: `exact`, or `no saved copy` for another source. The billed step does not make this check. A stored citation can have no `excerpt` and still covers its field. The reasons go into `metadata_sources` under `null_reasons`, which ends the web-search step's retries for that agreement. Each reason carries the date it was recorded, and reasons are public (they ship in the dump), so they stay short and factual. A stored `transaction_price_total` always stays; legs are filled only when their total is within 1% of it, and a conflict is recorded as the reason of the open legs and listed in `owner_actions.json`. Stored citations, notes and run stats are kept. `prepare --reopen --uuids-file F` takes agreements closed by null reasons (for example a price made public later); apply then removes the reason of each field it fills. Values below high confidence wait for a second reader. No billed provider. |

| Rule | Detail |
|---|---|
| Folder | `prepare` writes `manifest.json`, `BRIEF.md` (the rules for the judge) and `in/<uuid>.*`. The judge writes `out/<uuid>.json`. Use a new folder for each run, outside the repo and outside any worktree. |
| Dry run | `prepare` and `apply` change nothing without `--apply`. `validate` only reads files. |
| Validator | `validate` checks every output file against the contract (and, where a contract needs it, against its `in/` files through `Contract.validate_inputs`) and lists accepted, rejected and missing agreements. `apply` runs the same checks and applies only accepted files. |
| Backup and log | `apply` writes each row a judgment changes to `agent_review_log` with the old and the new values (rows the pipeline derives from them, such as the counsel mapping and the search tables, are rebuilt and not logged), in the same transaction as the change, one transaction per agreement, under the writer lock. The table comes from `etl/sql/migrations/20261214_agent_review.sql`; `apply` never creates it. One-off fixes write to the same table through `etl.tools.row_fixes`, under the contract name `row-fix`. |
| After apply | The result names the steps to run next (`next_steps`), and `applied_uuids.txt` in the folder is the uuid file for them. |
| Billed provider | `judge` fills `out/` with the billed model where the pipeline has one (`metadata`). It is refused while billed providers are off. `PROVIDER.json` records, per output file, which ones the billed provider wrote; every other file counts as `agent`. |

To add a contract, subclass `Contract` in a new module and add it to `CONTRACTS` in `review/__init__.py`.

## Models

The tables below come from an import scan of `etl/src/etl` and `backend/`. **Production** means that Dagster imports the module when it loads `etl.definitions`, directly or through another module in the table. Imports under `if TYPE_CHECKING:` do not run, so they do not count. Nothing in `backend/` imports `etl.models`. Every module is imported by another module or runs as a script, so none is unused. Paths in the table are relative to `etl/src/etl/models/`.

| Module | What it is | Use |
|---|---|---|
| `exhibit_classifier/exhibit_classifier.py` | Exhibit classifier: features, model, `ExhibitClassifier.load` | Production: `defs/a_staging_asset.py`, `domain/a_staging.py` |
| `exhibit_classifier/exhibit_classifier_train.py` | Trains the exhibit classifier | Training only: script (`__main__`) |
| `exhibit_classifier/create_agreement_data.py` | Builds exhibit training data from EDGAR exhibit links | Training only: script (`__main__`) |
| `ner/__init__.py` | Package marker | Runs when any `ner` module is imported |
| `ner/ner_inference.py` | Sliding-window NER inference (`NERInference`) | Production: `defs/resources.py` (`TaggingModel`) |
| `ner/ner_constants.py` | NER constants and the checkpoint path | Production: `defs/resources.py` |
| `ner/ner_classes.py` | Lightning tagger, loss and CRF decoder (`NERTagger`) | Production, through `ner/ner_inference.py` |
| `ner/torch_device.py` | Torch device choice | Production, through `ner/ner_inference.py` |
| `ner/bioes.py` | BIOES tag helpers | Production, through `ner/ner_inference.py` (`repair_stray_bioes`) and `ner/ner_classes.py` |
| `ner/paths.py` | NER root folder and its subfolders | Production, through `ner/ner_constants.py` |
| `ner/ner.py` | NER training CLI: tuning, grid runs, final training, audits | Training only: script (`__main__`), run by `run-ner.sbatch` and `run-ner-final.sbatch` |
| `ner/run_from_grid.py` | Runs one row of `configs/grid.csv` | Training only: script (`__main__`), run by `run-ner-grid-array.sbatch` |
| `ner/ner_trainer.py` | Data splits, Optuna search, Lightning training | Training only: imported by `ner/ner.py` |
| `ner/ner_datasets.py` | Training and validation datasets | Training only: imported by `ner/ner.py`, `ner/ner_trainer.py` |
| `ner/config.py` | Experiment configuration helpers | Training only: imported by `ner/ner.py`, `ner/ner_trainer.py` |
| `ner/entity_audit.py` | Exports problem entity cases from a checkpoint | Training only: imported by `ner/ner.py` |
| `ner/configs/` | `grid.csv`, `frozen_experiment_config.yaml`, `optuna_best_config.yaml` | Training only: read by `ner/ner.py`, `ner/config.py`, `ner/run_from_grid.py` and the sbatch files |
| `ner/*.sbatch` | Slurm jobs for NER training | Training only: submitted by hand; no file refers to them |
| `page_classifier_revamp/__init__.py` | Package marker | Runs when any `page_classifier_revamp` module is imported |
| `page_classifier_revamp/inference.py` | `ClassifierInference` (CRF page classifier) and `ReviewModelInference` | Production: `defs/resources.py` (`ClassifierModel`, `ReviewModel`), `domain/b_pre_processing.py` |
| `page_classifier_revamp/page_classifier_constants.py` | Paths of the page classifier files | Production: `defs/resources.py`, `domain/b_pre_processing.py` |
| `page_classifier_revamp/decoding.py` | Viterbi decoding and marginals | Production, through `page_classifier_revamp/inference.py`, `page_classifier_revamp/postprocess.py` |
| `page_classifier_revamp/features.py` | Page features: text patterns, per-page features, TF-IDF | Production, through `page_classifier_revamp/inference.py` |
| `page_classifier_revamp/postprocess.py` | Postprocessing and TypeSafe guards on decoded labels | Production, through `page_classifier_revamp/inference.py` |
| `page_classifier_revamp/typesafe_judgments.py` | TypeSafe page judgments used as CRF features | Production, through `page_classifier_revamp/inference.py`, `page_classifier_revamp/postprocess.py` |
| `page_classifier_revamp/page_types.py` | Page labels and document types | Production, through `page_classifier_revamp/inference.py` and the modules above |
| `page_classifier_revamp/crf_pipeline.py` | CRF training, evaluation and tuning CLI | Training only: script (`__main__`), also imported by `page_classifier_revamp/review_model.py`. `inference.py` imports it for type checking only. |
| `page_classifier_revamp/splits.py` | Train, validation and test split manifests | Training only: imported by `page_classifier_revamp/crf_pipeline.py`, `page_classifier_revamp/review_model.py` |
| `page_classifier_revamp/review_model.py` | Trains the agreement-level review model | Training only: script (`__main__`) |
| `page_classifier_revamp/resave_review_model_sk19.py` | Writes a copy of the review model file that scikit-learn 1.9 can load | Script (`__main__`): `python -m etl.models.page_classifier_revamp.resave_review_model_sk19` |

Files that production loads at run time. Every `model_files/` folder is git-ignored (`etl/**/model_files/` in `.gitignore`), so each machine that runs the pipeline needs its own copy.

| Loaded by | File | Path set in |
|---|---|---|
| `ClassifierModel` | `page_classifier_revamp/model_files/page-classifier-crf-typesafe_final_test.joblib` | `CLASSIFIER_CRF_PATH`, `page_classifier_revamp/page_classifier_constants.py` |
| `ReviewModel` | `page_classifier_revamp/model_files/page-classifier-review-model_dev_val-typesafe-sk19.joblib` | `CLASSIFIER_REVIEW_MODEL_PATH`, same file |
| `TaggingModel` | `ner/model_files/ner-model-latest-revamp.ckpt`, plus the tokenizer named by the checkpoint's `model_name` (`AutoTokenizer.from_pretrained`) | `NER_CKPT_PATH`, `ner/ner_constants.py`. The folder is `<NER root>/model_files`, where `ner/paths.py` takes the NER root from `PANDECTS_NER_ROOT` or `PANDECTS_REPO_ROOT`, else the folder that holds `ner.py`. |
| `defs/a_staging_asset.py` (no resource) | `exhibit_classifier/model_files/exhibit-classifier.joblib` | `EXHIBIT_CLASSIFIER_PATH` in `models/exhibit_classifier/exhibit_classifier_constants.py` |

Saved model files are loaded by path from the `*_constants.py` modules (`NER_CKPT_PATH`, `CLASSIFIER_CRF_PATH`, and others). A pickle or checkpoint can name a class by its module path. Do not move or rename a class or function in `models/` before you check how each saved file is loaded.

## Billed providers

OpenAI, Anthropic, Voyage and DeepSeek cost money per call. One switch controls all of them, and it is off by default.

- `etl/src/etl/utils/billed.py` is the only module that imports a billed SDK or builds a client. Each asset's `_oai_client()` or `_voyage_client()` calls it.
- Agents on the plan do the work of a billed step (the review contracts and the taxonomy labels). A step is never skipped because it would bill.
- With the switch off, a billed step raises `BilledProvidersDisabled` before it sends a request, also when the API key is set.
- To turn it on for one Dagster run, set `allow_billed_providers: true` in the `pipeline_config` resource config. Outside a Dagster run (a script, the agent commands), set `PANDECTS_ALLOW_BILLED_PROVIDERS=1` for that one command; never put it in a `.env` file. Inside a Dagster run only the run's config counts, and the variable is ignored. Do either only with the owner's go-ahead for the spend.
- A step with no billed work to do passes with the switch off. With the switch off, a run also cannot poll or pull the results of a batch that an earlier run already submitted; turn the switch on for the run that collects them.
- `etl/tests/test_billed_switch.py` fails if another module under `etl/src/etl` imports `openai`, `anthropic` or `voyageai` at run time, builds a client by its class name, or names a provider's API host. It is a scan of the source, so it does not catch a deliberately hidden import.
- TypeSafe (page classification) is not behind the switch. Its judgments may run during an ingest with the owner's go-ahead for the ingest (2026-12-16); set `TYPESAFE_JUDGMENT_CACHE_PATH` so no page is paid for twice.

## Contracts

- The tables and columns the backend reads, and the tables in `bulk/public_tables.txt`. A change to a public table needs a `bulk/changelog/changelog.yml` entry and updated `bulk/schema_docs/table_docs.yml`.
- The data shape rules in `etl/README.md` (`section_standard_id` can hold a JSON list).
- The served taxonomy columns have one writer, `utils/served_taxonomy.py`, plus `agent/taxonomy_publish.py` for the level tables. `etl/tests/test_legacy_taxonomy_retired.py` checks this.
- Schema changes go through `etl/sql/migrations/`. Asset code runs no DDL for new tables.
- The reader index output offsets, pinned by `etl/tests/test_reader_offset_contract.py`.

## How to add an asset

1. Put the logic in a `domain/` module and test it in `etl/tests/`.
2. Add the asset to the stage's module in `defs/`. Use `DBResource` and `PipelineConfig` from `defs/resources.py`. Check the tables you need with `assert_tables_exist`.
3. Add the asset to a job's selection in `defs/jobs.py` if a job runs it.
4. Run the unit tests, `make etl-typecheck` and `make etl-lint`.
