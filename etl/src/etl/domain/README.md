# ETL domain logic

This folder holds the logic of each pipeline stage, apart from Dagster. The assets in `etl/src/etl/defs/` read and write the database and call these modules. No module here imports `dagster`.

"Pure" below means the module does no I/O: no database, network, subprocess or file access. A pure module can be tested with plain inputs.

"Used by" lists the non-test modules under `etl/src/etl/` that import each module, by folder. A split of a module into a package keeps its row.

| Module | Used by | Pure | What it does |
|---|---|---|---|
| `a_staging.py` | defs: `a_staging_asset`; utils: `staging_cli`; tools: `backfill_auto_verify_edgar`, `eval_dedupe_similarity` | no: SEC requests through `etl.utils.sec_fetch`, exhibit classifier | Stage new filings: classify exhibit candidates, compute document signatures, keep one copy of each agreement in a batch |
| `a_staging_sec_fetch.py` | none | yes | Old import path of `etl/utils/sec_fetch.py`, which reads the SEC daily index, finds exhibit links and fetches exhibits and agreements with one retry policy. Kept only for scripts that still import it |
| `b_pre_processing.py` | domain: `a_staging`; defs: `b_pre_processing_asset`; models: `exhibit_classifier/create_agreement_data` | no: SEC requests through `etl.utils.sec_fetch`, page classifier (TypeSafe) | Pull agreement content, classify page types, build page rows |
| `b_html_format.py` | domain: `b_pre_processing` | yes | Turn HTML and text into clean page text, collapse tables, split pages |
| `c_tagging.py` | defs: `c_tagging_asset` | yes | NER tagging over pages through a model protocol |
| `d_ai_repair.py` | defs: `d_ai_repair_asset` | yes | Build prompts and batch lines to repair NER tags |
| `d_ai_repair_output.py` | defs: `d_ai_repair_asset` | yes | Parse repair responses, align spans with source pages and verify that inserting tags preserves the text |
| `f_xml.py` | domain: `a_staging`, `staging_dedupe`, `xml_df_repairs`; defs: `f_xml_asset`, `f_xml_repair_cycle_asset`; tools: `xml_builder_change_report` | yes | Assemble agreement XML from tagged pages |
| `g_sections.py` | domain: `f_xml`; defs: `g_sections_asset`; utils: `latest_sections_search`, `section_text_search` | yes | Extract sections and their search text from XML |
| `i_tx_metadata.py` | defs: `i_tx_metadata_asset` | yes | Web-search transaction metadata: request bodies, retry context, response parsing and retry merge |
| `i_tx_metadata_schema.py` | domain: `i_tx_metadata`, `i_tx_metadata_offline`, `i_tx_metadata_update_params` | yes | Transaction metadata field lists, JSON response schemas, prompt text and the shared enum validator |
| `i_tx_metadata_offline.py` | defs: `i_tx_metadata_asset` | yes | Offline transaction metadata and counsel: request bodies, response parsing, update params |
| `i_tx_metadata_update_params.py` | defs: `i_tx_metadata_asset` | yes | Sanitize a web-search metadata response and build its database update params |
| `citation_quotes.py` | agent: `review/deal_details` | yes | Compare the quote of a deal-detail citation with the saved text of its source |
| `counsel.py` | defs: `i_tx_metadata_asset` | yes | Split, clean and name law-firm counsel |
| `reader_index/` | defs: `l_reader_index_asset`; tools: `reader_gold` | yes | Reader index: outline, defined terms and cross-references for one agreement XML (a package; modules below) |
| `gating.py` | agent: `cli` | yes | Old import path of `apply_gating`, which now lives in `etl/utils/gating_sql.py` |
| `dedupe_signatures.py` | domain: `a_staging`, `staging_dedupe`; defs: `a_staging_asset`; utils: `agreement_signature_store`; tools: `backfill_agreement_signatures`, `eval_dedupe_similarity` | yes | Content signatures and duplicate detection |
| `staging_dedupe.py` | domain: `a_staging` | yes | Merge same-batch copies of one agreement and pick the copy to keep |
| `taxonomy_pack.py` | agent: `taxonomy`; domain: `taxonomy_labels`; tests and `design/full-taxonomy/` scripts | no: reads YAML files | Load and validate the taxonomy packs in `etl/taxonomy/` |
| `taxonomy_labels.py` | agent: `taxonomy` | no: reads JSON files | Parse and check the taxonomy label files that agents write, and turn the packs into `taxonomy_nodes` rows |
| `xml_hard_rules.py` | domain: `xml_df_repairs`; defs: `d_ai_repair_asset`, `f_xml_asset`, `f_xml_repair_cycle_asset`; tools: `toc_validation_audit`, `xml_builder_change_report` | yes | Hard rules that decide whether an agreement XML tree is valid, and the reason codes for a failure |
| `xml_df_repairs.py` | defs: `f_xml_asset`, `f_xml_repair_cycle_asset`; tools: `xml_builder_change_report` | yes | Safe tag repairs on the XML build DataFrames, kept only when they improve the hard-rule result |
| `protocols.py` | domain: `b_pre_processing`, `c_tagging`; defs: `c_tagging_asset`; utils: `staging_cli` | yes | Shared structural types (`ContextProtocol`, `LoggerProtocol`) for domain functions that log through a Dagster context, and `PrintLogger` for calls without one |

XML text-repair helpers, all pure:

| Module | Used by | What it does |
|---|---|---|
| `edgar_sgml.py` | domain: `f_xml` | Strip EDGAR SGML markup from pages of `.txt` filings |
| `heading_titles.py` | domain: `f_xml`, `raw_spaces` | Restore the space between a heading number and its title |
| `inline_tag_splits.py` | domain: `f_xml` | Rejoin ordinals and possessives split by an inline tag |
| `f_xml_toc.py` | domain: `f_xml`, `f_xml_signature` | Format a printed table of contents as a browser shows it, and find its running lines |
| `f_xml_signature.py` | domain: `f_xml` | Format signature pages as a browser shows them |
| `page_furniture/` | domain: `f_xml`, `f_xml_toc` | Strip running page headers and footers (a package; modules below) |
| `page_joins.py` | domain: `f_xml` | Join a paragraph cut by a page break |
| `raw_block_joins.py` | domain: `b_html_format`, `f_xml`, `raw_spaces` | Join paragraphs that the raw HTML prints as one block; parses HTML strings |
| `raw_spaces.py` | domain: `f_xml` | Restore lost word spaces and drop added ones, using the filed page |
| `txt_underlines.py` | domain: `f_xml` | Remove underline dash runs fused into `.txt` page text |
| `xml_tag_repairs.py` | domain: `missing_heading_tags`, `sentence_split_titles`, `xml_df_repairs` | Tag-boundary repairs for XML generation |
| `missing_heading_tags.py` | domain: `xml_df_repairs` | Tag an untagged section heading whose number fills a numbering gap |
| `heading_text.py` | domain: `missing_heading_tags`, `sentence_split_titles` | Word helpers for heading titles (title case, sentence openers) |
| `roman.py` | domain: `heading_titles`, `page_furniture`, `xml_hard_rules`, `xml_tag_repairs` | Roman numeral conversion |
| `sentence_split_titles.py` | domain: `xml_df_repairs` | Move a section's closing tag out of the clause's first sentence |

The `page_furniture/` package, one module per rule set. Importers use `etl.domain.page_furniture`:

- `body_lines.py`: whole-line headers, footers and page numbers on body pages, before the pages are joined.
- `fused.py`: furniture glued to the first or last body line of a page.
- `nonbody.py`: page numbers and running lines on signature and back-matter pages.
- `raw_edge.py`: furniture that the page as filed confirms, on all pages.
- `_common.py`: tuning constants, result types and the helpers the other modules share.

The `reader_index/` package. Each module imports only the ones above it, and importers use `etl.domain.reader_index`:

- `numbering.py`: Roman numerals and printed section numbers.
- `texts.py`: the anchor walk over `<text>` elements, UTF-16 offsets and the text hash.
- `outline.py`: articles, sections, paragraphs and attachments, with their printed numbers.
- `definitions.py`: defined-term declarations and the forms their uses take.
- `xrefs.py`: finding cross-references in text and resolving them against the outline.
- `payload.py`: `build_reader_index`, `reader_index_row` and `ENRICHER_VERSION`.

Names: the letter prefix matches the asset module in `defs/`. `reader_index/` has no prefix and serves `l_reader_index_asset.py`. `taxonomy_pack.py` reads the taxonomy pack files, and `taxonomy_labels.py` reads the label files that agents write.

A new module goes here when it holds stage logic that a test can call without Dagster. Keep it pure when you can, and add its row to this file.
