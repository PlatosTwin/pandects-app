# ETL domain logic

This folder holds the logic of each pipeline stage, apart from Dagster. The assets in `etl/src/etl/defs/` read and write the database and call these modules. No module here imports `dagster`.

"Pure" below means the module does no I/O: no database, network, subprocess or file access. A pure module can be tested with plain inputs.

| Module | Used by | Pure | What it does |
|---|---|---|---|
| `a_staging.py` | `a_staging_asset.py`, signature tools in `utils/` | no: SEC requests, exhibit classifier | Find new filings in the SEC index, pick exhibit candidates, fetch documents and signatures |
| `b_pre_processing.py` | `b_pre_processing_asset.py`, `a_staging.py` | no: SEC requests, Chrome subprocess, page classifier (TypeSafe) | Pull agreement content, split pages, classify page types, normalize text |
| `c_tagging.py` | `c_tagging_asset.py` | yes | NER tagging over pages through a model protocol |
| `d_ai_repair.py` | `d_ai_repair_asset.py` | yes | AI repair of NER tags: window choice, prompts, batch lines, strict output parsing |
| `f_xml.py` | `f_xml_asset.py`, `f_xml_repair_cycle_asset.py`, `h_taxonomy_asset.py` | yes | Assemble agreement XML from tagged pages |
| `g_sections.py` | `g_sections_asset.py`, `f_xml.py`, `tax_module.py`, `utils/section_text_search.py`, `utils/latest_sections_search.py` | yes | Extract sections and their search text from XML |
| `h_taxonomy.py` | `h_taxonomy_asset.py` | yes | Taxonomy prompts, request bodies and label serialization |
| `i_tx_metadata.py` | `i_tx_metadata_asset.py` | yes | Transaction metadata schemas, prompts and response parsing |
| `counsel.py` | `i_tx_metadata_asset.py` | yes | Split, clean and name law-firm counsel |
| `tax_module.py` | `k_tax_module_asset.py` | yes | Find tax sections, extract tax clauses, build tax prompts |
| `reader_index.py` | `l_reader_index_asset.py`, `utils/reader_gold.py` | yes | Reader index: outline, defined terms and cross-references for one agreement XML |
| `gating.py` | `gating_asset.py`, `utils/post_asset_refresh.py` | no: runs SQL | Apply gating rules to the database |
| `dedupe_signatures.py` | `a_staging_asset.py`, `a_staging.py`, signature tools in `utils/` | yes | Content signatures and duplicate detection |
| `taxonomy_pack.py` | no pipeline code (tests and `docs/plans/` scripts) | no: reads YAML files | Load and validate the taxonomy packs in `etl/taxonomy/` |
| `xml_hard_rules.py` | `f_xml_asset.py`, `f_xml_repair_cycle_asset.py`, `d_ai_repair_asset.py`, `xml_df_repairs.py`, two audit tools in `utils/` | yes | Hard rules that decide whether an agreement XML tree is valid, and the reason codes for a failure |
| `xml_df_repairs.py` | `f_xml_asset.py`, `f_xml_repair_cycle_asset.py`, `utils/xml_builder_change_report.py` | yes | Safe tag repairs on the XML build DataFrames, kept only when they improve the hard-rule result |
| `protocols.py` | `c_tagging.py`, `h_taxonomy.py` and their assets | yes | Shared structural types (`ContextProtocol`, `LoggerProtocol`) for domain functions that log through a Dagster context |

XML text-repair helpers, all pure, used by `f_xml.py` unless noted:

| Module | What it does |
|---|---|
| `edgar_sgml.py` | Strip EDGAR SGML markup from pages of `.txt` filings |
| `heading_titles.py` | Restore the space between a heading number and its title (also used by `raw_spaces.py`) |
| `inline_tag_splits.py` | Rejoin ordinals and possessives split by an inline tag |
| `page_furniture.py` | Strip running page headers and footers |
| `page_joins.py` | Join a paragraph cut by a page break |
| `raw_block_joins.py` | Join paragraphs that the raw HTML prints as one block (also used by `b_pre_processing.py` and `raw_spaces.py`); parses HTML strings |
| `raw_spaces.py` | Restore lost word spaces and drop added ones, using the filed page |
| `txt_underlines.py` | Remove underline dash runs fused into `.txt` page text |
| `xml_tag_repairs.py` | Tag-boundary repairs for XML generation (used by `xml_df_repairs.py` and `sentence_split_titles.py`) |
| `sentence_split_titles.py` | Move a section's closing tag out of the clause's first sentence (used by `xml_df_repairs.py`) |

Names: the letter prefix matches the asset module in `defs/`. Two modules have no prefix: `tax_module.py` serves `k_tax_module_asset.py`, and `reader_index.py` serves `l_reader_index_asset.py`. `h_taxonomy.py` (LLM taxonomy prompts), `tax_module.py` (tax clauses) and `taxonomy_pack.py` (taxonomy pack files) are three different things.

A new module goes here when it holds stage logic that a test can call without Dagster. Keep it pure when you can, and add its row to this file.
