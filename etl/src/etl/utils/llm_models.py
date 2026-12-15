"""Model names that ETL assets send to billed APIs.

The section taxonomy and tax module models are `PipelineConfig` fields
(`taxonomy_llm_model`, `tax_module_llm_model`); every other model is fixed here.
"""

XML_VERIFY_MODEL = "gpt-5.4-mini"

AI_REPAIR_FIRST_PASS_MODEL = "gpt-5.4-mini"
AI_REPAIR_RETRY_MODEL = "gpt-5.4"
AI_REPAIR_SOURCE_VERDICT_MODEL = "gpt-5.4"

TX_METADATA_OFFLINE_MODEL = "gpt-5.4-mini"
# Web search sends an agreement's first metadata pass to the first model and
# every later pass to the retry model.
TX_METADATA_WEB_SEARCH_FIRST_MODEL = "gpt-5.4-mini"
TX_METADATA_WEB_SEARCH_RETRY_MODEL = "gpt-5.4"

VOYAGE_EMBED_MODEL = "voyage-4-large"
