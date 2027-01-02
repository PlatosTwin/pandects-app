from __future__ import annotations

from backend.services.filtering import TRANSACTION_PRICE_BUCKETS

_SECTION_LIST_SORT_FIELDS = ("article_title", "section_title", "section_uuid", "document_order")
_TRANSACTION_PRICE_BUCKET_OPTIONS = TRANSACTION_PRICE_BUCKETS
_FILTER_OPTIONS_FIELDS = (
    "targets",
    "acquirers",
    "transaction_price_totals",
    "transaction_price_stocks",
    "transaction_price_cashes",
    "transaction_price_assets",
    "transaction_price_rollovers",
    "transaction_price_buyer_owned",
    "transaction_considerations",
    "target_types",
    "acquirer_types",
    "target_counsels",
    "acquirer_counsels",
    "target_industries",
    "acquirer_industries",
    "deal_statuses",
    "attitudes",
    "deal_types",
    "purposes",
    "target_pes",
    "acquirer_pes",
)
# Name lists with hundreds or thousands of entries. list_filter_options returns them only
# on request, so that its default answer fits in a model context.
_FILTER_OPTIONS_NAME_FIELDS = ("targets", "acquirers", "target_counsels", "acquirer_counsels")
# The filter argument that takes the values of each list_filter_options field.
_FILTER_OPTION_PARAMETERS: dict[str, str] = {
    "targets": "target",
    "acquirers": "acquirer",
    "transaction_price_totals": "transaction_price_total",
    "transaction_price_stocks": "transaction_price_stock",
    "transaction_price_cashes": "transaction_price_cash",
    "transaction_price_assets": "transaction_price_assets",
    "transaction_price_rollovers": "transaction_price_rollover",
    "transaction_price_buyer_owned": "transaction_price_buyer_owned",
    "transaction_considerations": "transaction_consideration",
    "target_types": "target_type",
    "acquirer_types": "acquirer_type",
    "target_counsels": "target_counsel",
    "acquirer_counsels": "acquirer_counsel",
    "target_industries": "target_industry",
    "acquirer_industries": "acquirer_industry",
    "deal_statuses": "deal_status",
    "attitudes": "attitude",
    "deal_types": "deal_type",
    "purposes": "purpose",
    "target_pes": "target_pe",
    "acquirer_pes": "acquirer_pe",
}
_STRUCTURED_FILTER_ARRAY_FIELDS = (
    "year",
    "target",
    "acquirer",
    "transaction_price_total",
    "transaction_price_stock",
    "transaction_price_cash",
    "transaction_price_assets",
    "transaction_price_rollover",
    "transaction_price_buyer_owned",
    "transaction_consideration",
    "target_type",
    "acquirer_type",
    "target_counsel",
    "acquirer_counsel",
    "any_counsel",
    "target_industry",
    "acquirer_industry",
    "deal_status",
    "attitude",
    "deal_type",
    "purpose",
    "target_pe",
    "acquirer_pe",
)
_FEEDBACK_CATEGORY_VALUES = (
    "bug",
    "friction",
    "missing_capability",
    "data_quality",
    "docs_gap",
    "praise",
    "other",
)
_FEEDBACK_SEVERITY_VALUES = ("low", "medium", "high")
_FIELD_REPRESENTATION_VALUES = (
    "first_class_agreement_field",
    "first_class_section_field",
    "taxonomy_assignment",
    "derived_from_text",
    "not_represented",
)
_CAPABILITIES_SECTIONS_ALL = ("server", "auth_help", "changelog", "tool_index", "field_inventory", "concept_notes", "tool_limitations", "workflows", "tools")
# Progressive disclosure: the default is a compact index (a few thousand characters);
# the reference sections behind it are fetched by name when a task needs them.
_CAPABILITIES_SECTIONS_DEFAULT = ("server", "auth_help", "changelog", "tool_index", "workflows")
_CAPABILITIES_SECTION_DESCRIPTIONS: dict[str, str] = {
    "server": "Server identity and the names of the discovery, introspection, metrics and feedback tools.",
    "auth_help": "What to do when the bearer token is missing or expired, and which scope unlocks full text.",
    "changelog": "Latest dataset/schema release, whether it was breaking, and where the full changelog lives.",
    "tool_index": "One line per tool: name, title, when to use it, required scopes, pagination, read-only flag.",
    "field_inventory": "Which tools accept each field as a named argument or return it in records or taxonomy results.",
    "concept_notes": "How common M&A concepts (no-shop, fiduciary out, MAE carveouts, ...) map onto tools, plus corpus provenance caveats.",
    "tool_limitations": "Every tool's negative guidance as a flat list (the same text each tool description carries).",
    "workflows": "Ready-made multi-step research recipes as tool sequences.",
    "tools": "Full per-tool records: schemas, examples, response examples, access and limits. Large; narrow it with tool_names.",
}
_TRENDS_SECTIONS_ALL = ("ownership", "target_industries", "pairings", "naics_catalog")
# The other sections hold over a thousand rows or repeat get_naics_catalog; exclude them by
# default so the response stays small enough for an LLM context.
_TRENDS_SECTIONS_DEFAULT = ("ownership",)
_LIST_AGREEMENTS_ROW_FIELDS = (
    "agreement_uuid",
    "year",
    "target",
    "acquirer",
    "filing_date",
    "prob_filing",
    "filing_company_name",
    "filing_company_cik",
    "form_type",
    "exhibit_type",
    "transaction_price_total",
    "transaction_price_stock",
    "transaction_price_cash",
    "transaction_price_assets",
    "transaction_price_rollover",
    "transaction_price_buyer_owned",
    "transaction_consideration",
    "target_type",
    "acquirer_type",
    "target_industry",
    "acquirer_industry",
    "target_industry_label",
    "acquirer_industry_label",
    "announce_date",
    "close_date",
    "deal_status",
    "attitude",
    "deal_type",
    "purpose",
    "target_pe",
    "acquirer_pe",
    "url",
    "pandects_url",
    "section_count",
    "target_counsel",
    "acquirer_counsel",
)
_SEARCH_AGREEMENTS_ROW_FIELDS = (
    "agreement_uuid",
    "year",
    "target",
    "acquirer",
    "filing_date",
    "url",
    "pandects_url",
    "verified",
    "transaction_price_total",
    "deal_status",
    "section_count",
    "target_counsel",
    "acquirer_counsel",
)
_LIST_AGREEMENTS_SORT_FIELDS = ("agreement_uuid", "year", "target", "acquirer", "filing_date")
_COUNT_MODE_VALUES = ("auto", "exact")
_COUNT_METHOD_VALUES = (
    "query_count",
    "table_estimate",
    "filtered_lower_bound",
    "fulltext_candidate_count",
)
_COUNT_RELIABILITY_VALUES = ("high", "medium", "low")
_TAXONOMY_MATCH_MODE_VALUES = ("exact_node", "expanded_descendants")
_CLAUSE_FIT_VALUES = ("canonical", "proxy", "broad_match")
_CLAUSE_CONFIDENCE_VALUES = ("high", "medium", "low")
_CLAUSE_COVERAGE_VALUES = ("canonical", "proxy", "weak", "none")
_TAX_EXTRACTION_STATUS_VALUES = ("found", "no_tax_clauses", "not_extracted")

_ANY_COUNSEL_OVERRIDE: dict[str, object] = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Filter to agreements where the firm appears on either side (target or acquirer). Use instead of target_counsel + acquirer_counsel when side is unknown.",
}

_YEAR_RANGE_OVERRIDES: dict[str, dict[str, object]] = {
    "year_min": {
        "type": ["integer", "null"],
        "description": "Earliest filing year to include (inclusive). Use with year_max for a range; use year for specific individual years.",
    },
    "year_max": {
        "type": ["integer", "null"],
        "description": "Latest filing year to include (inclusive). Use with year_min for a range.",
    },
    "filed_after": {
        "type": ["string", "null"],
        "description": "Include only agreements with filing_date >= this date (ISO 8601: YYYY-MM-DD). Provides sub-year precision over year_min.",
        "examples": ["2022-06-01"],
    },
    "filed_before": {
        "type": ["string", "null"],
        "description": "Include only agreements with filing_date < this date (ISO 8601: YYYY-MM-DD). Provides sub-year precision over year_max.",
        "examples": ["2024-01-01"],
    },
}
