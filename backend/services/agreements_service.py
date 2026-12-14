"""Old import path for the agreements service, kept for the MCP tools.

New code imports from the modules of ``backend.services.agreements`` (and the
tax-clause reads from ``backend.services.tax_clauses_service``).
"""

from __future__ import annotations

from backend.services.agreements.filter_options import (
    FILTER_OPTION_FIELDS,
    clause_types_tree,
    filter_option_values,
    filter_options_payload,
)
from backend.services.agreements.listing import agreements_index, list_agreements
from backend.services.agreements.metadata import (
    AGREEMENT_METADATA_COLUMNS,
    agreement_metadata_columns,
    row_to_agreement_metadata,
    to_float_or_none,
)
from backend.services.agreements.reads import (
    get_agreement,
    get_agreement_row,
    get_section,
    list_agreement_sections,
)
from backend.services.agreements.search import (
    MATCHED_SECTION_PREVIEW_LIMIT,
    METADATA_NOT_SUPPORTED_MESSAGE,
    search_agreements,
)
from backend.services.agreements.summaries import (
    agreements_corpus_summary_payload,
    agreements_deal_types_summary_payload,
    agreements_status_summary_payload,
    counsel_leaderboards_payload,
    metadata_field_coverage,
)
from backend.services.agreements.trends import (
    agreement_trends_payload,
    industry_pairings,
    naics_label_by_code,
    normalize_industry_label,
    ownership_trends,
    target_industries_by_year,
)
from backend.services.tax_clauses_service import tax_clause_count, tax_clause_rows


__all__ = [
    "AGREEMENT_METADATA_COLUMNS",
    "FILTER_OPTION_FIELDS",
    "MATCHED_SECTION_PREVIEW_LIMIT",
    "METADATA_NOT_SUPPORTED_MESSAGE",
    "agreement_metadata_columns",
    "agreement_trends_payload",
    "agreements_corpus_summary_payload",
    "agreements_deal_types_summary_payload",
    "agreements_index",
    "agreements_status_summary_payload",
    "clause_types_tree",
    "counsel_leaderboards_payload",
    "filter_option_values",
    "filter_options_payload",
    "get_agreement",
    "get_agreement_row",
    "get_section",
    "industry_pairings",
    "list_agreement_sections",
    "list_agreements",
    "metadata_field_coverage",
    "naics_label_by_code",
    "normalize_industry_label",
    "ownership_trends",
    "row_to_agreement_metadata",
    "search_agreements",
    "target_industries_by_year",
    "tax_clause_count",
    "tax_clause_rows",
    "to_float_or_none",
]
