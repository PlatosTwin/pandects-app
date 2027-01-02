"""The tool handlers, one module for each family."""

from backend.mcp.tools.handlers.agreements import (
    _get_agreement,
    _get_agreements_batch,
    _list_agreements,
    _search_agreements,
)
from backend.mcp.tools.handlers.sections import (
    _get_section,
    _get_section_snippet,
    _get_section_snippets_batch,
    _get_sections_batch,
    _list_agreement_sections,
    _list_agreement_sections_batch,
    _search_sections,
)
from backend.mcp.tools.handlers.tax import (
    _get_agreement_tax_clauses,
    _get_section_tax_clauses,
    _search_tax_clauses,
)
from backend.mcp.tools.handlers.reference import (
    _get_agreement_trends,
    _get_agreements_summary,
    _get_clause_taxonomy,
    _get_counsel_catalog,
    _get_naics_catalog,
    _get_tax_clause_taxonomy,
    _list_filter_options,
    _suggest_clause_families,
)
from backend.mcp.tools.handlers.feedback import _submit_feedback

__all__ = [
    "_get_agreement",
    "_get_agreement_tax_clauses",
    "_get_agreement_trends",
    "_get_agreements_batch",
    "_get_agreements_summary",
    "_get_clause_taxonomy",
    "_get_counsel_catalog",
    "_get_naics_catalog",
    "_get_section",
    "_get_section_snippet",
    "_get_section_snippets_batch",
    "_get_section_tax_clauses",
    "_get_sections_batch",
    "_get_tax_clause_taxonomy",
    "_list_agreement_sections",
    "_list_agreement_sections_batch",
    "_list_agreements",
    "_list_filter_options",
    "_search_agreements",
    "_search_sections",
    "_search_tax_clauses",
    "_submit_feedback",
    "_suggest_clause_families",
]
