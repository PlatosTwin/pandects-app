"""Temporary old import path, kept only for the frozen MCP code and ``backend/app.py``.

Delete this file when the MCP freeze ends; new code imports from ``backend.services.agreements``.
"""

from __future__ import annotations

from backend.services.agreements.metadata import (
    agreement_metadata_columns,
    row_to_agreement_metadata,
)
from backend.services.agreements.reads import get_agreement_row, get_section
from backend.services.agreements.trends import (
    industry_pairings,
    naics_label_by_code,
    ownership_trends,
    target_industries_by_year,
)
from backend.services.tax_clauses_service import tax_clause_count, tax_clause_rows

__all__ = [
    "agreement_metadata_columns",
    "get_agreement_row",
    "get_section",
    "industry_pairings",
    "naics_label_by_code",
    "ownership_trends",
    "row_to_agreement_metadata",
    "target_industries_by_year",
    "tax_clause_count",
    "tax_clause_rows",
]
