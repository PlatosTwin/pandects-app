from __future__ import annotations

from typing import cast

# Argument descriptions for the MCP surface of the four structured-filter search tools.
#
# They replace the longer descriptions the shared REST schemas carry, for two reasons:
# - Codex compacts any MCP tool input schema over 5,000 bytes (after dropping keys its
#   schema type does not model, such as examples and minimum) by stripping every
#   argument description from it. The REST descriptions pushed search_sections,
#   search_agreements and list_agreements over that budget, so Codex users saw these
#   tools with no argument guidance at all.
# - Tool-search hosts (Claude, Codex) index argument names, and Claude also indexes
#   their descriptions, so a bare filter such as target_counsel was invisible to a
#   query like "law firm".
# Keep entries short; tests hold every tool under the Codex budget. A name missing here
# keeps whatever description its schema already has; an empty string removes it.
_SHARED: dict[str, str] = {
    "year": "Filing years.",
    "year_min": "Earliest filing year (inclusive).",
    "year_max": "Latest filing year (inclusive).",
    "filed_after": "Filed on or after YYYY-MM-DD.",
    "filed_before": "Filed before YYYY-MM-DD.",
    "target": "Exact target company names.",
    "acquirer": "Exact acquirer company names.",
    # The other price filters drop their descriptions to keep search_sections under the
    # Codex budget; the total's description says they take the same labels. Only the
    # buyer-owned filter keeps a short one, because it is not part of the total.
    "transaction_price_total": "Total deal-value buckets; every price filter takes these labels.",
    "transaction_price_stock": "",
    "transaction_price_cash": "",
    "transaction_price_assets": "",
    "transaction_price_rollover": "",
    "transaction_price_buyer_owned": "Buyer's prior stake; not in total.",
    "transaction_consideration": "cash, stock, mixed, assets, or unknown.",
    "target_type": "public or private.",
    "acquirer_type": "public or private.",
    "target_counsel": "Target-side law firms (get_counsel_catalog names).",
    "acquirer_counsel": "Acquirer-side law firms (get_counsel_catalog names).",
    "any_counsel": "Law firms on either side; use when the side is unknown.",
    "target_industry": 'NAICS codes (e.g. "511"), not labels.',
    "acquirer_industry": 'NAICS codes (e.g. "511"), not labels.',
    "deal_status": "complete, pending, or cancelled.",
    "attitude": "friendly, unsolicited, or hostile.",
    "deal_type": "merger, stock_acquisition, asset_acquisition, membership_interest_purchase, or tender_offer.",
    "purpose": "strategic or financial.",
    "target_pe": "Buyout sponsor has a majority stake or control.",
    "acquirer_pe": "PE sponsor, fund, or acquisition vehicle. Excludes portfolio companies.",
    "include_dump": "Include dump_version if known (default true).",
    "count_mode": "`exact` can time out. Check count_metadata.",
    "page": "1-based page number.",
    # An empty string drops the description: the name and enum already say it all.
    "agreement_uuid": "",
    "section_uuid": "",
    "page_size": "",
    "sort_by": "",
    "sort_dir": "",
    "sort_direction": "",
}

_AGREEMENT_STANDARD_ID = (
    "Only agreements with a section tagged with any of these clause-family ids "
    "(ma.*, from suggest_clause_families). Labels cover part of the agreements. Unknown ids are listed in "
    "interpretation.unrecognized_standard_ids."
)
_AGREEMENT_FIELDS = (
    'Return only these row keys (agreement_uuid is always kept), e.g. ["agreement_uuid", "url"] '
    "for a bulk export."
)

_PER_TOOL: dict[str, dict[str, str]] = {
    "search_agreements": {
        "standard_id": _AGREEMENT_STANDARD_ID,
        "fields": _AGREEMENT_FIELDS,
    },
    "list_agreements": {
        "standard_id": _AGREEMENT_STANDARD_ID,
        "fields": _AGREEMENT_FIELDS,
        "cursor": "Cursor from the previous page.",
        "include_xml": "Include full agreement XML (large; needs agreements:read_fulltext).",
        "sort_by": "Sort key (default agreement_uuid). A cursor works only with the sort_by/sort_dir it came from.",
    },
    "search_sections": {
        "standard_id": (
            "ma.* clause-family ids (suggest_clause_families, get_clause_taxonomy). Parents include "
            "descendants; interpretation lists unknown ids. Labels cover part of the agreements."
        ),
        "text_query": (
            "Literal, case-insensitive text (max 256 chars, 24 terms). `*` only at a word end "
            "(max 4, stems of 3+ chars). Not semantic."
        ),
        "text_match_mode": "phrase keeps term order.",
        "metadata": "Extra fields under results[].metadata. transaction_price_total is always on the result itself.",
        "include_xml": "Include full section XML (large).",
        "include_snippet": "Add a snippet, matched_terms and monetary_values to each result.",
        "snippet_focus_terms": "Snippet focus terms (default: text_query terms).",
        "snippet_max_chars": "120-1200 (default 400).",
    },
    "search_tax_clauses": {
        "tax_standard_id": (
            "tax.* taxonomy ids (from suggest_clause_families with taxonomy='tax_clauses'). "
            "Parents include descendants. Labels cover part of the agreements."
        ),
        "include_rep_warranty": "Include clauses inside reps & warranties. Omitted: left out, unless tax_standard_id names a tax representation.",
        "clause_uuid": "Only this tax clause.",
    },
}


def with_compact_arg_descriptions(tool_name: str, input_schema: dict[str, object]) -> dict[str, object]:
    overrides = _PER_TOOL.get(tool_name)
    if overrides is None:
        return input_schema
    properties = cast(dict[str, dict[str, object]], input_schema.get("properties", {}))
    compacted: dict[str, object] = {}
    for name, schema in properties.items():
        description = overrides.get(name, _SHARED.get(name))
        if description is None:
            compacted[name] = schema
        elif description:
            compacted[name] = {**schema, "description": description}
        else:
            compacted[name] = {key: value for key, value in schema.items() if key != "description"}
    return {**input_schema, "properties": compacted}
