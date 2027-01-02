"""Clause family suggestions, catalogs, filter options, summary, and trends."""

from __future__ import annotations

from typing import cast

from backend.auth.mcp_runtime import McpPrincipal
from backend.mcp.tools.args_schemas import (
    McpAgreementTrendsArgsSchema,
    McpCounselCatalogArgsSchema,
    McpFilterOptionsArgsSchema,
    McpSuggestClauseFamiliesArgsSchema,
)
from backend.mcp.tools.constants import (
    _FILTER_OPTION_PARAMETERS,
    _FILTER_OPTIONS_FIELDS,
    _FILTER_OPTIONS_NAME_FIELDS,
    _TRANSACTION_PRICE_BUCKET_OPTIONS,
    _TRENDS_SECTIONS_ALL,
    _TRENDS_SECTIONS_DEFAULT,
)
from backend.mcp.tools.dispatch import (
    McpToolResult,
    _require_scope,
    _validate_payload,
)
from backend.mcp.tools.schema_utils import _filter_option_metadata
from backend.mcp.tools.taxonomy_match import (
    _BROADER_LABEL_NOTE,
    _ranked_taxonomy_matches,
    _taxonomy_coverage,
)
from backend.mcp.tools.payloads import (
    _agreement_trends_payload,
    _agreements_summary_payload,
    _counsel_payload,
)
from backend.core.deps import (
    AgreementsDeps,
    ReferenceDataDeps,
)
from backend.services.agreements.filter_options import (
    filter_option_counts,
    live_filter_options,
)
from backend.services.reference_data_service import naics_payload_cached
from backend.services.reference_labels import (
    industry_labels_for,
    with_sector_codes,
)
from backend.services.taxonomy_service import (
    TaxonomyKind,
    taxonomy_tree,
)


def _suggest_clause_families(
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpSuggestClauseFamiliesArgsSchema(), payload)
    concept = cast(str, parsed_args["concept"]).strip()
    taxonomy = cast(TaxonomyKind, parsed_args["taxonomy"])
    top_k = cast(int, parsed_args["top_k"])
    matches = _ranked_taxonomy_matches(concept=concept, taxonomy=taxonomy, top_k=top_k)
    coverage, coverage_note = _taxonomy_coverage(matches)
    if coverage != "canonical":
        # Tax concepts and deal concepts are separate trees; a caller who asked the
        # wrong one would otherwise read a tax topic as missing from the corpus.
        other: TaxonomyKind = "clauses" if taxonomy == "tax_clauses" else "tax_clauses"
        elsewhere = _ranked_taxonomy_matches(concept=concept, taxonomy=other, top_k=1)
        if elsewhere and (
            elsewhere[0]["fit"] == "canonical" or elsewhere[0]["scope_note"] == _BROADER_LABEL_NOTE
        ):
            coverage_note += (
                f" The other taxonomy names this concept: call again with taxonomy='{other}' "
                f"({elsewhere[0]['label']}, {elsewhere[0]['standard_id']})."
            )
    response = {
        "concept": concept,
        "taxonomy": taxonomy,
        "matches": matches,
        "returned_count": len(matches),
        "coverage": coverage,
        "coverage_note": coverage_note,
    }
    return McpToolResult(
        text=f"Suggested {len(matches)} clause family match(es) for '{concept}'.",
        structured_content=response,
    )


_TRANSACTION_PRICE_BUCKET_FIELDS = frozenset(
    {
        "transaction_price_totals",
        "transaction_price_stocks",
        "transaction_price_cashes",
        "transaction_price_assets",
        "transaction_price_rollovers",
        "transaction_price_buyer_owned",
    }
)


def _list_filter_options(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    requested_fields = cast(list[str], _validate_payload(McpFilterOptionsArgsSchema(), payload)["fields"])
    selected_fields = tuple(requested_fields) or tuple(
        field for field in _FILTER_OPTIONS_FIELDS if field not in _FILTER_OPTIONS_NAME_FIELDS
    )
    payload_out: dict[str, object] = {}
    if not requested_fields:
        payload_out["omitted_fields"] = filter_option_counts(deps, _FILTER_OPTIONS_NAME_FIELDS)
    live_fields: list[str] = []
    for field_name in _FILTER_OPTIONS_FIELDS:
        if field_name not in selected_fields:
            continue
        if field_name in _TRANSACTION_PRICE_BUCKET_FIELDS:
            payload_out[field_name] = list(_TRANSACTION_PRICE_BUCKET_OPTIONS)
        elif field_name in ("target_pes", "acquirer_pes"):
            payload_out[field_name] = ["true", "false"]
        else:
            live_fields.append(field_name)
    payload_out.update(live_filter_options(deps, tuple(live_fields)))

    industry_fields = [field for field in ("target_industries", "acquirer_industries") if field in payload_out]
    # Same sector codes and labels as REST /v1/filter-options.
    for field in industry_fields:
        payload_out[field] = with_sector_codes(cast(list[str], payload_out[field]))
    industry_codes = {code for field in industry_fields for code in cast(list[str], payload_out[field])}
    if industry_codes:
        payload_out["industry_labels"] = industry_labels_for(sorted(industry_codes))

    filter_metadata = _filter_option_metadata()
    response = {
        "fields": list(selected_fields),
        "retrieval_parameter_map": dict(_FILTER_OPTION_PARAMETERS),
        "field_metadata": {
            field_name: filter_metadata[field_name]
            for field_name in selected_fields
            if field_name in filter_metadata
        },
        **payload_out,
    }
    return McpToolResult(
        text=f"Returned {len(selected_fields)} filter option group(s).",
        structured_content=response,
    )


def _get_clause_taxonomy(
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    response = taxonomy_tree("clauses")
    return McpToolResult(
        text=f"Returned {len(response)} top-level clause taxonomy node(s).",
        structured_content=response,
    )


def _get_tax_clause_taxonomy(
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    response = taxonomy_tree("tax_clauses")
    return McpToolResult(
        text=f"Returned {len(response)} top-level tax clause taxonomy node(s).",
        structured_content=response,
    )


def _get_counsel_catalog(
    deps: ReferenceDataDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    parsed_args = _validate_payload(McpCounselCatalogArgsSchema(), payload)
    response = _counsel_payload(
        deps,
        query=cast("str | None", parsed_args["query"]),
        limit=cast("int | None", parsed_args["limit"]),
    )
    counsel_rows = cast(list[object], response.get("counsel", []))
    return McpToolResult(
        text=f"Returned {len(counsel_rows)} counsel entr{'y' if len(counsel_rows) == 1 else 'ies'}.",
        structured_content=response,
    )


def _get_naics_catalog(
    deps: ReferenceDataDeps,
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "sections:search")
    response = naics_payload_cached(deps)
    sector_rows = cast(list[object], response.get("sectors", []))
    return McpToolResult(
        text=f"Returned {len(sector_rows)} NAICS sector(s).",
        structured_content=response,
    )


def _get_agreements_summary(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    _require_scope(principal, "agreements:search")
    response = _agreements_summary_payload(deps)
    return McpToolResult(
        text="Returned corpus summary metrics.",
        structured_content=response,
    )


def _get_agreement_trends(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
    reference_data_deps: ReferenceDataDeps,
) -> McpToolResult:
    _require_scope(principal, "agreements:search")
    parsed_args = _validate_payload(McpAgreementTrendsArgsSchema(), payload)
    sections: list[str] = [s for s in cast(list[str], parsed_args["sections"]) if s]
    omitted_sections: tuple[str, ...] = ()
    if not payload.get("sections"):
        sections = list(_TRENDS_SECTIONS_DEFAULT)
        omitted_sections = tuple(name for name in _TRENDS_SECTIONS_ALL if name not in sections)
    response = _agreement_trends_payload(
        deps,
        reference_data_deps=reference_data_deps,
        sections=sections,
        omitted_sections=omitted_sections,
        year_min=cast("int | None", parsed_args.get("year_min")),
        year_max=cast("int | None", parsed_args.get("year_max")),
    )
    return McpToolResult(
        text="Returned agreement trend analytics.",
        structured_content=response,
    )
