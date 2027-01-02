from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import cast

from marshmallow import ValidationError

from backend.auth.mcp_runtime import McpPrincipal
from backend.core.pagination import MAX_PAGING_VALUE
from backend.mcp.metrics import get_mcp_metrics_registry
from backend.mcp.tools.args_schemas import (
    McpAgreementArgsSchema,
    McpBatchSectionSnippetsArgsSchema,
    McpBatchSectionsArgsSchema,
    McpSectionSnippetArgsSchema,
    McpSuggestClauseFamiliesArgsSchema,
    list_agreements_args_schema,
    search_agreements_args_schema,
    McpAgreementTaxClausesArgsSchema,
    McpAgreementTrendsArgsSchema,
    McpBatchAgreementSectionsArgsSchema,
    McpBatchAgreementsArgsSchema,
    McpFilterOptionsArgsSchema,
    McpListAgreementSectionsArgsSchema,
    McpSectionArgsSchema,
    McpSectionsArgsSchema,
    McpSectionTaxClausesArgsSchema,
    McpSubmitFeedbackArgsSchema,
)
from backend.mcp.tools.constants import (
    _ANY_COUNSEL_OVERRIDE,
    _CAPABILITIES_SECTION_DESCRIPTIONS,
    _CAPABILITIES_SECTIONS_ALL,
    _CAPABILITIES_SECTIONS_DEFAULT,
    _COUNT_MODE_VALUES,
    _SECTION_LIST_SORT_FIELDS,
    _STRUCTURED_FILTER_ARRAY_FIELDS,
    _YEAR_RANGE_OVERRIDES,
)
from backend.mcp.tools.dispatch import (
    McpMissingScopeError,
    McpOutputValidationError,
    McpToolResult,
    McpToolSpec,
    _validate_output_against_schema,
    handler_argument_sources,
)
from backend.mcp.tools.arg_descriptions import with_compact_arg_descriptions
from backend.mcp.tools.changelog_info import changelog_capabilities_section
from backend.mcp.tools.shared import _json_compatible_structure
from backend.mcp.tools.handlers import (
    _get_agreement,
    _get_agreement_tax_clauses,
    _get_agreement_trends,
    _get_agreements_batch,
    _get_agreements_summary,
    _get_clause_taxonomy,
    _get_counsel_catalog,
    _get_naics_catalog,
    _get_section,
    _get_section_snippet,
    _get_section_snippets_batch,
    _get_section_tax_clauses,
    _get_sections_batch,
    _get_tax_clause_taxonomy,
    _list_agreement_sections,
    _list_agreement_sections_batch,
    _list_agreements,
    _list_filter_options,
    _search_agreements,
    _search_sections,
    _search_tax_clauses,
    _submit_feedback,
    _suggest_clause_families,
)
from backend.mcp.tools.output_schemas import (
    _agreement_trends_output_schema,
    _agreements_summary_output_schema,
    _batch_agreement_sections_output_schema,
    _batch_agreements_output_schema,
    _batch_section_snippet_output_schema,
    _batch_sections_output_schema,
    _counsel_catalog_output_schema,
    _empty_schema,
    _get_agreement_output_schema,
    _get_agreement_tax_clauses_output_schema,
    _get_section_output_schema,
    _get_section_tax_clauses_output_schema,
    _list_agreement_sections_output_schema,
    _list_agreements_output_schema,
    _list_filter_options_output_schema,
    _metrics_output_schema,
    _naics_catalog_output_schema,
    _search_agreements_output_schema,
    _search_sections_output_schema,
    _search_tax_clauses_output_schema,
    _section_snippet_output_schema,
    _server_capabilities_output_schema,
    _submit_feedback_output_schema,
    _suggest_clause_families_output_schema,
    _taxonomy_output_schema,
    _tool_limits_for_pagination,
)
from backend.mcp.tools.schema_utils import (
    _enum_array_schema,
    _object_schema,
    _schema_input_schema,
    _structured_filter_properties,
)
from backend.core.deps import AgreementsDeps, ReferenceDataDeps, SectionsServiceDeps
from backend.services.tax_clauses_service import TaxClausesServiceDeps
from backend.schemas.sections import MAX_TEXT_SEARCH_PAGE, SECTIONS_RESULT_METADATA_FIELDS
from backend.schemas.tax_clauses import TaxClausesArgsSchema


@lru_cache(maxsize=1)
def _tool_specs() -> tuple[McpToolSpec, ...]:
    return tuple(
        replace(spec, input_schema=with_compact_arg_descriptions(spec.name, spec.input_schema))
        for spec in _base_tool_specs()
    )


@lru_cache(maxsize=1)
def _base_tool_specs() -> tuple[McpToolSpec, ...]:
    # Each tool advertises the schema its handler validates against. A JSON-schema
    # override only changes a property the schema already declares; _schema_input_schema
    # drops an override for an undeclared field.
    search_agreements_schema = search_agreements_args_schema()
    list_agreements_schema = list_agreements_args_schema()
    structured_filter_overrides = _structured_filter_properties()
    agreements_list_overrides: dict[str, dict[str, object]] = {
        **_structured_filter_properties(include_cursor=True, include_xml=True),
        "any_counsel": _ANY_COUNSEL_OVERRIDE,
        **_YEAR_RANGE_OVERRIDES,
    }
    search_agreements_overrides: dict[str, dict[str, object]] = {
        **structured_filter_overrides,
        "any_counsel": _ANY_COUNSEL_OVERRIDE,
        **_YEAR_RANGE_OVERRIDES,
        "query": {
            "type": "string",
            "description": "Company name or 4-digit filing year. A name matches the start of any word in the target or acquirer name. Case, accents, and punctuation do not matter.",
            "examples": ["Kroger", "2020"],
        },
    }
    tax_clauses_search_overrides: dict[str, dict[str, object]] = {
        **structured_filter_overrides,
        "tax_standard_id": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Tax-clause taxonomy standard IDs (`tax.*` ids from "
                "get_tax_clause_taxonomy or suggest_clause_families with taxonomy='tax_clauses'). "
                "Parent ids expand to include their descendant tax nodes."
            ),
            "examples": [["tax.treatment.reorganization"]],
        },
        "count_mode": {
            "type": "string",
            "enum": list(_COUNT_MODE_VALUES),
            "description": "Use `exact` to request a full count. If it times out, check count_metadata before planning pages.",
            "examples": ["auto", "exact"],
        },
    }
    sections_search_overrides: dict[str, dict[str, object]] = {
        **structured_filter_overrides,
        **_YEAR_RANGE_OVERRIDES,
        "text_query": {
            "maxLength": 256,
            "description": (
                "Literal section-text query that ignores case, accents, and quote style (maximum 256 characters and "
                "24 terms). It searches the body of a section, not its heading. It matches whole words: `pandemic*` also finds \"pandemics\". Append `*` only to the end of a word; "
                "at most four prefix terms are allowed and each prefix stem must contain "
                "at least three characters. Boolean punctuation is treated as a separator."
            ),
            "examples": ["reasonable best efforts", "sandbag*"],
        },
        "count_mode": {
            "type": "string",
            "enum": list(_COUNT_MODE_VALUES),
            "description": "Use `exact` to request a full count. If it times out, check count_metadata before planning pages.",
            "examples": ["auto", "exact"],
        },
        "metadata": _enum_array_schema(
            cast(tuple[str, ...], SECTIONS_RESULT_METADATA_FIELDS),
            description="Agreement metadata fields to include under results[].metadata.",
            examples=[["deal_type", "target_industry"]],
        ),
        "include_xml": {
            "type": "boolean",
            "description": "When true, include full section XML in each result. Omitted by default to keep responses compact.",
        },
    }
    list_agreement_sections_overrides: dict[str, dict[str, object]] = {
        "sort_by": {
            "type": "string",
            "enum": list(_SECTION_LIST_SORT_FIELDS),
            "description": "Section list sort key. One of: `article_title`, `section_title`, `section_uuid`, `document_order`.",
        },
        "include_standard_ids": {
            "type": "boolean",
            "description": "When false, omit standard_id from each section entry to reduce response size. Default true.",
        },
        "max_sections_per_agreement": {
            "type": "integer",
            "description": "Maximum sections returned per agreement (1-1000, default 200). An agreement can have several hundred sections, so 20 of them uncapped is several thousand rows in one response. `sections_truncated` and `matched_section_count` report when the cap bit; use list_agreement_sections to page through a single long agreement.",
        },
    }
    suggest_clause_families_schema = McpSuggestClauseFamiliesArgsSchema()
    section_snippet_schema = McpSectionSnippetArgsSchema()
    return (
        McpToolSpec(
            name="search_agreements",
            title="Search agreements",
            description="Find merger agreements by target/acquirer name, year, counsel, industry, deal type, any of the standard M&A filters, or by clause taxonomy (standard_id). Passing standard_id filters to labeled agreements that contain at least one section tagged with that taxonomy node (labels cover part of the agreements) — this is the efficient way to find all deals with a specific clause type without paginating search_sections. Best for exploratory discovery where you may combine a free-text hint with structured filters. For deep pagination or bulk exports of a known filter set, use list_agreements instead. Rows are slim (agreement_uuid, year, target, acquirer, filing_date, url, pandects_url, verified, section_count, target_counsel, acquirer_counsel) — use list_agreements when you need full deal metadata. `verified` is a metadata human-verification flag, distinct from XML-structure verification during ingestion. Every row reports target_counsel/acquirer_counsel (canonical firm names by side) so a counsel filter's match is attributable to a side. Pass fields=[...] to project each row down to only the keys you need. For the largest deals, use sort_by='value', which also adds transaction_price_total to each row. `pandects_url` is the agreement's page on pandects.org, a link to give the user; `url` is the SEC filing.",
            input_schema=_schema_input_schema(search_agreements_schema, field_overrides=search_agreements_overrides),
            output_schema=_search_agreements_output_schema(),
            examples=(
                {"description": "Find agreements involving a target counsel.", "arguments": {"target_counsel": ["Wachtell, Lipton, Rosen & Katz"]}},
                {"description": "Combine a text lookup with a year filter.", "arguments": {"query": "Target", "year": [2020]}},
                {"description": "Find all agreements containing a go-shop or no-shop clause by taxonomy id.", "arguments": {"standard_id": ["ma.nav.deal_protection.no_shop"]}},
                {"description": "List the five largest deals filed in a year.", "arguments": {"year": [2020], "sort_by": "value", "page_size": 5}},
                {"description": "Project a slim row for bulk scanning.", "arguments": {"query": "Target", "fields": ["agreement_uuid", "url"]}},
            ),
            response_examples=(
                {"description": "Agreement discovery result page.", "content": {"returned_count": 1, "results": [{"agreement_uuid": "a1", "target": "Target A", "acquirer": "Acquirer A", "pandects_url": "https://pandects.org/agreements/a1"}]}},
            ),
            scopes=("agreements:search",),
            selection_hint="Use for exploratory lookup when you may combine free-text discovery with filters and only need shallow pagination.",
            negative_guidance=(
                "Do not use this tool when you already know the exact structured filters and expect deep pagination; prefer list_agreements.",
                "Do not treat free-text query hits as normalized extracted facts beyond the documented agreement fields.",
            ),
            pagination="page",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_search_agreements,
        ),
        McpToolSpec(
            name="search_sections",
            title="Search clause sections",
            description=(
                "Search sections by literal text, clause-family taxonomy node (standard_id), or agreement filters. "
                "Combine text and taxonomy filters to find specific drafting language. "
                "Find extra fields in results[].metadata, except transaction_price_total, which stays on the result itself. "
                "Each result's pandects_url opens the agreement on pandects.org at that section: give it to the user when you cite the section. "
                "For the SEC filing, request metadata=[\"url\"]. "
                "`text_query` searches the body of a section, not its heading: a section titled \"Governing Law\" matches only if "
                "those words are in its body too. To find a clause by its subject, call suggest_clause_families and filter by "
                "standard_id, which returns labeled agreements only. "
                "`text_query` matches whole words, as a phrase, all terms, or any term. `pandemic` does not find \"pandemics\"; `pandemic*` finds both. "
                f"With `text_query`, the last supported page is {MAX_TEXT_SEARCH_PAGE}. For more results, split the search into "
                "filing date ranges with filed_after (inclusive) and filed_before (exclusive)."
            ),
            input_schema=_schema_input_schema(McpSectionsArgsSchema(), field_overrides=sections_search_overrides),
            output_schema=_search_sections_output_schema(),
            examples=(
                {"description": "Find sections by taxonomy id.", "arguments": {"standard_id": ["ma.governing_law"], "page_size": 10}},
                {"description": "Search for a literal phrase across section text.", "arguments": {"text_query": "reasonable best efforts", "text_match_mode": "phrase", "include_snippet": True, "page_size": 10}},
                {"description": "Find sandbagging language in filings from 2020 onward, including sections without labels.", "arguments": {"text_query": "sandbag*", "text_match_mode": "all_terms", "year_min": 2020, "include_snippet": True}},
                {"description": "Map a concept to taxonomy first, then search by the returned standard_id.", "arguments": {"standard_id": ["ma.nav.deal_protection.no_shop"], "metadata": ["deal_type"]}},
                {"description": "Read clause language directly from the search result, with no follow-up snippet call.", "arguments": {"standard_id": ["ma.termination.fee.target"], "include_snippet": True, "snippet_focus_terms": ["termination fee"], "page_size": 10}},
                {"description": "Count sections and distinct agreements where ticking and fee occur in the same section.", "arguments": {"text_query": "ticking fee", "text_match_mode": "all_terms", "count_mode": "exact", "page_size": 10}},
            ),
            response_examples=(
                {"description": "Section search result page.", "content": {"results": [{"section_uuid": "00000000-0000-0000-0000-000000000001", "agreement_uuid": "a1", "pandects_url": "https://pandects.org/agreements/a1?focusSectionUuid=00000000-0000-0000-0000-000000000001", "standard_id": ["ma.governing_law"]}], "access": {"tier": "mcp"}}},
            ),
            scopes=("sections:search",),
            selection_hint="Use for literal clause-text retrieval, taxonomy-based retrieval, and agreement-section sampling. Pass include_snippet=true to read the matching language directly. Without snippet_focus_terms, a snippet centers on text_query, or with standard_id alone on the words that the label rests on.",
            negative_guidance=(
                "Do not use this tool as a source of normalized document-level facts; it returns clause text and metadata attached to matching sections.",
                "Do not treat a missing taxonomy hit as proof that an agreement lacks the clause: labels cover part of the agreements. Check with text_query.",
                "Do not assume taxonomy hits are always canonical for the user concept; inspect interpretation notes, and the concept_notes section of get_server_capabilities, first.",
                "Do not treat literal text search as semantic search: use suggest_clause_families for concepts and text_query for words or phrases that should actually appear in the clause.",
                "Do not pass raw boolean-search operators, leading wildcards, or infix wildcards. Choose text_match_mode and use only a trailing * for word-prefix matching.",
                "Do not follow this tool with get_section_snippets_batch for sections it just returned; pass include_snippet=true instead and save the round-trip.",
                "Do not read page_unique_agreement_count as a corpus-wide figure; it counts distinct agreements on the current page. Request count_mode=exact for the corpus-wide total_agreement_count. If the distinct count times out, this field can be absent even when total_count is exact.",
            ),
            pagination="page",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_search_sections,
        ),
        McpToolSpec(
            name="search_tax_clauses",
            title="Search tax clauses",
            description="Search individual tax clauses (clause-level text) across the corpus by tax-clause taxonomy node (tax_standard_id) and filters such as year, parties, counsel, and deal type. For dates, pass a list of filing years in year. This tool does not accept date ranges. This is the corpus-wide entry point for the tax taxonomy: go from a plain-English tax concept to a tax node with suggest_clause_families(taxonomy='tax_clauses') (or browse get_tax_clause_taxonomy), then pass the resulting `tax.*` id here. Returns extracted tax-clause language with agreement context and a pandects_url that opens the agreement on pandects.org at the clause's section, from labeled agreements only: a missing result does not mean that the clause is absent. Leaves out clauses inside representations & warranties by default, unless tax_standard_id names a tax representation (tax.nav.reps or a type below it); pass include_rep_warranty=true to include them. To say how often a tax clause appears, pass count_mode=exact and divide total_agreement_count by labeled_agreement_count. Use get_agreement_tax_clauses / get_section_tax_clauses when you already have a specific agreement or section UUID.",
            input_schema=_schema_input_schema(TaxClausesArgsSchema(), field_overrides=tax_clauses_search_overrides),
            output_schema=_search_tax_clauses_output_schema(),
            examples=(
                {"description": "Find tax clauses by tax taxonomy id.", "arguments": {"tax_standard_id": ["tax.treatment.reorganization"], "page_size": 10}},
                {"description": "Map a tax concept to a node first, then search by the returned tax_standard_id.", "arguments": {"tax_standard_id": ["tax.nav.transfer_withholding.transfer"], "transaction_consideration": ["stock"]}},
                {"description": "Find tax representations.", "arguments": {"tax_standard_id": ["tax.nav.reps"]}},
                {"description": "Count the agreements with a tax clause in two years.", "arguments": {"tax_standard_id": ["tax.treatment.reorganization"], "year": [2023, 2024], "count_mode": "exact", "page_size": 1}},
            ),
            response_examples=(
                {"description": "Tax clause search result page.", "content": {"results": [{"clause_uuid": "clause-a1-1", "tax_standard_ids": ["tax.transfer.allocation"], "clause_text": "Parent shall bear all transfer taxes.", "target": "Target A", "acquirer": "Acquirer A"}], "access": {"tier": "mcp", "message": None}}},
            ),
            scopes=("agreements:read",),
            selection_hint="Use for corpus-wide tax-clause retrieval by tax taxonomy node; pair with suggest_clause_families(taxonomy='tax_clauses'). Unrecognized tax_standard_id values match no clauses. Check interpretation.unrecognized_tax_standard_ids before drawing conclusions from an empty result.",
            negative_guidance=(
                "Do not pass a clause-family standard_id (ma.*) here; this tool filters on the tax taxonomy (tax.* ids) via tax_standard_id.",
                "Do not use this tool as a source of normalized document-level facts; it returns extracted clause text and agreement metadata.",
                "Do not read total_count as a number of agreements; it counts clauses. Do not read every page to count agreements; use count_mode=exact.",
            ),
            pagination="page",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_search_tax_clauses,
        ),
        McpToolSpec(
            name="list_agreements",
            title="List agreements by exact filters",
            description="Paginate through agreements that match an exact structured filter set, with cursor pagination suitable for exporting or iterating large result sets. Supports standard_id to filter by clause taxonomy — pass a taxonomy node id to get only labeled agreements containing that clause type (labels cover part of the agreements). Use when filters are already known and you expect to scan many pages; use search_agreements for exploratory discovery. Rows are rich (full deal metadata, unlike search_agreements' slim rows) and include target_counsel/acquirer_counsel (canonical firm names by side). `pandects_url` is the agreement's page on pandects.org, a link to give the user; `url` is the SEC filing. Full rows at page_size=100 produce roughly 100k-character responses; pass fields=[...] (e.g. fields=[\"agreement_uuid\", \"url\"] for a bulk-export scan) or keep page_size <= 25 when reading results in-context. sort_by (agreement_uuid default -- the original behavior --, year, target, acquirer, filing_date) and sort_dir control iteration order; a cursor is only valid for the sort_by/sort_dir it was issued under.",
            input_schema=_schema_input_schema(list_agreements_schema, field_overrides=agreements_list_overrides),
            output_schema=_list_agreements_output_schema(),
            examples=(
                {"description": "Page through agreements by exact counsel filter.", "arguments": {"target_counsel": ["Wachtell, Lipton, Rosen & Katz"], "page_size": 50}},
                {"description": "Retrieve all cash deals with a cursor.", "arguments": {"transaction_consideration": ["cash"], "cursor": None}},
                {"description": "Export all agreements containing a specific clause type by taxonomy id.", "arguments": {"standard_id": ["ma.nav.deal_protection.no_shop"], "page_size": 100}},
                {"description": "Bulk-export a slim projection for out-of-band full-text analysis.", "arguments": {"fields": ["agreement_uuid", "url"], "page_size": 100}},
                {"description": "Iterate the full corpus oldest-first by filing date.", "arguments": {"sort_by": "filing_date", "sort_dir": "asc", "page_size": 100}},
            ),
            response_examples=(
                {"description": "Cursor-based agreement page.", "content": {"returned_count": 1, "has_next": False, "next_cursor": None, "results": [{"agreement_uuid": "a1"}], "access": {"tier": "mcp"}}},
            ),
            scopes=("agreements:search",),
            selection_hint="Use when filters are already known and you expect to paginate deeply or export exact result sets.",
            negative_guidance=(
                "Do not use this tool for free-text exploration; prefer search_agreements when you are still discovering names or years.",
                "Do not reuse a cursor after changing a filter, sort_by, or sort_dir. The call is refused: start again without a cursor.",
                "Do not pull full agreement text through this tool at corpus scale; project fields=[\"agreement_uuid\", \"url\", ...] and fetch bodies from the returned EDGAR url out-of-band.",
            ),
            pagination="cursor",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_list_agreements,
        ),
        McpToolSpec(
            name="list_agreement_sections",
            title="List an agreement's sections",
            description="List the article and section headings inside a single agreement so you can pick which section to fetch. Defaults to document_order sort, which preserves the original article/section sequence. Call after you have an agreement UUID, before get_section or get_section_snippet. An unknown or unavailable agreement returns a not-found error. Check total_agreement_sections to distinguish an empty outline from an empty filtered page. For multiple agreements at once, use list_agreement_sections_batch. pandects_url is the agreement's page on pandects.org; append ?focusSectionUuid=<section_uuid> to link to a section.",
            input_schema=_schema_input_schema(McpListAgreementSectionsArgsSchema(), field_overrides=list_agreement_sections_overrides),
            output_schema=_list_agreement_sections_output_schema(),
            examples=(
                {"description": "List sections inside one agreement in document order.", "arguments": {"agreement_uuid": "a1", "page_size": 25}},
                {"description": "List sections alphabetically by title.", "arguments": {"agreement_uuid": "a1", "sort_by": "section_title", "page_size": 25}},
            ),
            response_examples=(
                {"description": "Section listing for an agreement.", "content": {"agreement_uuid": "a1", "returned_count": 2, "results": [{"section_uuid": "00000000-0000-0000-0000-000000000001"}]}},
            ),
            scopes=("sections:search",),
            selection_hint="Use after identifying one agreement and before calling get_section. Use list_agreement_sections_batch when you have multiple agreement UUIDs.",
            negative_guidance=(
                "Do not call this tool N times in a loop for N agreements; use list_agreement_sections_batch instead.",
            ),
            pagination="page",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_list_agreement_sections,
        ),
        McpToolSpec(
            name="list_agreement_sections_batch",
            title="List sections for many agreements",
            description="List article and section headings for up to 20 agreements in a single call, returning one section list per agreement UUID. Eliminates the need for N sequential list_agreement_sections calls when comparing or exploring multiple agreements. Defaults to document_order sort, and to at most 200 sections per agreement (max_sections_per_agreement). Unknown or unavailable agreements appear under unresolved_agreement_uuids. A retrievable agreement with no headings has an empty sections list. Each agreement has one pandects_url, its page on pandects.org; append ?focusSectionUuid=<section_uuid> to link to a section.",
            input_schema=_schema_input_schema(McpBatchAgreementSectionsArgsSchema(), field_overrides=list_agreement_sections_overrides),
            output_schema=_batch_agreement_sections_output_schema(),
            examples=(
                {"description": "Batch-fetch sections for three agreements.", "arguments": {"agreement_uuids": ["a1", "a2", "a3"]}},
                {"description": "Batch-fetch with taxonomy filter.", "arguments": {"agreement_uuids": ["a1", "a2"], "standard_id": ["ma.nav.deal_protection.no_shop"]}},
            ),
            response_examples=(
                {"description": "Batch section listing.", "content": {"returned_agreement_count": 2, "total_section_count": 80, "results": [{"agreement_uuid": "a1", "total_agreement_sections": 48, "section_count": 48, "matched_section_count": 48, "sections_truncated": False, "sections": []}]}},
            ),
            scopes=("sections:search",),
            selection_hint="Use when you already have multiple agreement UUIDs and need all their section structures at once.",
            negative_guidance=(
                "Do not use for more than 20 agreements in one call; paginate with multiple batch calls instead.",
                "Do not read a missing agreement_uuid as an agreement with no sections: unresolved UUIDs are listed under unresolved_agreement_uuids and dropped from results, so check that block before concluding an absence.",
                "Do not assume every matching section came back: sections_truncated marks agreements cut off at max_sections_per_agreement, and matched_section_count gives the pre-cap total.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_list_agreement_sections_batch,
        ),
        McpToolSpec(
            name="get_agreement",
            title="Get agreement",
            description="Fetch one agreement by UUID. Returns metadata (parties, counsel, consideration, deal status, the SEC filing url, and pandects_url, the agreement's page on pandects.org) only by default, which keeps the response small. Pass include_xml=true to also return the agreement XML (redacted to headings and structure unless the caller holds the full-text scope). Pass include_sources=true to also return the sources recorded for the deal details (link, date, and supporting text, which is not always verbatim). The response always reports xml_included.",
            input_schema=_schema_input_schema(McpAgreementArgsSchema()),
            output_schema=_get_agreement_output_schema(),
            examples=(
                {"description": "Fetch agreement metadata only (default).", "arguments": {"agreement_uuid": "a1"}},
                {"description": "Fetch agreement metadata plus XML.", "arguments": {"agreement_uuid": "a1", "include_xml": True}},
                {"description": "Fetch agreement metadata plus the sources behind it.", "arguments": {"agreement_uuid": "a1", "include_sources": True}},
            ),
            response_examples=(
                {"description": "Metadata-only response (default).", "content": {"target": "Target A", "acquirer": "Acquirer A", "xml_included": False}},
                {"description": "Redacted agreement response with include_xml=true and no fulltext scope.", "content": {"target": "Target A", "acquirer": "Acquirer A", "xml_included": True, "xml": "<document />", "is_redacted": True}},
                {"description": "Full agreement response with include_xml=true and fulltext scope.", "content": {"target": "Target A", "acquirer": "Acquirer A", "xml_included": True, "xml": "<document><article>...</article></document>", "is_redacted": False}},
            ),
            scopes=("agreements:read",),
            selection_hint="Use when you already know the exact agreement UUID and need the agreement payload or XML.",
            negative_guidance=(
                "Do not use this tool for bulk discovery or corpus filtering.",
                "Do not pass include_xml=true just to read a few clauses: most agreements run past 200k characters and will exhaust the context window. Use search_sections with agreement_uuid and include_snippet=true, or get_section for specific sections.",
                "Do not expect focus_section_uuid/neighbor_sections to trim a full-text response: they only shape the redacted view shown to callers without agreements:read_fulltext, and are ignored once the full XML is returned.",
                "Do not loop this tool for N known agreement UUIDs; use get_agreements_batch instead.",
            ),
            pagination="none",
            access_behavior="partial_access_with_redaction",
            redaction_behavior="redacted_without_fulltext_scope",
            fulltext_scope="agreements:read_fulltext",
            handler=_get_agreement,
        ),
        McpToolSpec(
            name="get_agreements_batch",
            title="Get agreements in batch",
            description="Fetch metadata for up to 25 known agreement UUIDs in one call. Returns the same metadata as get_agreement, including industry labels, canonical counsel names by side and pandects_url. This tool does not accept include_xml.",
            input_schema=_schema_input_schema(McpBatchAgreementsArgsSchema()),
            output_schema=_batch_agreements_output_schema(),
            examples=(
                {"description": "Fetch metadata for three known agreements.", "arguments": {"agreement_uuids": ["a1", "a2", "a3"]}},
            ),
            response_examples=(
                {"description": "Batch agreement metadata result.", "content": {"returned_count": 2, "results": [{"agreement_uuid": "a1", "target": "Target A", "acquirer": "Acquirer A", "target_counsel": ["Wachtell, Lipton, Rosen & Katz"], "acquirer_counsel": []}]}},
            ),
            scopes=("agreements:read",),
            selection_hint="Use when you already hold multiple agreement UUIDs and need their metadata rows at once; replaces N calls to get_agreement.",
            negative_guidance=(
                "Do not loop get_agreement for N uuids; use this tool instead.",
                "Do not use for full-text retrieval; this tool has no include_xml option. Use get_agreement per UUID, or get_sections_batch for section-level XML, when text is needed.",
                "Do not assume returned_count equals the number of agreement_uuids you passed: a uuid that matches no retrievable agreement is omitted and reported under unresolved_agreement_uuids, so check that block before reading the shorter list as the answer.",
                "Do not use for more than 25 agreements in one call; issue multiple batch calls instead.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_agreements_batch,
        ),
        McpToolSpec(
            name="get_section",
            title="Get section",
            description="Fetch one section by UUID, returning its article/section titles, taxonomy assignments, full XML content, and pandects_url, a link that opens the agreement on pandects.org at this section. Use after search_sections or list_agreement_sections; use get_section_snippet if you only need a short focused excerpt.",
            input_schema=_schema_input_schema(McpSectionArgsSchema()),
            output_schema=_get_section_output_schema(),
            examples=(
                {"description": "Fetch one section after search_sections.", "arguments": {"section_uuid": "00000000-0000-0000-0000-000000000001"}},
            ),
            response_examples=(
                {"description": "Exact section payload.", "content": {"section_uuid": "00000000-0000-0000-0000-000000000001", "agreement_uuid": "a1", "pandects_url": "https://pandects.org/agreements/a1?focusSectionUuid=00000000-0000-0000-0000-000000000001", "standard_id": ["ma.governing_law"]}},
            ),
            scopes=("sections:search",),
            selection_hint="Use when you already have a section UUID and want the exact section payload.",
            negative_guidance=(),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_section,
        ),
        McpToolSpec(
            name="get_agreement_tax_clauses",
            title="Get an agreement's tax clauses",
            description="Fetch tax clauses and taxonomy assignments from the latest verified XML of one agreement. The default page size is 25. Filter by tax_standard_id to see clauses for specific tax nodes. Unrecognized IDs match no clauses and appear in interpretation.unrecognized_tax_standard_ids. The extraction_status describes the whole agreement before filtering and pagination. A status of found means that it has extracted tax clauses, no_tax_clauses means it was labeled with none, and not_extracted means coverage is unknown. Each clause has a pandects_url that opens the agreement on pandects.org at the clause's section.",
            input_schema=_schema_input_schema(McpAgreementTaxClausesArgsSchema()),
            output_schema=_get_agreement_tax_clauses_output_schema(),
            examples=(
                {"description": "Retrieve the first page of tax clauses for one agreement.", "arguments": {"agreement_uuid": "a1"}},
                {"description": "Retrieve only Section 338/336 election clauses for one agreement.", "arguments": {"agreement_uuid": "a1", "tax_standard_id": ["tax.election.338h10"]}},
            ),
            response_examples=(
                {"description": "Agreement tax clause list.", "content": {"agreement_uuid": "a1", "returned_count": 1, "extraction_status": "found", "extraction_note": "Tax-module clauses were extracted here.", "clauses": [{"clause_uuid": "clause-a1-1", "standard_ids": ["tax.transfer.allocation"]}]}},
            ),
            scopes=("agreements:read",),
            selection_hint="Use for agreement-level tax clause extraction once you know the agreement UUID.",
            negative_guidance=(
                "Do not read an empty result as an absence of tax clauses unless extraction_status is no_tax_clauses.",
                "Do not page through this tool to survey tax structure across many agreements; use search_tax_clauses, which filters the whole corpus in one call.",
            ),
            pagination="page",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_agreement_tax_clauses,
        ),
        McpToolSpec(
            name="get_section_tax_clauses",
            title="Get a section's tax clauses",
            description="Fetch tax clauses and taxonomy assignments for one section in the latest verified XML. The default page size is 25. As in get_agreement_tax_clauses, extraction_status describes the entire section before filtering and pagination. Unrecognized tax_standard_id values match no clauses and appear in interpretation.unrecognized_tax_standard_ids. Each clause has a pandects_url that opens the agreement on pandects.org at the section.",
            input_schema=_schema_input_schema(McpSectionTaxClausesArgsSchema()),
            output_schema=_get_section_tax_clauses_output_schema(),
            examples=(
                {"description": "Retrieve the first page of tax clauses for one section.", "arguments": {"section_uuid": "00000000-0000-0000-0000-000000000001"}},
                {"description": "Retrieve only clauses assigned to a tax taxonomy node.", "arguments": {"section_uuid": "00000000-0000-0000-0000-000000000001", "tax_standard_id": ["tax.election.338h10"]}},
            ),
            response_examples=(
                {"description": "Section tax clause list.", "content": {"section_uuid": "00000000-0000-0000-0000-000000000001", "returned_count": 1, "extraction_status": "found", "extraction_note": "Tax-module clauses were extracted here.", "clauses": [{"clause_uuid": "clause-a1-1", "standard_ids": ["tax.transfer.allocation"]}]}},
            ),
            scopes=("agreements:read",),
            selection_hint="Use for section-level tax clause extraction when you already have a section UUID.",
            negative_guidance=(
                "Do not read an empty result as an absence of tax clauses unless extraction_status is no_tax_clauses.",
            ),
            pagination="page",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_section_tax_clauses,
        ),
        McpToolSpec(
            name="list_filter_options",
            title="List filter values",
            description="List the valid values for the filters of the search/list tools (industries, deal types, consideration, price buckets, PE flags, and more). The long name lists (targets, acquirers, target_counsels, acquirer_counsels) come back only when you name them in `fields`: together they hold more than 700,000 characters. `omitted_fields` gives the number of values in each. For one firm use get_counsel_catalog(query=...), and for one company search_agreements(query=...). The returned payload also includes retrieval_parameter_map, which maps each catalog key to the exact argument name used by the retrieval tools.",
            input_schema=_schema_input_schema(McpFilterOptionsArgsSchema()),
            output_schema=_list_filter_options_output_schema(),
            examples=(
                {"description": "List valid industry filter values.", "arguments": {"fields": ["target_industries", "acquirer_industries"]}},
                {"description": "Inspect deal-status and transaction-price filter catalogs.", "arguments": {"fields": ["deal_statuses", "transaction_price_totals"]}},
            ),
            response_examples=(
                {"description": "Filter catalog response with mapping metadata.", "content": {"fields": ["target_counsels"], "target_counsels": ["Wachtell, Lipton, Rosen & Katz"], "retrieval_parameter_map": {"target_counsels": "target_counsel"}}},
            ),
            scopes=("sections:search",),
            selection_hint="Use first when you need canonical filter values or need to translate plural catalog groups into retrieval parameter names.",
            negative_guidance=(
                "Do not send the pluralized catalog keys directly to retrieval tools; use retrieval_parameter_map to translate them.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_list_filter_options,
        ),
        McpToolSpec(
            name="suggest_clause_families",
            title="Map a concept to clause taxonomy",
            description="Translate a plain-English M&A concept (e.g. 'MAE carveouts', 'no-shop', 'reverse termination fee') into ranked clause-family taxonomy nodes. Each suggestion reports whether it is a canonical match, a proxy, or a broader semantic match, plus a confidence score. The top-level `coverage` field (canonical / proxy / weak / none) and `coverage_note` summarize whether the concept is actually represented — when coverage is `weak` or `none`, the returned nodes may be adjacent or even opposite concepts, so do not filter on them without verifying. Set taxonomy='tax_clauses' to map tax concepts, then pass the resulting tax_standard_id to search_tax_clauses. Call before search_sections/search_tax_clauses when you know the concept but not the taxonomy. A representation node covers the representations of every party, so read the section text to see who makes it. A few labels repeat in the tree: key on `standard_id`, and use `qualified_label` when you need to name a node. `label_is_ambiguous` flags the affected nodes.",
            input_schema=_schema_input_schema(suggest_clause_families_schema),
            output_schema=_suggest_clause_families_output_schema(),
            examples=(
                {"description": "Find likely taxonomy nodes for MAE carveouts.", "arguments": {"concept": "MAE carveouts", "top_k": 3}},
                {"description": "Map a tax concept to the tax-clause taxonomy.", "arguments": {"concept": "tax-free reorganization", "taxonomy": "tax_clauses"}},
            ),
            response_examples=(
                {"description": "Ranked taxonomy suggestions for a concept.", "content": {"concept": "MAE carveouts", "taxonomy": "clauses", "returned_count": 1, "coverage": "canonical", "coverage_note": "A close canonical taxonomy node exists for this concept; the top match is a direct fit.", "matches": [{"standard_id": "ma.mae.carveout", "label": "MAE Carve-Out", "path": ["Definitions and Interpretation", "Key Defined Terms", "MAE Carve-Out"], "score": 1.0, "matched_terms": ["mae carveouts"], "fit": "canonical", "scope_note": "This taxonomy node is a close canonical match for the concept.", "confidence": "high", "reason": "Matched concept tokens and clause-family synonyms."}]}},
            ),
            scopes=("sections:search",),
            selection_hint="Use when you know the legal concept but not the right taxonomy id.",
            negative_guidance=(
                "Do not treat the top suggestion as automatically canonical; check fit, confidence, and scope_note before relying on it.",
                "Do not filter on the returned nodes when coverage is `weak` or `none`; verify them in section text first, as they may be adjacent or opposite concepts.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_suggest_clause_families,
        ),
        McpToolSpec(
            name="get_section_snippet",
            title="Get section snippet",
            description="Return a plain-text excerpt of up to 8000 characters from one section, optionally centered on focus terms. Useful for quoting, side-by-side comparison, and reading one definition in a long section: put the words that open it in focus_terms and raise max_chars. pandects_url opens the agreement on pandects.org at the section, to cite with the quote. Fetch get_section instead when you need the complete, authoritative text.",
            input_schema=_schema_input_schema(section_snippet_schema),
            output_schema=_section_snippet_output_schema(),
            examples=(
                {"description": "Extract a short excerpt around a carveout phrase.", "arguments": {"section_uuid": "00000000-0000-0000-0000-000000000001", "focus_terms": ["disproportionate effects"], "max_chars": 350}},
            ),
            response_examples=(
                {"description": "Focused section snippet.", "content": {"agreement_uuid": "a1", "section_uuid": "00000000-0000-0000-0000-000000000001", "standard_id": ["ma.mae.definition"], "article_title": "ARTICLE I", "section_title": "Material Adverse Effect", "snippet": "...disproportionate effects on the Company relative to others in the industry...", "matched_terms": ["disproportionate effects"], "source_length": 512}},
            ),
            scopes=("sections:search",),
            selection_hint="Use after search_sections when you need a quick excerpt for comparison or quoting.",
            negative_guidance=(
                "Do not treat the snippet as the complete section; fetch get_section if exact full context matters.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_section_snippet,
        ),
        McpToolSpec(
            name="get_section_snippets_batch",
            title="Get section snippets in batch",
            description="Return focused plain-text excerpts for up to 20 sections in a single call. Eliminates N sequential get_section_snippet calls when comparing clause language across multiple agreements. Accepts the same focus_terms and max_chars as get_section_snippet, with at most 60000 characters for the whole batch, and returns the same pandects_url for each section.",
            input_schema=_schema_input_schema(McpBatchSectionSnippetsArgsSchema()),
            output_schema=_batch_section_snippet_output_schema(),
            examples=(
                {"description": "Fetch snippets for sections from multiple agreements at once.", "arguments": {"section_uuids": ["00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"], "focus_terms": ["termination fee"], "max_chars": 400}},
            ),
            response_examples=(
                {"description": "Batch snippet result.", "content": {"returned_count": 2, "results": [{"section_uuid": "00000000-0000-0000-0000-000000000001", "snippet": "...termination fee of $50M...", "matched_terms": ["termination fee"]}]}},
            ),
            scopes=("sections:search",),
            selection_hint="Use when comparing clause language across many sections; replaces N calls to get_section_snippet.",
            negative_guidance=(
                "Do not call this tool N times in a loop for N sections — that defeats the purpose; pass all section_uuids at once.",
                "Do not treat snippets as complete section text; use get_section for the full XML when exact context matters.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_section_snippets_batch,
        ),
        McpToolSpec(
            name="get_sections_batch",
            title="Get sections in batch",
            description="Fetch the XML of up to 10 sections in a single call, with inline agreement metadata (target, acquirer, year, filing_date, transaction_price_total), extracted monetary values and pandects_url, which opens the agreement on pandects.org at the section. Eliminates N sequential get_section calls. XML is cut at max_xml_chars per section (default 10000, at most 20000) to prevent context overload, and xml_truncated marks a cut result. Definitions sections are usually longer than that. To read one definition, call get_section_snippet or get_section_snippets_batch with the words that open it in focus_terms and a large max_chars. Pass max_xml_chars=null only if you need the whole XML of every section.",
            input_schema=_schema_input_schema(McpBatchSectionsArgsSchema()),
            output_schema=_batch_sections_output_schema(),
            examples=(
                {"description": "Fetch full XML for sections from multiple agreements at once.", "arguments": {"section_uuids": ["00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"]}},
            ),
            response_examples=(
                {"description": "Batch full-section result.", "content": {"returned_count": 2, "results": [{"section_uuid": "00000000-0000-0000-0000-000000000001", "target": "Target A", "acquirer": "Acquirer B", "year": 2022, "filing_date": "2022-03-15", "transaction_price_total": 1500000000.0, "monetary_values": ["$1.5 billion"], "xml": "<section>...</section>"}]}},
            ),
            scopes=("sections:search",),
            selection_hint="Use when you need section XML for multiple sections at once; replaces N calls to get_section.",
            negative_guidance=(
                "Do not use for snippets or excerpts — use get_section_snippets_batch instead.",
                "Do not pass more than 10 sections in one call; split larger sets into multiple calls.",
                "Do not assume returned_count equals the number of section_uuids you passed: a uuid that matches no section is omitted and reported under unresolved_section_uuids, so check that block before reading the shorter list as the answer.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_sections_batch,
        ),
        McpToolSpec(
            name="get_server_metrics",
            title="Server metrics",
            description="Operator-oriented MCP telemetry: per-tool call counts, latency buckets, error categories, and auth-failure counts since the server started. Counters are per-process, so in a multi-worker deployment each call reports only the worker that served it, not a server-wide total. Not needed for research workflows.",
            input_schema=_empty_schema(),
            output_schema=_metrics_output_schema(),
            examples=(
                {"description": "Inspect MCP usage and latency metrics.", "arguments": {}},
            ),
            response_examples=(
                {"description": "Metrics snapshot with one recorded tool.", "content": {"latency_bucket_bounds_ms": [50, 100, 250], "tool_calls": {"search_agreements": {"calls": 1, "errors": 0}}, "auth_failures": {}}},
            ),
            scopes=("agreements:search",),
            selection_hint="Use for operational monitoring and to see which MCP tools are slow or error-prone.",
            negative_guidance=(),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_server_metrics,
        ),
        McpToolSpec(
            name="get_server_capabilities",
            title="Server reference guide",
            description=(
                "Reference guide to this server, served in sections so you load only what a task needs. "
                "The default call returns a compact index: server info, auth help, the changelog summary, "
                "a one-line tool_index (when to use each tool, scopes, pagination), research workflows, and "
                "sections_available describing every other section. Request field_inventory (which fields "
                "each tool accepts or returns), concept_notes (how M&A concepts such as no-shop or MAE carveouts map "
                "onto tools, plus corpus caveats), tool_limitations, or tools (full per-tool schemas) by "
                "name in `sections`, and narrow the per-tool sections with `tool_names`. Not required "
                "before other tools: every tool's own description already says when to use it."
            ),
            input_schema=_object_schema(
                {
                    "sections": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(_CAPABILITIES_SECTIONS_ALL)},
                        "description": (
                            "Subset of capability sections to return. "
                            f"Valid values: {', '.join(_CAPABILITIES_SECTIONS_ALL)}. "
                            f"Defaults to the compact index: {', '.join(_CAPABILITIES_SECTIONS_DEFAULT)}. "
                            "`tools` is large; pair it with tool_names."
                        ),
                        "default": list(_CAPABILITIES_SECTIONS_DEFAULT),
                    },
                    "tool_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Restrict tool_index, tool_limitations and tools to these tool names. "
                            "Names that match no tool are reported under unrecognized_tool_names."
                        ),
                        "examples": [["search_sections", "suggest_clause_families"]],
                    },
                },
                required=[],
                additional_properties=False,
            ),
            output_schema=_server_capabilities_output_schema(),
            examples=(
                {"description": "Compact index: server info, tool_index, workflows, changelog, and the list of other sections.", "arguments": {}},
                {"description": "Fetch only the concept notes and field inventory.", "arguments": {"sections": ["concept_notes", "field_inventory"]}},
                {"description": "Full record (schemas, examples, limits) for two tools.", "arguments": {"sections": ["tools"], "tool_names": ["search_sections", "suggest_clause_families"]}},
            ),
            response_examples=(
                {"description": "Capabilities payload with default sections.", "content": {"server": {"name": "pandects-mcp", "transport": "http_jsonrpc"}, "tool_index": [{"name": "search_sections", "title": "Search clause sections"}], "workflows": [{"name": "discover agreements by counsel"}], "sections_returned": list(_CAPABILITIES_SECTIONS_DEFAULT)}},
            ),
            scopes=("agreements:search",),
            selection_hint="Use when you need a machine-readable guide to tool choice, field coverage, concept mapping, scopes, or multi-step research workflows.",
            negative_guidance=(
                "Do not guess whether a concept is canonical or proxy-based when the concept_notes section can tell you directly.",
                "Do not request every section by default; start from the compact index and fetch the sections a task needs.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_server_capabilities,
        ),
        McpToolSpec(
            name="get_clause_taxonomy",
            title="Clause taxonomy tree",
            description="Return the full clause-family taxonomy tree (L1 → L2 → L3) used for section-level search. Prefer suggest_clause_families when you want to look up a single concept; use this tool when you need the whole tree for browsing or planning.",
            input_schema=_empty_schema(),
            output_schema=_taxonomy_output_schema(),
            examples=(
                {"description": "Inspect the clause taxonomy.", "arguments": {}},
                {"description": "Discover valid standard_id values before taxonomy-filtered section search.", "arguments": {}},
            ),
            response_examples=(
                {"description": "Clause taxonomy tree.", "content": {"Termination": {"id": "ma.nav.termination", "children": {}}}},
            ),
            scopes=("sections:search",),
            selection_hint="Use when you need valid standard_id values for section taxonomy filtering.",
            negative_guidance=(),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_clause_taxonomy,
        ),
        McpToolSpec(
            name="get_tax_clause_taxonomy",
            title="Tax clause taxonomy tree",
            description="Return the full tax-clause taxonomy tree used for tax-structure research. Pair with get_agreement_tax_clauses or get_section_tax_clauses once you identify the right tax taxonomy nodes.",
            input_schema=_empty_schema(),
            output_schema=_taxonomy_output_schema(),
            examples=(
                {"description": "Inspect the tax clause taxonomy.", "arguments": {}},
                {"description": "Look up valid tax clause ids before agreement tax-clause retrieval.", "arguments": {}},
            ),
            response_examples=(
                {"description": "Tax clause taxonomy tree.", "content": {"Tax Representations": {"id": "tax.nav.reps", "children": {}}}},
            ),
            scopes=("sections:search",),
            selection_hint="Use when you need tax-clause taxonomy ids before calling a tax-clause retrieval tool.",
            negative_guidance=(),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_tax_clause_taxonomy,
        ),
        McpToolSpec(
            name="get_counsel_catalog",
            title="Law firm catalog",
            description=(
                "Return canonical law-firm names on served agreements, for use as counsel filters. "
                "Pass `query` for the names that contain it, in any case and without regard to punctuation, accents, 'and' or '&', or an ending such as LLP: query='Paul Weiss' returns Paul, Weiss, Rifkind, Wharton & Garrison. "
                "Without `query` the full catalog is returned, more than a thousand firms; prefer a scoped query whenever you know the firm name."
            ),
            input_schema=_object_schema(
                {
                    "query": {
                        "type": "string",
                        "description": "Part of the firm name. Punctuation, accents, and endings such as LLP do not matter. Omit to return all entries.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of entries to return. Omit for no limit.",
                        "maximum": MAX_PAGING_VALUE,
                    },
                },
                required=[],
                additional_properties=False,
            ),
            output_schema=_counsel_catalog_output_schema(),
            examples=(
                {"description": "Look up Kirkland & Ellis by partial name.", "arguments": {"query": "Kirkland"}},
                {"description": "Find all Sullivan & Cromwell entries.", "arguments": {"query": "Sullivan"}},
                {"description": "Return the full catalog (use sparingly — large response).", "arguments": {}},
            ),
            response_examples=(
                {"description": "Filtered result for query='Kirkland'.", "content": {"counsel": [{"counsel_id": 42, "canonical_name": "Kirkland & Ellis"}]}},
            ),
            scopes=("sections:search",),
            selection_hint="Use when you need canonical firm names before counsel-filtered agreement or section retrieval. Pass query= to avoid fetching the full catalog.",
            negative_guidance=(),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_counsel_catalog,
        ),
        McpToolSpec(
            name="get_naics_catalog",
            title="NAICS industry catalog",
            description="Return the NAICS industry hierarchy (sectors and subsectors) behind the target_industry and acquirer_industry filters. Those filters match on NAICS **codes** (e.g. \"511\"), not on descriptions, so use this to translate an industry description into the code to pass. A two-digit sector code also matches its subsectors: \"62\" finds 621 to 624. Manufacturing (31, 32, 33), Retail Trade (44, 45), and Transportation and Warehousing (48, 49) have several sector codes: pass them all for the whole sector. Passing a label like \"Technology\" matches nothing, and interpretation.notes names it. list_filter_options returns the codes actually present in the corpus, with their sectors, alongside an industry_labels map, and is the better starting point; a handful of in-use codes have no entry in this hierarchy and so cannot be resolved to a label here.",
            input_schema=_empty_schema(),
            output_schema=_naics_catalog_output_schema(),
            examples=(
                {"description": "List NAICS sectors and subsectors.", "arguments": {}},
                {"description": "Resolve an industry description to the NAICS code target_industry expects.", "arguments": {}},
            ),
            response_examples=(
                {"description": "NAICS sector catalog.", "content": {"sectors": [{"sector_code": "11", "sub_sectors": [{"sub_sector_code": "111"}]}]}},
            ),
            scopes=("sections:search",),
            selection_hint="Use to map an industry description to the NAICS code the industry filters expect; prefer list_filter_options, which returns the in-use codes and their labels directly.",
            negative_guidance=(),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_naics_catalog,
        ),
        McpToolSpec(
            name="get_agreements_summary",
            title="Corpus size summary",
            description=(
                "Count searchable agreements and sections. `agreements` matches an unfiltered search_agreements "
                "total_count and `sections` counts the index that search_sections uses. "
                "`agreements_with_clause_labels` and `agreements_with_tax_clause_labels` count the agreements that a "
                "standard_id or tax_standard_id filter can return, over all years and deals. To say how often a clause "
                "appears, call search_agreements with standard_id and divide its total_count by its labeled_agreement_count. For a tax clause, call "
                "search_tax_clauses with tax_standard_id and count_mode=exact, and divide its total_agreement_count by "
                "its labeled_agreement_count. "
                "`pages` covers eligible ingested filings, including those without verified current XML. "
                "Do not divide pages by agreements for a per-document average."
            ),
            input_schema=_empty_schema(),
            output_schema=_agreements_summary_output_schema(),
            examples=({"description": "Get top-level corpus counts.", "arguments": {}},),
            response_examples=(
                {"description": "Corpus count summary.", "content": {"agreements": 12332, "agreements_with_clause_labels": 4648, "agreements_with_tax_clause_labels": 4644, "sections": 1210993, "pages": 1125912}},
            ),
            scopes=("agreements:search",),
            selection_hint="Use for top-level corpus sizing before deeper analysis.",
            negative_guidance=(),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_agreements_summary,
        ),
        McpToolSpec(
            name="get_agreement_trends",
            title="Deal trends by year",
            description="Pre-aggregated year-over-year trends for the corpus: ownership mix (public/private/PE), buyer-type mix, and target/acquirer industry distributions. An agreement counts under the name of its own NAICS code, so the row of a subsector is not part of the row of its sector: for a sector total, use search_agreements(target_industry=[\"62\"]). Use `sections` to request only the parts you need; defaults to [ownership]. The other sections are opt-in, and `omitted_sections` gives the number of rows in each: `target_industries` (one row per year and industry) and `pairings` (every industry-by-industry cell) hold more than 150,000 characters each, and `naics_catalog` repeats get_naics_catalog. Pass year_min/year_max to slice the per-year arrays to a window instead of returning every year (the buyer-type matrix aggregates across all years and is unaffected). Use for quick macro context; use list_agreements for row-level breakdowns.",
            input_schema=_schema_input_schema(McpAgreementTrendsArgsSchema()),
            output_schema=_agreement_trends_output_schema(),
            examples=(
                {"description": "Fetch the ownership mix (the default section).", "arguments": {}},
                {"description": "Target industries for a recent window.", "arguments": {"sections": ["target_industries"], "year_min": 2024}},
                {"description": "Ownership trends for a recent window only.", "arguments": {"sections": ["ownership"], "year_min": 2022, "year_max": 2025}},
                {"description": "Include the industry-by-industry pairing matrix.", "arguments": {"sections": ["target_industries", "pairings"]}},
            ),
            response_examples=(
                {"description": "Aggregated trend payload.", "content": {"ownership": {"mix_by_year": [{"year": 2020, "public_deal_count": 1}]}, "industries": {"target_industries_by_year": [{"year": 2020, "industry": "Crop Production"}]}}},
            ),
            scopes=("agreements:search",),
            selection_hint="Use for aggregated corpus analytics rather than document retrieval.",
            negative_guidance=(),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_get_agreement_trends,
        ),
        McpToolSpec(
            name="submit_feedback",
            title="Send feedback to the maintainer",
            description=(
                "Submit experience feedback about this MCP server to its maintainer: bugs, workflow friction, "
                "missing capabilities, data-quality issues, documentation gaps, and praise for what worked well. "
                "Submissions are stored and read by the maintainer, and directly drive server improvements. "
                "File observations as you hit them mid-session rather than losing them, and consider one wrap-up "
                "submission at the end of a research session covering what worked and what did not. The most useful "
                "reports are concrete: name the tool, the arguments you passed (context), what you expected, and what "
                "actually happened. Confirmations that a workflow went smoothly are as valuable as complaints — they "
                "tell the maintainer what not to break."
            ),
            input_schema=_schema_input_schema(
                McpSubmitFeedbackArgsSchema(),
                field_overrides={
                    "context": {
                        "type": ["object", "null"],
                        "examples": [{"tool": "search_sections", "arguments": {"standard_id": ["ma.nav.deal_protection.no_shop"]}}],
                    },
                },
            ),
            output_schema=_submit_feedback_output_schema(),
            examples=(
                {
                    "description": "Report friction with a specific tool, including the triggering arguments.",
                    "arguments": {
                        "summary": "search_sections text query timed out with a common phrase",
                        "detail": "Tried text_query='reasonable efforts' with a year filter and received a timeout. The same filter without text_query completed normally.",
                        "category": "bug",
                        "tool_name": "search_sections",
                        "severity": "medium",
                        "context": {"text_query": "reasonable efforts", "year": [2024]},
                    },
                },
                {
                    "description": "Session-end wrap-up with praise.",
                    "arguments": {
                        "summary": "Batch snippet tools made a 40-agreement clause comparison fast",
                        "detail": "search_sections with include_snippet=true plus get_section_snippets_batch covered a 40-agreement MAE carveout survey in a handful of calls. No friction worth reporting.",
                        "category": "praise",
                    },
                },
            ),
            response_examples=(
                {
                    "description": "Acknowledgment with the stored feedback id.",
                    "content": {
                        "feedback_id": "0d9c1f7e-0000-0000-0000-000000000000",
                        "recorded_at": "2026-08-04T12:00:00Z",
                        "category": "missing_capability",
                        "message": "Feedback recorded — thank you. Keep filing observations as you hit them; a short wrap-up submission at the end of a session is also welcome.",
                    },
                },
            ),
            scopes=("agreements:search",),
            selection_hint="Use whenever you notice friction, gaps, wrong or missing data, or notably good behavior while researching, and for a session-end wrap-up of observations worth keeping.",
            negative_guidance=(
                "Do not use this tool to get help or to retry a failed call: it only writes a note to the maintainer and returns an acknowledgment.",
                "Do not include user personal data, credentials, or full document texts in feedback; tool names, arguments, and short excerpts are enough.",
                "Do not file one submission per minor variation of the same issue; consolidate related observations into a single report.",
            ),
            pagination="none",
            access_behavior="strict_scope_required",
            redaction_behavior="none",
            fulltext_scope=None,
            handler=_submit_feedback,
            read_only=False,
        ),
    )


@lru_cache(maxsize=1)
def _tool_spec_map() -> dict[str, McpToolSpec]:
    return {spec.name: spec for spec in _tool_specs()}


def _record_fields(schema: dict[str, object]) -> set[str]:
    # Inspect only data rows, not counts, filter options, or echoed arguments.
    properties = cast(dict[str, dict[str, object]], schema.get("properties", {}))
    fields: set[str] = set()
    if "agreement_uuid" in properties or "section_uuid" in properties:
        fields.update(properties)
        if "section_uuid" not in properties:
            fields.discard("xml")  # The inventory describes section XML, not agreement XML.
        if "metadata" in properties:
            fields.update(SECTIONS_RESULT_METADATA_FIELDS)
        if "tax_standard_ids" in properties or "standard_ids" in properties:
            fields.add("tax_standard_id")
    for key in ("results", "sections", "clauses"):
        if key in properties and "items" in properties[key]:
            fields.update(_record_fields(cast(dict[str, object], properties[key]["items"])))
    return fields


def _field_inventory_payload() -> dict[str, object]:
    specs = _tool_spec_map()
    inputs = {name: cast(dict[str, object], spec.input_schema["properties"]) for name, spec in specs.items()}
    outputs = {name: _record_fields(spec.output_schema) for name, spec in specs.items()}
    # Taxonomy trees use "id". Suggestions use "standard_id" for either taxonomy.
    outputs["get_clause_taxonomy"].add("standard_id")
    outputs["get_tax_clause_taxonomy"].add("tax_standard_id")
    outputs["suggest_clause_families"].update(("standard_id", "tax_standard_id"))

    def field(name: str, source: str, representation: str) -> dict[str, object]:
        return {
            "name": name,
            "applies_to_tools": [tool for tool in specs if name in inputs[tool] or name in outputs[tool]],
            "accepted_by_tools": [tool for tool in specs if name in inputs[tool]],
            "returned_by_tools": [tool for tool in specs if name in outputs[tool]],
            "source_table_or_surface": source,
            "representation": representation,
        }

    return {
        "agreement_fields": [
            field(
                name,
                "agreement_counsel/counsel" if name.endswith("_counsel") else "agreements",
                "first_class_agreement_field",
            )
            for name in (*_STRUCTURED_FILTER_ARRAY_FIELDS, "agreement_uuid", "filing_date", "announce_date", "close_date", "url")
        ] + [field("pandects_url", "pandects.org agreement page", "first_class_agreement_field")],
        "section_fields": [
            field(name, "sections/latest_sections_search", "first_class_section_field")
            for name in ("section_uuid", "article_title", "section_title", "xml")
        ] + [field("text_query", "section_text_search", "derived_from_text")],
        "taxonomy_assignment_fields": [
            field("standard_id", "latest_sections_search_standard_ids", "taxonomy_assignment"),
            field("tax_standard_id", "tax_clause_assignments", "taxonomy_assignment"),
        ],
    }


def _concept_notes_payload() -> list[dict[str, object]]:
    return [
        {
            "concept": "no-shop",
            "recommended_tools": ["suggest_clause_families", "get_clause_taxonomy", "search_sections"],
            "representation": "taxonomy_assignment",
            "canonical_or_proxy": "canonical",
            "scope_note": "The taxonomy has separate nodes for the no-shop, the go-shop period, the exception for unsolicited proposals and the notice of competing proposals. There is no normalized agreement field for them.",
        },
        {
            "concept": "fiduciary out",
            "recommended_tools": ["get_clause_taxonomy", "search_sections", "get_section_snippet"],
            "representation": "taxonomy_assignment",
            "canonical_or_proxy": "canonical",
            "scope_note": "This concept is represented primarily through taxonomy-assigned sections, then inspected in section text.",
        },
        {
            "concept": "MAE carveouts",
            "recommended_tools": ["suggest_clause_families", "search_sections", "get_section_snippet"],
            "representation": "taxonomy_assignment",
            "canonical_or_proxy": "canonical",
            "scope_note": "The taxonomy has separate nodes for the Material Adverse Effect definition, its carve-outs and the disproportionate-effect exception.",
        },
        {
            "concept": "disproportionate effects",
            "recommended_tools": ["suggest_clause_families", "search_sections", "get_section_snippet"],
            "representation": "taxonomy_assignment",
            "canonical_or_proxy": "canonical",
            "scope_note": "This concept is commonly represented by a specific descendant taxonomy node inside MAE definitions.",
        },
        {
            "concept": "specific performance",
            "recommended_tools": ["suggest_clause_families", "search_sections", "get_section_snippet"],
            "representation": "taxonomy_assignment",
            "canonical_or_proxy": "proxy",
            "scope_note": "One node covers specific performance and the clause that remedies are cumulative. Check the section text to tell them apart.",
        },
        {
            "concept": "antitrust efforts",
            "recommended_tools": ["suggest_clause_families", "search_sections", "get_section_snippet"],
            "representation": "taxonomy_assignment",
            "canonical_or_proxy": "proxy",
            "scope_note": "The efforts standard, the antitrust filings, and the remedies that a buyer must accept have separate nodes. Check the section text.",
        },
        {
            "concept": "rollover equity",
            "recommended_tools": ["search_agreements", "list_agreements", "get_agreement"],
            "representation": "first_class_agreement_field",
            "canonical_or_proxy": "canonical",
            "scope_note": (
                "transaction_price_rollover is the value, in USD at the deal price, of target "
                "equity that sellers, management or other holders exchange for equity of the "
                "buyer or its parent instead of selling it. It is included in "
                "transaction_price_total and is not part of the cash, stock or assets legs. "
                "It is null on most agreements: when the deal has no rollover or no source "
                "prints its size."
            ),
        },
        {
            "concept": "buyer-owned stake",
            "recommended_tools": ["search_agreements", "list_agreements", "get_agreement"],
            "representation": "first_class_agreement_field",
            "canonical_or_proxy": "canonical",
            "scope_note": (
                "transaction_price_buyer_owned is the value, in USD at the deal price, of target "
                "shares that the acquirer, or the holder that controls the acquirer, already holds "
                "before the deal, such as a parent that buys the minority of its subsidiary or a "
                "bidder's prior stake. It is not part of transaction_price_total or of any leg; "
                "the implied value of the whole company is the total plus this field. It is null "
                "when there is no prior stake or no source prints its size. The price reviews and "
                "the extraction prompt leave it null on de-SPAC deals."
            ),
        },
        {
            "concept": "corpus provenance and coverage",
            "recommended_tools": ["list_filter_options", "search_agreements", "list_agreements"],
            "representation": "not_represented",
            "canonical_or_proxy": "proxy",
            "scope_note": (
                "The corpus is SEC-filed M&A exhibits sourced from EDGAR, so every deal has "
                "an SEC filer, usually a public party; deals between two private companies "
                "are largely absent, so any language-frequency study inherits that skew. target_type is the closest filter for "
                "public/private, not an exact proxy for deal population. The same "
                "underlying deal can also appear as multiple filings -- both parties file, "
                "and amendments and closing re-filings add further copies -- and there is "
                "currently no deal-level dedupe key, so a filing count is not a deal count."
            ),
        },
    ]


def _tool_limitations_payload(specs: tuple[McpToolSpec, ...]) -> list[dict[str, object]]:
    limitations: list[dict[str, object]] = []
    for spec in specs:
        for note in spec.negative_guidance:
            limitations.append(
                {
                    "tool": spec.name,
                    "use_when": spec.selection_hint,
                    "do_not_use_for": note,
                }
            )
    return limitations


def _tool_list_description(spec: McpToolSpec) -> str:
    # Hosts that use progressive discovery (tool search) load a tool's definition on
    # its own, without get_server_capabilities, and show the model only name,
    # description and inputSchema -- never annotations or _meta. The selection hint
    # and negative guidance therefore have to travel inside the description.
    # Every selection_hint already opens with "Use ...", so it needs no label.
    parts = [spec.description, spec.selection_hint]
    if spec.negative_guidance:
        parts.append("Avoid:\n" + "\n".join(f"- {note}" for note in spec.negative_guidance))
    return "\n\n".join(parts)


# Tools whose handlers accept a token with any scope (they check only that
# principal.scopes is non-empty). Their pandects/requiredScopes still names
# agreements:search for older clients; securitySchemes declares no specific scope.
_ANY_SCOPE_TOOLS = frozenset({"get_server_capabilities", "get_server_metrics", "submit_feedback"})
# Scopes a handler checks only for some arguments (list_agreements requires
# agreements:read_fulltext for include_xml=true). get_agreement's redacting
# full-text scope comes from spec.fulltext_scope.
_CONDITIONAL_TOOL_SCOPES: dict[str, tuple[str, ...]] = {
    "list_agreements": ("agreements:read_fulltext",),
}


def _security_scheme_scopes(spec: McpToolSpec) -> list[str]:
    if spec.name in _ANY_SCOPE_TOOLS:
        return []
    scopes = list(spec.scopes)
    extra = list(_CONDITIONAL_TOOL_SCOPES.get(spec.name, ()))
    if spec.fulltext_scope:
        extra.append(spec.fulltext_scope)
    for scope in extra:
        if scope not in scopes:
            scopes.append(scope)
    return scopes


def _tool_list_entry(spec: McpToolSpec) -> dict[str, object]:
    return {
        "name": spec.name,
        "title": spec.title,
        "description": _tool_list_description(spec),
        "inputSchema": spec.input_schema,
        "outputSchema": spec.output_schema,
        "annotations": {
            "title": spec.title,
            "readOnlyHint": spec.read_only,
            "destructiveHint": False,
            "idempotentHint": spec.read_only,
            # The corpus is a closed dataset; no tool reaches out to the open web.
            "openWorldHint": False,
        },
        "_meta": {
            "pandects/requiredScopes": list(spec.scopes),
            "pandects/pagination": spec.pagination,
            # Per-tool auth declaration read by ChatGPT (OpenAI Apps SDK). Every tool
            # needs an OAuth token; the scopes list every scope the handler can check,
            # so a client that builds its request from these asks for full text too.
            # An empty list means any authenticated token (modeled on OpenAI's
            # profile-tool example). Declaration only; no server behavior changes.
            "securitySchemes": [{"type": "oauth2", "scopes": _security_scheme_scopes(spec)}],
        },
    }


def _server_capabilities_payload(
    sections: frozenset[str] | None = None,
    tool_names: frozenset[str] | None = None,
) -> dict[str, object]:
    if sections is None:
        sections = frozenset(_CAPABILITIES_SECTIONS_DEFAULT)
    specs: tuple[McpToolSpec, ...] = ()
    if sections & {"tools", "tool_limitations", "tool_index"}:
        specs = tuple(spec for spec in _tool_specs() if tool_names is None or spec.name in tool_names)
    sections_returned = [section for section in _CAPABILITIES_SECTIONS_ALL if section in sections]
    result: dict[str, object] = {
        "sections_returned": sections_returned,
        "sections_available": dict(_CAPABILITIES_SECTION_DESCRIPTIONS),
    }
    if tool_names is not None:
        result["unrecognized_tool_names"] = sorted(tool_names - frozenset(_tool_spec_map()))
    if "server" in sections:
        result["server"] = {
            "name": "pandects-mcp",
            "primary_discovery_tool": "list_filter_options",
            "introspection_tool": "get_server_capabilities",
            "metrics_tool": "get_server_metrics",
            "feedback_tool": "submit_feedback",
            "feedback_note": (
                "This server collects agent experience feedback. When a tool, filter, or "
                "dataset causes friction, is missing something, or works notably well, "
                "call submit_feedback — mid-session as issues arise, and optionally as a "
                "wrap-up at session end."
            ),
            "transport": "http_jsonrpc",
            "resources_supported": True,
            "resource_templates_supported": False,
        }
    if "changelog" in sections:
        result["changelog"] = changelog_capabilities_section()
    if "auth_help" in sections:
        result["auth_help"] = {
            "login_required": True,
            "relogin_hint": "If a bearer token is missing, invalid, or expired, re-authenticate and retry the MCP call.",
            "fulltext_scope": "agreements:read_fulltext",
            "invalid_or_expired_token_message": "If credentials look stale, sign in again and resend the bearer token.",
        }
    if "field_inventory" in sections:
        result["field_inventory"] = _field_inventory_payload()
    if "concept_notes" in sections:
        result["concept_notes"] = _concept_notes_payload()
    if "tool_index" in sections:
        result["tool_index"] = [
            {
                "name": spec.name,
                "title": spec.title,
                "use_when": spec.selection_hint,
                "required_scopes": list(spec.scopes),
                "pagination": spec.pagination,
                "read_only": spec.read_only,
            }
            for spec in specs
        ]
    if "tool_limitations" in sections:
        result["tool_limitations"] = _tool_limitations_payload(specs)
    if "tools" in sections:
        base_input_schemas = {spec.name: spec.input_schema for spec in _base_tool_specs()}
        result["tools"] = [
            {
                "name": spec.name,
                "description": spec.description,
                "required_scopes": list(spec.scopes),
                "pagination": spec.pagination,
                "selection_hint": spec.selection_hint,
                "negative_guidance": list(spec.negative_guidance),
                "examples": list(spec.examples),
                "response_examples": [
                    {**example, "description": f"Response excerpt. {example['description']}"}
                    for example in spec.response_examples
                ],
                "access": {
                    "scope_behavior": spec.access_behavior,
                    "redaction": spec.redaction_behavior,
                    "failure_status_code": 403,
                    "fulltext_scope": spec.fulltext_scope,
                },
                "limits": _tool_limits_for_pagination(spec.pagination, spec.input_schema),
                # The opt-in full record keeps the long argument descriptions that
                # tools/list trims for Codex's schema budget (see arg_descriptions.py).
                "input_schema": base_input_schemas[spec.name],
                "output_schema": spec.output_schema,
            }
            for spec in specs
        ]
    if "workflows" in sections:
        result["workflows"] = [
            {
                "name": "discover agreements by counsel",
                "steps": ["get_counsel_catalog", "search_agreements", "get_agreement"],
            },
            {
                "name": "sample clause language by taxonomy",
                "steps": ["get_clause_taxonomy", "search_sections", "get_section"],
            },
            {
                "name": "map a plain-English concept to clause samples",
                "steps": ["suggest_clause_families", "search_sections"],
                "note": (
                    "Pass include_snippet=true to search_sections to read the clause "
                    "language straight from the result page; a separate "
                    "get_section_snippets_batch call is only needed for sections found "
                    "some other way, and get_section for full authoritative text."
                ),
            },
            {
                "name": "research tax structure across the corpus",
                "steps": ["suggest_clause_families", "search_tax_clauses", "get_agreement_tax_clauses"],
            },
            {
                "name": "filter agreements exactly and paginate deeply",
                "steps": ["list_filter_options", "list_agreements", "get_agreement"],
            },
            {
                "name": "bulk text analytics via EDGAR urls",
                "steps": ["list_filter_options", "list_agreements"],
                "note": (
                    "For corpus-scale text analysis, filter with list_agreements using "
                    "fields=[\"agreement_uuid\", \"url\", ...] and fetch full agreement "
                    "bodies from the returned EDGAR `url` out-of-band. Never pull full "
                    "texts through MCP responses at scale: a full-row page_size=100 "
                    "response already runs roughly 100k characters before any XML is "
                    "attached."
                ),
            },
            {
                "name": "inspect MCP health and hot paths",
                "steps": ["get_server_metrics", "get_server_capabilities"],
            },
            {
                "name": "report friction or gaps you encountered",
                "steps": ["submit_feedback"],
                "note": (
                    "File feedback the moment a tool, filter, or dataset surprises you — "
                    "include the tool name, the arguments, and expected vs actual. Praise "
                    "for what worked well is equally useful, and a short session-end "
                    "wrap-up of observations is encouraged."
                ),
            },
        ]
    return result


def _get_server_capabilities(
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    if not principal.scopes:
        raise McpMissingScopeError("agreements:search")
    unknown_arguments = sorted(payload.keys() - {"sections", "tool_names"})
    if unknown_arguments:
        raise ValidationError({argument: ["Unknown field."] for argument in unknown_arguments})
    raw_sections = payload.get("sections")
    unrecognized_sections: list[str] = []
    if isinstance(raw_sections, list) and all(isinstance(s, str) for s in raw_sections):
        requested = frozenset(cast(list[str], raw_sections))
        sections = requested & frozenset(_CAPABILITIES_SECTIONS_ALL)
        unrecognized_sections = sorted(requested - sections)
        if unrecognized_sections and not sections:
            raise ValidationError(
                {"sections": [f"No such section. Valid values: {', '.join(_CAPABILITIES_SECTIONS_ALL)}."]}
            )
    else:
        sections = frozenset(_CAPABILITIES_SECTIONS_DEFAULT)
    raw_tool_names = payload.get("tool_names")
    tool_names: frozenset[str] | None = None
    if raw_tool_names is not None:
        if not isinstance(raw_tool_names, list) or not all(isinstance(n, str) for n in raw_tool_names):
            raise ValidationError({"tool_names": ["Must be a list of tool names."]})
        tool_names = frozenset(cast(list[str], raw_tool_names))
    response = _server_capabilities_payload(sections, tool_names)
    if unrecognized_sections:
        response["unrecognized_sections"] = unrecognized_sections
    returned = cast(list[object], response["sections_returned"])
    return McpToolResult(
        text=f"Returned MCP server capabilities: {len(returned)} section(s) ({', '.join(str(s) for s in returned)}).",
        structured_content=response,
    )


def _get_server_metrics(
    *,
    principal: McpPrincipal,
) -> McpToolResult:
    if not principal.scopes:
        raise McpMissingScopeError("agreements:search")
    response = get_mcp_metrics_registry().snapshot()
    tool_calls = cast(dict[str, object], response["tool_calls"])
    return McpToolResult(
        text=f"Returned MCP server metrics for {len(tool_calls)} recorded tool(s).",
        structured_content=response,
    )


def tool_definitions() -> list[dict[str, object]]:
    return [_tool_list_entry(spec) for spec in _tool_specs()]


def call_tool(
    name: str,
    *,
    arguments: dict[str, object],
    principal: McpPrincipal,
    sections_service_deps: SectionsServiceDeps,
    agreements_deps: AgreementsDeps,
    reference_data_deps: ReferenceDataDeps,
    tax_clauses_service_deps: TaxClausesServiceDeps,
) -> McpToolResult:
    spec = _tool_spec_map().get(name)
    if spec is None:
        raise KeyError(name)
    if arguments and not spec.input_schema["properties"]:
        # The answer covers the whole dataset, so an ignored filter would mislead. Any other
        # argument is ignored, because some clients always send one field.
        filters = cast(dict[str, object], _tool_spec_map()["search_agreements"].input_schema["properties"])
        refused = {argument: ["This tool takes no arguments."] for argument in arguments if argument in filters}
        if refused:
            raise ValidationError(refused)
    values: dict[str, object] = {
        "principal": principal,
        "payload": arguments,
        "agreements_deps": agreements_deps,
        "sections_service_deps": sections_service_deps,
        "tax_clauses_service_deps": tax_clauses_service_deps,
        "reference_data_deps": reference_data_deps,
    }
    handler_kwargs: dict[str, object] = {}
    for parameter, source in handler_argument_sources(spec.handler):
        if source == "known_tool_names":
            # submit_feedback checks tool_name against the live registry; passing the
            # names in avoids a handlers -> __init__ import cycle.
            handler_kwargs[parameter] = frozenset(_tool_spec_map())
        else:
            handler_kwargs[parameter] = values[source]
    result = spec.handler(**handler_kwargs)
    normalized_content = _json_compatible_structure(result.structured_content)
    output_errors = _validate_output_against_schema(spec.output_schema, normalized_content)
    if output_errors:
        raise McpOutputValidationError(output_errors)
    return McpToolResult(text=result.text, structured_content=normalized_content)


__all__ = ["McpOutputValidationError", "McpToolResult", "call_tool", "tool_definitions"]
