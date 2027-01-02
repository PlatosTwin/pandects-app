from __future__ import annotations

from typing import cast

from backend.core.pagination import AUTHENTICATED_MAX_PAGE_SIZE, DEFAULT_PAGE_SIZE
from backend.mcp.tools.constants import (
    _CLAUSE_CONFIDENCE_VALUES,
    _CLAUSE_COVERAGE_VALUES,
    _CLAUSE_FIT_VALUES,
    _COUNT_METHOD_VALUES,
    _FEEDBACK_CATEGORY_VALUES,
    _TAX_EXTRACTION_STATUS_VALUES,
    _COUNT_RELIABILITY_VALUES,
    _FIELD_REPRESENTATION_VALUES,
    _FILTER_OPTIONS_FIELDS,
    _TAXONOMY_MATCH_MODE_VALUES,
)
from backend.mcp.tools.schema_utils import (
    _array_of,
    _object_schema,
    _pagination_response_properties,
)
from backend.schemas.labels import pe_flag_description


def _empty_schema() -> dict[str, object]:
    return {"type": "object", "properties": {}, "additionalProperties": False}


def _filing_url_schema() -> dict[str, object]:
    return {
        "type": ["string", "null"],
        "description": "The SEC filing on EDGAR. For the page on pandects.org, see pandects_url.",
    }


def _pandects_url_schema(*, opens_at_section: bool = False) -> dict[str, object]:
    return {
        "type": ["string", "null"],
        "description": (
            "Page on pandects.org that opens the agreement at this section."
            if opens_at_section
            else "Page on pandects.org for this agreement."
        ) + " A link to give the user. The SEC filing is a separate link.",
    }


def _outline_pandects_url_schema() -> dict[str, object]:
    return {
        "type": ["string", "null"],
        "description": (
            "Page on pandects.org for this agreement. To link to one of the sections "
            "below, append ?focusSectionUuid=<section_uuid>."
        ),
    }


def _access_schema() -> dict[str, object]:
    return _object_schema(
        {
            "tier": {"type": "string"},
            "message": {"type": ["string", "null"]},
        },
        required=["tier", "message"],
        additional_properties=False,
    )


def _dump_version_schema() -> dict[str, object]:
    return _object_schema(
        {"hash": {"type": "string"}, "dump_ts": {"type": "string"}},
        required=["hash", "dump_ts"],
        additional_properties=False,
    )


def _agreement_search_result_schema() -> dict[str, object]:
    return _object_schema(
        {
            "agreement_uuid": {"type": "string"},
            "year": {"type": ["integer", "null"]},
            "target": {"type": ["string", "null"]},
            "acquirer": {"type": ["string", "null"]},
            "filing_date": {"type": ["string", "null"]},
            "url": _filing_url_schema(),
            "pandects_url": _pandects_url_schema(),
            "verified": {
                "type": "boolean",
                "description": (
                    "Metadata human-verification flag: true when the agreement's "
                    "deal metadata has been reviewed and confirmed by hand, independent "
                    "of the automated XML-structure verifier run during ingestion. "
                    "Gated agreements only appear in results when this is true; "
                    "ungated agreements can appear with either value."
                ),
            },
            # The next two are present with sort_by=value, or when `fields` asks for them.
            "transaction_price_total": {"type": ["number", "null"]},
            "deal_status": {"type": ["string", "null"]},
            "section_count": {"type": ["integer", "null"]},
            "target_counsel": _array_of({"type": "string"}),
            "acquirer_counsel": _array_of({"type": "string"}),
        },
        # Only agreement_uuid is guaranteed: the `fields` projection parameter can trim
        # a row to any subset of keys.
        required=["agreement_uuid"],
    )


def _agreement_metadata_properties() -> dict[str, object]:
    return {
        "agreement_uuid": {"type": "string"},
        "year": {"type": ["integer", "null"]},
        "target": {"type": ["string", "null"]},
        "acquirer": {"type": ["string", "null"]},
        "filing_date": {"type": ["string", "null"]},
        "prob_filing": {"type": ["number", "null"]},
        "filing_company_name": {"type": ["string", "null"]},
        "filing_company_cik": {"type": ["string", "null"]},
        "form_type": {"type": ["string", "null"]},
        "exhibit_type": {"type": ["string", "null"]},
        "transaction_price_total": {"type": ["number", "null"]},
        "transaction_price_stock": {"type": ["number", "null"]},
        "transaction_price_cash": {"type": ["number", "null"]},
        "transaction_price_assets": {"type": ["number", "null"]},
        "transaction_price_rollover": {"type": ["number", "null"]},
        "transaction_price_buyer_owned": {"type": ["number", "null"]},
        "transaction_consideration": {"type": ["string", "null"]},
        "target_type": {"type": ["string", "null"]},
        "acquirer_type": {"type": ["string", "null"]},
        "target_industry": {"type": ["string", "null"]},
        "acquirer_industry": {"type": ["string", "null"]},
        "target_industry_label": {"type": ["string", "null"]},
        "acquirer_industry_label": {"type": ["string", "null"]},
        "announce_date": {"type": ["string", "null"]},
        "close_date": {"type": ["string", "null"]},
        "deal_status": {"type": ["string", "null"]},
        "attitude": {"type": ["string", "null"]},
        "deal_type": {"type": ["string", "null"]},
        "purpose": {"type": ["string", "null"]},
        "target_pe": {"type": ["integer", "null"], "description": pe_flag_description("target")},
        "acquirer_pe": {"type": ["integer", "null"], "description": pe_flag_description("acquirer")},
        "url": _filing_url_schema(),
        "pandects_url": _pandects_url_schema(),
        "target_counsel": _array_of({"type": "string"}),
        "acquirer_counsel": _array_of({"type": "string"}),
    }


def _agreement_list_result_schema(*, include_xml: bool = False) -> dict[str, object]:
    properties = _agreement_metadata_properties()
    properties["section_count"] = {"type": ["integer", "null"]}
    if include_xml:
        properties["xml"] = {"type": ["string", "null"]}
    # Only agreement_uuid is required: the `fields` projection parameter can trim a row
    # down to an arbitrary subset, so no other key is guaranteed present. When a row is
    # not projected, every field (including the two industry labels) is always emitted,
    # null rather than omitted when the underlying code is absent or undecodable.
    return _object_schema(properties, required=["agreement_uuid"])


def _section_result_schema() -> dict[str, object]:
    return _object_schema(
        {
            "agreement_uuid": {"type": ["string", "null"]},
            "section_uuid": {"type": "string"},
            "pandects_url": _pandects_url_schema(opens_at_section=True),
            "standard_id": _array_of({"type": "string"}),
            "xml": {"type": ["string", "null"]},
            "article_title": {"type": ["string", "null"]},
            "section_title": {"type": ["string", "null"]},
            "acquirer": {"type": ["string", "null"]},
            "target": {"type": ["string", "null"]},
            "year": {"type": ["integer", "null"]},
            "filing_date": {"type": ["string", "null"]},
            "transaction_price_total": {"type": ["number", "null"]},
            "verified": {"type": "boolean"},
            "metadata": {"type": "object", "additionalProperties": True},
            # Present only when include_snippet is requested.
            "snippet": {"type": "string"},
            "matched_terms": _array_of({"type": "string"}),
            "source_length": {"type": "integer"},
            "monetary_values": _array_of({"type": "string"}),
            "monetary_values_truncated": {"type": "boolean"},
        },
        required=["section_uuid", "standard_id", "verified"],
    )


def _list_section_result_schema() -> dict[str, object]:
    return _object_schema(
        {
            "agreement_uuid": {"type": ["string", "null"]},
            "section_uuid": {"type": "string"},
            "standard_id": _array_of({"type": "string"}),
            "article_title": {"type": ["string", "null"]},
            "section_title": {"type": ["string", "null"]},
            "target": {"type": ["string", "null"]},
            "acquirer": {"type": ["string", "null"]},
            "year": {"type": ["integer", "null"]},
            "verified": {"type": "boolean"},
        },
        required=["section_uuid", "verified"],
    )


def _count_metadata_schema() -> dict[str, object]:
    return _object_schema(
        {
            "mode": {"type": "string", "enum": ["exact", "estimated"]},
            "method": {"type": "string", "enum": list(_COUNT_METHOD_VALUES)},
            "planning_reliability": {"type": "string", "enum": list(_COUNT_RELIABILITY_VALUES)},
            "exact_count_requested": {"type": "boolean"},
        },
        required=["mode", "method", "planning_reliability", "exact_count_requested"],
        additional_properties=False,
    )


def _interpretation_filter_schema() -> dict[str, object]:
    return _object_schema(
        {
            "field": {"type": "string"},
            "representation": {"type": "string", "enum": list(_FIELD_REPRESENTATION_VALUES)},
            "match_kind": {"type": "string"},
        },
        required=["field", "representation", "match_kind"],
        additional_properties=False,
    )


def _taxonomy_filter_schema() -> dict[str, object]:
    return _object_schema(
        {
            "standard_id": {"type": "string"},
            "match_mode": {"type": "string", "enum": list(_TAXONOMY_MATCH_MODE_VALUES)},
        },
        required=["standard_id", "match_mode"],
        additional_properties=False,
    )


def _interpretation_schema() -> dict[str, object]:
    return _object_schema(
        {
            "applied_filters": _array_of(_interpretation_filter_schema()),
            "taxonomy_filters": _array_of(_taxonomy_filter_schema()),
            "unrecognized_standard_ids": _array_of({"type": "string"}),
            "heuristics_used": _array_of({"type": "string"}),
            "notes": _array_of({"type": "string"}),
        },
        required=["applied_filters", "taxonomy_filters", "heuristics_used", "notes"],
        additional_properties=False,
    )


def _dropped_filter_interpretation_schema(*, id_field: str) -> dict[str, object]:
    """Interpretation block for tools that only report silently-dropped taxonomy ids.

    Present only when ids were dropped, so its absence means every id was applied.
    """
    return _object_schema(
        {
            id_field: _array_of({"type": "string"}),
            "notes": _array_of({"type": "string"}),
        },
        required=[id_field, "notes"],
        additional_properties=False,
    )


def _taxonomy_filter_interpretation_schema(*, id_field: str) -> dict[str, object]:
    """Interpretation block of a search that a taxonomy filter narrows.

    Present on every filtered call, because the notes state what the labels cover. The
    notes of a search also name filter values that match nothing.
    ``id_field`` is present only when ids were dropped.
    """
    return _object_schema(
        {
            id_field: _array_of({"type": "string"}),
            "notes": _array_of({"type": "string"}),
        },
        required=["notes"],
        additional_properties=False,
    )


def _search_agreements_output_schema() -> dict[str, object]:
    properties = _pagination_response_properties()
    properties.update(
        {
            "returned_count": {"type": "integer"},
            "labeled_agreement_count": {
                "type": "integer",
                "description": (
                    "With standard_id: the agreements with clause-family labels that match all the other "
                    "filters. total_count divided by it says how often the clause appears."
                ),
            },
            "results": _array_of(_agreement_search_result_schema()),
            "dump_version": _dump_version_schema(),
            "count_metadata": _count_metadata_schema(),
            "interpretation": _interpretation_schema(),
        }
    )
    return _object_schema(
        properties,
        required=[
            "results",
            "returned_count",
            "count_metadata",
            "interpretation",
            "page",
            "page_size",
            "total_count",
            "total_pages",
            "has_next",
            "has_prev",
            "total_count_is_approximate",
        ],
    )


def _search_sections_output_schema() -> dict[str, object]:
    properties = _pagination_response_properties()
    properties.update(
        {
            "results": _array_of(_section_result_schema()),
            "dump_version": _dump_version_schema(),
            "page_unique_agreement_count": {
                "type": "integer",
                "description": "Distinct agreements represented on this result page only.",
            },
            "total_agreement_count": {
                "type": "integer",
                "description": (
                    "Exact distinct agreements across the complete filtered result set. "
                    "Present only when count_mode=exact."
                ),
            },
            # Present on every response that returned taxonomy-tagged sections, so a
            # client does not need get_clause_taxonomy for their labels.
            "standard_id_labels": {"type": "object", "additionalProperties": {"type": "string"}},
            "access": _access_schema(),
            "count_metadata": _count_metadata_schema(),
            "interpretation": _interpretation_schema(),
        }
    )
    return _object_schema(
        properties,
        required=[
            "results",
            "access",
            "count_metadata",
            "interpretation",
            "page",
            "page_size",
            "total_count",
            "total_pages",
            "has_next",
            "has_prev",
            "total_count_is_approximate",
        ],
    )


def _list_agreements_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "results": _array_of(_agreement_list_result_schema()),
            "dump_version": _dump_version_schema(),
            "access": _access_schema(),
            "page_size": {"type": "integer"},
            "returned_count": {"type": "integer"},
            "has_next": {"type": "boolean"},
            "next_cursor": {"type": ["string", "null"]},
            "interpretation": _taxonomy_filter_interpretation_schema(
                id_field="unrecognized_standard_ids"
            ),
        },
        required=["results", "access", "page_size", "returned_count", "has_next", "next_cursor"],
    )


def _list_agreement_sections_output_schema() -> dict[str, object]:
    properties = _pagination_response_properties()
    properties.update(
        {
            "agreement_uuid": {"type": "string"},
            "pandects_url": _outline_pandects_url_schema(),
            "total_agreement_sections": {"type": "integer"},
            "results": _array_of(_list_section_result_schema()),
            "returned_count": {"type": "integer"},
            "interpretation": _taxonomy_filter_interpretation_schema(
                id_field="unrecognized_standard_ids"
            ),
        }
    )
    return _object_schema(
        properties,
        required=["agreement_uuid", "total_agreement_sections", "results", "returned_count", "page", "page_size", "total_count", "total_pages", "has_next", "has_prev", "total_count_is_approximate"],
    )


def _batch_agreement_sections_output_schema() -> dict[str, object]:
    per_agreement_schema = _object_schema(
        {
            "agreement_uuid": {"type": "string"},
            "pandects_url": _outline_pandects_url_schema(),
            "total_agreement_sections": {"type": "integer"},
            "sections": _array_of(_list_section_result_schema()),
            "section_count": {"type": "integer"},
            "matched_section_count": {"type": "integer"},
            "sections_truncated": {"type": "boolean"},
        },
        required=[
            "agreement_uuid",
            "total_agreement_sections",
            "sections",
            "section_count",
            "matched_section_count",
            "sections_truncated",
        ],
    )
    return _object_schema(
        {
            "results": _array_of(per_agreement_schema),
            "returned_agreement_count": {"type": "integer"},
            "total_section_count": {"type": "integer"},
            "unresolved_agreement_uuids": _array_of({"type": "string"}),
            "interpretation": _object_schema(
                {
                    "unresolved_agreement_uuids": _array_of({"type": "string"}),
                    "unrecognized_standard_ids": _array_of({"type": "string"}),
                    "notes": _array_of({"type": "string"}),
                },
                required=["notes"],
                additional_properties=False,
            ),
        },
        required=["results", "returned_agreement_count", "total_section_count"],
    )


def _batch_section_snippet_output_schema() -> dict[str, object]:
    item_schema = _object_schema(
        {
            "agreement_uuid": {"type": ["string", "null"]},
            "section_uuid": {"type": "string"},
            "pandects_url": _pandects_url_schema(opens_at_section=True),
            "standard_id": _array_of({"type": "string"}),
            "article_title": {"type": ["string", "null"]},
            "section_title": {"type": ["string", "null"]},
            "snippet": {"type": "string"},
            "matched_terms": _array_of({"type": "string"}),
            "source_length": {"type": "integer"},
            "monetary_values": _array_of({"type": "string"}),
            "monetary_values_truncated": {"type": "boolean"},
        },
        required=["agreement_uuid", "section_uuid", "standard_id", "article_title", "section_title", "snippet", "matched_terms", "source_length", "monetary_values"],
        additional_properties=False,
    )
    return _object_schema(
        {
            "results": _array_of(item_schema),
            "returned_count": {"type": "integer"},
            "unresolved_section_uuids": _array_of({"type": "string"}),
            "interpretation": _dropped_filter_interpretation_schema(
                id_field="unresolved_section_uuids"
            ),
        },
        required=["results", "returned_count"],
        additional_properties=False,
    )


def _batch_sections_output_schema() -> dict[str, object]:
    item_schema = _object_schema(
        {
            "agreement_uuid": {"type": ["string", "null"]},
            "section_uuid": {"type": "string"},
            "pandects_url": _pandects_url_schema(opens_at_section=True),
            "standard_id": _array_of({"type": "string"}),
            "article_title": {"type": ["string", "null"]},
            "section_title": {"type": ["string", "null"]},
            "xml": {"type": ["string", "null"]},
            "xml_truncated": {"type": "boolean"},
            "target": {"type": ["string", "null"]},
            "acquirer": {"type": ["string", "null"]},
            "year": {"type": ["integer", "null"]},
            "filing_date": {"type": ["string", "null"]},
            "transaction_price_total": {"type": ["number", "null"]},
            "monetary_values": _array_of({"type": "string"}),
            "monetary_values_truncated": {"type": "boolean"},
        },
        required=["section_uuid", "standard_id", "xml_truncated", "monetary_values"],
        additional_properties=False,
    )
    return _object_schema(
        {
            "results": _array_of(item_schema),
            "returned_count": {"type": "integer"},
            "unresolved_section_uuids": _array_of({"type": "string"}),
            "interpretation": _dropped_filter_interpretation_schema(
                id_field="unresolved_section_uuids"
            ),
        },
        required=["results", "returned_count"],
        additional_properties=False,
    )


def _batch_agreement_result_schema() -> dict[str, object]:
    return _object_schema(
        _agreement_metadata_properties(),
        # get_agreements_batch has no field projection, so every metadata key on a
        # resolved row -- including the two industry labels -- is always present, null
        # when the underlying code is absent or undecodable.
        required=["agreement_uuid", "target_industry_label", "acquirer_industry_label"],
    )


def _batch_agreements_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "results": _array_of(_batch_agreement_result_schema()),
            "returned_count": {"type": "integer"},
            "unresolved_agreement_uuids": _array_of({"type": "string"}),
            "interpretation": _dropped_filter_interpretation_schema(
                id_field="unresolved_agreement_uuids"
            ),
        },
        required=["results", "returned_count"],
        additional_properties=False,
    )


def _get_agreement_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            **_agreement_metadata_properties(),
            "xml_included": {"type": "boolean"},
            "xml": {"type": ["string", "null"]},
            "is_redacted": {"type": "boolean"},
            # Present only when include_sources is requested.
            "sources": _array_of(
                _object_schema(
                    {
                        "field": {
                            "type": "string",
                            "description": "Name of the response field that the source is about. That field can be null even when it has a source.",
                        },
                        "url": {"type": "string"},
                        "published_at": {"type": ["string", "null"]},
                        "locator": {"type": ["string", "null"]},
                        "quote": {
                            "type": ["string", "null"],
                            "description": "Supporting text, as recorded. It can be shortened or paraphrased, or be a comment, so check it against the link before you quote it.",
                        },
                        "model": {
                            "type": ["string", "null"],
                            "description": "AI model that recorded the source. Null when it was not recorded.",
                        },
                    },
                    required=["field", "url", "published_at", "locator", "quote", "model"],
                )
            ),
            "uncited_fields": {
                **_array_of({"type": "string"}),
                "description": "Deal details that have a value but no source. deal_type is usually here, and transaction_price_total can be here when its parts have sources.",
            },
        },
        # get_agreement has no field projection, so every metadata key -- including the
        # two industry labels -- is always present, null when the underlying code is
        # absent or undecodable.
        required=["agreement_uuid", "xml_included", "target_industry_label", "acquirer_industry_label"],
    )


def _get_section_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "agreement_uuid": {"type": ["string", "null"]},
            "section_uuid": {"type": "string"},
            "pandects_url": _pandects_url_schema(opens_at_section=True),
            "standard_id": _array_of({"type": "string"}),
            "xml": {"type": ["string", "null"]},
            "article_title": {"type": ["string", "null"]},
            "section_title": {"type": ["string", "null"]},
        },
        required=["section_uuid", "standard_id"],
    )


def _taxonomy_match_schema() -> dict[str, object]:
    return _object_schema(
        {
            "standard_id": {"type": "string"},
            "label": {"type": "string"},
            "qualified_label": {
                "type": "string",
                "description": (
                    "Label guaranteed unique across the taxonomy. Identical to `label` "
                    "unless another node shares it, in which case the distinguishing "
                    "ancestor is appended in brackets. Use this when naming a node."
                ),
            },
            "label_is_ambiguous": {
                "type": "boolean",
                "description": (
                    "True when `label` is shared with another taxonomy node. Never select "
                    "such a node by `label` alone — use standard_id or qualified_label."
                ),
            },
            "path": _array_of({"type": "string"}),
            "score": {"type": "number"},
            "matched_terms": _array_of({"type": "string"}),
            "fit": {"type": "string", "enum": list(_CLAUSE_FIT_VALUES)},
            "scope_note": {"type": "string"},
            "confidence": {"type": "string", "enum": list(_CLAUSE_CONFIDENCE_VALUES)},
            "reason": {"type": "string"},
        },
        required=[
            "standard_id",
            "label",
            "qualified_label",
            "label_is_ambiguous",
            "path",
            "score",
            "matched_terms",
            "fit",
            "scope_note",
            "confidence",
            "reason",
        ],
        additional_properties=False,
    )


def _suggest_clause_families_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "concept": {"type": "string"},
            "taxonomy": {"type": "string", "enum": ["clauses", "tax_clauses"]},
            "matches": _array_of(_taxonomy_match_schema()),
            "returned_count": {"type": "integer"},
            "coverage": {"type": "string", "enum": list(_CLAUSE_COVERAGE_VALUES)},
            "coverage_note": {"type": "string"},
        },
        required=["concept", "taxonomy", "matches", "returned_count", "coverage", "coverage_note"],
        additional_properties=False,
    )


def _section_snippet_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "agreement_uuid": {"type": ["string", "null"]},
            "section_uuid": {"type": "string"},
            "pandects_url": _pandects_url_schema(opens_at_section=True),
            "standard_id": _array_of({"type": "string"}),
            "article_title": {"type": ["string", "null"]},
            "section_title": {"type": ["string", "null"]},
            "snippet": {"type": "string"},
            "matched_terms": _array_of({"type": "string"}),
            "source_length": {"type": "integer"},
            "monetary_values": _array_of({"type": "string"}),
            "monetary_values_truncated": {"type": "boolean"},
        },
        required=[
            "agreement_uuid",
            "section_uuid",
            "standard_id",
            "article_title",
            "section_title",
            "snippet",
            "matched_terms",
            "source_length",
            "monetary_values",
        ],
        additional_properties=False,
    )


def _metrics_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "latency_bucket_bounds_ms": _array_of({"type": "integer"}),
            "tool_calls": {
                "type": "object",
                "additionalProperties": _object_schema(
                    {
                        "calls": {"type": "integer"},
                        "errors": {"type": "integer"},
                        "avg_latency_ms": {"type": "number"},
                        "max_latency_ms": {"type": "integer"},
                        "latency_buckets": _array_of({"type": "integer"}),
                        "error_categories": {"type": "object", "additionalProperties": {"type": "integer"}},
                    },
                    required=["calls", "errors", "avg_latency_ms", "max_latency_ms", "latency_buckets", "error_categories"],
                ),
            },
            "auth_failures": {"type": "object", "additionalProperties": {"type": "integer"}},
        },
        required=["latency_bucket_bounds_ms", "tool_calls", "auth_failures"],
    )


def _tax_clause_result_schema() -> dict[str, object]:
    return _object_schema(
        {
            "clause_uuid": {"type": "string"},
            "agreement_uuid": {"type": ["string", "null"]},
            "section_uuid": {"type": ["string", "null"]},
            "pandects_url": _pandects_url_schema(opens_at_section=True),
            "article_title": {"type": ["string", "null"]},
            "section_title": {"type": ["string", "null"]},
            "anchor_label": {"type": ["string", "null"]},
            "start_char": {"type": ["integer", "null"]},
            "end_char": {"type": ["integer", "null"]},
            "clause_text": {"type": ["string", "null"]},
            "context_type": {"type": ["string", "null"]},
            "standard_ids": _array_of({"type": "string"}),
        },
        required=["clause_uuid", "standard_ids"],
        additional_properties=False,
    )


def _get_agreement_tax_clauses_output_schema() -> dict[str, object]:
    properties = _pagination_response_properties()
    properties.update(
        {
            "agreement_uuid": {"type": "string"},
            "clauses": _array_of(_tax_clause_result_schema()),
            "returned_count": {"type": "integer"},
            "extraction_status": {"type": "string", "enum": list(_TAX_EXTRACTION_STATUS_VALUES)},
            "extraction_note": {"type": "string"},
            "interpretation": _dropped_filter_interpretation_schema(
                id_field="unrecognized_tax_standard_ids"
            ),
        }
    )
    return _object_schema(
        properties,
        required=[
            "agreement_uuid",
            "clauses",
            "returned_count",
            "extraction_status",
            "extraction_note",
            "page",
            "page_size",
            "total_count",
            "total_pages",
            "has_next",
            "has_prev",
            "total_count_is_approximate",
        ],
        additional_properties=False,
    )


def _tax_clause_search_result_schema() -> dict[str, object]:
    return _object_schema(
        {
            "clause_uuid": {"type": "string"},
            "agreement_uuid": {"type": ["string", "null"]},
            "section_uuid": {"type": ["string", "null"]},
            "pandects_url": _pandects_url_schema(opens_at_section=True),
            "clause_text": {"type": ["string", "null"]},
            "anchor_label": {"type": ["string", "null"]},
            "context_type": {"type": ["string", "null"]},
            "source_method": {"type": ["string", "null"]},
            "tax_standard_ids": _array_of({"type": "string"}),
            "year": {"type": ["integer", "null"]},
            "target": {"type": ["string", "null"]},
            "acquirer": {"type": ["string", "null"]},
            "verified": {"type": "boolean"},
            "transaction_price_total": {"type": ["number", "null"]},
            "transaction_consideration": {"type": ["string", "null"]},
            "deal_status": {"type": ["string", "null"]},
            "deal_type": {"type": ["string", "null"]},
            "target_counsel": {"type": ["string", "null"]},
            "acquirer_counsel": {"type": ["string", "null"]},
        },
        required=["clause_uuid", "tax_standard_ids", "verified"],
    )


def _search_tax_clauses_output_schema() -> dict[str, object]:
    properties = _pagination_response_properties()
    properties.update(
        {
            "results": _array_of(_tax_clause_search_result_schema()),
            "total_agreement_count": {
                "type": "integer",
                "description": (
                    "With count_mode=exact: the distinct agreements across all pages. Missing if the count timed out."
                ),
            },
            "labeled_agreement_count": {
                "type": "integer",
                "description": (
                    "With count_mode=exact and tax_standard_id: the agreements with tax clause labels that match "
                    "all the other filters. total_agreement_count divided by it says how often the clause appears."
                ),
            },
            "access": _access_schema(),
            "count_metadata": _count_metadata_schema(),
            "interpretation": _taxonomy_filter_interpretation_schema(
                id_field="unrecognized_tax_standard_ids"
            ),
        }
    )
    return _object_schema(
        properties,
        required=[
            "results",
            "access",
            "count_metadata",
            "page",
            "page_size",
            "total_count",
            "total_pages",
            "has_next",
            "has_prev",
            "total_count_is_approximate",
        ],
    )


def _get_section_tax_clauses_output_schema() -> dict[str, object]:
    properties = _pagination_response_properties()
    properties.update(
        {
            "section_uuid": {"type": "string"},
            "clauses": _array_of(_tax_clause_result_schema()),
            "returned_count": {"type": "integer"},
            "extraction_status": {"type": "string", "enum": list(_TAX_EXTRACTION_STATUS_VALUES)},
            "extraction_note": {"type": "string"},
            "interpretation": _dropped_filter_interpretation_schema(
                id_field="unrecognized_tax_standard_ids"
            ),
        }
    )
    return _object_schema(
        properties,
        required=[
            "section_uuid",
            "clauses",
            "returned_count",
            "extraction_status",
            "extraction_note",
            "page",
            "page_size",
            "total_count",
            "total_pages",
            "has_next",
            "has_prev",
            "total_count_is_approximate",
        ],
        additional_properties=False,
    )


def _filter_option_metadata_schema() -> dict[str, object]:
    return _object_schema(
        {
            "retrieval_parameter": {"type": "string"},
            "applies_to": _array_of({"type": "string"}),
            "value_kind": {
                "type": "string",
                "enum": ["exact_string", "bucket", "string_boolean"],
            },
            "allowed_values": _array_of({"type": "string"}),
            "recommended_tools": _array_of({"type": "string"}),
            "examples": _array_of(_array_of({"type": "string"})),
        },
        required=["retrieval_parameter", "applies_to", "value_kind", "recommended_tools"],
        additional_properties=False,
    )


def _list_filter_options_output_schema() -> dict[str, object]:
    properties: dict[str, object] = {
        "fields": _array_of({"type": "string", "enum": list(_FILTER_OPTIONS_FIELDS)}),
        "retrieval_parameter_map": {"type": "object", "additionalProperties": {"type": "string"}},
        "field_metadata": {"type": "object", "additionalProperties": _filter_option_metadata_schema()},
        "industry_labels": {"type": "object", "additionalProperties": {"type": "string"}},
        "omitted_fields": {
            "type": "object",
            "additionalProperties": {"type": "integer"},
            "description": "Name lists that a call without fields leaves out, with the number of values in each.",
        },
    }
    for field_name in _FILTER_OPTIONS_FIELDS:
        properties[field_name] = _array_of({"type": "string"})
    return _object_schema(
        properties,
        required=["fields", "retrieval_parameter_map", "field_metadata"],
        additional_properties=False,
    )


def _taxonomy_leaf_node_schema() -> dict[str, object]:
    return _object_schema({"id": {"type": "string"}}, required=["id"], additional_properties=False)


def _taxonomy_branch_node_schema(*, child_schema: dict[str, object]) -> dict[str, object]:
    return _object_schema(
        {
            "id": {"type": "string"},
            "children": {"type": "object", "additionalProperties": child_schema},
        },
        required=["id", "children"],
        additional_properties=False,
    )


def _taxonomy_output_schema() -> dict[str, object]:
    level_three = _taxonomy_leaf_node_schema()
    level_two = _taxonomy_branch_node_schema(child_schema=level_three)
    level_one = _taxonomy_branch_node_schema(child_schema=level_two)
    return {"type": "object", "additionalProperties": level_one}


def _counsel_catalog_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "counsel": _array_of(
                _object_schema(
                    {
                        "counsel_id": {"type": "integer"},
                        "canonical_name": {"type": "string"},
                    },
                    required=["counsel_id", "canonical_name"],
                    additional_properties=False,
                )
            ),
            "interpretation": _object_schema(
                {"notes": _array_of({"type": "string"})}, required=["notes"], additional_properties=False
            ),
        },
        required=["counsel"],
        additional_properties=False,
    )


def _naics_catalog_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "sectors": _array_of(
                _object_schema(
                    {
                        "sector_code": {"type": "string"},
                        "sector_desc": {"type": "string"},
                        "sector_group": {"type": "string"},
                        "super_sector": {"type": "string"},
                        "sub_sectors": _array_of(
                            _object_schema(
                                {
                                    "sub_sector_code": {"type": "string"},
                                    "sub_sector_desc": {"type": "string"},
                                },
                                required=["sub_sector_code", "sub_sector_desc"],
                                additional_properties=False,
                            )
                        ),
                    },
                    required=["sector_code", "sector_desc", "sector_group", "super_sector", "sub_sectors"],
                    additional_properties=False,
                )
            )
        },
        required=["sectors"],
        additional_properties=False,
    )


def _agreements_summary_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "agreements": {"type": "integer"},
            "agreements_with_clause_labels": {"type": "integer"},
            "agreements_with_tax_clause_labels": {"type": "integer"},
            "sections": {"type": "integer"},
            "pages": {"type": "integer"},
        },
        required=[
            "agreements", "agreements_with_clause_labels", "agreements_with_tax_clause_labels", "sections", "pages",
        ],
        additional_properties=False,
    )


def _agreement_trends_output_schema() -> dict[str, object]:
    ownership_mix_item = _object_schema(
        {
            "year": {"type": "integer"},
            "public_deal_count": {"type": "integer"},
            "private_deal_count": {"type": "integer"},
            "public_total_transaction_value": {"type": "number"},
            "private_total_transaction_value": {"type": "number"},
        },
        required=[
            "year",
            "public_deal_count",
            "private_deal_count",
            "public_total_transaction_value",
            "private_total_transaction_value",
        ],
        additional_properties=False,
    )
    ownership_deal_size_item = _object_schema(
        {
            "year": {"type": "integer"},
            "public_deal_count": {"type": "integer"},
            "private_deal_count": {"type": "integer"},
            "public_p25_transaction_value": {"type": ["number", "null"]},
            "public_median_transaction_value": {"type": ["number", "null"]},
            "public_p75_transaction_value": {"type": ["number", "null"]},
            "private_p25_transaction_value": {"type": ["number", "null"]},
            "private_median_transaction_value": {"type": ["number", "null"]},
            "private_p75_transaction_value": {"type": ["number", "null"]},
        },
        required=[
            "year",
            "public_deal_count",
            "private_deal_count",
            "public_p25_transaction_value",
            "public_median_transaction_value",
            "public_p75_transaction_value",
            "private_p25_transaction_value",
            "private_median_transaction_value",
            "private_p75_transaction_value",
        ],
        additional_properties=False,
    )
    buyer_matrix_item = _object_schema(
        {
            "target_bucket": {"type": "string"},
            "buyer_bucket": {"type": "string"},
            "deal_count": {"type": "integer"},
            "median_transaction_value": {"type": ["number", "null"]},
        },
        required=["target_bucket", "buyer_bucket", "deal_count", "median_transaction_value"],
        additional_properties=False,
    )
    target_industry_item = _object_schema(
        {
            "year": {"type": "integer"},
            "industry": {"type": "string"},
            "deal_count": {"type": "integer"},
            "total_transaction_value": {"type": "number"},
        },
        required=["year", "industry", "deal_count", "total_transaction_value"],
        additional_properties=False,
    )
    pairing_item = _object_schema(
        {
            "target_industry": {"type": "string"},
            "acquirer_industry": {"type": "string"},
            "deal_count": {"type": "integer"},
            "total_transaction_value": {"type": "number"},
        },
        required=["target_industry", "acquirer_industry", "deal_count", "total_transaction_value"],
        additional_properties=False,
    )
    return _object_schema(
        {
            "sections_returned": _array_of({"type": "string"}),
            "omitted_sections": {
                "type": "object",
                "additionalProperties": {"type": "integer"},
                "description": "Sections that a call without sections leaves out, with the number of rows in each.",
            },
            "year_filter": _object_schema(
                {
                    "year_min": {"type": ["integer", "null"]},
                    "year_max": {"type": ["integer", "null"]},
                    "applied_to": _array_of({"type": "string"}),
                    "not_applied_to": _array_of({"type": "string"}),
                    "note": {"type": "string"},
                },
                required=["year_min", "year_max", "applied_to", "not_applied_to", "note"],
                additional_properties=False,
            ),
            "ownership": _object_schema(
                {
                    "mix_by_year": _array_of(ownership_mix_item),
                    "deal_size_by_year": _array_of(ownership_deal_size_item),
                    "buyer_type_matrix": _array_of(buyer_matrix_item),
                },
                required=["mix_by_year", "deal_size_by_year", "buyer_type_matrix"],
                additional_properties=False,
            ),
            "industries": _object_schema(
                {
                    "target_industries_by_year": _array_of(target_industry_item),
                    "pairings": _array_of(pairing_item),
                },
                additional_properties=False,
            ),
            "catalogs": _object_schema(
                {"naics": _naics_catalog_output_schema()},
                required=["naics"],
                additional_properties=False,
            ),
        },
        required=["sections_returned"],
        additional_properties=False,
    )


def _tool_example_schema() -> dict[str, object]:
    return _object_schema(
        {
            "description": {"type": "string"},
            "arguments": {"type": "object"},
        },
        required=["description", "arguments"],
        additional_properties=False,
    )


def _tool_response_example_schema() -> dict[str, object]:
    return _object_schema(
        {
            "description": {"type": "string"},
            "content": {"type": "object"},
        },
        required=["description", "content"],
        additional_properties=False,
    )


def _submit_feedback_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "feedback_id": {"type": "string"},
            "recorded_at": {"type": "string"},
            "category": {"type": "string", "enum": list(_FEEDBACK_CATEGORY_VALUES)},
            "message": {"type": "string"},
        },
        required=["feedback_id", "recorded_at", "category", "message"],
        additional_properties=False,
    )


def _tool_limits_for_pagination(pagination: str, input_schema: dict[str, object]) -> dict[str, object]:
    if pagination in {"page", "cursor"}:
        fields = cast(dict[str, dict[str, object]], input_schema["properties"])
        return {
            "mode": pagination,
            "default_page_size": DEFAULT_PAGE_SIZE,
            "max_page_size": fields["page_size"].get("maximum", AUTHENTICATED_MAX_PAGE_SIZE),
        }
    return {"mode": "none"}


def _tool_access_metadata_schema() -> dict[str, object]:
    return _object_schema(
        {
            "scope_behavior": {
                "type": "string",
                "enum": ["strict_scope_required", "partial_access_with_redaction"],
            },
            "redaction": {
                "type": "string",
                "enum": ["none", "redacted_without_fulltext_scope"],
            },
            "failure_status_code": {"type": "integer"},
            "fulltext_scope": {"type": ["string", "null"]},
        },
        required=["scope_behavior", "redaction", "failure_status_code", "fulltext_scope"],
        additional_properties=False,
    )


def _tool_capabilities_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "name": {"type": "string"},
            "description": {"type": "string"},
            "required_scopes": _array_of({"type": "string"}),
            "pagination": {"type": "string", "enum": ["page", "cursor", "none"]},
            "selection_hint": {"type": "string"},
            "negative_guidance": _array_of({"type": "string"}),
            "examples": _array_of(_tool_example_schema()),
            "response_examples": _array_of(_tool_response_example_schema()),
            "access": _tool_access_metadata_schema(),
            "limits": _object_schema(
                {
                    "mode": {"type": "string", "enum": ["page", "cursor", "none"]},
                    "default_page_size": {"type": "integer"},
                    "max_page_size": {"type": "integer"},
                },
                required=["mode"],
            ),
            "input_schema": {"type": "object"},
            "output_schema": {"type": "object"},
        },
        required=[
            "name",
            "description",
            "required_scopes",
            "pagination",
            "selection_hint",
            "negative_guidance",
            "examples",
            "response_examples",
            "access",
            "limits",
            "input_schema",
            "output_schema",
        ],
        additional_properties=False,
    )


def _workflow_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "name": {"type": "string"},
            "steps": _array_of({"type": "string"}),
            "note": {"type": "string"},
        },
        required=["name", "steps"],
        additional_properties=False,
    )


def _auth_help_schema() -> dict[str, object]:
    return _object_schema(
        {
            "login_required": {"type": "boolean"},
            "relogin_hint": {"type": "string"},
            "fulltext_scope": {"type": "string"},
            "invalid_or_expired_token_message": {"type": "string"},
        },
        required=[
            "login_required",
            "relogin_hint",
            "fulltext_scope",
            "invalid_or_expired_token_message",
        ],
        additional_properties=False,
    )


def _field_inventory_item_schema() -> dict[str, object]:
    return _object_schema(
        {
            "name": {"type": "string"},
            "applies_to_tools": _array_of({"type": "string"}),
            "accepted_by_tools": _array_of({"type": "string"}),
            "returned_by_tools": _array_of({"type": "string"}),
            "source_table_or_surface": {"type": "string"},
            "representation": {"type": "string", "enum": list(_FIELD_REPRESENTATION_VALUES)},
        },
        required=[
            "name", "applies_to_tools", "accepted_by_tools", "returned_by_tools",
            "source_table_or_surface", "representation",
        ],
        additional_properties=False,
    )


def _field_inventory_schema() -> dict[str, object]:
    return _object_schema(
        {
            "agreement_fields": _array_of(_field_inventory_item_schema()),
            "section_fields": _array_of(_field_inventory_item_schema()),
            "taxonomy_assignment_fields": _array_of(_field_inventory_item_schema()),
        },
        required=["agreement_fields", "section_fields", "taxonomy_assignment_fields"],
        additional_properties=False,
    )


def _concept_note_schema() -> dict[str, object]:
    return _object_schema(
        {
            "concept": {"type": "string"},
            "recommended_tools": _array_of({"type": "string"}),
            "representation": {"type": "string", "enum": list(_FIELD_REPRESENTATION_VALUES)},
            "canonical_or_proxy": {"type": "string", "enum": ["canonical", "proxy"]},
            "scope_note": {"type": "string"},
        },
        required=["concept", "recommended_tools", "representation", "canonical_or_proxy", "scope_note"],
        additional_properties=False,
    )


def _tool_index_entry_schema() -> dict[str, object]:
    return _object_schema(
        {
            "name": {"type": "string"},
            "title": {"type": "string"},
            "use_when": {"type": "string"},
            "required_scopes": _array_of({"type": "string"}),
            "pagination": {"type": "string"},
            "read_only": {"type": "boolean"},
        },
        required=["name", "title", "use_when", "required_scopes", "pagination", "read_only"],
        additional_properties=False,
    )


def _tool_limitation_schema() -> dict[str, object]:
    return _object_schema(
        {
            "tool": {"type": "string"},
            "use_when": {"type": "string"},
            "do_not_use_for": {"type": "string"},
        },
        required=["tool", "use_when", "do_not_use_for"],
        additional_properties=False,
    )




def _server_capabilities_output_schema() -> dict[str, object]:
    return _object_schema(
        {
            "server": _object_schema(
                {
                    "name": {"type": "string"},
                    "primary_discovery_tool": {"type": "string"},
                    "introspection_tool": {"type": "string"},
                    "metrics_tool": {"type": "string"},
                    "feedback_tool": {"type": "string"},
                    "feedback_note": {"type": "string"},
                    "transport": {"type": "string"},
                    "resources_supported": {"type": "boolean"},
                    "resource_templates_supported": {"type": "boolean"},
                },
                required=[
                    "name",
                    "primary_discovery_tool",
                    "introspection_tool",
                    "metrics_tool",
                    "feedback_tool",
                    "feedback_note",
                    "transport",
                    "resources_supported",
                    "resource_templates_supported",
                ],
                additional_properties=False,
            ),
            "auth_help": _auth_help_schema(),
            "changelog": _object_schema(
                {
                    "latest_version": {"type": ["string", "null"]},
                    "latest_released": {"type": ["string", "null"]},
                    "breaking_changes_in_latest": {"type": ["boolean", "null"]},
                    "latest_changes": {"type": ["array", "null"], "items": {"type": "string"}},
                    "url": {"type": "string"},
                    "api_route": {"type": "string"},
                    "note": {"type": "string"},
                },
                required=[
                    "latest_version",
                    "latest_released",
                    "breaking_changes_in_latest",
                    "latest_changes",
                    "url",
                    "api_route",
                    "note",
                ],
                additional_properties=False,
            ),
            "field_inventory": _field_inventory_schema(),
            "concept_notes": _array_of(_concept_note_schema()),
            "tool_index": _array_of(_tool_index_entry_schema()),
            "tool_limitations": _array_of(_tool_limitation_schema()),
            "tools": _array_of(_tool_capabilities_output_schema()),
            "workflows": _array_of(_workflow_output_schema()),
            "sections_returned": _array_of({"type": "string"}),
            "sections_available": _object_schema({}, additional_properties={"type": "string"}),
            "unrecognized_tool_names": _array_of({"type": "string"}),
            "unrecognized_sections": _array_of({"type": "string"}),
        },
        required=["sections_returned", "sections_available"],
        additional_properties=False,
    )

