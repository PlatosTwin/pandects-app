from __future__ import annotations

from typing import TypedDict, cast

from marshmallow import Schema, fields, validate

from backend.core.pagination import MAX_PAGING_VALUE
from backend.schemas.labels import TaxStandardIdLabelsSchema
from backend.schemas.sections import (
    SEARCH_PAGE_SIZE_TEXT,
    AccessInfoSchema,
    DumpVersionInfoSchema,
    company_list_field,
    counsel_list_field,
    deal_detail_list_field,
    id_filter_field,
    industry_list_field,
    pe_filter_list_field,
    price_bucket_list_field,
    taxonomy_id_field,
    year_list_field,
)


class TaxClausesArgsPayload(TypedDict):
    year: list[int]
    target: list[str]
    acquirer: list[str]
    tax_standard_id: list[str]
    transaction_price_total: list[str]
    transaction_price_stock: list[str]
    transaction_price_cash: list[str]
    transaction_price_assets: list[str]
    transaction_price_rollover: list[str]
    transaction_price_buyer_owned: list[str]
    transaction_consideration: list[str]
    target_type: list[str]
    acquirer_type: list[str]
    target_counsel: list[str]
    acquirer_counsel: list[str]
    target_industry: list[str]
    acquirer_industry: list[str]
    deal_status: list[str]
    attitude: list[str]
    deal_type: list[str]
    purpose: list[str]
    target_pe: list[str]
    acquirer_pe: list[str]
    agreement_uuid: str | None
    section_uuid: str | None
    clause_uuid: str | None
    include_rep_warranty: bool | None
    count_mode: str
    sort_by: str
    sort_direction: str
    page: int
    page_size: int


class TaxClausesArgsSchema(Schema):
    year = year_list_field()
    target = company_list_field("target")
    acquirer = company_list_field("acquirer")
    tax_standard_id = fields.List(
        taxonomy_id_field(),
        load_default=[],
        metadata={
            "description": (
                "Tax clause taxonomy standard IDs from `GET /v1/taxonomy/tax-clauses`, such as "
                "`tax.transfer.allocation`. Parent IDs expand to descendants. "
                "Labels cover part of the agreements, so a filter returns only labeled "
                "agreements, and a missing result does not mean that the clause is absent."
            ),
            "example": ["tax.transfer.allocation"],
        },
    )
    transaction_price_total = price_bucket_list_field()
    transaction_price_stock = price_bucket_list_field()
    transaction_price_cash = price_bucket_list_field()
    transaction_price_assets = price_bucket_list_field()
    transaction_price_rollover = price_bucket_list_field()
    transaction_price_buyer_owned = price_bucket_list_field()
    transaction_consideration = deal_detail_list_field("transaction_consideration")
    target_type = deal_detail_list_field("target_type")
    acquirer_type = deal_detail_list_field("acquirer_type")
    target_counsel = counsel_list_field("target")
    acquirer_counsel = counsel_list_field("acquirer")
    target_industry = industry_list_field("target")
    acquirer_industry = industry_list_field("acquirer")
    deal_status = deal_detail_list_field("deal_status")
    attitude = deal_detail_list_field("attitude")
    deal_type = deal_detail_list_field("deal_type")
    purpose = deal_detail_list_field("purpose")
    target_pe = pe_filter_list_field("target")
    acquirer_pe = pe_filter_list_field("acquirer")
    agreement_uuid = id_filter_field("agreement")
    section_uuid = id_filter_field("section")
    clause_uuid = id_filter_field("tax clause")
    include_rep_warranty = fields.Bool(
        load_default=None,
        allow_none=True,
        metadata={
            "description": (
                "Include clauses found inside representations & warranties. When omitted, "
                "they are left out, unless `tax_standard_id` names the tax representations "
                "branch (`tax.nav.reps`) or a type below it. An explicit value always applies."
            ),
        },
    )
    count_mode = fields.Str(
        load_default="auto",
        validate=validate.OneOf(["auto", "exact"]),
        metadata={
            "description": (
                "`auto` can reuse a recent total. `exact` counts again. If the count times out, "
                "the total is approximate in both modes. Check count_metadata."
            ),
        },
    )
    sort_by = fields.Str(
        load_default="year",
        validate=validate.OneOf(["year", "target", "acquirer"]),
    )
    sort_direction = fields.Str(
        load_default="desc",
        validate=validate.OneOf(["asc", "desc"]),
    )
    page = fields.Int(
        load_default=1,
        validate=validate.Range(max=MAX_PAGING_VALUE),
        metadata={"description": "1-based page number."},
    )
    page_size = fields.Int(load_default=25, metadata={"description": SEARCH_PAGE_SIZE_TEXT})


class TaxClausesQueryArgsSchema(TaxClausesArgsSchema):
    """`/v1/tax-clauses` arguments: the shared filter schema plus REST-only `include_dump`.

    The MCP `search_tax_clauses` tool validates against the base schema and returns no
    dump version, so the flag stays off its input schema.
    """

    include_dump = fields.Bool(
        load_default=True,
        metadata={
            "description": (
                "When false, omit `dump_version` from the response body. "
                "The API still sends the `X-Pandects-Dump-Hash` header when the release manifest is available."
            ),
        },
    )


class TaxClauseItemSchema(TaxStandardIdLabelsSchema):
    id = fields.Str(required=True)
    clause_uuid = fields.Str(required=True)
    agreement_uuid = fields.Str(required=True)
    section_uuid = fields.Str(required=True)
    clause_text = fields.Str(required=True)
    anchor_label = fields.Str(allow_none=True, required=True)
    context_type = fields.Str(
        required=True, validate=validate.OneOf(("operative", "rep_warranty"))
    )
    source_method = fields.Str(allow_none=True, required=True)
    tax_standard_ids = fields.List(fields.Str(), required=True)
    year = fields.Int(allow_none=True, required=True)
    target = fields.Str(allow_none=True, required=True)
    acquirer = fields.Str(allow_none=True, required=True)
    verified = fields.Bool(required=True)
    transaction_price_total = fields.Float(allow_none=True, required=True)
    transaction_consideration = fields.Str(allow_none=True, required=True)
    deal_status = fields.Str(allow_none=True, required=True)
    deal_type = fields.Str(allow_none=True, required=True)
    target_counsel = fields.Str(allow_none=True, required=True)
    acquirer_counsel = fields.Str(allow_none=True, required=True)


class TaxClausesResponseSchema(Schema):
    results: object = cast(
        object,
        fields.List(fields.Nested(TaxClauseItemSchema), required=True),
    )
    access = fields.Nested(AccessInfoSchema, required=True)
    page = fields.Int(required=True)
    page_size = fields.Int(required=True)
    total_count = fields.Int(required=True)
    total_agreement_count = fields.Int(
        required=False,
        metadata={
            "description": (
                "The distinct agreements across all pages. Present only with `count_mode=exact`, "
                "and missing if that count timed out."
            )
        },
    )
    total_count_is_approximate = fields.Bool(required=True)
    count_metadata = fields.Dict(
        required=True,
        metadata={
            "description": (
                "How total_count was computed: `mode` (exact/estimated), `method`, "
                "`planning_reliability`, `exact_count_requested`. When the total is approximate, "
                "`method` says what it is. `filtered_lower_bound` is a minimum. `table_estimate`, "
                "for a search without filters, is a database estimate."
            ),
        },
    )
    total_pages = fields.Int(required=True)
    has_next = fields.Bool(required=True)
    has_prev = fields.Bool(required=True)
    next_num = fields.Int(allow_none=True, required=True)
    prev_num = fields.Int(allow_none=True, required=True)
    dump_version = fields.Nested(DumpVersionInfoSchema, allow_none=True)


__all__ = [
    "TaxClausesArgsPayload",
    "TaxClausesArgsSchema",
    "TaxClausesQueryArgsSchema",
    "TaxClauseItemSchema",
    "TaxClausesResponseSchema",
]
