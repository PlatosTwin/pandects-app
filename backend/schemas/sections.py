from __future__ import annotations

from datetime import date
from typing import Literal, TypedDict, cast

from marshmallow import Schema, ValidationError, fields, post_dump, validate, validates_schema

from backend.models.agreement_values import AGREEMENT_ENUM_VALUES
from backend.services.filtering import TRANSACTION_PRICE_BUCKETS
from backend.schemas.examples import EXAMPLE_SECTION_UUID
from backend.schemas.labels import (
    DealSide,
    IndustryLabelsSchema,
    StandardIdLabelsSchema,
    pe_flag_description,
    pe_flag_field,
)
from backend.core.pagination import MAX_PAGING_VALUE
from backend.core.text_search import compile_boolean_text_query, validate_text_query_syntax


SECTIONS_RESULT_METADATA_FIELDS = (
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
    "announce_date",
    "close_date",
    "deal_status",
    "attitude",
    "deal_type",
    "purpose",
    "target_pe",
    "acquirer_pe",
    "url",
)
MAX_TEXT_SEARCH_PAGE = 100
SEARCH_PAGE_SIZE_TEXT = (
    "Page size. Effective max is 10 for unauthenticated callers and 100 for authenticated callers."
)


_MAX_FILTER_ID_LENGTH = 128


def validate_filter_id(value: str) -> None:
    if not value.strip():
        raise ValidationError("Provide a nonblank ID or omit this filter.")
    if len(value) > _MAX_FILTER_ID_LENGTH:
        raise ValidationError(f"An ID has at most {_MAX_FILTER_ID_LENGTH} characters.")


def taxonomy_id_field() -> fields.Str:
    # The database matches case-insensitively. Tree expansion and MCP diagnostics
    # also need the canonical lowercase IDs before they look up a branch.
    return fields.Str(validate=validate_filter_id, post_load=str.lower)


def validate_filing_date(value: str) -> None:
    # fromisoformat also accepts compact and week dates, which the SQL range filters cannot use.
    try:
        if date.fromisoformat(value).isoformat() == value:
            return
    except ValueError:
        pass
    raise ValidationError("Use a valid calendar date in YYYY-MM-DD format.")


def filing_date_field(*, inclusive: bool) -> fields.Str:
    return fields.Str(
        load_default=None,
        allow_none=True,
        validate=validate_filing_date,
        metadata={
            "format": "date",
            "pattern": r"^\d{4}-\d{2}-\d{2}$",
            "description": (
                "Only agreements filed on or after this date (YYYY-MM-DD)."
                if inclusive
                else "Only agreements filed before this date (YYYY-MM-DD, exclusive)."
            ),
        },
    )


def year_list_field() -> fields.List[int]:
    return fields.List(
        fields.Int(),
        load_default=[],
        metadata={
            "description": (
                "Filing year. Repeat the query key for multiple values, such as "
                "`year=2022&year=2023`."
            ),
        },
    )


def year_bound_field(bound: Literal["Earliest", "Latest"]) -> fields.Int:
    return fields.Int(
        load_default=None,
        allow_none=True,
        validate=validate.Range(min=1900, max=2100),
        metadata={"description": f"{bound} filing year to include (inclusive)."},
    )


def company_list_field(side: DealSide) -> fields.List[str]:
    example = {"target": "Slack Technologies, Inc.", "acquirer": "salesforce.com, inc."}[side]
    return fields.List(
        fields.Str(),
        load_default=[],
        metadata={"description": f"Exact {side} company names to include, such as `{example}`."},
    )


def id_filter_field(
    name: Literal["agreement", "section", "tax clause"], *, example: str | None = None
) -> fields.Str:
    metadata = {"description": f"Filter to one {name} UUID."}
    if example is not None:
        metadata["example"] = example
    return fields.Str(load_default=None, allow_none=True, validate=validate_filter_id, metadata=metadata)


# The filters below accept any value, so a client with an old or wrong value still gets an
# answer. The reader learns only from the description why the total is 0.
_NO_MATCH = "matches nothing and gives no error."

_DEAL_DETAIL_TEXT = {
    "transaction_consideration": "Form of consideration paid to the target's holders.",
    "target_type": "Whether the target is a public or private company.",
    "acquirer_type": "Whether the acquirer is a public or private company.",
    "deal_status": "Deal outcome to date.",
    "attitude": "Deal attitude.",
    "deal_type": "Transaction structure.",
    "purpose": "Whether the acquisition is strategic or financial.",
}


def deal_detail_list_field(column: str) -> fields.List[str]:
    values = ", ".join(f"`{value}`" for value in AGREEMENT_ENUM_VALUES[column])
    return fields.List(
        fields.Str(),
        load_default=[],
        metadata={
            "description": f"{_DEAL_DETAIL_TEXT[column]} One of: {values}. Another value {_NO_MATCH}"
        },
    )


def industry_list_field(side: DealSide) -> fields.List[str]:
    # An `example` would fill the request form of the reference with a second filter.
    return fields.List(
        fields.Str(),
        load_default=[],
        metadata={
            "description": (
                f"NAICS codes of the {side}'s industry, from `GET /v1/naics` (MCP: `get_naics_catalog`). "
                "A two-digit sector code also matches its subsectors: `62` finds `621` to `624`. "
                "NAICS splits three sectors over several codes. For all of Manufacturing, send `31`, "
                "`32`, and `33`; for Retail Trade, `44` and `45`; for Transportation and Warehousing, "
                f"`48` and `49`. A code that no agreement has {_NO_MATCH}"
            )
        },
    )


def counsel_list_field(side: DealSide | None = None) -> fields.List[str]:
    """A law firm filter. The MCP tools describe their filter for either side themselves."""
    description = (
        f"Law firm that advised the {side}, such as `Goodwin Procter`. "
        f"`GET /v1/counsel` lists the names (MCP: `get_counsel_catalog`). Another name {_NO_MATCH} A blank name is refused."
    )
    return fields.List(
        fields.Str(validate=validate.Regexp(r"\s*\S", error="Provide a firm name or omit this filter.")),
        load_default=[],
        metadata={} if side is None else {"description": description},
    )


def pe_filter_list_field(side: DealSide) -> fields.List[str]:
    """Reject invalid PE flags before a search can silently drop a filter."""
    return fields.List(
        fields.Str(
            validate=validate.OneOf(
                ("true", "false"),
                error="Unknown PE flag {input!r}. Valid values: {choices}.",
            )
        ),
        load_default=[],
        metadata={"description": pe_flag_description(side, as_filter=True)},
    )


PRICE_RANGE_DESCRIPTION = (
    "Price ranges in US dollars. Each range includes its lower bound and excludes its upper "
    "bound, so a deal of exactly 100M is in `100M - 250M`."
)


def price_bucket_list_field() -> fields.List[str]:
    """A price-range filter: repeatable, each value one of `TRANSACTION_PRICE_BUCKETS`.

    An unknown label is a 422 naming the field, the value, and the valid labels.
    """
    return fields.List(
        fields.Str(
            validate=validate.OneOf(
                TRANSACTION_PRICE_BUCKETS,
                error="Unknown price bucket {input!r}. Valid values: {choices}.",
            )
        ),
        load_default=[],
        metadata={
            "description": (
                f"{PRICE_RANGE_DESCRIPTION} Repeat the parameter to match any of several ranges. "
                "In a hand-written URL, write `20B+` as `20B%2B`."
            ),
        },
    )


def _validate_nonblank_text_query(value: str) -> None:
    try:
        validate_text_query_syntax(value)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


class SearchArgsPayload(TypedDict):
    year: list[int]
    year_min: int | None
    year_max: int | None
    target: list[str]
    acquirer: list[str]
    standard_id: list[str]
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
    filed_after: str | None
    filed_before: str | None
    agreement_uuid: str | None
    section_uuid: str | None
    text_query: str | None
    text_match_mode: str
    include_dump: bool
    count_mode: str
    sort_by: str
    sort_direction: str
    page: int
    page_size: int


class SectionsArgsPayload(SearchArgsPayload):
    metadata: list[str]
    include_xml: bool


class SectionsArgsSchema(Schema):
    year = year_list_field()
    year_min = year_bound_field("Earliest")
    year_max = year_bound_field("Latest")
    filed_after = filing_date_field(inclusive=True)
    filed_before = filing_date_field(inclusive=False)
    target = company_list_field("target")
    acquirer = company_list_field("acquirer")
    standard_id = fields.List(
        taxonomy_id_field(),
        load_default=[],
        metadata={
            "description": (
                "Clause type taxonomy standard IDs (Clause Type in the Search UI). "
                "These are the node IDs from `GET /v1/taxonomy` (the MCP tools "
                "get_clause_taxonomy and suggest_clause_families return the same IDs), such "
                "as `ma.governing_law`. "
                "Parent IDs expand to include descendant taxonomy nodes. "
                "Labels cover part of the agreements, so a filter returns only labeled "
                "agreements, and a missing result does not mean that the clause is absent. "
                "An unrecognized ID matches nothing. The REST response does not report it; "
                "the MCP tools list it under interpretation.unrecognized_standard_ids."
            ),
            "example": ["ma.termination.fee.target"],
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
    metadata = fields.List(
        fields.Str(validate=validate.OneOf(SECTIONS_RESULT_METADATA_FIELDS)),
        load_default=[],
        metadata={
            "description": (
                "Additional agreement metadata fields to include in each result under "
                "`results[].metadata`. Repeat query key for multiple values."
            ),
            "example": ["deal_type", "target_industry"],
        },
    )
    agreement_uuid = id_filter_field("agreement")
    section_uuid = id_filter_field("section", example=EXAMPLE_SECTION_UUID)
    text_query = fields.Str(
        load_default=None,
        allow_none=True,
        validate=validate.And(
            validate.Length(max=256),
            _validate_nonblank_text_query,
        ),
        metadata={
            "description": (
                "Literal section-text query that ignores case, accents, and whether quotes and "
                "apostrophes are straight or curly. It searches the body of "
                "a section, not the article or section heading, so a section with the words only in "
                "its heading does not match. To find a clause by its subject, filter by "
                "`standard_id`, which returns labeled agreements only. A single trailing `*` "
                "on a word enables prefix matching. Boolean-looking punctuation is "
                "tokenized as literal separators rather than interpreted as operators."
            ),
            "example": "termination fee",
        },
    )
    text_match_mode = fields.Str(
        load_default="phrase",
        validate=validate.OneOf(["phrase", "all_terms", "any_terms"]),
        metadata={
            "description": (
                "Text matching behavior. `phrase` preserves term order; `all_terms` "
                "requires every term; `any_terms` requires at least one term."
            ),
            "example": "phrase",
        },
    )

    @validates_schema
    def validate_text_search_mode(
        self,
        data: dict[str, object],
        **_: object,
    ) -> None:
        text_query = data.get("text_query")
        if not isinstance(text_query, str) or not text_query.strip():
            return
        match_mode = data.get("text_match_mode", "phrase")
        page = data.get("page", 1)
        if isinstance(page, int) and page > MAX_TEXT_SEARCH_PAGE:
            raise ValidationError(
                {
                    "page": [
                        f"Text search supports pages up to {MAX_TEXT_SEARCH_PAGE}; "
                        "add filters to narrow the result set."
                    ]
                }
            )
        try:
            compile_boolean_text_query(text_query, str(match_mode))
        except ValueError as exc:
            raise ValidationError({"text_query": [str(exc)]}) from exc
    count_mode = fields.Str(
        load_default="auto",
        validate=validate.OneOf(["auto", "exact"]),
        metadata={
            "description": (
                "`auto` may estimate totals for broad or paginated searches. "
                "`exact` requests a full count. If it times out, check count_metadata for an estimate."
            ),
            "example": "auto",
        },
    )
    sort_by = fields.Str(
        load_default="year",
        validate=validate.OneOf(["year", "target", "acquirer"]),
        metadata={"description": "Sort key. One of: `year`, `target`, `acquirer`."},
    )
    sort_direction = fields.Str(
        load_default="desc",
        validate=validate.OneOf(["asc", "desc"]),
        metadata={"description": "Sort direction. One of: `asc`, `desc`."},
    )
    page = fields.Int(
        load_default=1,
        validate=validate.Range(max=MAX_PAGING_VALUE),
        metadata={"description": "1-based page number.", "example": 1},
    )
    page_size = fields.Int(
        load_default=25,
        metadata={
            "description": SEARCH_PAGE_SIZE_TEXT,
            "example": 25,
        },
    )
    include_dump = fields.Bool(
        load_default=True,
        metadata={
            "description": (
                "When false, omit `dump_version` from the response body. "
                "The API still sends the `X-Pandects-Dump-Hash` header when the release manifest is available."
            ),
        },
    )
    include_xml = fields.Bool(
        load_default=False,
        metadata={
            "description": "Deprecated compatibility parameter. Section search results include section XML for all callers.",
        },
    )


class SectionsResultMetadataSchema(IndustryLabelsSchema):
    filing_date = fields.Str(allow_none=True)
    prob_filing = fields.Float(allow_none=True)
    filing_company_name = fields.Str(allow_none=True)
    filing_company_cik = fields.Str(allow_none=True)
    form_type = fields.Str(allow_none=True)
    exhibit_type = fields.Str(allow_none=True)
    transaction_price_total = fields.Float(allow_none=True)
    transaction_price_stock = fields.Float(allow_none=True)
    transaction_price_cash = fields.Float(allow_none=True)
    transaction_price_assets = fields.Float(allow_none=True)
    transaction_price_rollover = fields.Float(allow_none=True)
    transaction_price_buyer_owned = fields.Float(allow_none=True)
    transaction_consideration = fields.Str(allow_none=True)
    target_type = fields.Str(allow_none=True)
    acquirer_type = fields.Str(allow_none=True)
    target_industry = fields.Str(allow_none=True)
    acquirer_industry = fields.Str(allow_none=True)
    announce_date = fields.Str(allow_none=True)
    close_date = fields.Str(allow_none=True)
    deal_status = fields.Str(allow_none=True)
    attitude = fields.Str(allow_none=True)
    deal_type = fields.Str(allow_none=True)
    purpose = fields.Str(allow_none=True)
    target_pe = pe_flag_field("target")
    acquirer_pe = pe_flag_field("acquirer")
    url = fields.Str(allow_none=True)


class SectionItemSchema(StandardIdLabelsSchema):
    id = fields.Str(required=True)
    agreement_uuid = fields.Str(required=True)
    section_uuid = fields.Str(required=True)
    standard_id = fields.List(fields.Str(), required=True)
    xml = fields.Str()
    article_title = fields.Str(required=True, allow_none=True)
    section_title = fields.Str(required=True, allow_none=True)
    acquirer = fields.Str(required=True, allow_none=True)
    target = fields.Str(required=True, allow_none=True)
    year = fields.Int(required=True, allow_none=True)
    verified = fields.Bool(required=True)
    metadata = fields.Nested(
        lambda: SectionsResultMetadataSchema(),
        required=False,
        allow_none=True,
    )

    @post_dump
    def _drop_missing_xml(self, data: dict[str, object], **_kwargs: object) -> dict[str, object]:
        if data.get("xml") is None:
            _ = data.pop("xml", None)
        return data


class AccessInfoSchema(Schema):
    tier = fields.Str(required=True, validate=validate.OneOf(("anonymous", "user", "api_key")))
    message = fields.Str(required=True, allow_none=True)


class DumpVersionInfoSchema(Schema):
    hash = fields.Str(required=True)
    dump_ts = fields.Str(required=True)


class SectionsResponseSchema(Schema):
    results: object = cast(
        object,
        fields.List(
            fields.Nested(SectionItemSchema),
            required=True,
        ),
    )
    access = fields.Nested(AccessInfoSchema, required=True)
    page = fields.Int(required=True)
    page_size = fields.Int(required=True)
    total_count = fields.Int(required=True)
    total_agreement_count = fields.Int(required=False)
    total_count_is_approximate = fields.Bool(required=True)
    count_metadata = fields.Dict(
        required=True,
        metadata={
            "description": (
                "How total_count was computed: `mode` (exact/estimated), `method`, "
                "`planning_reliability`, `exact_count_requested`. When the total is approximate, "
                "`method` says what it is. `filtered_lower_bound` is a minimum. "
                "`fulltext_candidate_count` is a maximum: it counts the sections that contain the "
                "indexed words of a phrase in any order. `table_estimate` is a database estimate."
            ),
        },
    )
    interpretation = fields.Dict(required=True)
    total_pages = fields.Int(required=True)
    has_next = fields.Bool(required=True)
    has_prev = fields.Bool(required=True)
    next_num = fields.Int(allow_none=True, required=True)
    prev_num = fields.Int(allow_none=True, required=True)
    dump_version = fields.Nested(DumpVersionInfoSchema, allow_none=True)


__all__ = [
    "AccessInfoSchema",
    "DumpVersionInfoSchema",
    "SECTIONS_RESULT_METADATA_FIELDS",
    "SearchArgsPayload",
    "SectionsArgsPayload",
    "SectionsArgsSchema",
    "SectionsResponseSchema",
    "SectionsResultMetadataSchema",
    "SectionItemSchema",
]
