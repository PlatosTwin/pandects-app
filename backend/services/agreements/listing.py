"""Agreement listings: GET /v1/agreements (keyset) and GET /v1/agreements-index."""

from __future__ import annotations

from typing import Any, cast

from sqlalchemy import Column, Integer, MetaData, String, Table, asc, desc, or_

from backend.core.deps import AccessContextProtocol, AgreementsDeps
from backend.core.pagination import (
    AUTHENTICATED_MAX_PAGE_SIZE,
    XML_MAX_PAGE_SIZE,
    clamp_page_size,
    search_max_page_size,
)
from backend.services.filtering import (
    agreement_is_public_eligible_expr,
    apply_agreement_filters,
    escape_like_literal,
    is_filing_year_query,
)
from backend.schemas.public_api import AgreementsBulkArgsPayload
from backend.services.agreements.metadata import (
    agreement_metadata_columns,
    row_to_agreement_metadata,
    to_float_or_none,
)
from backend.models.main_db import (
    MAIN_SCHEMA_TOKEN,
    agreement_latest_xml_join_condition,
    section_latest_xml_join_condition,
)
from backend.core.runtime_utils import (
    decode_agreements_cursor,
    encode_agreements_cursor,
    pagination_metadata,
    row_mapping_as_dict,
    to_int,
)


def args_mapping(parsed_args: object) -> dict[str, object]:
    return cast(dict[str, object], parsed_args)


def served_agreements_query(deps: AgreementsDeps, *columns: Any) -> Any:
    """A query over the agreements the public surfaces serve, selecting ``columns``.

    Each row is an agreement joined to its latest verified XML, limited to
    public-eligible agreements.
    """
    agreements = deps.Agreements
    return (
        deps.db.session.query(*columns)
        .select_from(agreements)
        .join(deps.XML, agreement_latest_xml_join_condition())
        .filter(agreement_is_public_eligible_expr(agreements))
    )


def served_sections_query(deps: AgreementsDeps, *columns: Any) -> Any:
    """A query over the latest sections the public surfaces serve, selecting ``columns``."""
    sections, agreements = deps.Sections, deps.Agreements
    return (
        deps.db.session.query(*columns)
        .select_from(sections)
        .join(deps.XML, section_latest_xml_join_condition())
        .join(agreements, agreements.agreement_uuid == sections.agreement_uuid)
        .filter(agreement_is_public_eligible_expr(agreements))
    )


def served_counsel_ids(deps: Any) -> Any:
    """The firms that at least one served agreement names, for an ``in_`` filter.

    ``counsel`` also holds rows that no served agreement names, such as the old
    row of a folded spelling. The catalogs must not offer them as filter values.
    """
    links = deps.AgreementCounsel
    return served_agreements_query(deps, links.counsel_id).join(
        links, links.agreement_uuid == deps.Agreements.agreement_uuid
    )


def section_exists_filter(deps: AgreementsDeps, section_uuid: str) -> Any:
    """True for an agreement whose served XML version holds the section ``section_uuid``.

    Use in a query built by ``served_agreements_query``: it correlates on the
    agreements and XML rows of that query.
    """
    sections = deps.Sections
    return (
        deps.db.session.query(sections.section_uuid)
        .filter(
            sections.agreement_uuid == deps.Agreements.agreement_uuid,
            sections.section_uuid == section_uuid,
            sections.xml_version == deps.XML.version,
        )
        .exists()
    )


# ---------------------------------------------------------------------------
# GET /v1/agreements (keyset listing)
# ---------------------------------------------------------------------------


def list_agreements(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: AgreementsBulkArgsPayload,
) -> dict[str, object]:
    include_xml = parsed_args["include_xml"]
    page_size = clamp_page_size(
        parsed_args["page_size"],
        max_page_size=XML_MAX_PAGE_SIZE if include_xml else AUTHENTICATED_MAX_PAGE_SIZE,
    )
    after_agreement_uuid = decode_agreements_cursor(parsed_args["cursor"])

    agreements = deps.Agreements
    q = served_agreements_query(deps, *agreement_metadata_columns(deps))
    if include_xml:
        q = q.add_columns(deps.XML.xml.label("xml"))
    q = apply_agreement_filters(
        q,
        agreements,
        args_mapping(parsed_args),
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    )

    section_uuid = parsed_args["section_uuid"]
    if section_uuid and section_uuid.strip():
        q = q.filter(section_exists_filter(deps, section_uuid.strip()))

    if after_agreement_uuid:
        q = q.filter(agreements.agreement_uuid > after_agreement_uuid)

    rows = cast(
        list[object],
        q.order_by(asc(agreements.agreement_uuid)).limit(page_size + 1).all(),
    )
    has_next = len(rows) > page_size
    page_rows = rows[:page_size]

    results: list[dict[str, object]] = []
    for row in page_rows:
        row_map = row_mapping_as_dict(row)
        payload = row_to_agreement_metadata(row_map)
        if include_xml:
            payload["xml"] = row_map.get("xml")
        results.append(payload)

    next_cursor: str | None = None
    if has_next:
        last_agreement_uuid = row_mapping_as_dict(page_rows[-1]).get("agreement_uuid")
        if not isinstance(last_agreement_uuid, str) or not last_agreement_uuid:
            raise RuntimeError("Agreements list query returned a row without agreement_uuid.")
        next_cursor = encode_agreements_cursor(last_agreement_uuid)

    return {
        "results": results,
        "access": {
            "tier": ctx.tier,
            "message": None
            if ctx.is_authenticated
            else "XML access requires authentication. Use include_xml=true with a signed-in user or API key.",
        },
        "page_size": page_size,
        "returned_count": len(results),
        "has_next": has_next,
        "next_cursor": next_cursor,
    }


# ---------------------------------------------------------------------------
# GET /v1/agreements-index
# ---------------------------------------------------------------------------


_AGREEMENT_INDEX = Table(
    "agreement_index_summary",
    MetaData(),
    Column("agreement_uuid", String),
    Column("year", Integer),
    Column("target", String),
    Column("acquirer", String),
    schema=MAIN_SCHEMA_TOKEN,
)


def indexed_agreements_query(deps: AgreementsDeps) -> Any:
    """Check current eligibility before counting or paging the last index refresh."""
    return served_agreements_query(deps, _AGREEMENT_INDEX.c.agreement_uuid).join(
        _AGREEMENT_INDEX,
        _AGREEMENT_INDEX.c.agreement_uuid == deps.Agreements.agreement_uuid,
    )


def agreements_index(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    page: int,
    page_size: int,
    sort_by: str,
    sort_direction: str,
    query: str,
) -> dict[str, object]:
    page = max(page, 1)
    page_size = clamp_page_size(
        page_size,
        max_page_size=search_max_page_size(is_authenticated=ctx.is_authenticated),
    )
    index = _AGREEMENT_INDEX.c
    agreements = deps.Agreements
    matches = indexed_agreements_query(deps)
    if query:
        if is_filing_year_query(query):
            matches = matches.filter(index.year == int(query))
        else:
            prefix = f"{escape_like_literal(query)}%"
            matches = matches.filter(
                or_(index.target.like(prefix, escape="!"), index.acquirer.like(prefix, escape="!"))
            )
    total_count = to_int(matches.count())
    sort_column = {"year": index.year, "target": index.target, "acquirer": index.acquirer}[sort_by]
    order = desc if sort_direction.lower() == "desc" else asc
    items = (
        matches.add_columns(
            index.year,
            index.target,
            index.acquirer,
            agreements.verified,
            agreements.transaction_consideration,
            agreements.transaction_price_total,
        )
        .order_by(order(sort_column), asc(index.agreement_uuid))
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    meta = pagination_metadata(total_count=total_count, page=page, page_size=page_size)

    results: list[dict[str, object]] = []
    for row in items:
        row_map = row_mapping_as_dict(row)
        results.append(
            {
                "agreement_uuid": row_map["agreement_uuid"],
                "year": row_map["year"],
                "target": row_map["target"],
                "acquirer": row_map["acquirer"],
                "consideration_type": row_map["transaction_consideration"],
                "total_consideration": to_float_or_none(row_map["transaction_price_total"]),
                "verified": bool(row_map["verified"]),
            }
        )
    return {"results": results, **meta}
