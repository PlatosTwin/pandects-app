"""Agreement listings: GET /v1/agreements (keyset) and GET /v1/agreements-index."""

from __future__ import annotations

from typing import Any, cast

from sqlalchemy import asc, text

from backend.core.deps import AccessContextProtocol, AgreementsDeps
from backend.core.pagination import (
    AUTHENTICATED_MAX_PAGE_SIZE,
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
from backend.models.main_db import agreement_latest_xml_join_condition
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
    page_size = clamp_page_size(parsed_args["page_size"], max_page_size=AUTHENTICATED_MAX_PAGE_SIZE)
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
    db = deps.db
    sort_column = {"year": "year", "target": "target", "acquirer": "acquirer"}.get(sort_by, "year")
    sort_direction_sql = "DESC" if sort_direction.lower() == "desc" else "ASC"
    where_clauses = ["1 = 1"]
    params: dict[str, object] = {}
    if query:
        if is_filing_year_query(query):
            where_clauses.append("year = :year_value")
            params["year_value"] = int(query)
        else:
            where_clauses.append(
                "(target LIKE :query_like ESCAPE '!' OR acquirer LIKE :query_like ESCAPE '!')"
            )
            params["query_like"] = f"{escape_like_literal(query)}%"
    where_sql = " AND ".join(where_clauses)
    total_count = to_int(
        cast(
            object,
            db.session.execute(
                text(
                    f"""
                    SELECT COUNT(agreement_uuid) AS total_count
                    FROM {deps._schema_prefix()}agreement_index_summary
                    WHERE {where_sql}
                    """
                ),
                params,
            ).scalar(),
        )
    )
    items = (
        db.session.execute(
            text(
                f"""
                SELECT agreement_uuid, year, target, acquirer, verified
                FROM {deps._schema_prefix()}agreement_index_summary
                WHERE {where_sql}
                ORDER BY {sort_column} {sort_direction_sql}, agreement_uuid ASC
                LIMIT :limit_value OFFSET :offset_value
                """
            ),
            {**params, "limit_value": page_size, "offset_value": (page - 1) * page_size},
        )
        .mappings()
        .all()
    )
    meta = pagination_metadata(total_count=total_count, page=page, page_size=page_size)

    # The summary table carries only the sortable columns; deal terms for the
    # visible page come from the agreements table by primary key.
    page_uuids = [
        str(uuid)
        for uuid in (row_mapping_as_dict(cast(object, row)).get("agreement_uuid") for row in items)
        if uuid
    ]
    deal_terms: dict[str, tuple[object, object]] = {}
    if page_uuids:
        agreements = deps.Agreements
        for term_row in (
            db.session.query(
                agreements.agreement_uuid,
                agreements.transaction_consideration,
                agreements.transaction_price_total,
            )
            .filter(agreements.agreement_uuid.in_(page_uuids))
            .all()
        ):
            deal_terms[str(term_row[0])] = (term_row[1], term_row[2])

    results: list[dict[str, object]] = []
    for row in items:
        row_map = row_mapping_as_dict(cast(object, row))
        verified_value = row_map.get("verified")
        consideration_type, total_consideration = deal_terms.get(
            str(row_map.get("agreement_uuid")), (None, None)
        )
        results.append(
            {
                "agreement_uuid": row_map.get("agreement_uuid"),
                "year": row_map.get("year"),
                "target": row_map.get("target"),
                "acquirer": row_map.get("acquirer"),
                "consideration_type": consideration_type,
                "total_consideration": to_float_or_none(total_consideration),
                "verified": bool(verified_value) if verified_value is not None else False,
            }
        )
    return {"results": results, **meta}
