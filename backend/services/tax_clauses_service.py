from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Protocol, cast

from marshmallow import ValidationError
from sqlalchemy import and_, asc, desc, false
from sqlalchemy.exc import DatabaseError
from sqlalchemy.sql.elements import ColumnElement

from backend.core.fulltext_slots import sort_slot
from backend.core.pagination import clamp_page_size, search_max_page_size
from backend.services.agreements.listing import served_agreements_query
from backend.services.filtering import (
    agreement_is_public_eligible_expr,
    apply_agreement_filters,
    has_agreement_filters,
)
from backend.models.main_db import (
    clause_section_join_condition,
    expand_tax_clause_taxonomy_standard_ids_cached,
    tax_clause_standard_id_filter_expr,
    xml_latest_ok_filter,
    year_from_filing_date_value,
)
from backend.core.deps import (
    AccessContextProtocol,
    AgreementsDeps,
    CachedExactQueryCountProtocol,
)
from backend.services.search_counts import build_search_count_cache_key
from backend.services.taxonomy_service import names_tax_representation
from backend.services.text_search_plans import (
    PAGE_TOO_SLOW_MESSAGE,
    budgeted_exact_count,
    budgeted_page_total,
    is_statement_timeout_error,
)
from backend.core.text_search import TEXT_SEARCH_MAX_STATEMENT_SECONDS
from backend.schemas.tax_clauses import TaxClausesArgsPayload
from backend.core.runtime_utils import pagination_metadata, row_mapping_as_dict


@dataclass(frozen=True)
class TaxClausesServiceDeps:
    db: Any
    AgreementCounsel: Any
    Agreements: Any
    Clauses: Any
    Counsel: Any
    Sections: Any
    TaxClauseAssignment: Any
    TaxClauseTaxonomyL1: Any
    TaxClauseTaxonomyL2: Any
    TaxClauseTaxonomyL3: Any
    XML: Any
    _cached_exact_query_count: CachedExactQueryCountProtocol


class _Query(Protocol):
    def filter(self, *args: object) -> "_Query": ...
    def order_by(self, *args: object) -> "_Query": ...
    def distinct(self) -> "_Query": ...
    def execution_options(self, **options: object) -> "_Query": ...
    def offset(self, n: int) -> "_Query": ...
    def limit(self, n: int) -> "_Query": ...
    def all(self) -> list[object]: ...
    def count(self) -> int: ...


def _tax_id_filter(tax_standard_ids: list[str]) -> ColumnElement[bool]:
    key = tuple(sorted({value for value in tax_standard_ids if value}))
    expanded = list(expand_tax_clause_taxonomy_standard_ids_cached(key))
    return tax_clause_standard_id_filter_expr(expanded) if expanded else false()


def run_tax_clauses(
    deps: TaxClausesServiceDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: TaxClausesArgsPayload,
) -> dict[str, object]:
    db = deps.db
    agreement_counsel = deps.AgreementCounsel
    counsel = deps.Counsel
    agreements = deps.Agreements
    clauses = deps.Clauses
    tax_clause_assignment = deps.TaxClauseAssignment
    xml = deps.XML

    tax_standard_ids = parsed_args["tax_standard_id"]
    section_uuid = parsed_args["section_uuid"]
    clause_uuid = parsed_args["clause_uuid"]
    include_rep_warranty = parsed_args["include_rep_warranty"]
    count_mode = parsed_args["count_mode"]
    sort_by = parsed_args["sort_by"]
    sort_direction = parsed_args["sort_direction"]
    page = parsed_args["page"]
    page_size = parsed_args["page_size"]

    if page < 1:
        page = 1
    page_size = clamp_page_size(
        page_size,
        max_page_size=search_max_page_size(is_authenticated=ctx.is_authenticated),
    )

    q = cast(
        _Query,
        db.session.query(clauses.clause_uuid.label("clause_uuid"))
        .join(deps.Sections, clause_section_join_condition(clauses, deps.Sections))
        .join(agreements, clauses.agreement_uuid == agreements.agreement_uuid)
        .join(
            xml,
            and_(
                clauses.agreement_uuid == xml.agreement_uuid,
                clauses.xml_version == xml.version,
                xml_latest_ok_filter(),
            ),
        )
        .filter(
            clauses.module == "tax",
            agreement_is_public_eligible_expr(agreements),
        ),
    )

    # Without the flag, a search leaves out clauses inside representations, unless
    # its taxonomy filter names a tax representation.
    if include_rep_warranty is None:
        include_rep_warranty = names_tax_representation(tax_standard_ids)
    if not include_rep_warranty:
        q = q.filter(clauses.context_type != "rep_warranty")

    q = cast(
        _Query,
        apply_agreement_filters(
            q,
            agreements,
            cast(dict[str, object], cast(object, parsed_args)),
            agreement_counsel=agreement_counsel,
            counsel=counsel,
        ),
    )

    if tax_standard_ids:
        q = q.filter(_tax_id_filter(tax_standard_ids))

    if section_uuid and section_uuid.strip():
        q = q.filter(clauses.section_uuid == section_uuid.strip())
    if clause_uuid and clause_uuid.strip():
        q = q.filter(clauses.clause_uuid == clause_uuid.strip())

    descending = sort_direction == "desc"
    if sort_by == "year":
        primary_sort = agreements.filing_date
    elif sort_by == "target":
        primary_sort = agreements.target
    else:
        primary_sort = agreements.acquirer
    if descending:
        q = q.order_by(
            desc(primary_sort),
            desc(clauses.agreement_uuid),
            asc(clauses.section_uuid),
            asc(clauses.clause_order),
        )
    else:
        q = q.order_by(
            asc(primary_sort),
            asc(clauses.agreement_uuid),
            asc(clauses.section_uuid),
            asc(clauses.clause_order),
        )

    offset = (page - 1) * page_size
    page_query = q.execution_options(max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS)
    try:
        # No index can serve the other orders.
        with nullcontext() if sort_by == "year" else sort_slot(db.engine):
            page_rows = page_query.offset(offset).limit(page_size + 1).all()
    except DatabaseError as exc:
        if not is_statement_timeout_error(exc):
            raise
        db.session.rollback()
        raise ValidationError({"page": [PAGE_TOO_SLOW_MESSAGE]}) from exc
    has_next = len(page_rows) > page_size
    item_rows = page_rows[:page_size]

    clause_uuids: list[str] = []
    for row in item_rows:
        value = row_mapping_as_dict(row).get("clause_uuid")
        if isinstance(value, str):
            clause_uuids.append(value)

    count_cache_key = build_search_count_cache_key("tax_clauses", parsed_args)
    total_count, total_count_is_approximate, count_method = budgeted_page_total(
        db,
        cached_exact_query_count=deps._cached_exact_query_count,
        # DISTINCT changes no row here. It keeps MariaDB from merging the query into
        # COUNT(*), where it would test the taxonomy EXISTS on every tax clause.
        query=q.distinct() if tax_standard_ids else q,
        cache_key=count_cache_key,
        fresh=count_mode == "exact",
        page=page,
        page_size=page_size,
        item_count=len(item_rows),
        has_next=has_next,
    )
    unfiltered = not (
        tax_standard_ids
        or (section_uuid and section_uuid.strip())
        or (clause_uuid and clause_uuid.strip())
        or has_agreement_filters(cast(dict[str, object], cast(object, parsed_args)))
    )
    if count_method == "filtered_lower_bound" and has_next and unfiltered:
        # Without the joins, one index answers in milliseconds. The rows can include
        # clauses of agreements that are not served, so the number is an estimate.
        clause_rows = db.session.query(clauses.clause_uuid).filter(clauses.module == "tax")
        if not include_rep_warranty:
            clause_rows = clause_rows.filter(clauses.context_type != "rep_warranty")
        estimate = budgeted_exact_count(
            db,
            cached_exact_query_count=deps._cached_exact_query_count,
            query=clause_rows,
            cache_key=f"{count_cache_key}:clause-rows",
        )
        # A true total cannot be smaller than the matches this page shows.
        if estimate is not None and estimate >= total_count:
            total_count, count_method = estimate, "table_estimate"

    details_by_uuid: dict[str, dict[str, object]] = {}
    assignments_by_uuid: dict[str, list[str]] = {}
    if clause_uuids:
        detail_rows = (
            db.session.query(
                clauses.clause_uuid.label("clause_uuid"),
                clauses.agreement_uuid.label("agreement_uuid"),
                clauses.section_uuid.label("section_uuid"),
                clauses.clause_text.label("clause_text"),
                clauses.anchor_label.label("anchor_label"),
                clauses.context_type.label("context_type"),
                clauses.source_method.label("source_method"),
                agreements.filing_date.label("filing_date"),
                agreements.target.label("target"),
                agreements.acquirer.label("acquirer"),
                agreements.verified.label("verified"),
                agreements.transaction_price_total.label("transaction_price_total"),
                agreements.transaction_consideration.label("transaction_consideration"),
                agreements.deal_status.label("deal_status"),
                agreements.deal_type.label("deal_type"),
                agreements.target_counsel.label("target_counsel"),
                agreements.acquirer_counsel.label("acquirer_counsel"),
            )
            .join(agreements, clauses.agreement_uuid == agreements.agreement_uuid)
            .filter(clauses.clause_uuid.in_(clause_uuids))
            .all()
        )
        for row in detail_rows:
            row_map = row_mapping_as_dict(row)
            row_clause_uuid = row_map.get("clause_uuid")
            if isinstance(row_clause_uuid, str):
                details_by_uuid[row_clause_uuid] = row_map

        assignment_rows = cast(
            list[tuple[object, object]],
            db.session.query(
                tax_clause_assignment.clause_uuid,
                tax_clause_assignment.standard_id,
            )
            .filter(tax_clause_assignment.clause_uuid.in_(clause_uuids))
            .all(),
        )
        for clause_uuid_value, standard_id_value in assignment_rows:
            if isinstance(clause_uuid_value, str) and isinstance(standard_id_value, str):
                assignments_by_uuid.setdefault(clause_uuid_value, []).append(standard_id_value)

    meta = pagination_metadata(
        total_count=total_count,
        page=page,
        page_size=page_size,
        has_next_override=has_next,
        total_count_is_approximate=total_count_is_approximate,
    )

    results: list[dict[str, object]] = []
    for clause_uuid_value in clause_uuids:
        detail = details_by_uuid.get(clause_uuid_value)
        if detail is None:
            raise RuntimeError(
                f"Clause UUID {clause_uuid_value} missing from detail lookup."
            )
        results.append(
            {
                "id": clause_uuid_value,
                "clause_uuid": clause_uuid_value,
                "agreement_uuid": detail.get("agreement_uuid"),
                "section_uuid": detail.get("section_uuid"),
                "clause_text": detail.get("clause_text"),
                "anchor_label": detail.get("anchor_label"),
                "context_type": detail.get("context_type"),
                "source_method": detail.get("source_method"),
                "tax_standard_ids": sorted(set(assignments_by_uuid.get(clause_uuid_value, []))),
                "year": year_from_filing_date_value(detail.get("filing_date")),
                "target": detail.get("target"),
                "acquirer": detail.get("acquirer"),
                "verified": (
                    bool(detail.get("verified"))
                    if detail.get("verified") is not None
                    else False
                ),
                "transaction_price_total": detail.get("transaction_price_total"),
                "transaction_consideration": detail.get("transaction_consideration"),
                "deal_status": detail.get("deal_status"),
                "deal_type": detail.get("deal_type"),
                "target_counsel": detail.get("target_counsel"),
                "acquirer_counsel": detail.get("acquirer_counsel"),
            }
        )

    return {
        "results": results,
        "access": {
            "tier": ctx.tier,
            "message": None
            if ctx.is_authenticated
            else "Limited mode: sign in to unlock full pagination and use the MCP server.",
        },
        "count_metadata": {
            "mode": "estimated" if total_count_is_approximate else "exact",
            "method": count_method,
            "planning_reliability": (
                "high" if not total_count_is_approximate
                else "medium" if count_method == "table_estimate" else "low"
            ),
            "exact_count_requested": count_mode == "exact",
        },
        **meta,
    }


# ---------------------------------------------------------------------------
# Tax-module clauses for one agreement or section
# ---------------------------------------------------------------------------


def _record_sections(
    deps: AgreementsDeps, *, agreement_uuid: str | None, section_uuid: str | None
) -> Any:
    """Sections in the public, latest verified XML for this agreement or section."""
    sections = deps.Sections
    query = served_agreements_query(deps, sections.section_uuid).join(
        sections,
        and_(
            sections.agreement_uuid == deps.Agreements.agreement_uuid,
            sections.xml_version == deps.XML.version,
        ),
    )
    if agreement_uuid is not None:
        query = query.filter(sections.agreement_uuid == agreement_uuid)
    if section_uuid is not None:
        query = query.filter(sections.section_uuid == section_uuid)
    return query


def tax_record_is_served(
    deps: AgreementsDeps, *, agreement_uuid: str | None = None, section_uuid: str | None = None
) -> bool:
    """Whether the public agreement and section routes serve this record.

    An unknown, hidden, or unverified record has no clauses to return, like a served
    record without any. Only this check tells them apart.
    """
    if agreement_uuid is not None:
        agreements = deps.Agreements
        query = served_agreements_query(deps, agreements.agreement_uuid).filter(
            agreements.agreement_uuid == agreement_uuid
        )
    else:
        query = _record_sections(deps, agreement_uuid=None, section_uuid=section_uuid)
    return query.first() is not None


def _record_clauses(
    deps: AgreementsDeps, *, agreement_uuid: str | None, section_uuid: str | None
) -> Any:
    sections, clauses = deps.Sections, deps.Clauses
    query = _record_sections(deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid)
    return query.join(clauses, clause_section_join_condition(clauses, sections)).with_entities(
        clauses.clause_uuid.label("clause_uuid")
    )


def record_has_clause_labels(
    deps: AgreementsDeps, *, agreement_uuid: str | None, section_uuid: str | None
) -> bool:
    """A clause of any module or a clause-family label proves that labeling ran."""
    clauses = _record_clauses(deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid)
    if clauses.first() is not None:
        return True
    labels, sections = deps.LatestSectionsSearchStandardId, deps.Sections
    query = _record_sections(deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid)
    return query.join(
        labels,
        and_(
            labels.agreement_uuid == sections.agreement_uuid,
            labels.section_uuid == sections.section_uuid,
        ),
    ).filter(labels.standard_id.like("ma.%")).first() is not None


def _tax_clause_id_query(
    deps: AgreementsDeps,
    *,
    agreement_uuid: str | None = None,
    section_uuid: str | None = None,
) -> Any:
    """Distinct tax-module clause ids matching the filters, in document order.

    Kept separate from the row fetch so callers can count and paginate on whole
    clauses. Paginating the joined row set instead would slice mid-clause and
    silently drop taxonomy assignments from the boundary clause.
    """
    clauses, sections = deps.Clauses, deps.Sections
    query = _record_clauses(
        deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid
    ).filter(clauses.module == "tax")
    return query.order_by(
        asc(sections.article_order),
        asc(sections.section_order),
        asc(clauses.section_uuid),
        asc(clauses.clause_order),
    )


def tax_clause_count(
    deps: AgreementsDeps,
    *,
    agreement_uuid: str | None = None,
    section_uuid: str | None = None,
    tax_standard_id: list[str] | None = None,
) -> int:
    ids = _tax_clause_id_query(deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid)
    if tax_standard_id:
        ids = ids.filter(_tax_id_filter(tax_standard_id))
    return cast(int, ids.order_by(None).count())


def tax_clause_rows(
    deps: AgreementsDeps,
    *,
    agreement_uuid: str | None = None,
    section_uuid: str | None = None,
    tax_standard_id: list[str] | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict[str, object]]:
    clauses, sections, assignments = deps.Clauses, deps.Sections, deps.TaxClauseAssignment
    query = _tax_clause_id_query(deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid)
    if limit is not None or offset or tax_standard_id:
        # Filter page membership only. Keep all assignments for each selected clause.
        ids = query.filter(_tax_id_filter(tax_standard_id)) if tax_standard_id else query
        if offset:
            ids = ids.offset(offset)
        if limit is not None:
            ids = ids.limit(limit)
        page_clause_uuids = [row.clause_uuid for row in ids.all()]
        if not page_clause_uuids:
            return []
        query = query.filter(clauses.clause_uuid.in_(page_clause_uuids))

    rows = (
        query.outerjoin(assignments, assignments.clause_uuid == clauses.clause_uuid)
        .with_entities(
            clauses.clause_uuid,
            clauses.agreement_uuid,
            clauses.section_uuid,
            sections.article_title,
            sections.section_title,
            clauses.anchor_label,
            clauses.start_char,
            clauses.end_char,
            clauses.clause_text,
            clauses.context_type,
            assignments.standard_id,
        )
        .order_by(asc(assignments.standard_id))
        .all()
    )

    grouped: dict[str, dict[str, object]] = {}
    for row in rows:
        row_map = row_mapping_as_dict(cast(object, row))
        clause_uuid = str(row_map["clause_uuid"])
        grouped_row = grouped.get(clause_uuid)
        if grouped_row is None:
            grouped_row = {
                "clause_uuid": clause_uuid,
                "agreement_uuid": row_map.get("agreement_uuid"),
                "section_uuid": row_map.get("section_uuid"),
                "article_title": row_map.get("article_title"),
                "section_title": row_map.get("section_title"),
                "anchor_label": row_map.get("anchor_label"),
                "start_char": row_map.get("start_char"),
                "end_char": row_map.get("end_char"),
                "clause_text": row_map.get("clause_text"),
                "context_type": row_map.get("context_type"),
                "standard_ids": [],
            }
            grouped[clause_uuid] = grouped_row
        standard_id = row_map.get("standard_id")
        if isinstance(standard_id, str) and standard_id:
            standard_ids = cast(list[str], grouped_row["standard_ids"])
            if standard_id not in standard_ids:
                standard_ids.append(standard_id)
    return list(grouped.values())


__all__ = [
    "TaxClausesServiceDeps",
    "record_has_clause_labels",
    "run_tax_clauses",
    "tax_clause_count",
    "tax_clause_rows",
    "tax_record_is_served",
]
