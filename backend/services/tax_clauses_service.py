from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, cast

from marshmallow import ValidationError
from sqlalchemy import and_, asc, desc, false, func
from sqlalchemy.exc import DatabaseError
from sqlalchemy.sql.elements import ColumnElement

from backend.core.fulltext_slots import deep_page_slot, sort_slot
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
from backend.services.search_counts import DistinctCount, build_search_count_cache_key
from backend.services.release_counts import known_release_counts, release_counts
from backend.services.sections_service import excluded_agreement_uuids
from backend.services.taxonomy_service import (
    known_node_total,
    labeled_agreement_uuids,
    names_tax_representation,
)
from backend.services.text_search_plans import (
    budgeted_exact_count,
    budgeted_page_total,
    is_statement_timeout_error,
    page_too_slow_message,
)
from backend.core.text_search import TEXT_SEARCH_MAX_STATEMENT_SECONDS
from backend.schemas.tax_clauses import TaxClausesArgsPayload
from backend.core.runtime_utils import pagination_metadata, row_mapping_as_dict


_CLAUSES_PER_AGREEMENT = "tax_clauses_per_agreement"
# For a page further back, the clauses of most agreements are needed in any case, and the
# two steps took twice as long as one sort.
_AGREEMENT_FIRST_MAX_ROWS = 1000


@dataclass(frozen=True)
class TaxClausesServiceDeps:
    db: Any
    AgreementCounsel: Any
    Agreements: Any
    Clauses: Any
    Counsel: Any
    LatestSectionsSearch: Any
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


def _served_clauses_query(deps: TaxClausesServiceDeps, *columns: Any) -> Any:
    """Tax clauses of sections in the latest verified XML of their agreement."""
    clauses, xml = deps.Clauses, deps.XML
    return (
        deps.db.session.query(*columns)
        .select_from(clauses)
        .join(deps.Sections, clause_section_join_condition(clauses, deps.Sections))
        .join(
            xml,
            and_(
                clauses.agreement_uuid == xml.agreement_uuid,
                clauses.xml_version == xml.version,
                xml_latest_ok_filter(),
            ),
        )
        .filter(clauses.module == "tax")
    )


def _filter_agreements(deps: TaxClausesServiceDeps, query: Any, parsed_args: TaxClausesArgsPayload) -> Any:
    """Keep the public agreements that match the deal filters."""
    return apply_agreement_filters(
        query.filter(agreement_is_public_eligible_expr(deps.Agreements)),
        deps.Agreements,
        cast(dict[str, object], cast(object, parsed_args)),
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
    )


def tax_clauses_per_agreement(deps: TaxClausesServiceDeps) -> dict[str, tuple[int, int]]:
    """Each agreement's number of tax clauses outside and inside representations."""

    def _build() -> dict[str, tuple[int, int]]:
        owner, context = deps.Clauses.agreement_uuid, deps.Clauses.context_type
        rows = _served_clauses_query(deps, owner, context, func.count()).group_by(owner, context)
        counts: dict[str, tuple[int, int]] = {}
        for agreement_uuid, context_type, count in rows:
            outside, inside = counts.get(agreement_uuid, (0, 0))
            counts[agreement_uuid] = (
                (outside, inside + count) if context_type == "rep_warranty" else (outside + count, inside)
            )
        return counts

    return release_counts(_CLAUSES_PER_AGREEMENT, _build)


def _totals_from_release_counts(
    deps: TaxClausesServiceDeps,
    parsed_args: TaxClausesArgsPayload,
    excluded: tuple[str, ...],
    *,
    include_rep_warranty: bool,
) -> tuple[int | None, int | None]:
    """The exact numbers of matching clauses and agreements that the counts of the release give.

    A number is None if they cannot answer it or are not ready.
    """
    tax_standard_ids = parsed_args["tax_standard_id"]
    if tax_standard_ids:
        if (
            len(tax_standard_ids) != 1
            or not include_rep_warranty
            or has_agreement_filters(cast(dict[str, object], cast(object, parsed_args)))
        ):
            return None, None
        return known_node_total("tax_clauses", tax_standard_ids[0], excluded), None
    per_agreement = cast("dict[str, tuple[int, int]] | None", known_release_counts(_CLAUSES_PER_AGREEMENT))
    if per_agreement is None:
        return None, None
    found: list[int] = []
    for (agreement_uuid,) in _filter_agreements(
        deps, deps.db.session.query(deps.Agreements.agreement_uuid), parsed_args
    ):
        outside, inside = (0, 0) if agreement_uuid in excluded else per_agreement.get(agreement_uuid, (0, 0))
        found.append(outside + inside if include_rep_warranty else outside)
    return sum(found), sum(count > 0 for count in found)


def labeled_agreement_count(deps: TaxClausesServiceDeps, parsed_args: TaxClausesArgsPayload) -> int:
    """The agreements with tax clause labels that match the deal filters."""
    labeled = labeled_agreement_uuids("tax_clauses")
    matching = _filter_agreements(deps, deps.db.session.query(deps.Agreements.agreement_uuid), parsed_args)
    return sum(agreement_uuid in labeled for (agreement_uuid,) in matching)


class _ClauseCounts(NamedTuple):
    total: int
    approximate: bool
    method: str
    agreements: int | None


def _count_clauses(
    deps: TaxClausesServiceDeps,
    query: Any,
    parsed_args: TaxClausesArgsPayload,
    *,
    include_rep_warranty: bool,
    one_record: bool,
    page: int,
    page_size: int,
    row_count: int,
) -> _ClauseCounts:
    """The totals of a search after its page, which read ``row_count`` rows of ``query``.

    ``agreements`` is None unless ``count_mode`` is exact, the search has other pages, and
    the count fits its time.
    """
    clauses = deps.Clauses
    exact_requested = parsed_args["count_mode"] == "exact"
    has_next = row_count > page_size
    item_count = min(row_count, page_size)
    excluded = excluded_agreement_uuids(deps)
    cache_key = build_search_count_cache_key("tax_clauses", parsed_args, excluded)
    release_total = agreement_count = None
    if not one_record and (has_next or (page > 1 and not item_count)):
        release_total, agreement_count = _totals_from_release_counts(
            deps, parsed_args, excluded, include_rep_warranty=include_rep_warranty
        )
    # A true total cannot be smaller than the matches this page shows. The counts are then
    # from another release, and so is their number of agreements.
    if release_total is not None and item_count and release_total < (page - 1) * page_size + item_count:
        release_total = agreement_count = None
    if release_total is not None:
        total, approximate, method = release_total, False, "query_count"
    else:
        total, approximate, method = budgeted_page_total(
            deps.db,
            cached_exact_query_count=deps._cached_exact_query_count,
            # DISTINCT changes no row here. It keeps MariaDB from merging the query into
            # COUNT(*), where it would test the taxonomy EXISTS on every tax clause.
            query=query.distinct() if parsed_args["tax_standard_id"] else query,
            cache_key=cache_key,
            fresh=exact_requested,
            page=page,
            page_size=page_size,
            item_count=item_count,
            has_next=has_next,
        )
    unfiltered = not (
        one_record
        or parsed_args["tax_standard_id"]
        or has_agreement_filters(cast(dict[str, object], cast(object, parsed_args)))
    )
    if method == "filtered_lower_bound" and has_next and unfiltered:
        # Without the joins, one index answers in milliseconds. The rows can include
        # clauses of agreements that are not served, so the number is an estimate.
        clause_rows = deps.db.session.query(clauses.clause_uuid).filter(clauses.module == "tax")
        if not include_rep_warranty:
            clause_rows = clause_rows.filter(clauses.context_type != "rep_warranty")
        estimate = budgeted_exact_count(
            deps.db,
            cached_exact_query_count=deps._cached_exact_query_count,
            query=clause_rows,
            cache_key=f"{cache_key}:clause-rows",
        )
        # A true total cannot be smaller than the matches this page shows.
        if estimate is not None and estimate >= total:
            total, method = estimate, "table_estimate"
    if not exact_requested or approximate or (page == 1 and not has_next):
        agreement_count = None
    elif agreement_count is None:
        agreement_count = budgeted_exact_count(
            deps.db,
            cached_exact_query_count=deps._cached_exact_query_count,
            query=DistinctCount(query.order_by(None), clauses.agreement_uuid),
            cache_key=f"{cache_key}:agreements",
        )
    return _ClauseCounts(total, approximate, method, agreement_count)


def run_tax_clauses(
    deps: TaxClausesServiceDeps,
    *,
    ctx: AccessContextProtocol,
    parsed_args: TaxClausesArgsPayload,
) -> dict[str, object]:
    db = deps.db
    agreements = deps.Agreements
    clauses = deps.Clauses
    tax_clause_assignment = deps.TaxClauseAssignment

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

    # Without the flag, a search leaves out clauses inside representations, unless
    # its taxonomy filter names a tax representation.
    if include_rep_warranty is None:
        include_rep_warranty = names_tax_representation(tax_standard_ids)
    clause_filters: list[ColumnElement[bool]] = []
    if not include_rep_warranty:
        clause_filters.append(clauses.context_type != "rep_warranty")
    if tax_standard_ids:
        clause_filters.append(_tax_id_filter(tax_standard_ids))
    if section_uuid and section_uuid.strip():
        clause_filters.append(clauses.section_uuid == section_uuid.strip())
    if clause_uuid and clause_uuid.strip():
        clause_filters.append(clauses.clause_uuid == clause_uuid.strip())

    matching_clauses = _served_clauses_query(deps, clauses.clause_uuid.label("clause_uuid")).filter(*clause_filters)
    q = cast(
        _Query,
        _filter_agreements(
            deps,
            matching_clauses.join(agreements, clauses.agreement_uuid == agreements.agreement_uuid),
            parsed_args,
        ),
    )

    primary_sort = agreements.filing_date if sort_by == "year" else getattr(agreements, sort_by)
    order = desc if sort_direction == "desc" else asc
    q = q.order_by(
        order(primary_sort),
        order(clauses.agreement_uuid),
        asc(clauses.section_uuid),
        asc(clauses.clause_order),
    )

    offset = (page - 1) * page_size
    one_record = any((value or "").strip() for value in (section_uuid, clause_uuid, parsed_args["agreement_uuid"]))
    agreement_first = not one_record and offset + page_size < _AGREEMENT_FIRST_MAX_ROWS
    if sort_by != "year":
        # MariaDB sorts the names of all matching agreements.
        slot = sort_slot(db.engine)
    elif one_record or agreement_first:
        slot = nullcontext()
    else:
        slot = deep_page_slot(db.engine)
    try:
        with slot:
            deadline = time.monotonic() + TEXT_SEARCH_MAX_STATEMENT_SECONDS
            page_query = q
            if agreement_first:
                # Every clause sorts under its agreement. So the first agreements with a
                # match hold every row up to the end of the page, and the query does not
                # read and sort all the clauses. MariaDB turns an EXISTS into a join that
                # starts from every clause. A single-row lookup stops at the first one.
                first_match = (
                    matching_clauses.filter(clauses.agreement_uuid == agreements.agreement_uuid)
                    .correlate(agreements)
                    .limit(1)
                    .scalar_subquery()
                )
                leading = (
                    _filter_agreements(deps, db.session.query(agreements.agreement_uuid), parsed_args)
                    .filter(first_match.is_not(None))
                    .order_by(order(primary_sort), order(agreements.agreement_uuid))
                    .limit(offset + page_size + 1)
                    .execution_options(max_statement_time=TEXT_SEARCH_MAX_STATEMENT_SECONDS)
                    .all()
                )
                page_query = q.filter(clauses.agreement_uuid.in_([row[0] for row in leading]))
            # The two statements share one time limit. MariaDB takes 0 as no limit.
            seconds = max(0.1, round(deadline - time.monotonic(), 1))
            page_rows = (
                page_query.execution_options(max_statement_time=seconds).offset(offset).limit(page_size + 1).all()
            )
            counted = _count_clauses(
                deps,
                q,
                parsed_args,
                include_rep_warranty=include_rep_warranty,
                one_record=one_record,
                page=page,
                page_size=page_size,
                row_count=len(page_rows),
            )
    except DatabaseError as exc:
        if not is_statement_timeout_error(exc):
            raise
        db.session.rollback()
        raise ValidationError({"page": [page_too_slow_message(sort_by, page)]}) from exc
    has_next = len(page_rows) > page_size

    clause_uuids: list[str] = []
    for row in page_rows[:page_size]:
        value = row_mapping_as_dict(row).get("clause_uuid")
        if isinstance(value, str):
            clause_uuids.append(value)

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
        total_count=counted.total,
        page=page,
        page_size=page_size,
        has_next_override=has_next,
        total_count_is_approximate=counted.approximate,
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

    total_agreement_count = counted.agreements
    if count_mode == "exact" and page == 1 and not has_next:
        total_agreement_count = len({row["agreement_uuid"] for row in results})
    response: dict[str, object] = {
        "results": results,
        "access": {
            "tier": ctx.tier,
            "message": None
            if ctx.is_authenticated
            else "Limited mode: sign in to unlock full pagination and use the MCP server.",
        },
        "count_metadata": {
            "mode": "estimated" if counted.approximate else "exact",
            "method": counted.method,
            "planning_reliability": (
                "high" if not counted.approximate
                else "medium" if counted.method == "table_estimate" else "low"
            ),
            "exact_count_requested": count_mode == "exact",
        },
        **meta,
    }
    if total_agreement_count is not None:
        response["total_agreement_count"] = total_agreement_count
    return response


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
    "labeled_agreement_count",
    "record_has_clause_labels",
    "run_tax_clauses",
    "tax_clause_count",
    "tax_clause_rows",
    "tax_clauses_per_agreement",
    "tax_record_is_served",
]
