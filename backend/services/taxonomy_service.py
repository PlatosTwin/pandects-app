"""The clause and tax-clause taxonomies: one tree builder, cached trees, labels and counts.

``GET /v1/taxonomy``, ``GET /v1/taxonomy/tax-clauses``, the deprecated
``clause_types`` field of ``GET /v1/filter-options``, and the MCP
``get_clause_taxonomy``/``get_tax_clause_taxonomy`` tools all return the tree
built by ``build_taxonomy_tree``.

The taxonomies and the NAICS catalog change only when a dump is restored, so the
derived payloads are cached per process for ``TAXONOMY_TTL_SECONDS`` (the same
setting the taxonomy routes use for ``Cache-Control``). The counts are slow to build,
so ``release_counts`` keeps them for the life of the release.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable, Collection
from typing import Any, Literal, NamedTuple, TypeVar, cast

from sqlalchemy import Column, MetaData, Select, String, Table, and_, distinct, func, select, tuple_, union_all
from sqlalchemy.exc import SQLAlchemyError

from backend.core.caching import TtlStore, request_cached, ttl_cached, unverified_dump_request
from backend.extensions import db
from backend.services.filtering import (
    agreement_is_public_eligible_expr,
    ineligible_agreement_uuids_query,
    join_indexed_label_sections,
)
from backend.services.release_counts import clear_release_counts, known_release_counts, release_counts
from backend.models.main_db import (
    MAIN_SCHEMA_TOKEN,
    TAXONOMY_TTL_SECONDS,
    XML,
    Agreements,
    Clauses,
    LatestSectionsSearch,
    LatestSectionsSearchStandardId,
    Sections,
    TaxClauseAssignment,
    TaxClauseTaxonomyL1,
    TaxClauseTaxonomyL2,
    TaxClauseTaxonomyL3,
    TaxonomyL1,
    TaxonomyL2,
    TaxonomyL3,
    agreement_latest_xml_join_condition,
    clause_section_join_condition,
    database_cache_scope,
    xml_latest_ok_filter,
)

logger = logging.getLogger(__name__)

TaxonomyKind = Literal["clauses", "tax_clauses"]

_SECTION_COUNTS = "taxonomy_section_counts"
_TAX_CLAUSE_COUNTS = "tax_clause_taxonomy_clause_counts"


class _NodeCounts(NamedTuple):
    by_node: dict[str, int]
    # The agreements that search left out when the counts were built.
    excluded: frozenset[str]


# The branch of the tax taxonomy that holds the tax representations.
_TAX_REPRESENTATIONS_ID = "tax.nav.reps"

def _labeled_agreements_key(kind: TaxonomyKind, /) -> tuple[str, ...]:
    return (*database_cache_scope(), kind)


@ttl_cached(3600, key=_labeled_agreements_key, max_keys=4, require_dump=True)
def labeled_agreement_uuids(kind: TaxonomyKind, /) -> frozenset[str]:
    """The served agreements that a filter on this taxonomy can return.

    The two taxonomies differ by the labeled agreements that have no tax clause.
    """
    # GROUP BY reads one index entry per agreement. EXISTS would read all 900,000 labels.
    if kind == "tax_clauses":
        labeled = (
            db.session.query(Clauses.agreement_uuid, Clauses.xml_version)
            .filter(Clauses.module == "tax")
            .group_by(Clauses.agreement_uuid, Clauses.xml_version)
            .subquery()
        )
        matches = and_(labeled.c.agreement_uuid == Agreements.agreement_uuid, labeled.c.xml_version == XML.version)
    else:
        labels = LatestSectionsSearchStandardId
        labeled = db.session.query(labels.agreement_uuid).group_by(labels.agreement_uuid).subquery()
        matches = labeled.c.agreement_uuid == Agreements.agreement_uuid
    rows = (
        db.session.query(Agreements.agreement_uuid)
        .join(XML, agreement_latest_xml_join_condition())
        .join(labeled, matches)
        .filter(agreement_is_public_eligible_expr(cast(Any, Agreements)))
        .all()
    )
    return frozenset(cast(str, agreement_uuid) for (agreement_uuid,) in rows)


TAXONOMY_COVERAGE_NOTE = (
    "Taxonomy labels cover part of the agreements. A taxonomy filter returns only labeled "
    "agreements, so a missing result does not mean that the clause is absent."
)
TAXONOMY_PROXY_NOTE = (
    "Taxonomy filters reflect clause-family assignments and may act as proxies for broader legal concepts."
)


def taxonomy_total_note(kind: TaxonomyKind = "clauses") -> str:
    """The coverage note of a search whose total counts sections or tax clauses."""
    labels, records = ("tax clause", "tax clauses") if kind == "tax_clauses" else ("clause-family", "sections")
    note = (
        f"{TAXONOMY_COVERAGE_NOTE} Over all years and deals, {len(labeled_agreement_uuids(kind)):,} searchable "
        f"agreements have {labels} labels. total_count counts {records}, not agreements, so do not divide "
        "it by that number."
    )
    if kind == "tax_clauses":
        # No search counts the agreements of a tax label.
        note += (
            " To say how often a tax clause appears, read every page, count the different agreement_uuid values, "
            "and divide by that number. With other filters, divide by the labeled_agreement_count of "
            "search_agreements with the same filters and any standard_id."
        )
    return note


_SECTION_LABELS = Table(
    "section_taxonomy_labels",
    MetaData(),
    Column("section_uuid", String),
    Column("concept_id", String),
    Column("quote", String),
    Column("superseded_by", String),
    schema=MAIN_SCHEMA_TOKEN,
)


def label_quotes(section_uuids: Collection[str], standard_ids: Collection[str]) -> dict[str, list[str]]:
    """The words of each section that its labels rest on, for the labels in ``standard_ids``.

    The words only place an excerpt, so a failed or slow read gives no words and does not raise.
    """
    if not section_uuids or not standard_ids:
        return {}
    labels = _SECTION_LABELS.c
    query = (
        select(labels.section_uuid, labels.quote)
        .where(
            labels.section_uuid.in_(section_uuids),
            labels.concept_id.in_(standard_ids),
            labels.superseded_by.is_(None),
            labels.quote.is_not(None),
        )
    )
    quotes: dict[str, list[str]] = defaultdict(list)
    try:
        for section_uuid, quote in db.session.execute(query, execution_options={"max_statement_time": 2.0}):
            quotes[section_uuid].append(quote)
    except SQLAlchemyError:
        # The failed statement leaves the session unusable, and the search still needs it.
        db.session.rollback()
        logger.warning("label_quotes_failed", exc_info=True)
        return {}
    return dict(quotes)


_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Tree builder
# ---------------------------------------------------------------------------


def build_taxonomy_tree(
    session: Any, *, l1_model: object, l2_model: object, l3_model: object
) -> dict[str, object]:
    """``{l1_label: {"id", "children": {l2_label: {"id", "children": {l3_label: {"id"}}}}}}``.

    Levels are sorted by label. A row with a non-string id, label, or parent id
    raises: the taxonomy tables are seeded out-of-band, and a silently dropped node
    would hide every section filed under it.
    """
    l1 = cast(Any, l1_model)
    l2 = cast(Any, l2_model)
    l3 = cast(Any, l3_model)
    l1_rows = cast(list[tuple[object, object]], session.query(l1.standard_id, l1.label).all())
    l2_rows = cast(
        list[tuple[object, object, object]],
        session.query(l2.standard_id, l2.label, l2.parent_id).all(),
    )
    l3_rows = cast(
        list[tuple[object, object, object]],
        session.query(l3.standard_id, l3.label, l3.parent_id).all(),
    )

    def _children_by_parent(
        rows: list[tuple[object, object, object]], table: str
    ) -> dict[str, list[tuple[str, str]]]:
        by_parent: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for standard_id, label, parent_id in rows:
            if (
                not isinstance(standard_id, str)
                or not isinstance(label, str)
                or not isinstance(parent_id, str)
            ):
                raise ValueError(f"{table} has invalid parent_id or label.")
            by_parent[parent_id].append((standard_id, label))
        return by_parent

    l2_by_parent = _children_by_parent(l2_rows, "taxonomy_l2")
    l3_by_parent = _children_by_parent(l3_rows, "taxonomy_l3")

    validated_l1_rows: list[tuple[str, str]] = []
    for standard_id, label in l1_rows:
        if not isinstance(standard_id, str) or not isinstance(label, str):
            raise ValueError("taxonomy_l1 has invalid standard_id or label.")
        validated_l1_rows.append((standard_id, label))

    def _by_label(row: tuple[str, str]) -> str:
        return row[1]

    tree: dict[str, object] = {}
    for l1_id, l1_label in sorted(validated_l1_rows, key=_by_label):
        l2_children: dict[str, object] = {}
        for l2_id, l2_label in sorted(l2_by_parent.get(l1_id, []), key=_by_label):
            l3_children: dict[str, object] = {}
            for l3_id, l3_label in sorted(l3_by_parent.get(l2_id, []), key=_by_label):
                l3_children[l3_label] = {"id": l3_id}
            l2_children[l2_label] = {"id": l2_id, "children": l3_children}
        tree[l1_label] = {"id": l1_id, "children": l2_children}
    return tree


def iter_taxonomy_nodes(
    tree: dict[str, object],
) -> list[tuple[str, str, tuple[str, ...]]]:
    """Flatten a tree into ``(standard_id, label, ancestor_ids)`` rows, root first."""
    nodes: list[tuple[str, str, tuple[str, ...]]] = []

    def _visit(children: dict[str, object], ancestors: tuple[str, ...]) -> None:
        for label, raw_node in children.items():
            node = cast(dict[str, object], raw_node)
            standard_id = cast(str, node["id"])
            nodes.append((standard_id, label, ancestors))
            grandchildren = node.get("children")
            if isinstance(grandchildren, dict):
                _visit(cast(dict[str, object], grandchildren), (*ancestors, standard_id))

    _visit(tree, ())
    return nodes


# ---------------------------------------------------------------------------
# Process cache
# ---------------------------------------------------------------------------

_cache_lock = threading.Lock()
_cache: TtlStore[tuple[str, str, str, str], object] = TtlStore(
    ttl_seconds=TAXONOMY_TTL_SECONDS, max_keys=64
)
# Lock only by fixed payload name so retired versions never accumulate locks.
_build_locks: dict[str, threading.Lock] = {}


def cached_reference_value(name: str, build: Callable[[], _T]) -> _T:
    """Return ``build()``, cached for ``TAXONOMY_TTL_SECONDS`` per database and release.

    Concurrent misses on one key wait for a single build rather than each
    running the (possibly expensive) query.
    """
    key = (*database_cache_scope(), name)
    if unverified_dump_request():
        return request_cached(key, build)
    entry = _cache.get(key)
    if entry is not None:
        return cast(_T, entry)
    with _cache_lock:
        build_lock = _build_locks.setdefault(name, threading.Lock())
    with build_lock:
        entry = _cache.get(key)
        if entry is not None:
            return cast(_T, entry)
        value = build()
        _cache.set(key, value)
        return value


def clear_reference_caches() -> None:
    _cache.clear()
    clear_release_counts()


# ---------------------------------------------------------------------------
# Cached trees and labels
# ---------------------------------------------------------------------------


def _models(kind: TaxonomyKind) -> tuple[object, object, object]:
    if kind == "tax_clauses":
        return TaxClauseTaxonomyL1, TaxClauseTaxonomyL2, TaxClauseTaxonomyL3
    return TaxonomyL1, TaxonomyL2, TaxonomyL3


def taxonomy_tree(kind: TaxonomyKind = "clauses") -> dict[str, object]:
    def _build() -> dict[str, object]:
        l1_model, l2_model, l3_model = _models(kind)
        return build_taxonomy_tree(
            db.session, l1_model=l1_model, l2_model=l2_model, l3_model=l3_model
        )

    return cached_reference_value(f"taxonomy_tree:{kind}", _build)


def taxonomy_label_by_id(kind: TaxonomyKind = "clauses") -> dict[str, str]:
    """Every node's label keyed by ``standard_id`` (L1, L2 and L3)."""

    def _build() -> dict[str, str]:
        return {
            standard_id: label
            for standard_id, label, _ in iter_taxonomy_nodes(taxonomy_tree(kind))
        }

    return cached_reference_value(f"taxonomy_labels:{kind}", _build)


def standard_id_labels(
    standard_ids: object, *, kind: TaxonomyKind = "clauses"
) -> dict[str, str]:
    """``{standard_id: label}`` for the ids in ``standard_ids`` that are taxonomy nodes."""
    if not isinstance(standard_ids, (list, tuple)):
        return {}
    label_by_id = taxonomy_label_by_id(kind)
    labels: dict[str, str] = {}
    for standard_id in cast(list[object], standard_ids):
        if isinstance(standard_id, str):
            label = label_by_id.get(standard_id)
            if label is not None:
                labels[standard_id] = label
    return labels


# ---------------------------------------------------------------------------
# Corpus counts
# ---------------------------------------------------------------------------


def _stale_labels_query() -> Select[Any, Any]:
    """Label rows whose section the search index no longer has under the same agreement."""
    assignments = LatestSectionsSearchStandardId
    pairs = select(assignments.section_uuid, assignments.agreement_uuid).correlate(None)
    if any(idx.name == "idx_lsssi_agreement_uuid" for idx in assignments.__table__.indexes):
        pairs = pairs.with_hint(assignments, "FORCE INDEX (idx_lsssi_agreement_uuid)", dialect_name="mysql")
    return join_indexed_label_sections(
        pairs, assignments, LatestSectionsSearch, isouter=True
    ).where(LatestSectionsSearch.section_uuid.is_(None))


def _section_counts_query(
    *, stale_labels: bool, agreement_uuids: list[str] | None = None
) -> Select[Any, int]:
    """Distinct latest sections per node; L1/L2 nodes count their descendants too.

    Leaving out ``stale_labels`` costs more than the rest, so ask for it only if some exist.
    """
    assignments = LatestSectionsSearchStandardId
    # (assigned standard_id, node it counts toward): itself plus every ancestor.
    node_map = union_all(
        select(TaxonomyL3.standard_id.label("standard_id"), TaxonomyL3.standard_id.label("node_id")),
        select(TaxonomyL3.standard_id, TaxonomyL3.parent_id),
        select(TaxonomyL3.standard_id, TaxonomyL2.parent_id).join(
            TaxonomyL2, TaxonomyL2.standard_id == TaxonomyL3.parent_id
        ),
        select(TaxonomyL2.standard_id, TaxonomyL2.standard_id),
        select(TaxonomyL2.standard_id, TaxonomyL2.parent_id),
        select(TaxonomyL1.standard_id, TaxonomyL1.standard_id),
    ).subquery("node_map")
    query = select(
        node_map.c.node_id,
        func.count(distinct(assignments.section_uuid)).label("section_count"),
    ).join(node_map, node_map.c.standard_id == assignments.standard_id)
    if stale_labels:
        query = query.where(
            tuple_(assignments.section_uuid, assignments.agreement_uuid).not_in(_stale_labels_query())
        )
    if agreement_uuids is not None:
        query = query.where(assignments.agreement_uuid.in_(agreement_uuids))
    return query.group_by(node_map.c.node_id)


def _ineligible_agreements_with_sections() -> list[str]:
    """Ineligible agreements that still have rows in the section index, as section search finds them."""
    ineligible = ineligible_agreement_uuids_query(LatestSectionsSearch.agreement_uuid, cast(Any, Agreements))
    rows = db.session.execute(ineligible).all()
    return [value for (value,) in rows if isinstance(value, str)]


def taxonomy_section_counts() -> dict[str, int]:
    """Latest sections per clause-taxonomy node, as ``/v1/sections?standard_id=`` counts them.

    Search expands a parent id to its descendants, so a parent's count is the number
    of distinct sections tagged with it or any descendant. Search also excludes
    sections of ineligible agreements. Filtering every assignment row by
    eligibility costs seconds, so the ineligible agreements that have sections
    are found first and their sections are counted
    separately and subtracted. A section belongs to one agreement, so the two
    distinct counts are disjoint and the difference is exact.

    The value does not follow an agreement that is hidden by hand during a release.
    """

    def _build() -> _NodeCounts:
        stale_labels = db.session.execute(_stale_labels_query().limit(1)).first() is not None
        counts: dict[str, int] = {}
        for node_id, section_count in db.session.execute(_section_counts_query(stale_labels=stale_labels)).all():
            if isinstance(node_id, str):
                counts[node_id] = int(section_count)
        ineligible_uuids = _ineligible_agreements_with_sections()
        if ineligible_uuids:
            for node_id, section_count in db.session.execute(
                _section_counts_query(stale_labels=stale_labels, agreement_uuids=ineligible_uuids)
            ).all():
                if isinstance(node_id, str) and node_id in counts:
                    counts[node_id] -= int(section_count)
        return _NodeCounts(
            {node_id: count for node_id, count in counts.items() if count > 0}, frozenset(ineligible_uuids)
        )

    return release_counts(_SECTION_COUNTS, _build).by_node


def known_taxonomy_section_counts() -> dict[str, int] | None:
    """The counts of ``taxonomy_section_counts`` if this worker has already built them."""
    counts = cast("_NodeCounts | None", known_release_counts(_SECTION_COUNTS))
    return None if counts is None else counts.by_node


def known_node_total(kind: TaxonomyKind, standard_id: str, excluded: Collection[str]) -> int | None:
    """The count of a node, if it is built and search still leaves out the same agreements.

    Both counts include the descendants, and the tax count includes representations.
    """
    name = _TAX_CLAUSE_COUNTS if kind == "tax_clauses" else _SECTION_COUNTS
    counts = cast("_NodeCounts | None", known_release_counts(name))
    if counts is None or counts.excluded != frozenset(excluded):
        return None
    return counts.by_node.get(standard_id)


def names_tax_representation(standard_ids: list[str]) -> bool:
    """Whether an id is the tax representations branch or sits below it in the tree."""
    selected = {value for value in standard_ids if value}
    return bool(selected) and any(
        standard_id in selected and _TAX_REPRESENTATIONS_ID in (standard_id, *ancestors)
        for standard_id, _, ancestors in iter_taxonomy_nodes(taxonomy_tree("tax_clauses"))
    )


def tax_clause_taxonomy_clause_counts() -> dict[str, int]:
    """Tax clauses per tax-taxonomy node, clauses inside representations included.

    Same gates as ``/v1/tax-clauses`` with ``include_rep_warranty=true``: tax
    module, eligible agreement, parent section in the latest valid XML. A parent counts the distinct
    clauses tagged with it or any descendant.
    """

    def _build() -> _NodeCounts:
        ancestors_by_id = {
            standard_id: ancestors
            for standard_id, _, ancestors in iter_taxonomy_nodes(taxonomy_tree("tax_clauses"))
        }
        rows = db.session.execute(
            select(TaxClauseAssignment.clause_uuid, TaxClauseAssignment.standard_id)
            .join(Clauses, Clauses.clause_uuid == TaxClauseAssignment.clause_uuid)
            .join(Sections, clause_section_join_condition(Clauses, Sections))
            .join(Agreements, Agreements.agreement_uuid == Clauses.agreement_uuid)
            .join(
                XML,
                and_(
                    XML.agreement_uuid == Clauses.agreement_uuid,
                    XML.version == Clauses.xml_version,
                    xml_latest_ok_filter(),
                ),
            )
            .where(
                Clauses.module == "tax",
                agreement_is_public_eligible_expr(cast(Any, Agreements)),
            )
        ).all()
        clauses_by_node: dict[str, set[str]] = defaultdict(set)
        for clause_uuid, standard_id in rows:
            if not isinstance(clause_uuid, str) or not isinstance(standard_id, str):
                continue
            ancestors = ancestors_by_id.get(standard_id)
            if ancestors is None:
                continue
            for node_id in (standard_id, *ancestors):
                clauses_by_node[node_id].add(clause_uuid)
        return _NodeCounts(
            {node_id: len(clause_uuids) for node_id, clause_uuids in clauses_by_node.items()},
            frozenset(_ineligible_agreements_with_sections()),
        )

    return release_counts(_TAX_CLAUSE_COUNTS, _build).by_node


__all__ = [
    "TAXONOMY_TTL_SECONDS",
    "TaxonomyKind",
    "TAXONOMY_COVERAGE_NOTE",
    "TAXONOMY_PROXY_NOTE",
    "known_node_total",
    "known_taxonomy_section_counts",
    "labeled_agreement_uuids",
    "taxonomy_total_note",
    "build_taxonomy_tree",
    "cached_reference_value",
    "clear_reference_caches",
    "iter_taxonomy_nodes",
    "label_quotes",
    "names_tax_representation",
    "standard_id_labels",
    "tax_clause_taxonomy_clause_counts",
    "taxonomy_label_by_id",
    "taxonomy_section_counts",
    "taxonomy_tree",
]
