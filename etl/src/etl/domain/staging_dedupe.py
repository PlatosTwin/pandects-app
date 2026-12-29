# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportMissingTypeStubs=false
"""Merge same-batch copies of one agreement before staging. Pure: no I/O."""

import datetime
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TypeVar, cast

from datasketch import MinHashLSH

from etl.domain.dedupe_signatures import (
    CoverIdentity,
    DocumentSignature,
    DuplicateAction,
    LSH_INDEX_THRESHOLD,
    MINHASH_NUM_PERM,
    SurvivorCandidate,
    decide_duplicate,
    pick_survivor,
    same_edgar_accession,
)
from etl.domain.f_xml import get_uuid

_Member = TypeVar("_Member")


def first_unconfirmed_pair(
    group: Sequence[_Member],
    can_merge: Callable[[_Member, _Member], bool],
) -> tuple[_Member, _Member] | None:
    """A chain of confirmed pairs can still join distinct agreements.

    Both staging passes form groups from confirmed pairs. For three or
    more members, check even the pairs the candidate search did not visit.
    """
    if len(group) > 2:
        for left, right in combinations(group, 2):
            if not can_merge(left, right):
                return left, right
    return None


@dataclass
class AgreementCandidateResult:
    """Classification result for a candidate agreement filing."""

    candidate_url: str
    is_ma_agreement: bool
    ma_probability: float
    form_type: str
    filing_company_name: str
    filing_company_cik: str
    filing_date: str  # YYYYMMDD format from idx
    exhibit_type: str  # "2" or "10"
    page_count: int
    auto_status_verified: bool
    # Full-text content signature and cover identity for duplicate detection.
    # None when computation failed; such candidates are never silently merged
    # and get recorded in pending-reconciliation state by the staging asset.
    signature: DocumentSignature | None
    cover_identity: CoverIdentity | None


@dataclass(frozen=True)
class BatchSurvivor:
    """The copy of an agreement that a batch keeps, and the URLs of its other copies."""

    candidate: AgreementCandidateResult
    duplicate_urls: list[str]
    group_size: int


def _parse_idx_filing_date(filing_date: str) -> datetime.date:
    return datetime.datetime.strptime(filing_date, "%Y%m%d").date()


def _candidate_survivor_input(idx: int, candidate: AgreementCandidateResult) -> SurvivorCandidate:
    # Encode batch order in ingested_date so recency tie-breaks follow .idx
    # file order deterministically (later in the index = more recent).
    return SurvivorCandidate(
        agreement_uuid=get_uuid(candidate.candidate_url),
        url=candidate.candidate_url,
        filing_date=_parse_idx_filing_date(candidate.filing_date),
        ingested_date=datetime.datetime.min + datetime.timedelta(seconds=idx),
        page_count=candidate.page_count,
    )


def _batch_pair_action(
    left_idx: int,
    left: AgreementCandidateResult,
    right_idx: int,
    right: AgreementCandidateResult,
) -> DuplicateAction:
    """Decide whether two same-batch candidates are copies of the same agreement.

    Only auto-merges on an exact fingerprint match or a content hit confirmed by
    cover identity (matching dated-as-of, or an amends-and-restates newer copy).
    Unconfirmed content hits are left un-merged on purpose: both copies get
    ingested and the corpus-wide reconciliation flags the pair for review
    instead of silently dropping one.
    """
    if left.signature is None or right.signature is None:
        return DuplicateAction.NONE
    same_accession = same_edgar_accession(left.candidate_url, right.candidate_url)
    left_cover = left.cover_identity
    right_cover = right.cover_identity
    if left_cover is None or right_cover is None:
        # Sibling exhibits of one filing are never duplicates, even byte-identical.
        if not same_accession and left.signature.content_fingerprint == right.signature.content_fingerprint:
            return DuplicateAction.AUTO_DEDUPE
        return DuplicateAction.NONE
    left_key = (left.filing_date, left_idx)
    right_key = (right.filing_date, right_idx)
    if left_key >= right_key:
        newer, older = left, right
        newer_cover_ordered, older_cover_ordered = left_cover, right_cover
    else:
        newer, older = right, left
        newer_cover_ordered, older_cover_ordered = right_cover, left_cover
    assert newer.signature is not None and older.signature is not None
    return decide_duplicate(
        newer.signature,
        newer_cover_ordered,
        older.signature,
        older_cover_ordered,
        same_accession=same_accession,
    ).action


def merge_batch_duplicates(
    ma_candidates: Sequence[AgreementCandidateResult],
) -> list[BatchSurvivor]:
    """Group same-batch copies of one agreement and pick the copy to keep.

    Copies are the same agreement filed by target and acquirer, possibly with
    heavy wrapper or formatting differences. Full-text MinHash LSH at a low
    index threshold surfaces pairs, and _batch_pair_action decides each
    one. Returns one survivor per group, in the order of each group's first
    candidate.
    """
    # union-find structure: parent[i] = parent index, or self if root
    parent: list[int] = list(range(len(ma_candidates)))

    def find(x: int) -> int:
        if parent[x] != x:
            parent[x] = find(parent[x])  # path compression
        return parent[x]

    def union(x: int, y: int) -> None:
        px, py = find(x), find(y)
        if px != py:
            # Always merge to lower index (earlier in queue)
            if px < py:
                parent[py] = px
            else:
                parent[px] = py

    # LSH over FULL-TEXT minhashes at a low threshold: a copy embedded in a
    # larger wrapper can have low Jaccard despite near-total containment, so
    # the index only surfaces candidates and _batch_pair_action decides.
    lsh = MinHashLSH(threshold=LSH_INDEX_THRESHOLD, num_perm=MINHASH_NUM_PERM)
    fingerprint_first_seen: dict[str, int] = {}
    review_endpoints: set[int] = set()

    for idx, candidate in enumerate(ma_candidates):
        if candidate.signature is None:
            continue
        similar = {int(cast(str, key)) for key in lsh.query(candidate.signature.minhash)}
        first_seen_idx = fingerprint_first_seen.setdefault(candidate.signature.content_fingerprint, idx)
        if first_seen_idx != idx:
            similar.add(first_seen_idx)
        for other_idx in similar:
            action = _batch_pair_action(other_idx, ma_candidates[other_idx], idx, candidate)
            if action is DuplicateAction.AUTO_DEDUPE:
                union(idx, other_idx)
            elif action is DuplicateAction.REVIEW:
                review_endpoints.update((idx, other_idx))
        # Insert with index as key
        lsh.insert(str(idx), candidate.signature.minhash)

    # Group by root parent
    groups: dict[int, list[tuple[int, AgreementCandidateResult]]] = {}
    for idx, candidate in enumerate(ma_candidates):
        root = find(idx)
        if root not in groups:
            groups[root] = []
        groups[root].append((idx, candidate))

    survivors: dict[int, BatchSurvivor] = {}
    for root, group in groups.items():
        # Only one secondary URL can survive. A larger group of different
        # documents must retain all its signatures for the corpus pass.
        if (
            any(idx in review_endpoints for idx, _ in group)
            or (len(group) > 2 and len({c.signature.content_fingerprint for _, c in group if c.signature}) > 1)
            or first_unconfirmed_pair(group, lambda a, b: _batch_pair_action(*a, *b) is DuplicateAction.AUTO_DEDUPE)
        ):
            # Keep every exhibit for corpus review, in its original batch position.
            for idx, candidate in group:
                survivors[idx] = BatchSurvivor(candidate=candidate, duplicate_urls=[], group_size=1)
            continue

        # Stable order: filing_date, then original index (.idx file order)
        group.sort(key=lambda x: (x[1].filing_date, x[0]))

        primary_idx, primary = group[0]
        other_urls: list[str] = []

        if len(group) > 1:
            # Survivor rule: keep the most recent copy, unless it has
            # drastically less parsed content than a complete one.
            survivor_input = _candidate_survivor_input(primary_idx, primary)
            by_url = {candidate.candidate_url: (idx, candidate) for idx, candidate in group}
            for idx, candidate in group[1:]:
                survivor_input, _ = pick_survivor(
                    survivor_input, _candidate_survivor_input(idx, candidate)
                )
            primary_idx, primary = by_url[survivor_input.url]
            other_urls = [
                c.candidate_url for _, c in group if c.candidate_url != primary.candidate_url
            ]

        survivors[root] = BatchSurvivor(candidate=primary, duplicate_urls=other_urls, group_size=len(group))

    return [survivors[idx] for idx in sorted(survivors)]
