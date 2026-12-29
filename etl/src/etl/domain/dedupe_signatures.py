# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportMissingTypeStubs=false
"""Content signatures and duplicate-detection logic for agreement documents.

Pure domain logic (no DB, no network). Used by the staging pipeline to detect
the same signed agreement ingested at different EDGAR URLs, regardless of which
filer's copy it is or how far apart the filings are.

Design notes (from the 2026-08-05 duplicate audit of 176 known dupe pairs):

- The first-20k-char MinHash caught only 24% of known duplicate pairs at 0.85
  Jaccard, because cover page/TOC formatting is where EDGAR prep vendors differ
  most. Full-text shingles catch 87.5%. Signatures here hash the FULL text.
- Digits and punctuation are stripped from shingles so TOC page numbers and
  section numbering artifacts do not dilute similarity.
- One filer's copy can embed the agreement in a much larger wrapper (a measured
  case had 3.3x the characters), so plain Jaccard under-scores true duplicates.
  We additionally estimate CONTAINMENT (intersection over the smaller shingle
  set), which stays high for a document embedded in a larger wrapper.
- Party identity alone must NEVER auto-dedupe: the same target/acquirer pair
  can sign genuinely different agreements (terminated-then-re-signed deals,
  the same target courting two different SPACs). Party match only forces a
  content comparison.
- A buyer can sign several agreements on the same day using the same template.
  Similarity flags candidates for review. To merge same-day wrappers we
  must also find the complete smaller agreement, including its numbers.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Final
from urllib.parse import urlparse

from datasketch import MinHash

MINHASH_NUM_PERM: Final[int] = 128
SHINGLE_SIZE: Final[int] = 5

# LSH index threshold is deliberately low: a true duplicate embedded in a 3.3x
# wrapper has Jaccard ~0.3 even though containment is ~1.0, and datasketch's
# banding at 0.3 only surfaces j~0.39 pairs about half the time (a measured
# true-dupe pair was missed). At 0.2 such pairs surface reliably; the extra
# candidate noise is filtered by cheap in-memory verification, and the actual
# dedupe decision is made by decide_duplicate below.
LSH_INDEX_THRESHOLD: Final[float] = 0.2

# Validated on the labeled pairs in dedupe_plan_20260805 (171 true-dupe pairs,
# 5 non-dupe pairs including 4 distinct-deal traps) via
# etl/src/etl/tools/eval_dedupe_similarity.py.
#
# Two tiers:
# - "content hit" (the lower pair): the pair is copies-or-near-copies and at
#   minimum must be flagged for review.
# - "strong" (the higher pair): eligible for further identity checks.
#   The strong tier exists because an
#   AMENDED agreement keeps the original cover date and can score j~0.89
#   against the original (measured: KushCo/Greenlane pair, j=0.891 c=0.942,
#   labeled non-dupe) -- moderate similarity plus a matching date must only
#   ever reach review, never auto-delete.
JACCARD_DUPLICATE_THRESHOLD: Final[float] = 0.80
CONTAINMENT_DUPLICATE_THRESHOLD: Final[float] = 0.85
STRONG_JACCARD_THRESHOLD: Final[float] = 0.94
STRONG_CONTAINMENT_THRESHOLD: Final[float] = 0.97

# Survivor rule: keep the most recent copy, unless it has drastically less
# parsed content than the other copy (a truncated/partial re-filing must not
# displace a complete document).
DRASTIC_CONTENT_RATIO: Final[float] = 0.5

# Window of leading text scanned for cover-page identity signals. The date
# window is wide because "dated as of" can sit in the recitals after the TOC;
# party names live on the cover/preamble, so their window is narrow to avoid
# harvesting TOC headings as entity names. The A&R flag is scoped to the
# document's own TITLE (first ~300 chars): a wider window reaches recitals that
# reference OTHER amended-and-restated documents (e.g. "Amended and Restated
# Registration Rights Agreement") — a prod sample of 8 wide-window A&R flags
# found all 8 false.
COVER_WINDOW_CHARS: Final[int] = 8000
PARTY_WINDOW_CHARS: Final[int] = 2500
AR_TITLE_WINDOW_CHARS: Final[int] = 300
# How far past an A&R phrase to look for the recital's reference to the
# superseded agreement's date ("...amends and restates ... the Original
# Agreement, dated as of October 31, 2022").
AR_REFERENCE_SCAN_CHARS: Final[int] = 400

_SHINGLE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class DocumentSignature:
    """Content identity of one rendered agreement document."""

    content_fingerprint: str
    minhash: MinHash
    shingle_count: int
    char_count: int
    page_count: int
    # Only available while comparing newly rendered filings. The persistent
    # MinHash loses word order, digits and punctuation, so cannot prove a copy.
    comparison_text: str | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class CoverIdentity:
    """High-precision identity signals extracted from the cover pages.

    `amends_and_restates` is a TITLE-level flag (first ~300 chars only).
    `ar_reference_dates` holds dates the document cites near its own
    amends-and-restates language — for a genuine A&R agreement this includes
    the superseded agreement's dated-as-of ("Original Agreement, dated as of
    October 31, 2022").
    """

    dated_as_of: date | None
    party_tokens: frozenset[str]
    amends_and_restates: bool
    ar_reference_dates: frozenset[date] = field(default_factory=frozenset)


@dataclass(frozen=True)
class SimilarityScores:
    jaccard: float
    containment: float


class DuplicateAction(str, Enum):
    NONE = "none"
    AUTO_DEDUPE = "auto_dedupe"
    REVIEW = "review"


@dataclass(frozen=True)
class DuplicateDecision:
    action: DuplicateAction
    reason: str
    fingerprint_match: bool
    scores: SimilarityScores


def _comparison_text(rendered_text: str) -> str:
    return re.sub(r"\s+", " ", rendered_text.lower()).strip()


def compute_content_fingerprint(rendered_text: str) -> str:
    """Stable fingerprint for exact duplicate detection.

    Normalizes case and collapses whitespace so filings that differ only in SEC
    wrapper formatting still collapse deterministically.
    """
    return hashlib.sha256(_comparison_text(rendered_text).encode("utf-8")).hexdigest()


def normalized_shingles(rendered_text: str) -> set[str]:
    """Word shingles over alphabetic tokens only.

    Stripping digits/punctuation kills TOC page-number noise and pagination
    artifacts that differ between two filers' copies of the same agreement.
    """
    tokens = _SHINGLE_TOKEN_RE.findall(rendered_text.lower())
    if not tokens:
        return set()
    if len(tokens) < SHINGLE_SIZE:
        return set(tokens)
    return {
        " ".join(tokens[i : i + SHINGLE_SIZE])
        for i in range(len(tokens) - SHINGLE_SIZE + 1)
    }


def compute_document_signature(rendered_text: str, *, page_count: int) -> DocumentSignature:
    """Compute the persistent content signature for one document (full text)."""
    shingles = normalized_shingles(rendered_text)
    minhash = MinHash(num_perm=MINHASH_NUM_PERM)
    if shingles:
        minhash.update_batch([shingle.encode("utf-8") for shingle in shingles])
    normalized = _comparison_text(rendered_text)
    return DocumentSignature(
        content_fingerprint=hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        comparison_text=normalized,
        minhash=minhash,
        shingle_count=len(shingles),
        char_count=len(rendered_text),
        page_count=page_count,
    )


def similarity_scores(left: DocumentSignature, right: DocumentSignature) -> SimilarityScores:
    """Estimate Jaccard and containment (intersection over the smaller set).

    Containment is derived from the MinHash Jaccard estimate and the exact
    shingle counts: |A n B| ~= J / (1 + J) * (|A| + |B|).
    """
    jaccard = float(left.minhash.jaccard(right.minhash))
    smaller = min(left.shingle_count, right.shingle_count)
    if smaller <= 0:
        return SimilarityScores(jaccard=jaccard, containment=0.0)
    estimated_intersection = jaccard / (1.0 + jaccard) * (left.shingle_count + right.shingle_count)
    containment = min(1.0, estimated_intersection / smaller)
    return SimilarityScores(jaccard=jaccard, containment=containment)


# --- Cover identity extraction -------------------------------------------------

_MONTHS: Final[dict[str, int]] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

_MONTH_PATTERN: Final[str] = "|".join(
    sorted(_MONTHS.keys(), key=len, reverse=True)
)

# Date bodies, most specific first. Named groups: day / month / year.
_DATE_BODIES: Final[tuple[str, ...]] = (
    # "the 21st day of June, 2021"
    rf"(?:the\s+)?(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+day\s+of\s+(?P<month>{_MONTH_PATTERN})\.?\s*,?\s*(?P<year>\d{{4}})",
    # "June 21, 2021"
    rf"(?P<month>{_MONTH_PATTERN})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(?P<year>\d{{4}})",
    # "21 June 2021"
    rf"(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<month>{_MONTH_PATTERN})\.?\s*,?\s*(?P<year>\d{{4}})",
)

_DATE_ANCHORS: Final[tuple[str, ...]] = (
    # "dated as of", "is made and entered into as of", "entered into as of"
    r"(?:dated|made|entered\s+into)[a-z,\s]{0,40}?\bas\s+of\s+(?:the\s+)?",
    # "Dated: June 21, 2021" / "dated June 21, 2021"
    r"dated\s*:?\s+(?:the\s+)?",
)

_DATED_AS_OF_RES: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(anchor + body, re.IGNORECASE)
    for anchor in _DATE_ANCHORS
    for body in _DATE_BODIES
)

# Requires "agreement"/"merger" within a few words after the phrase so that
# boilerplate like "Amended and Restated Certificate of Incorporation" (present
# in ordinary, non-A&R agreements) does not trigger the flag. Matches both the
# title form ("AMENDED AND RESTATED AGREEMENT AND PLAN OF MERGER") and the
# recital form ("amends and restates in its entirety the Agreement ...").
_AMENDS_AND_RESTATES_RE: Final[re.Pattern[str]] = re.compile(
    r"amend(?:s|ed)?\s+and\s+restat(?:es|ed|e)\b(?:\W+\w+){0,6}?\W+(?:agreement|merger)",
    re.IGNORECASE,
)

# OCR/rendering artifacts split digit runs ("202 5" for 2025). Joining adjacent
# digit runs inside the cover window is safe: real dates separate numbers with
# punctuation or month names.
_SPLIT_DIGITS_RE: Final[re.Pattern[str]] = re.compile(r"(?<=\d)\s+(?=\d)")

_CORP_SUFFIX_WORDS: Final[tuple[str, ...]] = (
    "Incorporated",
    "Corporation",
    "Company",
    "Limited",
    "Inc",
    "Corp",
    "LLC",
    "L.L.C",
    "Ltd",
    "L.P",
    "LP",
    "LLP",
    "Co",
    "N.V",
    "B.V",
    "S.A",
    "A.G",
    "GmbH",
    "plc",
    "PLC",
)

_CORP_SUFFIX_PATTERN: Final[str] = "|".join(
    # Match Title-case and ALL-CAPS cover styling, but not lowercase prose like
    # "a Delaware corporation".
    f"(?:{re.escape(word)}|{re.escape(word.upper())})"
    for word in sorted(_CORP_SUFFIX_WORDS, key=len, reverse=True)
)

# Digits distinguish counterparties such as Solar Farm 1 and Solar Farm 2
# even though the similarity index ignores them.
# Stop at lead-ins and sentence boundaries, except periods in initials.
_PARTY_WORD: Final[str] = (
    r"(?!(?i:among|between|and)\b)(?:(?:[A-Z]\.)+|(?i:no)\.(?=\s+\d)|#?\d+|[A-Z0-9][A-Za-z0-9&'’\-.]*(?<!\.))"
)
_LEGAL_DESCRIPTION: Final[re.Pattern[str]] = re.compile(
    r",\s+an?\s+(?:[\w.-]+\s+){1,5}?"
    r"(?:limited liability company|limited partnership|corporation|company|limited|LLC|LP)\b",
    re.IGNORECASE,
)
_PARTY_RE: Final[re.Pattern[str]] = re.compile(
    rf"\b({_PARTY_WORD}(?:\s+(?:{_PARTY_WORD}|&|and|of|the)){{0,6}}?)"
    + rf",?\s+({_CORP_SUFFIX_PATTERN})\.?(?=[\s,.;:)”\"]|$)"
)

_SUFFIX_TOKENS: Final[frozenset[str]] = frozenset(
    word.upper().replace(".", "") for word in _CORP_SUFFIX_WORDS
)

_PARTY_STOP_TOKENS: Final[frozenset[str]] = frozenset({"THE", "AND", "OF", "A", "AN"})


def normalize_party_name(name: str) -> str:
    """Normalize an entity name for identity comparison.

    Uppercases, strips punctuation, and drops legal-suffix tokens so
    "BlackSky Holdings, Inc." and "BLACKSKY HOLDINGS INC" compare equal.
    """
    cleaned = re.sub(r"[^A-Za-z0-9&\s]", " ", name.upper())
    tokens = [token for token in cleaned.split() if token]
    while tokens and tokens[-1] in _SUFFIX_TOKENS:
        _ = tokens.pop()
    tokens = [token for token in tokens if token not in _PARTY_STOP_TOKENS]
    return " ".join(tokens)


def _parse_extracted_date(day_raw: str, month_raw: str, year_raw: str) -> date | None:
    month = _MONTHS.get(month_raw.lower())
    if month is None:
        return None
    try:
        day = int(day_raw)
        year = int(year_raw)
    except ValueError:
        return None
    if not 1990 <= year <= 2100:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _normalize_window(raw: str) -> str:
    """Collapse whitespace and join OCR-split digit runs ("202 5" -> "2025")."""
    return _SPLIT_DIGITS_RE.sub("", re.sub(r"\s+", " ", raw))


def extract_dated_as_of(rendered_text: str, *, window_chars: int = COVER_WINDOW_CHARS) -> date | None:
    """Extract the cover page's "dated as of <date>" (and variants).

    Handles "dated as of June 21, 2021", "Dated: June 21, 2021",
    "dated as of the 21st day of June, 2021", "21 June 2021", and OCR
    artifacts that split digit runs ("202 1").
    """
    window = _normalize_window(rendered_text[:window_chars])

    best: tuple[int, date] | None = None
    for pattern in _DATED_AS_OF_RES:
        match = pattern.search(window)
        if match is None:
            continue
        parsed = _parse_extracted_date(
            match.group("day"), match.group("month"), match.group("year")
        )
        if parsed is None:
            continue
        if best is None or match.start() < best[0]:
            best = (match.start(), parsed)
    return None if best is None else best[1]


def extract_ar_reference_dates(
    rendered_text: str, *, window_chars: int = COVER_WINDOW_CHARS
) -> frozenset[date]:
    """Dates cited near the document's amends-and-restates language.

    A genuine A&R agreement's recital references the superseded agreement's
    exact date ("...amends and restates in its entirety the Original
    Agreement, dated as of October 31, 2022"). Boilerplate references to
    unrelated A&R documents rarely cite the older merger agreement's
    dated-as-of, so this is the confirmation signal for A&R supersession.
    """
    window = _normalize_window(rendered_text[:window_chars])
    reference_dates: set[date] = set()
    for ar_match in _AMENDS_AND_RESTATES_RE.finditer(window):
        scan_slice = window[ar_match.start() : ar_match.end() + AR_REFERENCE_SCAN_CHARS]
        for pattern in _DATED_AS_OF_RES:
            for date_match in pattern.finditer(scan_slice):
                parsed = _parse_extracted_date(
                    date_match.group("day"),
                    date_match.group("month"),
                    date_match.group("year"),
                )
                if parsed is not None:
                    reference_dates.add(parsed)
    return frozenset(reference_dates)


def extract_party_tokens(
    rendered_text: str, *, window_chars: int = PARTY_WINDOW_CHARS
) -> frozenset[str]:
    """Extract normalized corporate entity names from the cover pages."""
    window = re.sub(r"\s+", " ", rendered_text[:window_chars])
    # "Atlas, Inc., a Delaware Limited Liability Company" names one party.
    window = _LEGAL_DESCRIPTION.sub(",", window)
    tokens: set[str] = set()
    for match in _PARTY_RE.finditer(window):
        normalized = normalize_party_name(match.group(1))
        if len(normalized) >= 3:
            tokens.add(normalized)
    return frozenset(tokens)


def extract_cover_identity(
    rendered_text: str, *, window_chars: int = COVER_WINDOW_CHARS
) -> CoverIdentity:
    # The A&R flag is TITLE-scoped: only the document's own title region may
    # set it, never recital references to other A&R documents.
    title_window = _normalize_window(
        rendered_text[: min(window_chars, AR_TITLE_WINDOW_CHARS)]
    )
    return CoverIdentity(
        dated_as_of=extract_dated_as_of(rendered_text, window_chars=window_chars),
        party_tokens=extract_party_tokens(
            rendered_text, window_chars=min(window_chars, PARTY_WINDOW_CHARS)
        ),
        amends_and_restates=_AMENDS_AND_RESTATES_RE.search(title_window) is not None,
        ar_reference_dates=extract_ar_reference_dates(
            rendered_text, window_chars=window_chars
        ),
    )


def same_edgar_accession(left_url: str, right_url: str) -> bool:
    """Whether two exhibit URLs belong to the same EDGAR filing (accession).

    Sibling exhibits of one filing (.../<accession>/ex2-1.htm and
    .../<accession>/ex2-2.htm) are DIFFERENT agreements filed together
    (audit-verified: Aria Energy vs Archaea Energy II, Cottonwood REIT I vs
    II, DESRI II vs V) and must never auto-dedupe, however similar their
    boilerplate is.
    """
    left_parsed = urlparse(left_url)
    right_parsed = urlparse(right_url)
    left_dir = posixpath.dirname(left_parsed.path)
    right_dir = posixpath.dirname(right_parsed.path)
    # A root-level directory is not an accession folder.
    if left_dir in {"", "/"} or right_dir in {"", "/"}:
        return False
    return (left_parsed.netloc, left_dir) == (right_parsed.netloc, right_dir)


def party_names_conflict(left_name: str | None, right_name: str | None) -> bool:
    """Compare names recorded for the same role, allowing acquisition vehicle aliases."""
    if not left_name or not right_name:
        return False
    left = normalize_party_name(left_name)
    right = normalize_party_name(right_name)
    if not left or not right or left == right:
        return False
    # The same sponsor can appear as "X Acquisition" and "X Merger Sub".
    # Neither "Holdings" nor a shared sponsor name alone identifies a party.
    return not any(
        acquisition.endswith(" ACQUISITION")
        and merger_sub == acquisition.removesuffix(" ACQUISITION") + " MERGER SUB"
        for acquisition, merger_sub in ((left, right), (right, left))
    )


def party_metadata_conflict(
    left_target: str | None,
    left_acquirer: str | None,
    right_target: str | None,
    right_acquirer: str | None,
) -> bool:
    """Whether curated (target, acquirer) metadata materially disagrees."""
    return party_names_conflict(left_target, right_target) or party_names_conflict(
        left_acquirer, right_acquirer
    )


# A renderer can join a title or a previous party's suffix to the next name.
_COVER_LEAD_IN: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:AGREEMENT|PLAN|MERGER|PURCHASE|SALE|BY)*(?:AMONG|BETWEEN)|(?:LLC|INC|CORP|LP)AND)"
)


def _same_cover_entity(left: str, right: str) -> bool:
    """Allow known rendering artifacts without treating arbitrary suffixes as aliases."""
    if left == right:
        return True
    short, long = sorted((left.replace(" ", ""), right.replace(" ", "")), key=len)
    if not long.endswith(short):
        return False
    prefix = long.removesuffix(short)
    return not prefix or _COVER_LEAD_IN.fullmatch(prefix) is not None


def cover_party_conflict(left: CoverIdentity, right: CoverIdentity) -> bool:
    """Flag two distinct counterparties even if the covers share a buyer and date.

    One copy's cover window may reach more names than the other. Require
    unmatched names on both sides. A bare "HOLDINGS" can be a clipped name.
    """

    def has_unmatched_party(source: CoverIdentity, other: CoverIdentity) -> bool:
        for name in source.party_tokens:
            if name == "HOLDINGS" and any(candidate.endswith(" HOLDINGS") for candidate in other.party_tokens):
                continue
            if not any(_same_cover_entity(name, candidate) for candidate in other.party_tokens):
                return True
        return False

    return has_unmatched_party(left, right) and has_unmatched_party(right, left)


# --- Duplicate decision --------------------------------------------------------


# The cover window sometimes reaches headings or clipped names. These
# fragments cannot establish a second party, even when both copies have them.
_NON_IDENTIFYING_NAMES: Final = frozenset({
    "ACQUISITION", "BUYER", "CONVERSION", "HOLDINGS", "LIABILITY", "MERGER SUB",
    "PARENT", "PURCHASER", "SELLER", "STANDING", "TARGET",
})


def _confirmed_cover_parties(left: CoverIdentity, right: CoverIdentity) -> bool:
    """Require two distinct shared names before deleting a non-identical copy."""
    shared: set[str] = set()
    for name in left.party_tokens & right.party_tokens:
        # A cover and preamble can name the same buyer twice. Older signatures
        # may still include a lead-in or the preceding party's suffix.
        name = re.split(r"\b(?:AMONG|BETWEEN)\s+", name)[-1]
        name = re.sub(r"^(?:LLC|INC|CORP|LP) ", "", name)
        if name in _NON_IDENTIFYING_NAMES or name.isdigit():
            continue
        compact = name.replace(" ", "")
        if not _COVER_LEAD_IN.match(compact):
            shared.add(compact)
    return len(shared) >= 2


def _confirmed_wrapper(left: DocumentSignature, right: DocumentSignature) -> bool:
    """Only merge a wrapped copy if we can verify the full text directly."""
    if not left.comparison_text or not right.comparison_text:
        return False
    inner, outer = sorted((left.comparison_text, right.comparison_text), key=len)
    # A clipped amount such as "$1" could be the start of "$1 million".
    if inner[-1].isdigit():
        return False
    return f" {inner} " in f" {outer} "


def _ar_supersedes(
    newer_cover: CoverIdentity, older_cover: CoverIdentity, *, strong_hit: bool
) -> bool:
    """Whether the newer document is a confirmed A&R of the older one.

    Requires ALL of: strong content tier, a title-level A&R flag on the newer
    document, an explicit recital reference to the older document's exact
    dated-as-of, and two shared parties. A loose "newer doc says A&R" rule
    was audit-tested at 10/11 false (SPAC boilerplate pairing unrelated
    deals), so every leg is mandatory.
    """
    return (
        strong_hit
        and newer_cover.amends_and_restates
        and older_cover.dated_as_of is not None
        and older_cover.dated_as_of in newer_cover.ar_reference_dates
        and _confirmed_cover_parties(newer_cover, older_cover)
    )


def decide_duplicate(
    newer_signature: DocumentSignature,
    newer_cover: CoverIdentity,
    older_signature: DocumentSignature,
    older_cover: CoverIdentity,
    *,
    party_match: bool = False,
    party_conflict: bool = False,
    same_accession: bool = False,
) -> DuplicateDecision:
    """Decide whether two documents are duplicates and how to act.

    The caller orders the pair by recency (filing_date, then ingested_date).
    `party_match=True` means the pair was surfaced by a party-identity trigger;
    it NEVER suffices on its own (the same parties can sign genuinely different
    agreements). `party_conflict=True` means both sides carry curated
    (target, acquirer) metadata that materially disagrees — such pairs never
    auto-dedupe. Covers with conflicting parties likewise never auto-dedupe.
    `same_accession=True` means both URLs belong to the same EDGAR filing.
    Sibling exhibits are never duplicates.
    """
    fingerprint_match = newer_signature.content_fingerprint == older_signature.content_fingerprint
    scores = similarity_scores(newer_signature, older_signature)
    if same_accession:
        return DuplicateDecision(
            action=DuplicateAction.NONE,
            reason="same_accession_siblings",
            fingerprint_match=fingerprint_match,
            scores=scores,
        )
    content_hit = fingerprint_match or (
        scores.jaccard >= JACCARD_DUPLICATE_THRESHOLD
        or scores.containment >= CONTAINMENT_DUPLICATE_THRESHOLD
    )
    if not content_hit:
        reason = "party_match_without_content_match" if party_match else "below_threshold"
        return DuplicateDecision(
            action=DuplicateAction.NONE,
            reason=reason,
            fingerprint_match=fingerprint_match,
            scores=scores,
        )
    if party_conflict:
        # Disagreeing curated party metadata defeats same-day sibling template
        # deals: never auto-dedupe, even on strong content + matching date.
        return DuplicateDecision(
            action=DuplicateAction.REVIEW,
            reason="party_metadata_conflict",
            fingerprint_match=fingerprint_match,
            scores=scores,
        )
    if cover_party_conflict(newer_cover, older_cover):
        # Same safeguard read off the covers, for rows with no curated
        # metadata (every staging row): Enbridge's Elephant and Quail
        # purchases from Dominion matched on content and dated-as-of.
        return DuplicateDecision(
            action=DuplicateAction.REVIEW,
            reason="cover_party_conflict",
            fingerprint_match=fingerprint_match,
            scores=scores,
        )
    if fingerprint_match:
        return DuplicateDecision(
            action=DuplicateAction.AUTO_DEDUPE,
            reason="exact_fingerprint",
            fingerprint_match=True,
            scores=scores,
        )
    strong_hit = (
        scores.jaccard >= STRONG_JACCARD_THRESHOLD
        or scores.containment >= STRONG_CONTAINMENT_THRESHOLD
    )
    if newer_cover.dated_as_of is not None and older_cover.dated_as_of is not None:
        if newer_cover.dated_as_of == older_cover.dated_as_of:
            if strong_hit:
                if not _confirmed_cover_parties(newer_cover, older_cover):
                    return DuplicateDecision(
                        action=DuplicateAction.REVIEW,
                        reason="insufficient_cover_parties",
                        fingerprint_match=False,
                        scores=scores,
                    )
                if not _confirmed_wrapper(newer_signature, older_signature):
                    return DuplicateDecision(
                        action=DuplicateAction.REVIEW,
                        reason="unconfirmed_copy",
                        fingerprint_match=False,
                        scores=scores,
                    )
                return DuplicateDecision(
                    action=DuplicateAction.AUTO_DEDUPE,
                    reason="content_and_dated_as_of",
                    fingerprint_match=False,
                    scores=scores,
                )
            # An amended agreement keeps the original cover date but differs in
            # body content, so a matching date with only moderate similarity
            # must be reviewed, never auto-deleted.
            return DuplicateDecision(
                action=DuplicateAction.REVIEW,
                reason="dated_as_of_match_but_moderate_similarity",
                fingerprint_match=False,
                scores=scores,
            )
        if _ar_supersedes(newer_cover, older_cover, strong_hit=strong_hit):
            # Confirmed amended & restated: same live deal, keep the most
            # recent per the operative-document principle.
            return DuplicateDecision(
                action=DuplicateAction.AUTO_DEDUPE,
                reason="amends_and_restates_keep_most_recent",
                fingerprint_match=False,
                scores=scores,
            )
        return DuplicateDecision(
            action=DuplicateAction.REVIEW,
            reason="dated_as_of_mismatch",
            fingerprint_match=False,
            scores=scores,
        )
    if _ar_supersedes(newer_cover, older_cover, strong_hit=strong_hit):
        return DuplicateDecision(
            action=DuplicateAction.AUTO_DEDUPE,
            reason="amends_and_restates_keep_most_recent",
            fingerprint_match=False,
            scores=scores,
        )
    return DuplicateDecision(
        action=DuplicateAction.REVIEW,
        reason="content_match_without_cover_identity",
        fingerprint_match=False,
        scores=scores,
    )


# --- Survivor selection --------------------------------------------------------


@dataclass(frozen=True)
class SurvivorCandidate:
    agreement_uuid: str
    url: str
    filing_date: date
    ingested_date: datetime | None
    page_count: int | None


def _recency_key(candidate: SurvivorCandidate) -> tuple[date, datetime, str]:
    return (
        candidate.filing_date,
        candidate.ingested_date or datetime.min,
        candidate.url,
    )


def pick_survivor(
    left: SurvivorCandidate, right: SurvivorCandidate
) -> tuple[SurvivorCandidate, SurvivorCandidate]:
    """Operative-document survivor rule.

    Keep the most recent copy (filing_date, then ingested_date), except a copy
    with drastically less parsed content must not survive over a complete one.
    Returns (survivor, loser).
    """
    if _recency_key(left) >= _recency_key(right):
        newer, older = left, right
    else:
        newer, older = right, left
    newer_pages = newer.page_count or 0
    older_pages = older.page_count or 0
    if older_pages > 0 and newer_pages < DRASTIC_CONTENT_RATIO * older_pages:
        return older, newer
    return newer, older
