# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
# pyright: reportMissingTypeStubs=false
import datetime
from dataclasses import dataclass
from typing import Protocol

from datasketch import MinHash

from etl.domain.b_pre_processing import format_content, split_to_pages
from etl.domain.f_xml import get_uuid
from etl.domain.dedupe_signatures import (
    CoverIdentity,
    DocumentSignature,
    compute_content_fingerprint,
    compute_document_signature,
    extract_cover_identity,
)
from etl.domain.staging_dedupe import (
    AgreementCandidateResult as AgreementCandidateResult,
    BatchSurvivor,
    merge_batch_duplicates,
)
from etl.utils.sec_fetch import (
    ExhibitCandidate,
    SecRateLimiter,
    _Context,  # pyright: ignore[reportPrivateUsage]
    _fetch_exhibit_content,  # pyright: ignore[reportPrivateUsage]
    fetch_material_exhibit_links,
    sec_fetch_error_for,
)
from etl.utils.sec_utils import sec_user_agent


@dataclass
class FilingMetadata:
    """Metadata for a filing document.
    
    Supports two schemas:
    - DMA corpus: has target, acquirer, announce_date, filing_date as None (no SEC filing date available)
    - SEC index: has prob_filing, filing_company_name, filing_company_cik, form_type, filing_date as str
    """
    agreement_uuid: str
    url: str
    filing_date: datetime.datetime | str | None = None  # str (YYYYMMDD) for SEC index, None for DMA corpus
    # DMA corpus fields (optional for SEC index flow)
    target: str | None = None
    acquirer: str | None = None
    announce_date: datetime.datetime | None = None  # Deal announcement date (from DMA corpus)
    # SEC index fields (optional for DMA corpus flow)
    prob_filing: float | None = None
    filing_company_name: str | None = None
    filing_company_cik: str | None = None
    form_type: str | None = None
    exhibit_type: str | None = None  # "2" or "10"
    secondary_filing_url: str | None = None  # URL of duplicate filing if detected
    auto_status_verified: bool = False


class ExhibitClassifierProtocol(Protocol):
    decision_threshold: float
    min_chars_hard_negative: int

    def predict(self, text: str, threshold: float | None = None) -> bool: ...

    def predict_proba(self, text: str) -> float: ...

    def predict_proba_batch(self, texts: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class StagedFiling:
    """A staged filing plus the content signature persisted alongside it."""

    metadata: FilingMetadata
    signature: DocumentSignature | None
    cover_identity: CoverIdentity | None


@dataclass(frozen=True)
class StagingFetchSettings:
    """How the staging fetch reads SEC: request rate, worker threads, keyword scan."""

    rate_limit_max_requests: int
    rate_limit_window_seconds: float
    max_workers: int
    use_keyword_filter: bool

    def make_limiter(self) -> SecRateLimiter:
        return SecRateLimiter(self.rate_limit_max_requests, self.rate_limit_window_seconds)


@dataclass(frozen=True)
class ExhibitSignature:
    page_count: int
    auto_status_verified: bool
    content_fingerprint: str
    minhash: MinHash


# MinHash parameters for near-duplicate detection
_MINHASH_NUM_PERM = 128  # Number of permutations (higher = more accurate, slower)
_MINHASH_SHINGLE_SIZE = 5  # Size of word shingles
# The auto-verify rule: owner ruling; do not change without the owner.
_AUTO_VERIFY_FIRST_CHARS = 500
_AUTO_VERIFY_MIN_PAGES = 15
_AUTO_VERIFY_INCLUDE_PHRASES = (
    "agreement and plan of merger",
    "business combination",
    "membership interest purchase",
)
_AUTO_VERIFY_EXCLUDE_PHRASES = ("amend", "restate")


def compute_minhash(rendered_text: str) -> MinHash:
    """Compute a MinHash signature for near-duplicate detection.
    
    Uses only the first 20,000 characters to focus on the main agreement content
    (roughly the first N pages equivalent) and ignore exhibit sections that may 
    differ between filings.
    Uses word-level shingles (n-grams) for robustness against minor text differences.
    For very short texts (fewer words than shingle size), falls back to individual words.
    """
    # Use only the first 20,000 characters (roughly first N pages equivalent)
    text = rendered_text[:20000]
    
    mh = MinHash(num_perm=_MINHASH_NUM_PERM)
    words = text.lower().split()
    
    if len(words) < _MINHASH_SHINGLE_SIZE:
        # Fallback for very short documents: use individual words
        for word in words:
            mh.update(word.encode("utf-8"))
    else:
        # Create shingles (word n-grams)
        for i in range(len(words) - _MINHASH_SHINGLE_SIZE + 1):
            shingle = " ".join(words[i:i + _MINHASH_SHINGLE_SIZE])
            mh.update(shingle.encode("utf-8"))
    return mh


def _compute_content_fingerprint(rendered_text: str) -> str:
    """Compute a stable fingerprint for exact duplicate detection.

    Delegates to dedupe_signatures.compute_content_fingerprint (kept as a
    module-level name for the legacy ExhibitSignature path and tests).
    """
    return compute_content_fingerprint(rendered_text)


def fetch_document_signature(
    exhibit_url: str, *, user_agent: str | None = None, limiter: SecRateLimiter | None = None
) -> tuple[DocumentSignature, CoverIdentity] | None:
    """Fetch a document and compute its full-text signature and cover identity.

    Returns None for unsupported file types. Raises on fetch failures so
    callers can record the candidate for retry instead of silently skipping.
    Without user_agent, it reads the SEC contact setting (sec_user_agent).
    """
    fetch_result = _fetch_exhibit_content(
        exhibit_url, user_agent=sec_user_agent() if user_agent is None else user_agent, limiter=limiter
    )
    if fetch_result is None:
        return None
    content, is_txt, is_html = fetch_result
    agreement_text, page_count = render_agreement_text_and_page_count(
        content, is_txt=is_txt, is_html=is_html
    )
    return (
        compute_document_signature(agreement_text, page_count=page_count),
        extract_cover_identity(agreement_text),
    )


def fetch_exhibit_signature(
    exhibit_url: str, *, user_agent: str | None = None
) -> ExhibitSignature | None:
    fetch_result = _fetch_exhibit_content(
        exhibit_url, user_agent=sec_user_agent() if user_agent is None else user_agent
    )
    if fetch_result is None:
        return None
    content, is_txt, is_html = fetch_result
    agreement_text, page_count = render_agreement_text_and_page_count(
        content, is_txt=is_txt, is_html=is_html
    )
    return ExhibitSignature(
        page_count=page_count,
        auto_status_verified=should_auto_verify_agreement(agreement_text, page_count),
        content_fingerprint=_compute_content_fingerprint(agreement_text),
        minhash=compute_minhash(agreement_text),
    )


def should_auto_verify_agreement(rendered_text: str, page_count: int) -> bool:
    """Return whether the rendered agreement qualifies for staging auto-verify."""
    if page_count < _AUTO_VERIFY_MIN_PAGES:
        return False

    normalized_text = rendered_text.casefold()
    first_window = normalized_text[:_AUTO_VERIFY_FIRST_CHARS]

    if not any(phrase in first_window for phrase in _AUTO_VERIFY_INCLUDE_PHRASES):
        return False
    if any(phrase in first_window for phrase in _AUTO_VERIFY_EXCLUDE_PHRASES):
        return False
    return True


def classify_exhibit_candidates(
    exhibit_classifier: ExhibitClassifierProtocol,
    context: _Context,
    start_date: str,
    fetch_settings: StagingFetchSettings,
    *,
    days_override: int | None = None,
    limiter: SecRateLimiter | None = None,
) -> list[AgreementCandidateResult]:
    """
    Fetch and classify all exhibit candidates from SEC indexes.
    
    Returns ALL candidates with their classification results (not filtered).
    Includes MinHash for near-duplicate detection.
    
    Args:
        days_override: Number of days to fetch starting from start_date.
                       Useful for day-by-day processing.
    """
    if days_override is None:
        raise ValueError("days_override is required for classify_exhibit_candidates.")
    days_to_fetch = days_override
    user_agent = sec_user_agent()
    if limiter is None:
        limiter = fetch_settings.make_limiter()
    exhibit_candidates = fetch_material_exhibit_links(
        start_date=start_date,
        days=days_to_fetch,
        user_agent=user_agent,
        context=context,
        limiter=limiter,
        max_workers=fetch_settings.max_workers,
        use_keyword_filter=fetch_settings.use_keyword_filter,
    )
    
    # Fetch content and filter out unsupported file types
    valid_candidates: list[ExhibitCandidate] = []
    agreement_texts: list[str] = []
    signatures: list[DocumentSignature | None] = []
    cover_identities: list[CoverIdentity | None] = []
    page_counts: list[int] = []
    auto_statuses_verified: list[bool] = []
    cached_exhibits: dict[
        str, tuple[str, int, DocumentSignature | None, CoverIdentity | None, bool] | None
    ] = {}

    total_candidates = len(exhibit_candidates)
    context.log.info(f"PROGRESS staging_fetch 0/{total_candidates}")
    for done, candidate in enumerate(exhibit_candidates):
        if done and done % 10 == 0:
            context.log.info(f"PROGRESS staging_fetch {done}/{total_candidates}")
        cached = cached_exhibits.get(candidate.exhibit_url)
        if cached is None and candidate.exhibit_url in cached_exhibits:
            context.log.info(f"Skipping unsupported file type: {candidate.exhibit_url}")
            continue
        if cached is None:
            try:
                fetch_result = _fetch_exhibit_content(
                    candidate.exhibit_url, user_agent=user_agent, log=context.log, limiter=limiter
                )
            except Exception as e:
                # A refusal or a failure after retries fails the day, so the
                # staging cursor stays. A 404 skips only this candidate.
                error = sec_fetch_error_for(candidate.exhibit_url, e)
                if error is not None:
                    raise error from e
                context.log.warning(f"Skipping exhibit {candidate.exhibit_url}: {e}")
                continue

            if fetch_result is None:
                cached_exhibits[candidate.exhibit_url] = None
                context.log.info(f"Skipping unsupported file type: {candidate.exhibit_url}")
                continue
            content, is_txt, is_html = fetch_result
            agreement_text, page_count = render_agreement_text_and_page_count(
                content, is_txt=is_txt, is_html=is_html
            )
            auto_status_verified = should_auto_verify_agreement(
                agreement_text,
                page_count,
            )
            signature: DocumentSignature | None
            cover_identity: CoverIdentity | None
            try:
                signature = compute_document_signature(agreement_text, page_count=page_count)
                cover_identity = extract_cover_identity(agreement_text)
            except Exception as e:
                # Never silently drop the candidate: it is still ingested, and
                # the staging asset records it for pending reconciliation.
                context.log.warning(
                    f"Signature computation failed for {candidate.exhibit_url}: {e}"
                )
                signature = None
                cover_identity = None
            cached_exhibits[candidate.exhibit_url] = (
                agreement_text,
                page_count,
                signature,
                cover_identity,
                auto_status_verified,
            )
        else:
            agreement_text, page_count, signature, cover_identity, auto_status_verified = cached

        agreement_texts.append(agreement_text)
        signatures.append(signature)
        cover_identities.append(cover_identity)
        page_counts.append(page_count)
        auto_statuses_verified.append(auto_status_verified)
        valid_candidates.append(candidate)

    context.log.info(f"PROGRESS staging_fetch {total_candidates}/{total_candidates}")

    # Early return if no valid candidates (all fetches failed/skipped)
    if not valid_candidates:
        context.log.info("No valid exhibit candidates to classify after fetching.")
        return []

    probabilities = exhibit_classifier.predict_proba_batch(agreement_texts)
    threshold = exhibit_classifier.decision_threshold
    min_chars_hard_negative = exhibit_classifier.min_chars_hard_negative
    is_ma_predictions = [
        len(str(text)) >= min_chars_hard_negative and probability >= threshold
        for text, probability in zip(agreement_texts, probabilities)
    ]

    results: list[AgreementCandidateResult] = []
    for idx, candidate in enumerate(valid_candidates):
        probability = probabilities[idx]
        is_ma = is_ma_predictions[idx]
        context.log.info(
            f"Exhibit classifier candidate {idx + 1}/{len(valid_candidates)}: ma_probability={probability:.3f} is_ma={is_ma}"
        )
        results.append(
            AgreementCandidateResult(
                candidate_url=candidate.exhibit_url,
                is_ma_agreement=is_ma,
                ma_probability=probability,
                form_type=candidate.form_type,
                filing_company_name=candidate.filing_company_name,
                filing_company_cik=candidate.filing_company_cik,
                filing_date=candidate.filing_date,
                exhibit_type=candidate.exhibit_type,
                page_count=page_counts[idx],
                auto_status_verified=auto_statuses_verified[idx],
                signature=signatures[idx],
                cover_identity=cover_identities[idx],
            )
        )

    return results


def fetch_new_filings_sec_index(
    exhibit_classifier: ExhibitClassifierProtocol,
    context: _Context,
    start_date: str,
    fetch_settings: StagingFetchSettings,
    *,
    days_override: int | None = None,
    defer_dedupe: bool = False,
    limiter: SecRateLimiter | None = None,
) -> list[StagedFiling]:
    """
    Fetch agreement candidates from SEC indexes and filter using the exhibit classifier.

    Returns only filings classified as M&A agreements under the model's
    decision threshold and hard-negative guards, each paired with its full-text
    content signature for persistence.

    De-duplicates same-batch copies of the same agreement (same agreement filed
    by target and acquirer, possibly with heavy wrapper/formatting differences)
    using full-text MinHash LSH at a low index threshold plus Jaccard/containment
    verification, gated on cover-identity confirmation.

    Args:
        days_override: Number of days to fetch starting from start_date.
                       Useful for day-by-day processing with incremental commits.
        defer_dedupe: Keep every candidate for comparison across index days.
    """
    all_candidates = classify_exhibit_candidates(
        exhibit_classifier=exhibit_classifier,
        context=context,
        start_date=start_date,
        fetch_settings=fetch_settings,
        days_override=days_override,
        limiter=limiter,
    )

    # Filter to M&A candidates only
    ma_candidates = [c for c in all_candidates if c.is_ma_agreement]

    results: list[StagedFiling] = []
    survivors = (
        [BatchSurvivor(candidate=c, duplicate_urls=[], group_size=1) for c in ma_candidates]
        if defer_dedupe
        else merge_batch_duplicates(ma_candidates)
    )
    for survivor in survivors:
        primary = survivor.candidate
        secondary_url = survivor.duplicate_urls[0] if survivor.duplicate_urls else None
        if survivor.group_size > 1:
            context.log.info(
                f"De-dup: {primary.candidate_url} (primary, survivor rule) has near-duplicate(s): {', '.join(survivor.duplicate_urls)}"
            )

        results.append(
            StagedFiling(
                metadata=FilingMetadata(
                    agreement_uuid=get_uuid(primary.candidate_url),
                    url=primary.candidate_url,
                    filing_date=primary.filing_date,
                    prob_filing=primary.ma_probability,
                    filing_company_name=primary.filing_company_name,
                    filing_company_cik=primary.filing_company_cik,
                    form_type=primary.form_type,
                    exhibit_type=primary.exhibit_type,
                    secondary_filing_url=secondary_url,
                    auto_status_verified=primary.auto_status_verified,
                ),
                signature=primary.signature,
                cover_identity=primary.cover_identity,
            )
        )

    return results


def render_agreement_text_and_page_count(
    content: str, is_txt: bool, is_html: bool
) -> tuple[str, int]:
    pages = split_to_pages(content, is_txt=is_txt, is_html=is_html)
    rendered_pages = [
        format_content(page["content"], is_txt=is_txt, is_html=is_html).strip()
        for page in pages
    ]
    return "\n\n".join(page for page in rendered_pages if page), len(pages)
