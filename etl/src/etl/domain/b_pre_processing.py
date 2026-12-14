# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
# Standard library
import os
import re
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict, cast
from urllib.parse import urlparse

# Third-party libraries
import pandas as pd
import requests
from requests.api import get as requests_get

from etl.domain.b_html_format import (
    PageFragment,
    _normalize_rendered_visible_text as _normalize_rendered_visible_text,  # pyright: ignore[reportPrivateUsage]
    format_content as format_content,
    normalize_padded_quoted_terms as normalize_padded_quoted_terms,
    split_to_pages as split_to_pages,
)
from etl.models.page_classifier_revamp.inference import (
    AgreementReviewSummary,
    build_agreement_review_summary,
)
from etl.utils.sec_utils import SEC_USER_AGENT


# Rate limiting configuration
_request_times: deque[float] = deque()
_request_lock = threading.Lock()
_RATE_LIMIT = 10  # requests per period
_RATE_PERIOD = 1.025  # seconds
_SEC_FETCH_MAX_ATTEMPTS = 3
_SEC_FETCH_BACKOFF_SECONDS = 2.0


class ClassifierProbs(TypedDict):
    front_matter: float
    toc: float
    body: float
    sig: float
    back_matter: float


class ClassifierPrediction(TypedDict):
    pred_class: str
    pred_probs: ClassifierProbs
    postprocess_modified: bool


ClassifierPredRaw = dict[str, object]
ClassifierPredsRaw = Sequence[ClassifierPredRaw] | Sequence[Sequence[ClassifierPredRaw]]


class ClassifierModelProtocol(Protocol):
    def classify(self, df: pd.DataFrame) -> ClassifierPredsRaw: ...


class ReviewPrediction(TypedDict):
    agreement_uuid: str
    needs_review: bool
    review_probability: float
    review_threshold: float
    review_score: float


class ReviewModelProtocol(Protocol):
    def predict_from_summaries(
        self,
        summaries: list[AgreementReviewSummary],
    ) -> list[ReviewPrediction]: ...


class LoggerProtocol(Protocol):
    def info(self, msg: str) -> None: ...


class ContextProtocol(Protocol):
    log: LoggerProtocol


class AgreementRow(TypedDict):
    url: str
    agreement_uuid: str


class CleanupRow(TypedDict):
    agreement_uuid: str
    is_txt: bool
    is_html: bool
    page_order: int
    content: str
    page_uuid: str | None
    gold_label: str | None
    processed_page_content: str | None
    source_page_type: str | None
    page_type_prob_front_matter: float | None
    page_type_prob_toc: float | None
    page_type_prob_body: float | None
    page_type_prob_sig: float | None
    page_type_prob_back_matter: float | None
    postprocess_modified: bool | None
    review_flag: bool | None
    validation_priority: float | None


@dataclass
class PageMetadata:
    """Metadata for a single page of an agreement."""

    agreement_uuid: str | None = None
    page_order: int | None = None
    raw_page_content: str | None = None
    processed_page_content: str | None = None
    source_is_txt: bool | None = None
    source_is_html: bool | None = None
    source_page_type: str | None = None
    page_type_prob_front_matter: float | None = None
    page_type_prob_toc: float | None = None
    page_type_prob_body: float | None = None
    page_type_prob_sig: float | None = -1
    page_type_prob_back_matter: float | None = None
    page_uuid: str | None = None
    postprocess_modified: bool | None = None
    review_flag: bool | None = None
    validation_priority: float | None = None
    gold_label: str | None = None


def _wait_for_sec_rate_limit_slot() -> None:
    with _request_lock:
        now = time.time()
        while _request_times and now - _request_times[0] >= _RATE_PERIOD:
            _ = _request_times.popleft()

        if len(_request_times) >= _RATE_LIMIT:
            sleep_for = _RATE_PERIOD - (now - _request_times[0])
            if sleep_for > 0:
                time.sleep(sleep_for)

        _request_times.append(time.time())


def _is_retryable_sec_exception(exc: requests.exceptions.RequestException) -> bool:
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    if not isinstance(exc, requests.exceptions.HTTPError):
        return False
    if exc.response is None:
        return False
    status_code = exc.response.status_code
    return status_code == 429 or 500 <= status_code < 600


def pull_agreement_content(
    url: str,
    timeout: float = 30.0,
    *,
    max_attempts: int = _SEC_FETCH_MAX_ATTEMPTS,
    backoff_seconds: float = _SEC_FETCH_BACKOFF_SECONDS,
) -> str:
    """
    Fetch the HTML content at the given URL with rate limiting.
    Used in FROM_SCRATCH mode only.

    Args:
        url: The URL to pull.
        timeout: Seconds to wait before timing out.
        max_attempts: Number of attempts for retryable SEC failures.
        backoff_seconds: Base delay between retries.

    Returns:
        The page's HTML content.

    Raises:
        requests.HTTPError: On bad HTTP status codes.
        requests.exceptions.RequestException: On connection issues, timeouts, etc.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    headers = {
        "User-Agent": SEC_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate",
        "Host": "www.sec.gov",
        "Connection": "keep-alive",
    }
    for attempt in range(1, max_attempts + 1):
        _wait_for_sec_rate_limit_slot()
        try:
            resp = requests_get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.text
        except requests.exceptions.RequestException as exc:
            should_retry = _is_retryable_sec_exception(exc)
            if not should_retry or attempt == max_attempts:
                raise
            time.sleep(backoff_seconds * attempt)

    raise RuntimeError("SEC fetch retry loop exited unexpectedly.")


def classify(
    classifier_model: ClassifierModelProtocol, data: list[PageMetadata]
) -> ClassifierPredsRaw:
    """
    Classify pages using the provided classifier model.

    Args:
        classifier_model: The classifier model to use for classification.
        data: List of PageMetadata objects to classify.

    Returns:
        List of classification results for each page.
    """
    agreement_uuids = [pm.agreement_uuid for pm in data]
    texts = [pm.processed_page_content for pm in data]
    orders = [pm.page_order for pm in data]
    htmls = [
        pm.raw_page_content
        if (pm.source_is_html is True and pm.source_is_txt is not True)
        else None
        for pm in data
    ]

    df = pd.DataFrame(
        {"agreement_uuid": agreement_uuids, "text": texts, "html": htmls, "order": orders},
        copy=False,
    )

    return classifier_model.classify(df)


def _format_page(page: PageFragment, is_txt: bool, is_html: bool) -> str:
    return format_content(page["content"], is_txt, is_html)


def _count_alpha_tokens(text: str) -> int:
    return sum(1 for token in text.split() if re.search(r"[A-Za-z]", token))


def _attach_preds_to_pages(
    page_objs: list[PageMetadata], preds: ClassifierPredsRaw
) -> None:
    # Flatten preds (supports list or list-of-lists) into a single list
    if preds and isinstance(preds[0], dict):
        flat_preds = list(cast(Sequence[ClassifierPredRaw], preds))
    else:
        flat_preds = [
            item
            for sublist in cast(Sequence[Sequence[ClassifierPredRaw]], preds)
            for item in sublist
        ]
    for po, pc in zip(page_objs, flat_preds):
        if po.gold_label is not None:
            continue
        pred = cast(ClassifierPrediction, cast(object, pc))
        po.source_page_type = pred["pred_class"]
        pp = pred["pred_probs"]
        po.page_type_prob_front_matter = pp["front_matter"]
        po.page_type_prob_toc = pp["toc"]
        po.page_type_prob_body = pp["body"]
        po.page_type_prob_sig = pp["sig"]
        po.page_type_prob_back_matter = pp["back_matter"]
        po.postprocess_modified = pred["postprocess_modified"]


def _build_review_summaries_from_pages(
    page_objs: list[PageMetadata],
) -> list[AgreementReviewSummary]:
    pages_by_agreement: dict[str, list[PageMetadata]] = {}
    for page in page_objs:
        if page.agreement_uuid is None:
            raise ValueError("PageMetadata.agreement_uuid must be set before review scoring.")
        pages_by_agreement.setdefault(page.agreement_uuid, []).append(page)

    summaries: list[AgreementReviewSummary] = []
    for agreement_uuid, agreement_pages in sorted(pages_by_agreement.items()):
        sorted_pages = sorted(
            agreement_pages,
            key=lambda page: (
                -1 if page.page_order is None else int(page.page_order),
                "" if page.page_uuid is None else page.page_uuid,
            ),
        )
        predicted_labels: list[str] = []
        marginal_rows: list[dict[str, float]] = []
        for page in sorted_pages:
            if page.source_page_type is None:
                raise ValueError(
                    f"Page {page.page_uuid or '<missing-page-uuid>'} is missing source_page_type."
                )
            if (
                page.page_type_prob_front_matter is None
                or page.page_type_prob_toc is None
                or page.page_type_prob_body is None
                or page.page_type_prob_sig is None
                or page.page_type_prob_back_matter is None
            ):
                raise ValueError(
                    f"Page {page.page_uuid or '<missing-page-uuid>'} is missing page-class probabilities."
                )
            predicted_labels.append(page.source_page_type)
            marginal_rows.append(
                {
                    "front_matter": float(page.page_type_prob_front_matter),
                    "toc": float(page.page_type_prob_toc),
                    "body": float(page.page_type_prob_body),
                    "sig": float(page.page_type_prob_sig),
                    "back_matter": float(page.page_type_prob_back_matter),
                }
            )
        summaries.append(
            build_agreement_review_summary(
                agreement_uuid,
                predicted_labels,
                marginal_rows,
            )
        )
    return summaries


def _attach_review_predictions_to_pages(
    page_objs: list[PageMetadata],
    review_model: ReviewModelProtocol,
) -> None:
    summaries = _build_review_summaries_from_pages(page_objs)
    predictions = review_model.predict_from_summaries(summaries)
    review_predictions_by_agreement = {
        prediction["agreement_uuid"]: prediction
        for prediction in predictions
    }
    for page in page_objs:
        if page.agreement_uuid is None:
            raise ValueError(
                "PageMetadata.agreement_uuid must be set before attaching review predictions."
            )
        if page.agreement_uuid not in review_predictions_by_agreement:
            raise ValueError(
                f"Missing review prediction for agreement {page.agreement_uuid}."
            )
        review_prediction = review_predictions_by_agreement[page.agreement_uuid]
        review_probability = float(review_prediction["review_probability"])
        page.review_flag = bool(review_prediction["needs_review"])
        page.validation_priority = 1.0 - review_probability


def pre_process(
    context: ContextProtocol | None,
    rows: list[AgreementRow],
    classifier_model: ClassifierModelProtocol,
    review_model: ReviewModelProtocol,
) -> tuple[list[PageMetadata], dict[str, bool]]:
    """
    Split agreements into pages, classify page type, and process HTML into formatted text.

    Args:
        context: Optional context for logging.
        rows: List of agreement data dictionaries.
        classifier_model: Model to use for page classification.
        review_model: Model to use for agreement-level review prediction.

    Returns:
        Tuple of processed PageMetadata objects and a mapping of agreement UUIDs
        to whether they appear paginated.
    """
    staged_pages: list[PageMetadata] = []
    all_page_objs: list[PageMetadata] = []
    pagination_statuses: dict[str, bool] = {}

    for agreement in rows:
        raw_url = agreement["url"]
        if raw_url.startswith("view-source:"):
            raw_url = raw_url.split(":", 1)[1]
        path = urlparse(raw_url).path
        filename = os.path.basename(path)
        _, ext = os.path.splitext(filename)

        if ext.lower() in [".html", ".htm"]:
            is_html = True
            is_txt = False
        elif ext.lower() in [".txt"]:
            is_html = False
            is_txt = True
        else:
            raise RuntimeError(f"Unknown filing extension: {ext}")

        # Pull down content from EDGAR
        try:
            content = pull_agreement_content(raw_url)
        except requests.exceptions.RequestException as exc:
            message = (
                f"Failed to fetch agreement {agreement['agreement_uuid']} from {raw_url} "
                f"after SEC retries: {exc}. Skipping for now."
            )
            if context:
                context.log.info(message)
            else:
                print(message)
            continue

        # Split into individual pages
        pages = split_to_pages(content, is_txt, is_html)

        is_paginated = len(pages) > 10
        pagination_statuses[agreement["agreement_uuid"]] = is_paginated

        if not is_paginated:
            if context:
                context.log.info(
                    f"Agreement {agreement['agreement_uuid']} likely is not paginated. Skipping page upload."
                )
            else:
                print(
                    f"Agreement {agreement['agreement_uuid']} likely is not paginated. Skipping page upload."
                )
            continue

        # Format and classify
        page_objs: list[PageMetadata] = []
        page_order = 0
        for page in pages:
            formatted = _format_page(page, is_txt, is_html)
            if not formatted:
                continue
            if _count_alpha_tokens(formatted) > 2000:
                if context:
                    context.log.info(
                        f"Agreement {agreement['agreement_uuid']} has a long page. Skipping page upload."
                    )
                else:
                    print(
                        f"Agreement {agreement['agreement_uuid']} has a long page. Skipping page upload."
                    )
                pagination_statuses[agreement["agreement_uuid"]] = False
                page_objs = []
                break
            page_objs.append(
                PageMetadata(
                    agreement_uuid=agreement["agreement_uuid"],
                    page_order=page_order,
                    raw_page_content=page["content"],
                    processed_page_content=formatted,
                    source_is_txt=is_txt,
                    source_is_html=is_html,
                    page_uuid=page.get("page_uuid"),
                )
            )
            page_order += 1
        if page_objs:
            all_page_objs.extend(page_objs)

    if not all_page_objs:
        return staged_pages, pagination_statuses

    preds = classify(classifier_model, all_page_objs)
    _attach_preds_to_pages(all_page_objs, preds)
    _attach_review_predictions_to_pages(all_page_objs, review_model)
    staged_pages.extend(all_page_objs)
    return staged_pages, pagination_statuses


def cleanup(
    rows: list[CleanupRow],
    classifier_model: ClassifierModelProtocol,
    review_model: ReviewModelProtocol,
    context: ContextProtocol | None = None,
) -> list[PageMetadata]:
    """
    Clean up and reprocess existing page data.

    Args:
        rows: List of page data dictionaries.
        classifier_model: Model to use for page classification.
        review_model: Model to use for agreement-level review prediction.
        context: Optional context for logging.

    Returns:
        List of reprocessed PageMetadata objects.
    """
    _ = context
    if not rows:
        return []

    all_page_objs: list[PageMetadata] = []
    mutable_page_objs: list[PageMetadata] = []
    for agreement in set(r["agreement_uuid"] for r in rows):
        pages = [r for r in rows if r["agreement_uuid"] == agreement]
        is_txt = pages[0]["is_txt"]
        is_html = pages[0]["is_html"]
        page_order = 0
        for p in sorted(pages, key=lambda x: x["page_order"]):
            formatted = format_content(p["content"], is_txt, is_html)
            if not formatted:
                continue

            gold_label = p["gold_label"]
            if gold_label is not None:
                use_existing_probs = (
                    p["page_type_prob_front_matter"] is not None
                    and p["page_type_prob_toc"] is not None
                    and p["page_type_prob_body"] is not None
                    and p["page_type_prob_sig"] is not None
                    and p["page_type_prob_back_matter"] is not None
                )
                all_page_objs.append(
                    PageMetadata(
                        agreement_uuid=agreement,
                        page_order=page_order,
                        raw_page_content=p["content"],
                        processed_page_content=(
                            p["processed_page_content"]
                            if p["processed_page_content"] is not None
                            else formatted
                        ),
                        source_is_txt=is_txt,
                        source_is_html=is_html,
                        source_page_type=gold_label,
                        page_type_prob_front_matter=(
                            float(cast(float, p["page_type_prob_front_matter"]))
                            if use_existing_probs
                            else (1.0 if gold_label == "front_matter" else 0.0)
                        ),
                        page_type_prob_toc=(
                            float(cast(float, p["page_type_prob_toc"]))
                            if use_existing_probs
                            else (1.0 if gold_label == "toc" else 0.0)
                        ),
                        page_type_prob_body=(
                            float(cast(float, p["page_type_prob_body"]))
                            if use_existing_probs
                            else (1.0 if gold_label == "body" else 0.0)
                        ),
                        page_type_prob_sig=(
                            float(cast(float, p["page_type_prob_sig"]))
                            if use_existing_probs
                            else (1.0 if gold_label == "sig" else 0.0)
                        ),
                        page_type_prob_back_matter=(
                            float(cast(float, p["page_type_prob_back_matter"]))
                            if use_existing_probs
                            else (1.0 if gold_label == "back_matter" else 0.0)
                        ),
                        page_uuid=p["page_uuid"],
                        postprocess_modified=p["postprocess_modified"],
                        review_flag=p["review_flag"],
                        validation_priority=p["validation_priority"],
                        gold_label=gold_label,
                    )
                )
            else:
                page_obj = PageMetadata(
                    agreement_uuid=agreement,
                    page_order=page_order,
                    raw_page_content=p["content"],
                    processed_page_content=formatted,
                    source_is_txt=is_txt,
                    source_is_html=is_html,
                    page_uuid=p["page_uuid"],
                )
                all_page_objs.append(page_obj)
                mutable_page_objs.append(page_obj)
            page_order += 1

    if not all_page_objs or not mutable_page_objs:
        return []

    preds = classify(classifier_model, all_page_objs)
    _attach_preds_to_pages(all_page_objs, preds)
    _attach_review_predictions_to_pages(all_page_objs, review_model)
    
    return mutable_page_objs


if __name__ == "__main__":
    from etl.models.page_classifier_revamp.inference import ClassifierInference
    from etl.models.page_classifier_revamp.page_classifier_constants import (
        CLASSIFIER_CRF_PATH,
    )

    clf_mdl = ClassifierInference(model_path=CLASSIFIER_CRF_PATH)

    from etl.models.page_classifier_revamp.inference import ReviewModelInference

    review_mdl = ReviewModelInference(page_classifier=clf_mdl)

    _, _ = pre_process(
        None,
        [
            {
                "url": "https://www.sec.gov/Archives/edgar/data/1035884/000110465907050454/a07-17577_1ex2d1.htm",
                "agreement_uuid": "foo",
            }
        ],
        cast(ClassifierModelProtocol, cast(object, clf_mdl)),
        cast(ReviewModelProtocol, cast(object, review_mdl)),
    )

    print()
