"""TypeSafe page judgments used as extra CRF features.

Each page gets one TypeSafe System One request with three questions: which part of the
filing the page is in (Choice), whether it is a signature page of the main agreement (Noul),
and whether it begins material attached after the main agreement (Noul). The CRF consumes the
answers as features; code keeps owning sequence structure.
"""
# pyright: reportAny=false

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TypedDict, cast

import requests
from requests.adapters import HTTPAdapter

from .page_types import PAGE_LABELS, AgreementDocument, FeatureDict

logger = logging.getLogger(__name__)

TYPESAFE_API_URL = "https://api.typesafe.ai/v1/systemone"
TYPESAFE_MODEL = "jev-1.13.0"
TYPESAFE_PROMPT_VERSION = "v3"
# SHA-256 of `QUESTIONS` for TYPESAFE_PROMPT_VERSION. The cache key holds the version, not the
# question text, so a test fails when QUESTIONS changes without a new version and a new hash.
TYPESAFE_QUESTIONS_SHA256 = "5fe2deb94ee011de349f453de252677e388939aed12c89f45d85e1fe0b1070ce"
TYPESAFE_MAX_PAGE_CHARS = 12000
TYPESAFE_NEIGHBOR_EXCERPT_CHARS = 500
TYPESAFE_CONCURRENCY = 16
TYPESAFE_MAX_ATTEMPTS = 8
TYPESAFE_RETRY_STATUSES = frozenset({429, 500, 502, 503, 529})
MAIN_SIG_SEEN_THRESHOLD = 0.8

PART_QUESTION: dict[str, object] = {
    "type": "choice",
    "instructions": (
        "`page` is one page of an M&A agreement as filed with the SEC (merger agreement, stock or asset "
        "purchase agreement, and similar). `position` says where the page falls in the filed document, and "
        "`previous_page_end` / `next_page_start` are excerpts of the neighboring pages. Which part of the "
        "filed document is `page` in? The parts always appear in this order: cover, table of contents, "
        "main agreement text, signature pages of the main agreement, then attachments. Judge `page` by its "
        "content, not by running headers or footers repeated on every page (for example 'Table of "
        "Contents', the agreement's name, or 'Execution Version' printed at the top or bottom of each page)."
    ),
    "criteria": {
        "front_matter": (
            "Cover or title page before the table of contents and before the agreement text begins: "
            "agreement title, parties, date, filing legends such as 'Exhibit 2.1' or 'Execution Version'."
        ),
        "toc": (
            "Table of contents or index at the front of the document, before the main agreement text "
            "starts: lists of articles and sections with page numbers, lists of exhibits and schedules, or "
            "an index of defined terms that appears before the agreement text."
        ),
        "body": (
            "Operative text of the main agreement, from its preamble ('This Agreement ... dated as of ... by "
            "and among') through its last numbered section, including recitals, definitions articles, and "
            "any 'Intentionally omitted' pages within the agreement."
        ),
        "sig": (
            "Signature page of the main agreement: 'IN WITNESS WHEREOF', 'By: / Name: / Title:' blocks, "
            "'[Signature Page to Agreement and Plan of Merger]'. Signature pages that belong to an attached "
            "exhibit or ancillary agreement are not this part."
        ),
        "back_matter": (
            "Anything attached after the main agreement's signature pages: exhibits, schedules, annexes, "
            "appendices, forms of ancillary agreements (even if they contain full agreement text or their "
            "own signature blocks), disclosure letters, and an index of defined terms placed at the end."
        ),
    },
}
MAIN_SIG_QUESTION: dict[str, object] = {
    "type": "noul",
    "instructions": (
        "Is `page` a signature page of the main agreement in this filing, where the parties to that "
        "agreement sign it ('IN WITNESS WHEREOF' followed by 'By: / Name: / Title:' blocks, or '[Signature "
        "Page to ...]' naming the main agreement), or a continuation page of those same signature blocks? "
        "Answer no for signature blocks that belong to an exhibit, a form of ancillary agreement, or any "
        "other attached document."
    ),
}
ATTACHMENT_START_QUESTION: dict[str, object] = {
    "type": "noul",
    "instructions": (
        "Does `page` begin material that is attached after the main agreement has ended, such as the first "
        "page of an exhibit, schedule, annex, appendix, a form of another agreement, a list of omitted "
        "schedules, a placeholder saying an exhibit was filed separately or redacted, or an index of defined "
        "terms at the end? Answer no if `page` is the main agreement's cover, table of contents, operative "
        "text, or signature page, and no if `page` continues an attachment that began on an earlier page. "
        "A filing legend such as 'Exhibit 2.1' or 'Exhibit 10.2' on the main agreement's cover page marks "
        "the whole filing, not an attachment, so answer no for that cover page and for a table of contents "
        "that lists exhibits or schedules."
    ),
}
QUESTIONS: dict[str, dict[str, object]] = {
    "part": PART_QUESTION,
    "main_sig": MAIN_SIG_QUESTION,
    "attachment_start": ATTACHMENT_START_QUESTION,
}


class PageJudgment(TypedDict):
    part_probs: dict[str, float]
    main_sig: float
    attachment_start: float


class TypeSafeError(RuntimeError):
    """Raised when TypeSafe judgments cannot be obtained."""


def build_page_state(page_texts: list[str], page_index: int) -> dict[str, str]:
    page_count = len(page_texts)
    position = page_index + 1
    return {
        "position": (
            f"page {position} of {page_count} "
            + f"({round(100 * position / page_count)}% of the way through the document)"
        ),
        "page": page_texts[page_index][:TYPESAFE_MAX_PAGE_CHARS],
        "previous_page_end": (
            page_texts[page_index - 1][-TYPESAFE_NEIGHBOR_EXCERPT_CHARS:]
            if page_index > 0
            else "(none: this is the first page)"
        ),
        "next_page_start": (
            page_texts[page_index + 1][:TYPESAFE_NEIGHBOR_EXCERPT_CHARS]
            if page_index + 1 < page_count
            else "(none: this is the last page)"
        ),
    }


def _cache_key(state: dict[str, str]) -> str:
    payload = json.dumps(
        {"model": TYPESAFE_MODEL, "prompt_version": TYPESAFE_PROMPT_VERSION, "state": state},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_judgment(response_json: dict[str, object]) -> PageJudgment:
    answers = cast(dict[str, dict[str, object]], response_json["answers"])
    probabilities = cast(dict[str, float], answers["part"]["probabilities"])
    return {
        "part_probs": {label: float(probabilities.get(label, 0.0)) for label in PAGE_LABELS},
        "main_sig": float(cast(float, answers["main_sig"]["noul"])),
        "attachment_start": float(cast(float, answers["attachment_start"]["noul"])),
    }


def _checked_judgment(value: object) -> PageJudgment:
    """A cached judgment with all three fields, or a ValueError for a line to skip."""
    if not isinstance(value, dict):
        raise ValueError("judgment is not an object")
    record = cast(dict[str, object], value)
    part_probs = record["part_probs"]
    if not isinstance(part_probs, dict):
        raise ValueError("part_probs is not an object")
    return {
        "part_probs": {str(label): float(prob) for label, prob in cast(dict[str, float], part_probs).items()},
        "main_sig": float(cast(float, record["main_sig"])),
        "attachment_start": float(cast(float, record["attachment_start"])),
    }


class JudgmentCache:
    """Append-only JSONL cache of judgments keyed by model, prompt version and page state.

    A line that does not parse (a run killed mid-write) is skipped with a warning. Each append
    is one `os.write` on an O_APPEND descriptor under an exclusive `flock`, so lines from two
    processes cannot interleave.
    """

    def __init__(self, path: Path | None) -> None:
        self.path: Path | None = path
        self._entries: dict[str, PageJudgment] = {}
        if path is not None and path.exists():
            with path.open("rb") as handle:
                for line_number, raw_line in enumerate(handle, start=1):
                    if not raw_line.strip():
                        continue
                    try:
                        record = cast(dict[str, object], json.loads(raw_line.decode("utf-8")))
                        key = str(record["key"])
                        judgment = _checked_judgment(record["judgment"])
                    except (ValueError, KeyError, TypeError) as exc:
                        logger.warning(
                            "Skipping unreadable TypeSafe judgment cache line %s:%d (%s)",
                            path,
                            line_number,
                            type(exc).__name__,
                        )
                        continue
                    self._entries[key] = judgment

    def get(self, key: str) -> PageJudgment | None:
        return self._entries.get(key)

    def put_many(self, items: list[tuple[str, PageJudgment]]) -> None:
        for key, judgment in items:
            self._entries[key] = judgment
        if self.path is None or not items:
            return
        payload = "".join(json.dumps({"key": key, "judgment": judgment}) + "\n" for key, judgment in items)
        self._append(payload.encode("utf-8"))

    def _append(self, data: bytes) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                size = os.fstat(fd).st_size
                # A killed run can leave a last line with no newline; end it so this write
                # starts a fresh line instead of corrupting itself.
                if size > 0 and os.pread(fd, 1, size - 1) != b"\n":
                    data = b"\n" + data
                view = memoryview(data)
                while view:
                    written = os.write(fd, view)
                    view = view[written:]
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _request_judgment(session: requests.Session, api_key: str, state: dict[str, str]) -> PageJudgment:
    # Any: requests types `json=` as a recursive JSON type that nested dicts do not match.
    body: dict[str, Any] = {"model": TYPESAFE_MODEL, "state": state, "questions": QUESTIONS}
    last_error = "no attempt made"
    for attempt in range(TYPESAFE_MAX_ATTEMPTS):
        try:
            response = session.post(
                TYPESAFE_API_URL,
                json=body,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=120,
            )
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                return _parse_judgment(cast(dict[str, object], response.json()))
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code not in TYPESAFE_RETRY_STATUSES:
                raise TypeSafeError(f"TypeSafe request failed: {last_error}")
        time.sleep(min(60.0, 2.0**attempt + random.random()))
    raise TypeSafeError(f"TypeSafe request failed after {TYPESAFE_MAX_ATTEMPTS} attempts: {last_error}")


def judgment_cache_path_from_env() -> Path | None:
    """The JSONL file that keeps paid judgments between runs, when one is set."""
    raw = os.environ.get("TYPESAFE_JUDGMENT_CACHE_PATH", "").strip()
    return Path(raw).expanduser() if raw else None


def fetch_page_judgments(
    documents: list[AgreementDocument],
    *,
    cache_path: Path | None = None,
    api_key: str | None = None,
) -> list[list[PageJudgment]]:
    """Return one judgment per page, calling TypeSafe only for pages missing from the cache."""
    cache = JudgmentCache(cache_path)
    keyed_states: list[list[tuple[str, dict[str, str]]]] = []
    missing: dict[str, dict[str, str]] = {}
    for document in documents:
        document_states: list[tuple[str, dict[str, str]]] = []
        for page_index in range(len(document.page_texts)):
            state = build_page_state(document.page_texts, page_index)
            key = _cache_key(state)
            document_states.append((key, state))
            if cache.get(key) is None:
                missing[key] = state
        keyed_states.append(document_states)

    if missing:
        resolved_api_key = api_key or os.getenv("TYPESAFE_API_KEY")
        if not resolved_api_key:
            raise ValueError("TYPESAFE_API_KEY is required for TypeSafe page judgments.")
        keys = list(missing)
        errors: dict[str, BaseException] = {}
        write_error: OSError | None = None
        with requests.Session() as session, ThreadPoolExecutor(max_workers=TYPESAFE_CONCURRENCY) as pool:
            # The default pool keeps 10 connections; size it to the worker count so no thread's
            # connection is dropped and reopened.
            session.mount("https://", HTTPAdapter(pool_connections=1, pool_maxsize=TYPESAFE_CONCURRENCY))
            futures = {
                pool.submit(_request_judgment, session, resolved_api_key, missing[key]): key for key in keys
            }
            # Store each paid judgment as it arrives, so a failure later in the call keeps it.
            for future in as_completed(futures):
                key = futures[future]
                error = future.exception()
                if error is not None:
                    errors[key] = error
                    continue
                try:
                    cache.put_many([(key, future.result())])
                except OSError as exc:
                    # Keep collecting: the judgments still in flight are paid for too. The
                    # judgment stays in memory, and the error is raised after the loop.
                    write_error = write_error or exc
        if errors:
            # Raise the error of the first failed page in request order, as pool.map did.
            raise next(errors[key] for key in keys if key in errors)
        if write_error is not None:
            raise write_error

    return [
        [cast(PageJudgment, cache.get(key)) for key, _ in document_states]
        for document_states in keyed_states
    ]


def append_typesafe_features(
    sequences: list[list[FeatureDict]],
    judgments: list[list[PageJudgment]],
) -> list[list[FeatureDict]]:
    """Add TypeSafe judgment features to each page's CRF feature dict, in place."""
    for sequence, document_judgments in zip(sequences, judgments, strict=True):
        if len(sequence) != len(document_judgments):
            raise ValueError("Feature sequence and TypeSafe judgments differ in page count.")
        main_sig_seen = 0.0
        for page_index, (feature_dict, judgment) in enumerate(
            zip(sequence, document_judgments, strict=True)
        ):
            for label in PAGE_LABELS:
                feature_dict[f"ts_p_{label}"] = float(judgment["part_probs"].get(label, 0.0))
            feature_dict["ts_main_sig"] = float(judgment["main_sig"])
            feature_dict["ts_att_start"] = float(judgment["attachment_start"])
            feature_dict["ts_prev_main_sig"] = (
                float(document_judgments[page_index - 1]["main_sig"]) if page_index > 0 else 0.0
            )
            feature_dict["ts_next_att_start"] = (
                float(document_judgments[page_index + 1]["attachment_start"])
                if page_index + 1 < len(document_judgments)
                else 0.0
            )
            if judgment["main_sig"] >= MAIN_SIG_SEEN_THRESHOLD:
                main_sig_seen = 1.0
            feature_dict["ts_seen_main_sig"] = main_sig_seen
    return sequences


def typesafe_artifact_metadata() -> dict[str, str]:
    return {"model": TYPESAFE_MODEL, "prompt_version": TYPESAFE_PROMPT_VERSION}
