"""Validate repair batch responses and align proposed tags to the original page text.

New batches produce page tags or source verdicts. Old batches can still return
rulings on excerpts.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false
from __future__ import annotations

import json
from typing import Any

from etl.utils.openai_responses import extract_output_text_from_batch_body

_ALLOWED_FULL_MODE_TAGS: tuple[str, ...] = (
    "<article>",
    "</article>",
    "<section>",
    "</section>",
    "<page>",
    "</page>",
)


def extract_usage(body: dict[str, Any]) -> dict[str, Any]:
    usage = body["usage"]
    if not isinstance(usage, dict):
        raise ValueError("Expected usage to be an object.")
    required = ("input_tokens", "output_tokens", "total_tokens")
    for key in required:
        if key not in usage:
            raise ValueError(f"Missing usage field: {key}")
        if not isinstance(usage[key], int):
            raise ValueError(f"usage.{key} must be an integer.")
    details_keys = ("input_tokens_details", "output_tokens_details")
    for key in details_keys:
        if key in usage and not isinstance(usage[key], dict):
            raise ValueError(f"usage.{key} must be an object when present.")
    return usage


def _response_payload(raw: dict[str, Any]) -> tuple[str, object]:
    request_id = raw["custom_id"]
    response = raw["response"]
    status = response["status_code"]
    if status not in (200, 201, 202):
        raise ValueError(f"Non-success status_code: {status}")
    return request_id, json.loads(extract_output_text_from_batch_body(response["body"]))


def parse_full_page_tag_spans(raw: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Return (request_id, spans) strictly or raise."""
    rid, obj = _response_payload(raw)
    if not isinstance(obj, dict) or "spans" not in obj or "warnings" not in obj:
        raise ValueError("Missing 'spans' or 'warnings' in full-page output.")
    spans = obj["spans"]
    if not isinstance(spans, list):
        raise ValueError("'spans' must be a list.")
    parsed_spans: list[dict[str, Any]] = []
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError("span is not an object")
        start_char = span["start_char"]
        end_char = span["end_char"]
        label = span["label"]
        selected_text = span["selected_text"]
        if not isinstance(start_char, int) or not isinstance(end_char, int):
            raise ValueError("start_char/end_char must be integers")
        if label not in ("article", "section", "page"):
            raise ValueError(f"invalid span label: {label}")
        if not isinstance(selected_text, str):
            raise ValueError("selected_text must be a string")
        parsed_spans.append(
            {
                "start_char": start_char,
                "end_char": end_char,
                "label": label,
                "selected_text": selected_text,
            }
        )
    return rid, parsed_spans


def parse_source_text_verdict(raw: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    rid, obj = _response_payload(raw)
    if not isinstance(obj, dict):
        raise ValueError("source-text verdict output must be an object.")
    required = (
        "verdict",
        "source_text_is_correct",
        "flagged_pages_are_causal",
        "saw_full_problem_text",
        "confidence",
        "problem_summary",
        "evidence",
        "missing_or_duplicate_section_numbers",
        "warnings",
    )
    for key in required:
        if key not in obj:
            raise ValueError(f"Missing source-text verdict field: {key}")
    verdict = obj["verdict"]
    if verdict not in (
        "source_text_hard_rule_exception",
        "tagging_error_or_missing_tag",
        "insufficient_context",
    ):
        raise ValueError(f"invalid source-text verdict: {verdict}")
    for key in ("source_text_is_correct", "flagged_pages_are_causal", "saw_full_problem_text"):
        if not isinstance(obj[key], bool):
            raise ValueError(f"{key} must be boolean.")
    confidence = obj["confidence"]
    if not isinstance(confidence, (int, float)) or confidence < 0 or confidence > 1:
        raise ValueError("confidence must be a number between 0 and 1.")
    if not isinstance(obj["problem_summary"], str):
        raise ValueError("problem_summary must be a string.")
    if not isinstance(obj["evidence"], list):
        raise ValueError("evidence must be a list.")
    for evidence in obj["evidence"]:
        if not isinstance(evidence, dict):
            raise ValueError("evidence entries must be objects.")
        for key in ("page_uuid", "quote", "interpretation"):
            if not isinstance(evidence.get(key), str):
                raise ValueError(f"evidence.{key} must be a string.")
    if not isinstance(obj["missing_or_duplicate_section_numbers"], list) or not all(
        isinstance(value, str) for value in obj["missing_or_duplicate_section_numbers"]
    ):
        raise ValueError("missing_or_duplicate_section_numbers must be a string list.")
    if not isinstance(obj["warnings"], list) or not all(isinstance(value, str) for value in obj["warnings"]):
        raise ValueError("warnings must be a string list.")
    return rid, {
        "verdict": str(verdict),
        "source_text_is_correct": bool(obj["source_text_is_correct"]),
        "flagged_pages_are_causal": bool(obj["flagged_pages_are_causal"]),
        "saw_full_problem_text": bool(obj["saw_full_problem_text"]),
        "confidence": float(confidence),
        "problem_summary": str(obj["problem_summary"]),
        "evidence": obj["evidence"],
        "missing_or_duplicate_section_numbers": obj["missing_or_duplicate_section_numbers"],
        "warnings": obj["warnings"],
    }


def _choose_best_alignment_candidate(
    candidates: list[tuple[int, int]],
    *,
    approx_start: int,
    approx_end: int,
) -> tuple[int, int]:
    if not candidates:
        raise ValueError("No alignment candidates available.")
    ranked = sorted(
        candidates,
        key=lambda item: (
            abs(item[0] - approx_start),
            abs(item[1] - approx_end),
            item[0],
            item[1],
        ),
    )
    best = ranked[0]
    if len(ranked) > 1:
        best_score = (
            abs(best[0] - approx_start),
            abs(best[1] - approx_end),
        )
        second = ranked[1]
        second_score = (
            abs(second[0] - approx_start),
            abs(second[1] - approx_end),
        )
        if second_score == best_score:
            raise ValueError("Span alignment is ambiguous near the provided offsets.")
    return best


def _find_nearby_exact_alignment(
    source_text: str,
    selected_text: str,
    *,
    approx_start: int,
    approx_end: int,
    radius: int = 128,
) -> tuple[int, int] | None:
    if not selected_text:
        return None
    lo = max(0, approx_start - radius)
    hi = min(len(source_text), approx_end + radius)
    candidates: list[tuple[int, int]] = []
    search_from = lo
    while search_from <= hi:
        idx = source_text.find(selected_text, search_from, hi)
        if idx == -1:
            break
        candidates.append((idx, idx + len(selected_text)))
        search_from = idx + 1
    if not candidates:
        return None
    return _choose_best_alignment_candidate(
        candidates,
        approx_start=approx_start,
        approx_end=approx_end,
    )


def _find_nearby_whitespace_insensitive_alignment(
    source_text: str,
    selected_text: str,
    *,
    approx_start: int,
    approx_end: int,
    radius: int = 128,
) -> tuple[int, int] | None:
    selected_compact_chars = [ch for ch in selected_text if not ch.isspace()]
    if not selected_compact_chars:
        return None
    selected_compact = "".join(selected_compact_chars)

    lo = max(0, approx_start - radius)
    hi = min(len(source_text), approx_end + radius)
    window = source_text[lo:hi]
    compact_chars: list[str] = []
    compact_to_source: list[int] = []
    for idx, ch in enumerate(window):
        if ch.isspace():
            continue
        compact_chars.append(ch)
        compact_to_source.append(lo + idx)
    compact_window = "".join(compact_chars)
    if not compact_window:
        return None

    candidates: list[tuple[int, int]] = []
    search_from = 0
    while search_from <= len(compact_window):
        idx = compact_window.find(selected_compact, search_from)
        if idx == -1:
            break
        source_start = compact_to_source[idx]
        source_end = compact_to_source[idx + len(selected_compact) - 1] + 1
        candidates.append((source_start, source_end))
        search_from = idx + 1
    if not candidates:
        return None
    return _choose_best_alignment_candidate(
        candidates,
        approx_start=approx_start,
        approx_end=approx_end,
    )


def _align_span_to_source(
    source_text: str,
    *,
    start_char: int,
    end_char: int,
    selected_text: str,
) -> tuple[int, int, str]:
    if end_char <= start_char:
        raise ValueError("span offsets are out of bounds.")
    approx_start = min(max(start_char, 0), len(source_text))
    approx_end = min(max(end_char, 0), len(source_text))

    if start_char >= 0 and end_char <= len(source_text):
        direct_text = source_text[start_char:end_char]
    else:
        direct_text = ""
    if direct_text == selected_text:
        return start_char, end_char, direct_text

    exact_alignment = _find_nearby_exact_alignment(
        source_text,
        selected_text,
        approx_start=approx_start,
        approx_end=approx_end,
    )
    if exact_alignment is not None:
        aligned_start, aligned_end = exact_alignment
        return aligned_start, aligned_end, source_text[aligned_start:aligned_end]

    whitespace_alignment = _find_nearby_whitespace_insensitive_alignment(
        source_text,
        selected_text,
        approx_start=approx_start,
        approx_end=approx_end,
    )
    if whitespace_alignment is not None:
        aligned_start, aligned_end = whitespace_alignment
        return aligned_start, aligned_end, source_text[aligned_start:aligned_end]

    # The model's offsets were too far off for the windowed searches (radius=128). Try the
    # full page — offsets still serve as a tiebreaker when multiple matches exist.
    full_page_radius = len(source_text)
    full_exact = _find_nearby_exact_alignment(
        source_text,
        selected_text,
        approx_start=approx_start,
        approx_end=approx_end,
        radius=full_page_radius,
    )
    if full_exact is not None:
        aligned_start, aligned_end = full_exact
        return aligned_start, aligned_end, source_text[aligned_start:aligned_end]

    full_ws = _find_nearby_whitespace_insensitive_alignment(
        source_text,
        selected_text,
        approx_start=approx_start,
        approx_end=approx_end,
        radius=full_page_radius,
    )
    if full_ws is not None:
        aligned_start, aligned_end = full_ws
        return aligned_start, aligned_end, source_text[aligned_start:aligned_end]

    raise ValueError("selected_text could not be aligned to source text near the provided offsets.")


def validate_full_page_tag_spans(
    source_text: str,
    spans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    validated_spans: list[dict[str, Any]] = []
    for span in spans:
        start_char = int(span["start_char"])
        end_char = int(span["end_char"])
        label = str(span["label"])
        selected_text = str(span["selected_text"])
        aligned_start, aligned_end, aligned_text = _align_span_to_source(
            source_text,
            start_char=start_char,
            end_char=end_char,
            selected_text=selected_text,
        )
        validated_spans.append(
            {
                "start_char": aligned_start,
                "end_char": aligned_end,
                "label": label,
                "selected_text": aligned_text,
            }
        )

    validated_spans.sort(key=lambda span: (int(span["start_char"]), int(span["end_char"])))
    previous_end = -1
    for span in validated_spans:
        start_char = int(span["start_char"])
        end_char = int(span["end_char"])
        if start_char < previous_end:
            raise ValueError("spans overlap or nest.")
        previous_end = end_char
    return validated_spans


def apply_full_page_tag_spans(
    source_text: str,
    spans: list[dict[str, Any]],
) -> str:
    validated_spans = validate_full_page_tag_spans(source_text, spans)
    pieces: list[str] = []
    cursor = 0
    for span in validated_spans:
        start_char = int(span["start_char"])
        end_char = int(span["end_char"])
        label = str(span["label"])
        pieces.append(source_text[cursor:start_char])
        pieces.append(f"<{label}>")
        pieces.append(source_text[start_char:end_char])
        pieces.append(f"</{label}>")
        cursor = end_char
    pieces.append(source_text[cursor:])
    tagged_text = "".join(pieces)
    reconstructed_source = tagged_text
    for tag in _ALLOWED_FULL_MODE_TAGS:
        reconstructed_source = reconstructed_source.replace(tag, "")
    if reconstructed_source != source_text:
        raise ValueError("tag insertion produced non-source-preserving output.")
    return tagged_text


def parse_excerpt_rulings(raw: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Return (request_id, rulings) strictly or raise."""
    rid, obj = _response_payload(raw)
    if not isinstance(obj, dict) or "rulings" not in obj or "warnings" not in obj:
        raise ValueError("Missing 'rulings' or 'warnings' in excerpt output.")
    rulings = obj["rulings"]
    if not isinstance(rulings, list):
        raise ValueError("'rulings' must be a list.")
    out: list[dict[str, Any]] = []
    for r in rulings:
        if not isinstance(r, dict):
            raise ValueError("ruling is not an object")
        s = r["start_char"]
        e = r["end_char"]
        lab = r["label"]
        if not isinstance(s, int) or not isinstance(e, int):
            raise ValueError("start_char/end_char must be integers")
        if lab not in ("article", "section", "page", "none"):
            raise ValueError(f"invalid ruling label: {lab}")
        out.append({"start_char": s, "end_char": e, "label": lab})
    return rid, out
