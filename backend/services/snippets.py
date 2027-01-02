"""Plain-text excerpts of section XML, shared by the REST and MCP search surfaces."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections import Counter, deque
from html import unescape

from backend.core.text_search import parse_text_search_terms, searchable_form

_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
# The last character, with the word that it belongs to and the punctuation before that word.
_CUT_END_RE = re.compile(r"\W*(?:\w+|\W)$")
_MAX_LEAD_CHARS = 400
# Page breaks inside section XML: `<page>69</page>` (the printed page number) and
# `<pageUUID>66af9b9a-...</pageUUID>` (the page id). Their content is not agreement
# text, so it is dropped with the element instead of leaking into excerpts as
# "... 69 66af9b9a-20dc-11f1-ac97-be44a5e954c8 ...".
_PAGE_MARKER_RE = re.compile(r"<(pageUUID|page)\b[^>]*?(?:/>|>.*?</\1\s*>)", re.DOTALL)


def _strip_tags(xml: str) -> str:
    return _TAG_RE.sub(" ", _PAGE_MARKER_RE.sub(" ", xml))


def extract_text_from_xml(xml: object) -> str:
    """Strip tags, page markers, and entities from section XML, collapsing whitespace."""
    if not isinstance(xml, str):
        return ""
    text_content = unescape(_strip_tags(xml))
    return _WHITESPACE_RE.sub(" ", text_content).strip()


def strip_xml_snippet(xml_value: object, *, max_chars: int = 220) -> str | None:
    """Leading excerpt of a section, or None when it has no text."""
    normalized = extract_text_from_xml(xml_value)
    if not normalized:
        return None
    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[: max_chars - 1].rstrip()}…"


def focused_snippet(
    text_content: str, *, focus_terms: list[str], max_chars: int
) -> tuple[str, list[str]]:
    """Excerpt centered on the focus terms, plus the terms that were found.

    Falls back to the leading excerpt when no focus term occurs in the text.
    """
    patterns: list[tuple[re.Pattern[str], str | None]] = [
        (re.compile(re.escape(form), re.IGNORECASE), term)
        for term in focus_terms if (form := searchable_form(term.strip()))
    ]
    return _matched_excerpt(text_content, patterns, max_chars)


def _lead_chars(max_chars: int) -> int:
    """The text before the hit: a third of a short excerpt, and no more of a long one."""
    return min(max_chars // 3, _MAX_LEAD_CHARS)


def _snippet_window(cleaned_text: str, focus_index: int | None, max_chars: int) -> tuple[str, int]:
    """The excerpt, and where it ends in the text."""
    if len(cleaned_text) <= max_chars:
        return cleaned_text, len(cleaned_text)

    start = max((focus_index or 0) - _lead_chars(max_chars), 0)
    start = min(start, len(cleaned_text) - max_chars)
    end = start + max_chars
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(cleaned_text) else ""
    snippet = cleaned_text[start + len(prefix) : end - len(suffix)].strip()
    if suffix:
        snippet = snippet.rstrip(" .,;:")
    return prefix + snippet + suffix, end - len(suffix)


def _term_pattern(term: str) -> str:
    if term.endswith("*"):
        return re.escape(term[:-1]) + r"\w*"
    return re.escape(term)


def text_match_patterns(text_query: str, match_mode: str) -> list[re.Pattern[str]]:
    """Regexes locating a text query in extracted text, mirroring the search semantics.

    ``phrase`` yields one ordered pattern; ``all_terms``/``any_terms`` yield one per term.
    A trailing ``*`` matches any word continuation, as in the search itself.
    """
    terms = parse_text_search_terms(text_query)
    if match_mode == "phrase":
        body = r"\W+".join(_term_pattern(term) for term in terms)
        return [re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)]
    return [
        re.compile(rf"(?<!\w){_term_pattern(term)}(?!\w)", re.IGNORECASE)
        for term in dict.fromkeys(terms)
    ]


def _source_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Locate a normalized match in the original spelling, including expansions like ﬁ."""
    def prefix_length(position: int) -> int:
        return len(searchable_form(text[:position]))

    # The rightmost prefix includes any composing marks. A match ending
    # partway through a ligature must include that entire source character.
    positions = range(len(text) + 1)
    left = bisect_right(positions, start, key=prefix_length) - 1
    right = bisect_right(positions, end, lo=left, key=prefix_length) - 1
    return left, right + int(prefix_length(right) < end)


def text_match_snippet(
    text_content: str, *, patterns: list[re.Pattern[str]], max_chars: int
) -> tuple[str, list[str]]:
    """Excerpt centered on the text-query matches, plus the matched spans.

    ``matched_terms`` holds the distinct spans as they appear in the text (for example
    ``"Termination Fee"``), so a client can highlight them without re-tokenizing.
    """
    return _matched_excerpt(text_content, [(pattern, None) for pattern in patterns], max_chars)


def quoted_snippet(text_content: str, *, quotes: list[str], max_chars: int) -> tuple[str, list[str]]:
    """Excerpt centered on words quoted from the text, plus the quotes that it shows, as the text has them.

    A quote can differ from the text in case, accents, punctuation, and spacing. If a quote is longer
    than the excerpt, the words that the excerpt shows stand for it.
    """
    patterns = [
        re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)
        for quote in quotes
        if (body := r"\W+".join(map(re.escape, re.findall(r"\w+", searchable_form(quote)))))
    ]
    return _matched_excerpt(text_content, [(pattern, None) for pattern in patterns], max_chars, shown_only=True)


def _closest_hits(text: str, patterns: list[re.Pattern[str]], reach: int) -> dict[int, tuple[int, int]]:
    """One hit for each pattern in the first place where the most patterns occur together.

    ``reach`` is the text that the excerpt shows from the first of these hits on. If no
    place has every pattern, one with the rarest pattern wins: in "ticking fee", an
    excerpt with only "fee" says little. The keys are the positions of the patterns.
    """
    hits = sorted(
        (*found.span(), index) for index, pattern in enumerate(patterns) for found in pattern.finditer(text)
    )
    totals = Counter(index for _, _, index in hits)
    place: deque[tuple[int, int, int]] = deque()
    in_place: Counter[int] = Counter()
    best: dict[int, tuple[int, int]] = {}
    best_score = (0, 0)
    for hit in hits:
        place.append(hit)
        in_place[hit[2]] += 1
        # Start the place at a term that it does not hold again further on.
        while len(place) > 1 and (hit[1] - place[0][0] > reach or in_place[place[0][2]] > 1):
            first = place.popleft()[2]
            in_place[first] -= 1
            if not in_place[first]:
                del in_place[first]
        score = (len(in_place), -min(totals[index] for index in in_place))
        if not best or score > best_score:
            best_score = score
            best = {index: (start, end) for start, end, index in reversed(place)}
        if len(best) == len(patterns):
            break
    return best


def _matched_excerpt(
    text_content: str,
    patterns: list[tuple[re.Pattern[str], str | None]],
    max_chars: int,
    *,
    shown_only: bool = False,
) -> tuple[str, list[str]]:
    cleaned_text = unicodedata.normalize("NFC", _WHITESPACE_RE.sub(" ", text_content).strip())
    if cleaned_text == "":
        return "", []
    indexed = cleaned_text if cleaned_text.isascii() else searchable_form(cleaned_text)
    # Equal total lengths alone do not imply equal offsets. A contraction
    # elsewhere in the section can cancel an expansion in a matched word.
    remap = len(indexed) != len(cleaned_text) or any(
        len(searchable_form(char)) != 1 for char in set(cleaned_text)
    )
    found = [
        (pattern, label, first.span()) for pattern, label in patterns if (first := pattern.search(indexed))
    ]
    # _snippet_window puts the lead and an ellipsis before the first hit.
    reach = max_chars - _lead_chars(max_chars) - len("...")
    closest = _closest_hits(indexed, [pattern for pattern, _, _ in found], reach) if found else {}
    starts: list[int] = []
    spans: list[tuple[str | None, int, int]] = []
    for index, (_, label, first_span) in enumerate(found):
        if shown_only and index not in closest:
            continue
        # Name the hit that the excerpt shows. Another spelling can come first elsewhere.
        start, end = closest.get(index, first_span)
        if remap:
            start, end = _source_span(cleaned_text, start, end)
        spans.append((label, start, end))
        if index in closest:
            starts.append(start)
    snippet, shown_end = _snippet_window(cleaned_text, min(starts, default=None), max_chars)
    matched_terms: list[str] = []
    for label, start, end in spans:
        # Focus terms echo the supplied labels. Text queries return the actual source spans.
        span = label if label is not None else cleaned_text[start:end]
        if shown_only and end > shown_end:
            span = _CUT_END_RE.sub("", cleaned_text[start : shown_end + 1])
        if label is not None or (span and span not in matched_terms):
            matched_terms.append(span)
    return snippet, matched_terms


__all__ = [
    "extract_text_from_xml",
    "focused_snippet",
    "quoted_snippet",
    "strip_xml_snippet",
    "text_match_patterns",
    "text_match_snippet",
]
