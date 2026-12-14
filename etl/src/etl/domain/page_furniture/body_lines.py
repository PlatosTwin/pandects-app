# The page_furniture modules share private names with each other by design.
# pyright: reportPrivateUsage=false
"""Strip running page headers and footers from body pages before they are joined.

Body pages are concatenated into one text before sectioning, so a running header
or footer on each page (a "Table of Contents" back-link, a law-firm document ID,
an "EXECUTION VERSION" banner, a bare page number) ends up inside the served text
of whichever section spans that page boundary.

The strip is deliberately narrow. Every removed line must:

- match one of the furniture patterns below as a whole trimmed line; a line with
  any other words or with a tag in it is never touched;
- be one of the first or last ``EDGE_LINE_WINDOW`` non-empty lines of its page
  (lines that are only a ``<page>`` page-number marker do not count);
- not sit inside an ``<article>`` or ``<section>`` heading tag.

On top of that, each kind needs its own evidence that it is a running line:

- Table of Contents links, exhibit labels and marked document IDs (a letter
  prefix with a separator, a ``v`` version suffix, an underscore): the same
  line shape (digits collapsed) sits at a page edge on ``MIN_REPEAT_PAGES``
  pages. An unmarked ID (``33067829.14``, ``ASIA 34949044``) needs the exact
  same ID text on ``MIN_REPEAT_PAGES`` pages (a trailing page number may vary).
- Page numbers: the number must fit the agreement's page sequence. Candidates
  are chained across pages while the number rises and ``number - page index``
  stays within ``PAGE_OFFSET_TOLERANCE`` of the previous link; only chains of at least
  ``MIN_REPEAT_PAGES`` pages are stripped, and only when the chain's pages plus
  the pages numbered some other way (a tagged ``<page>`` number, or a short
  split-off header/footer fragment) cover at least ``MIN_CHAIN_COVERAGE`` of the
  pages it spans. On pages that also carry a tagged ``<page>`` number, the bare
  number must sit the same distance from the tagged one on every link of the
  chain (list items 3, 4, 6 on pages tagged 11-13 do not). At most one number
  per page is removed:
  when both edges of a page fit, the agreement's dominant edge wins (a tie
  strips neither). A number off the dominant edge that sits right above a
  heading-like line is kept, and a number whose next non-blank line opens a
  heading without a number of its own is always kept (``12`` above
  ``<section>Miscellaneous</section>`` is a clause number).
- Banners (EXECUTION VERSION, CONFIDENTIAL): the shape repeats on
  ``MIN_REPEAT_PAGES`` pages and every non-empty line between the banner and the
  page edge is itself being stripped, so the banner is the outermost text.
- Running titles: the line (digits collapsed, a trailing ``<page>`` tag read as
  its number) sits at a page edge on at least ``MIN_TITLE_PAGE_SHARE`` of the
  body pages and on ``MIN_TITLE_PAGES`` pages, is outermost like a banner, and
  never equals a tagged heading of the agreement. A title with a page number
  ("ASSET PURCHASE AGREEMENT PAGE 12", "Share Sale Agreement - 12",
  "12 Share Sale Agreement") must also fit the page sequence like a bare page
  number; when its number is tagged (``PAGE <page>12</page>``) the ``<page>``
  tag is left in place. A bare title ("Share Sale Agreement", at least two words,
  naming an agreement or plan) must be the agreement's own printed title: the
  first line of the first body page, or text in the opening pages outside the
  running lines. Its copy on the first body page is kept as the cover title, and
  so is any copy whose next line opens a preamble ("THIS", "dated", "by and
  among", "between", "made", "is entered into") or names the title inside longer
  text. At most
  one copy per page edge goes (the outermost), and only on the title's dominant
  edge.

- Page labels: a line that is only a label glued to a tagged page number
  ("Page <page>12</page>") at a page edge, on ``MIN_REPEAT_PAGES`` pages, loses
  the label word; the ``<page>`` tag stays.
- Any other repeated edge line (deal names, firm names, legends, document IDs in
  other formats, split counters such as "Page <page>2</page> of 23"): the exact
  residue, meaning the line with its clean ``<page>`` tags taken out and any other
  ``<page>`` tag unwrapped ("<page>4848-</page>1716-0445" is the ID
  "4848-1716-0445"), sits at a page edge on at least ``MIN_TITLE_PAGE_SHARE`` of
  the body pages and on ``MIN_TITLE_PAGES`` pages. The residue must not equal a
  tagged heading or precede a preamble opener. At most one copy per page edge is
  removed (the outermost), only on the residue's dominant edge, and only when it
  is outermost. Clean page tags on the line are kept.
  - On most of its pages the line must be the outermost line left after the
    other rules, or sit directly under such a stripped running line. Only
    legends, dates and lines carrying a page tag stack deeper (multi-line
    legends); other lines never cascade in once the lines above them go.
  - The residue's first copy stays unless it is on the first body page: an
    embedded schedule's header or table row is real text where it first appears.
  - Left alone: single words other than "page"/"back" (word-per-line text,
    defined terms), lines with no letters or digits (rules, blanks), and lines
    without digits that end like a clause (".", ";", ":", ","), unless they are a
    confidentiality or omission legend. Also page-break boilerplate ("[Signature
    Page Follows]", "[Remainder of page ...]", "intentionally left blank"),
    signature-block lines ("By:", "Name:", "Title:", "/s/"), "(continued)" lines,
    lone enumerators ("(a)", "(iv)", and "(1)" unless beside a page tag), and
    lines that open with Exhibit, Schedule, Annex or Appendix.

Removed lines are dropped whole (except a kept ``<page>`` tag).

Known limitations (each needs a coincidence the rules cannot see through):

- A bare number on the dominant edge of a page that lost its own page number is
  stripped when it happens to equal that page's number.
- Clause numbers equal to the page number on 3 or more consecutive tagged pages
  are stripped (they sit a constant distance from the tagged numbers).
- An untagged one-word ``CONFIDENTIAL`` heading on the last line of 3 or more
  pages is stripped as a banner.
- An identical amount (``250000.00``) alone on the edges of 3 or more pages is
  stripped as a numeric document ID.
- A heading or sentence split across lines whose last line, at a page edge,
  equals the agreement's running title is stripped with the running title.
- A title with a page number need not name an agreement, so a repeated firm
  footer such as "DLA Piper | 12" is stripped. Its words must be identical on
  every page (title words carry no digits, so the digit-collapsed shape fixes
  them), and its number must fit the page sequence.
"""

import re
from collections.abc import Callable
from functools import lru_cache

from etl.domain.page_furniture._common import (
    EDGE_LINE_WINDOW,
    FurnitureStripResult,
    MAX_TITLE_CHARS,
    MIN_CHAIN_COVERAGE,
    MIN_REPEAT_PAGES,
    MIN_TITLE_PAGES,
    MIN_TITLE_PAGE_SHARE,
    PAGE_OFFSET_TOLERANCE,
    RemovedFurnitureLine,
    _CLEAN_PAGE_TAG_RE,
    _Candidate,
    _HEADING_CLOSE_RE,
    _HEADING_OPEN_RE,
    _countable_indexes,
)
from etl.domain.page_furniture.fused import _strip_fused_furniture


_PAGE_TAG_RE = re.compile(r"<page>.*?</page>", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")
_HEADING_START_RE = re.compile(r"^\s*<(article|section)>(?P<inner>[^<]*)", re.IGNORECASE)
# A heading carries its own number: digits, a Roman numeral, or a letter enumerator ("B.", "(a)").
_HEADING_HAS_NUMBER_RE = re.compile(r"\d|\b[IVXLC]+\b|^\s*(?:[A-Z]\.|\([A-Za-z]\))")

_CURRENCY_PREFIXES = r"(?!(?:USD|US\$|EUR|GBP|CAD|AUD|NZD|JPY|CHF|CNY|RMB|HKD|SGD|INR|BRL|MXN|SEK|NOK|DKK|ZAR)\b)"

# Each pattern must match the whole trimmed line (re.fullmatch).
FURNITURE_PATTERNS: dict[str, re.Pattern[str]] = {
    # HTML filings: the running "Table of Contents" back-link.
    "toc_link": re.compile(
        r"table\s+of\s+contents|(?:back|return)\s+to\s+(?:the\s+)?(?:table\s+of\s+)?contents",
        re.IGNORECASE,
    ),
    # Law-firm document-management IDs.
    "doc_id": re.compile(
        r"\|*\s*(?:"
        # US-DOCS\123456789.12, ACTIVE/123456789.1, ACTIVE 123456789v1
        r"(?:US-DOCS|DOCS|ACTIVE|LEGAL|DMS)\s?[\\/: ]\s?\d{5,}(?:\s?v\.?\s?\d{1,4}|[._]\d{1,4}){0,2}"
        # EAST\1234567.2, HOU:1234567.1, H:836720 2 (letter prefix with \ / : separator)
        + r"|" + _CURRENCY_PREFIXES + r"[A-Z]{1,6}\s?[\\/:]\s?\d{6,}(?:\s?v\.?\s?\d{1,4}|[._]\d{1,4}(?:\.\d{1,4})?)?(?:\s\d{1,3})?"
        # NY 12345678v3, ATL 1234567v2 (space separator with a version suffix)
        + r"|" + _CURRENCY_PREFIXES + r"[A-Z]{1,6}\s\d{6,}\s?v\.?\s?\d{1,4}(?:\s\d{1,3})?"
        # ASIA 34949044 5 (space separator, no version: the exact ID must repeat)
        + r"|" + _CURRENCY_PREFIXES + r"[A-Z]{2,6}\s\d{6,}(?:\s\d{1,3})?"
        # 1002446029v14, 249717839 v15, 62323062_2 (marked by v or underscore)
        r"|\d{6,}(?:\s?v\.?\s?\d{1,4}|_\d{1,4})(?:\s\d{1,3})?"
        # 33067829.14, 51175145.1 2 (purely numeric: exact text must repeat)
        r"|\d{6,}\.\d{1,4}(?:\.\d{1,4})?(?:\s\d{1,3})?"
        # 041945-0274-Active.21403067.2
        r"|\d{3,}(?:-\d{2,}){1,3}-Active\.\d{5,}(?:\.\d{1,4})?(?:\s\d{1,3})?"
        r")\s*\|*"
    ),
    # Draft-status and confidentiality banners.
    "banner": re.compile(
        r"\**\s*(?:(?:final\s+)?execution(?:\s+(?:copy|version))?"
        r"|(?:strictly\s+)?confidential(?:\s+treatment\s+requested)?)\s*\**",
        re.IGNORECASE,
    ),
    # Page numbers the tagger did not wrap in <page>: 12, - 12 -, -12-, Page 12,
    # Page 12 of 80, 12/80, 12 | 80, A-12.
    "page_number": re.compile(
        r"\d{1,3}"
        r"|[-–—]\s*\d{1,3}\s*[-–—]"
        r"|page\s+\d{1,3}(?:\s+of\s+\d{1,3})?"
        r"|\d{1,3}\s?[/|]\s?\d{1,3}"
        r"|[A-Z]{1,2}-\d{1,3}",
        re.IGNORECASE,
    ),
    # 8-K exhibit label repeated on every page: Exhibit 2.1, EXHIBIT 10.1.
    "exhibit_label": re.compile(r"exhibit\s+\d{1,2}(?:\.\d{1,2})?", re.IGNORECASE),
}

# Doc IDs with no marker beyond digits must repeat with identical ID text; the
# group is the ID without any trailing page number.
# Running titles. Title words: letters and light punctuation, no digits.
_TITLE_WORDS = r"[A-Za-z][A-Za-z&,.'\u2019()/ -]{0,74}[A-Za-z.)]"
_TITLE_WITH_NUMBER_RES = [
    # ASSET PURCHASE AGREEMENT PAGE 12
    re.compile(rf"(?P<title>{_TITLE_WORDS})\s+page\s+(?P<number>\d{{1,3}})", re.IGNORECASE),
    # Share Sale Agreement - 12, Share Sale Agreement | 12
    re.compile(rf"(?P<title>{_TITLE_WORDS})\s*[-\u2013\u2014|]\s*(?P<number>\d{{1,3}})"),
    # 12 Share Sale Agreement, 12 | Share Sale Agreement
    re.compile(rf"(?P<number>\d{{1,3}})\s*[-\u2013\u2014|]?\s+(?P<title>{_TITLE_WORDS})"),
]
_TITLE_LINE_RE = re.compile(_TITLE_WORDS)
# A titled page number whose number the tagger wrapped: "ASSET PURCHASE AGREEMENT PAGE <page>6</page>".
_TRAILING_PAGE_TAG_RE = re.compile(r"^(?P<head>[^<>]*?)\s*(?P<tag><page>\s*(?P<number>\d{1,3})\s*</page>)$", re.IGNORECASE)
_AGREEMENT_WORD_RE = re.compile(r"\b(?:agreement|plan\s+of\s+(?:merger|arrangement|reorganization))\b", re.IGNORECASE)

_UNMARKED_DOC_ID_RE = re.compile(
    r"\|*\s*(?P<id>\d{6,}\.\d{1,4}(?:\.\d{1,4})?|[A-Z]{2,6}\s\d{6,})(?:\s\d{1,3})?\s*\|*"
)


def furniture_kind(line: str) -> str | None:
    """Return the furniture pattern name a whole trimmed line matches, else None."""
    stripped = line.strip()
    if not stripped or "<" in stripped or ">" in stripped:
        return None
    for kind, pattern in FURNITURE_PATTERNS.items():
        if pattern.fullmatch(stripped):
            return kind
    return None


def _untag_trailing_page_number(line: str) -> tuple[str, str | None]:
    """("TITLE PAGE 6", "<page>6</page>") for "TITLE PAGE <page>6</page>"; (line, None) otherwise."""
    stripped = " ".join(line.split())
    match = _TRAILING_PAGE_TAG_RE.match(stripped)
    if match is None or not match.group("head"):
        return stripped, None
    return f"{match.group('head')} {match.group('number')}", match.group("tag")


def running_title_kind(line: str) -> str | None:
    """"titled_page_number" for a title with a page number ("ASSET PURCHASE AGREEMENT
    PAGE 12", also with the number tagged as ``<page>12</page>``), "title" for a bare
    agreement title ("Share Sale Agreement"), else None. Lines that match an
    ordinary furniture pattern are not running titles."""
    stripped, tag = _untag_trailing_page_number(line)
    if not stripped or len(stripped) > MAX_TITLE_CHARS or "<" in stripped or ">" in stripped:
        return None
    if tag is not None:
        if any(pattern.fullmatch(stripped) for pattern in _TITLE_WITH_NUMBER_RES[:2]):
            return "titled_page_number"
        return None
    if furniture_kind(stripped) is not None:
        return None
    for pattern in _TITLE_WITH_NUMBER_RES:
        if pattern.fullmatch(stripped):
            return "titled_page_number"
    if (
        _TITLE_LINE_RE.fullmatch(stripped)
        and len(stripped.split()) >= 2
        and _AGREEMENT_WORD_RE.search(stripped)
    ):
        return "title"
    return None


def _title_number(text: str) -> int:
    untagged, _ = _untag_trailing_page_number(text)
    for pattern in _TITLE_WITH_NUMBER_RES:
        match = pattern.fullmatch(untagged)
        if match is not None:
            return int(match.group("number"))
    raise ValueError(text)


@lru_cache(maxsize=1 << 16)
def _line_shape(line: str) -> str:
    return _DIGITS_RE.sub("#", " ".join(line.split()))


def _title_shape(line: str) -> str:
    return _line_shape(_untag_trailing_page_number(line)[0])


def _repeat_key(candidate: _Candidate) -> str:
    if candidate.kind == "doc_id":
        unmarked = _UNMARKED_DOC_ID_RE.fullmatch(candidate.text)
        if unmarked is not None:
            return "exact:" + unmarked.group("id")
    return candidate.kind + ":" + _line_shape(candidate.text)


def _lines_inside_headings(lines: list[str]) -> set[int]:
    """Indexes of lines that sit inside an open <article>/<section> heading tag."""
    inside: set[int] = set()
    depth = 0
    for index, line in enumerate(lines):
        if depth > 0:
            inside.add(index)
        depth += len(_HEADING_OPEN_RE.findall(line))
        depth -= len(_HEADING_CLOSE_RE.findall(line))
        depth = max(depth, 0)
        if depth > 0:
            inside.add(index)
    return inside


def _next_line_opens_unnumbered_heading(lines: list[str], index: int) -> bool:
    for line in lines[index + 1:]:
        if not line.strip():
            continue
        match = _HEADING_START_RE.match(line)
        if match is None:
            return False
        return _HEADING_HAS_NUMBER_RE.search(match.group("inner")) is None
    return False


def _page_is_numbered_elsewhere(text: str) -> bool:
    """A page that needs no bare page number to count as numbered: it carries a
    tagged <page> number, or it is a short fragment (a split-off header or footer)."""
    return _PAGE_TAG_RE.search(text) is not None or len(_countable_indexes(text.split("\n"))) <= EDGE_LINE_WINDOW


def _next_line_is_heading_like(lines: list[str], index: int) -> bool:
    """True when the next non-blank line opens a tagged heading or is a short all-caps title."""
    for line in lines[index + 1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if _HEADING_START_RE.match(stripped):
            return True
        letters = [ch for ch in stripped if ch.isalpha()]
        return bool(letters) and all(ch.isupper() for ch in letters) and len(stripped.split()) <= 8
    return False


# A printed table of contents opens with a "Page" column header ("Page", "PAGE ----",
# "<TABLE> <CAPTION> Page") or goes straight into article entries that end in page
# numbers ("ARTICLE IV CAPITAL STOCK 8 4.1 Issuance of Stock 8"). An index of defined
# terms ("Exchange Agent 3.2(a) Exchange Fund 3.2(b)") cites sections, not pages.
_TOC_PAGE_HEADER_RE = re.compile(r"(?:<TABLE>\s*<CAPTION>\s*)?page\b", re.IGNORECASE)
_TOC_ARTICLE_ENTRY_RE = re.compile(r"(?:ARTICLE|Article)\s")
_TOC_ENTRY_PAGE_RE = re.compile(r"\s(?:[A-Z]-)?\d{1,3}\s+(?=ARTICLE\b|Article\b|SECTION\b|Section\b|\d+\.\d+)")


# A whole-line page number ("Page 91", "Page-12", "Page 3 of 40"), not a column header
# followed by an entry number ("Page 5.6.5 Treasurer 15").
_PAGE_NUMBER_WORD_RE = re.compile(r"page\s*[-\u2013]?\s*\d{1,4}(?:\s+of\s+\d{1,4})?", re.IGNORECASE)


def _opens_toc_listing(lines: list[str], index: int, skip: set[int] | frozenset[int] = frozenset()) -> bool:
    """True when the line after ``index`` starts a printed table of contents, so a
    "Table of Contents" line at ``index`` is that table's heading, not the back-link.
    Lines in ``skip`` (already dropped as furniture) are passed over, except another
    "Table of Contents" line, which makes this one the back-link above the heading; a
    page number ("Page 3 of 40") is not a "Page" column header."""
    for offset, line in enumerate(lines[index + 1:], start=index + 1):
        stripped = line.strip()
        if not stripped:
            continue
        if furniture_kind(stripped) == "toc_link":
            return False
        if offset in skip:
            continue
        if furniture_kind(stripped) == "page_number" or _PAGE_NUMBER_WORD_RE.fullmatch(stripped):
            return False
        if _TOC_PAGE_HEADER_RE.match(stripped):
            return True
        return bool(_TOC_ARTICLE_ENTRY_RE.match(stripped)) and len(_TOC_ENTRY_PAGE_RE.findall(stripped)) >= 2
    return False


def _toc_heading_lines(
    page_lines: list[list[str]], drops: list[set[int]], consecutive: Callable[[int], bool]
) -> list[set[int]]:
    """The dropped "Table of Contents" lines to keep as a printed table's heading, per page.

    A table that runs over several pages repeats its "Page" column header, and the
    back-link above it on the continuation pages is still furniture, so a heading is
    kept only on a page whose previous page (``consecutive(k)``) opens no listing.
    """
    opens = [
        {i for i, line in enumerate(lines) if furniture_kind(line) == "toc_link" and _opens_toc_listing(lines, i, drop)}
        for lines, drop in zip(page_lines, drops)
    ]
    return [
        set() if k > 0 and consecutive(k) and opens[k - 1] else opens[k] & drops[k]
        for k in range(len(page_lines))
    ]


def _page_candidates(page_index: int, text: str) -> list[_Candidate]:
    lines = text.split("\n")
    countable = _countable_indexes(lines)
    if not countable:
        return []
    inside = _lines_inside_headings(lines)
    positions: dict[int, tuple[str, int]] = {}
    for rank, index in enumerate(countable[:EDGE_LINE_WINDOW]):
        positions[index] = ("top", rank)
    for rank, index in enumerate(reversed(countable[-EDGE_LINE_WINDOW:])):
        if index not in positions or rank < positions[index][1]:
            positions[index] = ("bottom", rank)
    candidates: list[_Candidate] = []
    for index in sorted(positions):
        if index in inside:
            continue
        kind = furniture_kind(lines[index]) or running_title_kind(lines[index])
        if kind is None:
            continue
        if kind == "page_number" and _next_line_opens_unnumbered_heading(lines, index):
            continue
        side, rank = positions[index]
        keep = _untag_trailing_page_number(lines[index])[1] if kind == "titled_page_number" else None
        candidates.append(
            _Candidate(
                page_index,
                index,
                kind,
                lines[index].strip(),
                side,
                rank,
                next_is_heading_like=_next_line_is_heading_like(lines, index),
                keep=keep,
            )
        )
    return candidates


def _repeated(candidates: list[_Candidate]) -> list[_Candidate]:
    pages_by_key: dict[str, set[int]] = {}
    for candidate in candidates:
        pages_by_key.setdefault(_repeat_key(candidate), set()).add(candidate.page_index)
    return [c for c in candidates if len(pages_by_key[_repeat_key(c)]) >= MIN_REPEAT_PAGES]


def _page_number_value(text: str) -> int:
    if running_title_kind(text) == "titled_page_number":
        return _title_number(text)
    match = _DIGITS_RE.search(text)
    assert match is not None
    return int(match.group())


def _tagged_page_numbers(page_texts: list[str]) -> dict[int, int]:
    """The tagged <page> number of each page that has one.

    A value repeated on a neighboring page (a document ID the tagger wrapped in
    <page>, say) is not a page number and is left out.
    """
    values: dict[int, int] = {}
    for index, text in enumerate(page_texts):
        match = _CLEAN_PAGE_TAG_RE.search(text)
        if match is not None:
            values[index] = int(match.group("dashed") or match.group("plain"))
    return {
        index: value
        for index, value in values.items()
        if values.get(index - 1) != value and values.get(index + 1) != value
    }


def _tag_gap(candidate: _Candidate, tagged: dict[int, int]) -> int | None:
    tag = tagged.get(candidate.page_index)
    return None if tag is None else _page_number_value(candidate.text) - tag


def _chain_tag_gap(chain: list[_Candidate], tagged: dict[int, int]) -> int | None:
    for link in chain:
        gap = _tag_gap(link, tagged)
        if gap is not None:
            return gap
    return None


def _fits_after(candidate: _Candidate, chain: list[_Candidate], tagged: dict[int, int]) -> bool:
    last = chain[-1]
    value = _page_number_value(candidate.text)
    last_value = _page_number_value(last.text)
    offset = value - candidate.page_index
    last_offset = last_value - last.page_index
    if not (value > last_value and abs(offset - last_offset) <= PAGE_OFFSET_TOLERANCE):
        return False
    # On tagged pages, the bare number must sit a constant distance from the tagged one.
    gap = _tag_gap(candidate, tagged)
    chain_gap = _chain_tag_gap(chain, tagged)
    return gap is None or chain_gap is None or gap == chain_gap


def _chain_page_numbers(
    group: list[_Candidate], dominant: str | None, tagged: dict[int, int]
) -> list[list[_Candidate]]:
    """Link one shape's candidates into rising page sequences.

    When a chain can be extended by candidates on both edges of one page, the
    candidate on the agreement's dominant side wins; with no dominant side,
    neither is used.
    """
    by_page: dict[int, list[_Candidate]] = {}
    for candidate in group:
        by_page.setdefault(candidate.page_index, []).append(candidate)
    chains: list[list[_Candidate]] = []
    for page_index in sorted(by_page):
        page_candidates = sorted(by_page[page_index], key=lambda c: c.rank)
        used: set[int] = set()
        for chain in sorted(chains, key=len, reverse=True):
            fitting = [
                c for c in page_candidates if id(c) not in used and _fits_after(c, chain, tagged)
            ]
            if not fitting:
                continue
            if len({c.side for c in fitting}) == 2:
                if dominant is None:
                    used.update(id(c) for c in fitting)
                    continue
                fitting = [c for c in fitting if c.side == dominant]
            pick = min(fitting, key=lambda c: c.rank)
            chain.append(pick)
            used.add(id(pick))
        for candidate in page_candidates:
            if id(candidate) not in used:
                chains.append([candidate])
                used.add(id(candidate))
    return chains


def _accepted_chain(chain: list[_Candidate], numbered_pages: set[int]) -> bool:
    """A chain needs MIN_REPEAT_PAGES links, and the pages it spans must be numbered
    densely: its links plus pages numbered some other way cover MIN_CHAIN_COVERAGE."""
    if len(chain) < MIN_REPEAT_PAGES:
        return False
    first, last = chain[0].page_index, chain[-1].page_index
    numbered = {c.page_index for c in chain} | {p for p in numbered_pages if first <= p <= last}
    return len(numbered) >= MIN_CHAIN_COVERAGE * (last - first + 1)


def _accepted_page_numbers(
    candidates: list[_Candidate], dominant: str | None, numbered_pages: set[int], tagged: dict[int, int]
) -> list[_Candidate]:
    accepted: list[_Candidate] = []
    by_shape: dict[str, list[_Candidate]] = {}
    for candidate in candidates:
        by_shape.setdefault(_title_shape(candidate.text), []).append(candidate)
    for group in by_shape.values():
        for chain in _chain_page_numbers(group, dominant, tagged):
            if _accepted_chain(chain, numbered_pages):
                accepted.extend(chain)
    return accepted


def _dominant_side(candidates: list[_Candidate]) -> str | None:
    top = sum(1 for c in candidates if c.side == "top")
    bottom = len(candidates) - top
    if top == bottom:
        return None
    return "top" if top > bottom else "bottom"


def _sequenced_page_numbers(
    candidates: list[_Candidate], numbered_pages: set[int], tagged: dict[int, int]
) -> list[_Candidate]:
    """Keep page-number candidates that chain into the agreement's page sequence."""
    dominant = _dominant_side(_accepted_page_numbers(candidates, None, numbered_pages, tagged))
    accepted = _accepted_page_numbers(candidates, dominant, numbered_pages, tagged)
    if dominant is not None:
        # Off the usual edge, a number right above a heading is a clause number.
        accepted = [c for c in accepted if c.side == dominant or not c.next_is_heading_like]
    by_page: dict[int, list[_Candidate]] = {}
    for candidate in accepted:
        by_page.setdefault(candidate.page_index, []).append(candidate)
    result: list[_Candidate] = []
    for page_candidates in by_page.values():
        sides = {c.side for c in page_candidates}
        if len(sides) == 2:
            if dominant is None:
                continue
            page_candidates = [c for c in page_candidates if c.side == dominant]
        # At most one page number per page: keep the outermost.
        result.append(min(page_candidates, key=lambda c: c.rank))
    return result


def _banner_is_outermost(candidate: _Candidate, lines: list[str], removed_lines: set[int]) -> bool:
    countable = _countable_indexes(lines)
    position = countable.index(candidate.line_index)
    between = countable[:position] if candidate.side == "top" else countable[position + 1:]
    return all(index in removed_lines for index in between)


def _heading_texts(page_texts: list[str]) -> set[str]:
    """Normalized text of every tagged <article>/<section> heading in the agreement."""
    texts: set[str] = set()
    for text in page_texts:
        for match in re.finditer(r"<(article|section)>(.*?)</\1>", text, re.IGNORECASE | re.DOTALL):
            texts.add(" ".join(match.group(2).split()).lower())
    return texts


def _title_is_printed(title: str, page_texts: list[str], title_lines: set[tuple[int, int]]) -> bool:
    """The title is the agreement's own: it is the first line of the first body page,
    or it appears in the opening body pages outside the running-title lines."""
    if not page_texts:
        return False
    first_lines = [line.strip() for line in page_texts[0].split("\n") if line.strip()]
    if first_lines and " ".join(first_lines[0].split()) == title:
        return True
    needle = title.lower()
    for page_index, text in enumerate(page_texts[:2]):
        for line_index, line in enumerate(text.split("\n")):
            if (page_index, line_index) in title_lines:
                continue
            if needle in " ".join(line.split()).lower():
                return True
    return False


# How a preamble opens. Capitalized forms only for words that also start body
# continuation lines ("this Agreement and ...", "between the parties ...").
_PREAMBLE_START_RE = re.compile(
    r"^\s*(?:"
    r"(?:THIS|This)\b"
    r"|(?:DATED|Dated|dated)\b"
    r"|(?:BY AND|By and|by and)\s+(?:AMONG|BETWEEN|among|between)\b"
    r"|(?:BETWEEN|Between)\b"
    r"|(?:MADE|Made)\b"
    r"|(?:IS|Is)\s+(?:MADE|ENTERED\s+INTO|made|entered\s+into)\b"
    r")"
)


def _next_nonblank(lines: list[str], index: int) -> str | None:
    for line in lines[index + 1:]:
        if line.strip():
            return line.strip()
    return None


def _opens_preamble_or_repeats_title(next_line: str | None, title: str) -> bool:
    """The line after a title copy opens the agreement ("THIS AGREEMENT is dated ...",
    "by and among ...") or names the title inside longer text: that copy is a real title."""
    if next_line is None:
        return False
    following = " ".join(next_line.split()).lower()
    # A line that is exactly the title again is a second copy, not a preamble.
    return bool(_PREAMBLE_START_RE.match(next_line) or (title.lower() in following and following != title.lower()))


def _bare_title_copies(group: list[_Candidate], page_texts: list[str], title: str) -> list[_Candidate]:
    """The copies of a bare running title to strip.

    The first body page's copy (the cover title) and any copy followed by a
    preamble, or by longer text naming the title, are kept. At most one copy per page edge is
    stripped (the outermost), and only on the agreement's dominant edge for this
    title; with no dominant edge, none is stripped.
    """
    outermost: dict[tuple[int, str], _Candidate] = {}
    for candidate in group:
        if candidate.page_index == 0:
            continue
        lines = page_texts[candidate.page_index].split("\n")
        if _opens_preamble_or_repeats_title(_next_nonblank(lines, candidate.line_index), title):
            continue
        key = (candidate.page_index, candidate.side)
        if key not in outermost or candidate.rank < outermost[key].rank:
            outermost[key] = candidate
    dominant = _dominant_side(list(outermost.values()))
    if dominant is None:
        return []
    return [c for c in outermost.values() if c.side == dominant]


def _running_titles(
    candidates: list[_Candidate],
    page_texts: list[str],
    numbered_pages: set[int],
    tagged: dict[int, int],
) -> list[_Candidate]:
    """Running titles repeated on most body pages.

    A shape (digits collapsed) must sit at a page edge on at least
    MIN_TITLE_PAGE_SHARE of the body pages and on MIN_TITLE_PAGES pages. A title
    with a page number must also fit the page sequence like a bare page number; a
    bare title must be the agreement's own printed title, and its copy on the first
    body page (the cover title) is kept. A line that is also a tagged heading
    anywhere in the agreement is never stripped.
    """
    needed = max(MIN_TITLE_PAGES, MIN_TITLE_PAGE_SHARE * len(page_texts))
    headings = _heading_texts(page_texts)
    by_shape: dict[str, list[_Candidate]] = {}
    for candidate in candidates:
        by_shape.setdefault(_title_shape(candidate.text), []).append(candidate)
    accepted: list[_Candidate] = []
    for shape, group in by_shape.items():
        if len({c.page_index for c in group}) < needed:
            continue
        if any(_untag_trailing_page_number(c.text)[0].lower() in headings for c in group):
            continue
        if group[0].kind == "titled_page_number":
            accepted += _sequenced_page_numbers(group, numbered_pages, tagged)
            continue
        title_lines = {(c.page_index, c.line_index) for c in group}
        if not _title_is_printed(shape, page_texts, title_lines):
            continue
        accepted += _bare_title_copies(group, page_texts, shape)
    return accepted


# A whole line that is a page label glued to a tagged page number: "Page <page>12</page>".
_PAGE_LABEL_LINE_RE = re.compile(r"(?:page|Page|PAGE)\s*(?P<tag><page>\s*\d{1,4}\s*</page>)")
_ANY_PAGE_TAG_RE = re.compile(r"<page>(?P<inner>.*?)</page>", re.IGNORECASE | re.DOTALL)
_OTHER_TAG_RE = re.compile(r"</?(?!page>)[a-zA-Z]+>")
# Single words repeat at page edges when text is broken word-per-line, or as a
# defined term; only these two are page furniture.
_SINGLE_WORD_FURNITURE = {"page", "back"}
# Legend words: a legend sentence repeated on most pages is furniture, not text.
_LEGEND_WORD_RE = re.compile(r"confidential|omitted|redacted", re.IGNORECASE)
MAX_REPEATED_LINE_CHARS = 100


def _line_residue(line: str) -> tuple[str, str | None]:
    """The furniture text of a line and the genuine page tags to keep.

    Clean page-number tags (``<page>12</page>``) are taken out and returned to be
    kept; any other <page> tag is unwrapped into the residue, since its content is
    not a page number ("<page>4898-</page>3834-0359.9" is the document ID
    "4898-3834-0359.9")."""
    kept: list[str] = []

    def take(match: re.Match[str]) -> str:
        tag = match.group(0)
        if _CLEAN_PAGE_TAG_RE.fullmatch(tag) and re.fullmatch(r"\s*(?:page\s*)?[-\u2013\u2014]?\s*\d{1,4}\s*[-\u2013\u2014]?\s*", match.group("inner"), re.IGNORECASE):
            kept.append(tag)
            return " "
        return match.group("inner")

    residue = _ANY_PAGE_TAG_RE.sub(take, line)
    return " ".join(residue.split()), (" ".join(kept) or None)


# Lines that repeat on many pages but belong to the agreement's own structure:
# page-break boilerplate, signature blocks, continued-table markers, enumerators
# and exhibit/schedule captions.
_REPEATED_LINE_EXCLUDED_RES = [
    re.compile(r"\[[^\]]*(?:remainder\s+of|signature\s+page|left\s+blank)[^\]]*\]?", re.IGNORECASE),
    re.compile(r".*\bintentionally\s+(?:left\s+)?blank\b.*", re.IGNORECASE),
    re.compile(r"(?:by|name|title|its)\s*:.*|/s/.*", re.IGNORECASE),
    re.compile(r".*\(\s*cont(?:inued|['’]d|\.)?\s*\).*|continued\b.*", re.IGNORECASE),
    re.compile(r"\(?(?:[a-z]{1,2}|[ivxlc]{1,6}|[A-Z]{1,2}|[IVXLC]{1,6})[.)]", re.IGNORECASE),
    re.compile(r"(?:exhibit|schedule|annex|appendix)\b.*", re.IGNORECASE),
]
_DIGIT_ENUMERATOR_RE = re.compile(r"\(?\d{1,3}[.)]")


def _residue_is_eligible(residue: str, keep: str | None = None) -> bool:
    if not residue or len(residue) > MAX_REPEATED_LINE_CHARS or "<" in residue or ">" in residue:
        return False
    if any(pattern.fullmatch(residue) for pattern in _REPEATED_LINE_EXCLUDED_RES):
        return False
    if keep is None and _DIGIT_ENUMERATOR_RE.fullmatch(residue):
        return False  # a lone "(1)" or "2." is an enumerator unless it sits beside a page tag
    if not any(ch.isalnum() for ch in residue):
        return False  # rules and blanks ("-----", "[______]") are left alone
    if " " not in residue and residue.isalpha() and residue.lower() not in _SINGLE_WORD_FURNITURE:
        return False  # a single word: word-per-line body text ("each") or a defined term ("Agreement")
    has_digit = any(ch.isdigit() for ch in residue)
    if not has_digit and residue[-1] in ".;:," and not _LEGEND_WORD_RE.search(residue):
        return False  # reads as a sentence or clause of body text
    return True


_DATE_LINE_RE = re.compile(
    r"(?:\d{1,2}(?:/\d{1,2})?\.?\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
    r"(?:\s+\d{1,2},?)?\s+\d{4}",
    re.IGNORECASE,
)


def _stacks_deeper(residue: str, copies: list[_Candidate]) -> bool:
    """A line that may sit under two or more stripped running lines."""
    return bool(
        _LEGEND_WORD_RE.search(residue)
        or _DATE_LINE_RE.fullmatch(residue)
        or any(c.keep is not None for c in copies)
    )


def _repeated_edge_lines(
    page_texts: list[str], removed_by_page: dict[int, set[int]]
) -> list[_Candidate]:
    """Any other line repeated, word for word, at the edges of most body pages.

    The exact residue (the line without its genuine page tags) must sit at a page
    edge on at least MIN_TITLE_PAGE_SHARE of the body pages and on MIN_TITLE_PAGES
    pages, never equal a tagged heading, and not be followed by a preamble opener.
    At most one copy per page edge goes (the outermost), only on the residue's
    dominant edge, and only when every line between it and the edge is also
    being stripped. Bare agreement titles and titles with page numbers are left
    to the running-title rule.
    """
    needed = max(MIN_TITLE_PAGES, MIN_TITLE_PAGE_SHARE * len(page_texts))
    headings = _heading_texts(page_texts)
    by_residue: dict[str, list[_Candidate]] = {}
    outer_line: dict[tuple[int, int], int] = {}
    page_lines = [text.split("\n") for text in page_texts]
    for page_index, lines in enumerate(page_lines):
        countable = _countable_indexes(lines)
        if not countable:
            continue
        inside = _lines_inside_headings(lines)
        positions: dict[int, tuple[str, int]] = {}
        for rank, index in enumerate(countable[:EDGE_LINE_WINDOW]):
            positions[index] = ("top", rank)
        for rank, index in enumerate(reversed(countable[-EDGE_LINE_WINDOW:])):
            if index not in positions or rank < positions[index][1]:
                positions[index] = ("bottom", rank)
        for index, (side, rank) in positions.items():
            if index in inside or index in removed_by_page.get(page_index, set()):
                continue
            line = lines[index]
            if _OTHER_TAG_RE.search(line):
                continue
            residue, keep = _line_residue(line)
            if not _residue_is_eligible(residue, keep):
                continue
            # Titles with page numbers and bare agreement titles have their own rule.
            title_kind = running_title_kind(residue)
            if title_kind == "titled_page_number" or (title_kind == "title" and keep is None):
                continue
            # Rank once the lines already stripped by the other rules are gone.
            edge_side = countable if side == "top" else countable[::-1]
            outer = edge_side[: edge_side.index(index)]
            removed = removed_by_page.get(page_index, set())
            effective = [i for i in outer if i not in removed]
            candidate = _Candidate(page_index, index, "repeated_line", line.strip(), side, len(effective), keep=keep)
            by_residue.setdefault(residue, []).append(candidate)
            if effective:
                outer_line[(page_index, index)] = effective[-1]
    copies_by_residue: dict[str, list[_Candidate]] = {}
    for residue, group in by_residue.items():
        if len({c.page_index for c in group}) < needed or residue.lower() in headings:
            continue
        outermost: dict[tuple[int, str], _Candidate] = {}
        for candidate in group:
            following = _next_nonblank(page_lines[candidate.page_index], candidate.line_index)
            if following is not None and _PREAMBLE_START_RE.match(following):
                continue
            key = (candidate.page_index, candidate.side)
            if key not in outermost or candidate.rank < outermost[key].rank:
                outermost[key] = candidate
        dominant = _dominant_side(list(outermost.values()))
        if dominant is None:
            continue
        copies = [c for c in outermost.values() if c.side == dominant]
        # The residue's first copy stays unless it is on the first body page:
        # a schedule header or table row repeated on later pages is real text
        # where it first appears, and a schedule never opens the agreement.
        first_page = min(c.page_index for c in group)
        if first_page > 0:
            copies = [c for c in copies if c.page_index != first_page]
        copies_by_residue[residue] = copies

    def mostly(copies: list[_Candidate], ok: Callable[[_Candidate], bool]) -> list[_Candidate]:
        good = [c for c in copies if ok(c)]
        return good if copies and 2 * len(good) > len(copies) else []

    # The line must be the outermost one left on most of its pages, or sit right
    # under such a running line. Only legends, dates and lines that carry a page
    # tag stack deeper (multi-line legends, "Project X / date / version"
    # headers); other lines never cascade in once the lines above them go.
    accepted: list[_Candidate] = []
    accepted_lines: set[tuple[int, int]] = set()
    pending = dict(copies_by_residue)

    def under_accepted(candidate: _Candidate, max_rank: int) -> bool:
        if candidate.rank == 0:
            return True
        above = outer_line.get((candidate.page_index, candidate.line_index))
        return candidate.rank <= max_rank and (candidate.page_index, above) in accepted_lines

    for max_rank in (0, 1, EDGE_LINE_WINDOW, EDGE_LINE_WINDOW):
        for residue, copies in list(pending.items()):
            if max_rank > 1 and not _stacks_deeper(residue, copies):
                continue
            good = mostly(copies, lambda c: under_accepted(c, max_rank))
            if good:
                accepted += good
                accepted_lines.update((c.page_index, c.line_index) for c in good)
                del pending[residue]
    return accepted


def _page_label_lines(page_texts: list[str]) -> list[_Candidate]:
    """ "Page <page>12</page>" lines at a page edge: the label word goes, the tag stays.

    The line must be among the first or last EDGE_LINE_WINDOW non-empty lines, and
    the agreement must carry such labels on MIN_REPEAT_PAGES pages."""
    found: list[_Candidate] = []
    for page_index, text in enumerate(page_texts):
        lines = text.split("\n")
        nonempty = [i for i, line in enumerate(lines) if line.strip()]
        edge = set(nonempty[:EDGE_LINE_WINDOW]) | set(nonempty[-EDGE_LINE_WINDOW:])
        for index in sorted(edge):
            match = _PAGE_LABEL_LINE_RE.fullmatch(lines[index].strip())
            if match is not None:
                found.append(
                    _Candidate(page_index, index, "page_label", lines[index].strip(), "top", 0, keep=match.group("tag"))
                )
    if len({c.page_index for c in found}) < MIN_REPEAT_PAGES:
        return []
    return found


def strip_page_furniture(page_texts: list[str]) -> FurnitureStripResult:
    """Remove running headers/footers from the edges of an agreement's body pages.

    ``page_texts`` is the tagged text of each body page, in page order. Returns the
    texts with furniture lines dropped plus a record of each removed line.
    """
    all_candidates = [c for i, text in enumerate(page_texts) for c in _page_candidates(i, text)]
    accepted = _repeated([c for c in all_candidates if c.kind in ("toc_link", "doc_id", "exhibit_label")])
    numbered_pages = {i for i, text in enumerate(page_texts) if _page_is_numbered_elsewhere(text)}
    tagged = _tagged_page_numbers(page_texts)
    accepted += _sequenced_page_numbers(
        [c for c in all_candidates if c.kind == "page_number"], numbered_pages, tagged
    )

    removed_by_page: dict[int, set[int]] = {}
    for candidate in accepted:
        removed_by_page.setdefault(candidate.page_index, set()).add(candidate.line_index)

    banners = [c for c in all_candidates if c.kind == "banner"]
    banner_lines_by_page: dict[int, set[int]] = {}
    for candidate in banners:
        banner_lines_by_page.setdefault(candidate.page_index, set()).add(candidate.line_index)
    page_lines = [text.split("\n") for text in page_texts]

    def outermost(candidate: _Candidate, extra: dict[int, set[int]]) -> bool:
        allowed = removed_by_page.get(candidate.page_index, set()) | extra.get(candidate.page_index, set())
        return _banner_is_outermost(candidate, page_lines[candidate.page_index], allowed)

    banners = _repeated([c for c in banners if outermost(c, banner_lines_by_page)])
    kept_banner_lines: dict[int, set[int]] = {}
    for candidate in banners:
        kept_banner_lines.setdefault(candidate.page_index, set()).add(candidate.line_index)
    banners = [c for c in banners if outermost(c, kept_banner_lines)]
    accepted += banners
    for candidate in banners:
        removed_by_page.setdefault(candidate.page_index, set()).add(candidate.line_index)

    titles = _running_titles(
        [c for c in all_candidates if c.kind in ("titled_page_number", "title")],
        page_texts,
        numbered_pages,
        tagged,
    )
    title_lines_by_page: dict[int, set[int]] = {}
    for candidate in titles:
        title_lines_by_page.setdefault(candidate.page_index, set()).add(candidate.line_index)
    titles = [c for c in titles if outermost(c, title_lines_by_page)]
    for candidate in titles:
        candidate.kind = "running_title"
        removed_by_page.setdefault(candidate.page_index, set()).add(candidate.line_index)
    accepted += titles

    repeated = _repeated_edge_lines(page_texts, removed_by_page)
    for _ in range(2):
        repeated_lines_by_page: dict[int, set[int]] = {}
        for candidate in repeated:
            repeated_lines_by_page.setdefault(candidate.page_index, set()).add(candidate.line_index)
        repeated = [c for c in repeated if outermost(c, repeated_lines_by_page)]
    accepted += repeated

    already = {(c.page_index, c.line_index) for c in accepted}
    accepted += [c for c in _page_label_lines(page_texts) if (c.page_index, c.line_index) not in already]

    drop: dict[int, dict[int, _Candidate]] = {}
    for candidate in accepted:
        drop.setdefault(candidate.page_index, {})[candidate.line_index] = candidate

    toc_headings = _toc_heading_lines(
        page_lines, [set(drop.get(k, {})) for k in range(len(page_texts))], lambda k: True
    )
    result = FurnitureStripResult(page_texts=[])
    for page_index, text in enumerate(page_texts):
        page_drop = drop.get(page_index)
        if not page_drop:
            result.page_texts.append(text)
            continue
        kept: list[str] = []
        for line_index, line in enumerate(page_lines[page_index]):
            # A table's own heading stays; it still counted as an edge line for the line rules above.
            if line_index in page_drop and not (
                page_drop[line_index].kind == "toc_link" and line_index in toc_headings[page_index]
            ):
                candidate = page_drop[line_index]
                result.removed.append(RemovedFurnitureLine(page_index=page_index, line=line.strip(), kind=candidate.kind))
                if candidate.keep is not None:
                    kept.append(candidate.keep)
                continue
            kept.append(line)
        result.page_texts.append("\n".join(kept))
    _strip_fused_furniture(result, accepted, tagged)
    return result
