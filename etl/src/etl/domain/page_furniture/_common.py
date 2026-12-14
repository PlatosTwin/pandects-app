"""Tuning constants, result types and helpers shared by the page furniture rules."""

import re
from dataclasses import dataclass, field


EDGE_LINE_WINDOW = 3
MIN_REPEAT_PAGES = 3
PAGE_OFFSET_TOLERANCE = 2
# Share of the pages a page-number chain spans that must be numbered: by a chain
# link, a tagged <page> number, or as a short split-off header/footer fragment.
MIN_CHAIN_COVERAGE = 0.5

# A line that is only a tagged page number ("<page>12</page>", "Page <page>12</page>").
_PAGE_MARKER_LINE_RE = re.compile(r"(?:page\s*)?<page>.*?</page>", re.IGNORECASE)
# A tagged page number: "<page>12</page>", "<page>- 12 -</page>". Not a tag glued to
# other text ("<page>4893-</page>2596-7688v2" is a document ID the tagger split).
_CLEAN_PAGE_TAG_RE = re.compile(
    r"(?<![\w-])<page>\s*(?:page\s*)?"
    r"(?:[-\u2013\u2014]\s*(?P<dashed>\d{1,4})\s*[-\u2013\u2014]|(?P<plain>\d{1,4}))"
    r"\s*</page>(?![\w-])",
    re.IGNORECASE,
)
_HEADING_OPEN_RE = re.compile(r"<(article|section)>", re.IGNORECASE)
_HEADING_CLOSE_RE = re.compile(r"</(article|section)>", re.IGNORECASE)
MAX_TITLE_CHARS = 80
# A running title must sit at a page edge on at least this share of body pages.
MIN_TITLE_PAGE_SHARE = 0.5
MIN_TITLE_PAGES = 5


@dataclass
class RemovedFurnitureLine:
    page_index: int
    line: str
    kind: str


@dataclass
class FurnitureStripResult:
    page_texts: list[str]
    removed: list[RemovedFurnitureLine] = field(default_factory=list)


@dataclass
class _Candidate:  # pyright: ignore[reportUnusedClass]
    page_index: int
    line_index: int
    kind: str
    text: str
    side: str  # "top" or "bottom"
    rank: int  # 0 = outermost countable line on its side
    next_is_heading_like: bool = False  # the next non-blank line looks like a heading
    keep: str | None = None  # text left in place of the line when it is stripped (a <page> tag)


def _countable_indexes(lines: list[str]) -> list[int]:  # pyright: ignore[reportUnusedFunction]
    return [
        index
        for index, line in enumerate(lines)
        if line.strip() and not _PAGE_MARKER_LINE_RE.fullmatch(line.strip())
    ]
