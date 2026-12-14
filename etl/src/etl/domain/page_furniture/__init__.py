"""Strip page furniture (running headers, footers, page numbers) from agreement pages.

- ``body_lines``: whole-line furniture on body pages, before they are joined.
- ``fused``: furniture glued to the first or last body line of a page.
- ``nonbody``: page numbers and running lines on signature and back-matter pages.
- ``raw_edge``: furniture that the page as filed confirms, on all pages.
- ``_common``: tuning constants, result types and shared helpers.
"""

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
)
from etl.domain.page_furniture.body_lines import (
    FURNITURE_PATTERNS,
    MAX_REPEATED_LINE_CHARS,
    furniture_kind,
    running_title_kind,
    strip_page_furniture,
)
from etl.domain.page_furniture.fused import (
    MAX_FOOTER_PREFIX_TOKENS,
    MIN_FUSED_CHARS,
    MIN_FUSED_REST_CHARS,
)
from etl.domain.page_furniture.nonbody import (
    MAX_ROMAN_PAGE,
    NONBODY_LEARNED_KINDS,
    strip_nonbody_page_furniture,
)
from etl.domain.page_furniture.raw_edge import (
    MAX_EXHIBIT_FOOTER_WORDS,
    MAX_FOOTER_ID_CHARS,
    MAX_LEGEND_CONTINUATION_LINES,
    MAX_PAGE_TOKEN_CHARS,
    MAX_PAGE_TOKEN_RAW_CHARS,
    MAX_RAW_AFFIX_TOKENS,
    MAX_RAW_JOINED_LINES,
    MAX_RAW_LEGEND_CHARS,
    MAX_RAW_LINE_CHARS,
    MAX_RAW_REPEATED_CHARS,
    MAX_RAW_ROMAN_PAGE,
    MIN_EXHIBIT_FOOTER_PAGES,
    MIN_EXHIBIT_FOOTER_SHARE,
    MIN_RAW_LEGEND_CHARS,
    MIN_RAW_REPEAT_PAGES,
    MIN_RAW_REPEAT_SHARE,
    MIN_TITLE_SIMILARITY,
    RAW_CHAIN_DISTANCE,
    RAW_EDGE_WINDOW,
    RawEdgePage,
    raw_page_lines,
    strip_raw_edge_furniture,
)

__all__ = [
    "EDGE_LINE_WINDOW",
    "FURNITURE_PATTERNS",
    "FurnitureStripResult",
    "MAX_EXHIBIT_FOOTER_WORDS",
    "MAX_FOOTER_ID_CHARS",
    "MAX_FOOTER_PREFIX_TOKENS",
    "MAX_LEGEND_CONTINUATION_LINES",
    "MAX_PAGE_TOKEN_CHARS",
    "MAX_PAGE_TOKEN_RAW_CHARS",
    "MAX_RAW_AFFIX_TOKENS",
    "MAX_RAW_JOINED_LINES",
    "MAX_RAW_LEGEND_CHARS",
    "MAX_RAW_LINE_CHARS",
    "MAX_RAW_REPEATED_CHARS",
    "MAX_RAW_ROMAN_PAGE",
    "MAX_REPEATED_LINE_CHARS",
    "MAX_ROMAN_PAGE",
    "MAX_TITLE_CHARS",
    "MIN_CHAIN_COVERAGE",
    "MIN_EXHIBIT_FOOTER_PAGES",
    "MIN_EXHIBIT_FOOTER_SHARE",
    "MIN_FUSED_CHARS",
    "MIN_FUSED_REST_CHARS",
    "MIN_RAW_LEGEND_CHARS",
    "MIN_RAW_REPEAT_PAGES",
    "MIN_RAW_REPEAT_SHARE",
    "MIN_REPEAT_PAGES",
    "MIN_TITLE_PAGES",
    "MIN_TITLE_PAGE_SHARE",
    "MIN_TITLE_SIMILARITY",
    "NONBODY_LEARNED_KINDS",
    "PAGE_OFFSET_TOLERANCE",
    "RAW_CHAIN_DISTANCE",
    "RAW_EDGE_WINDOW",
    "RawEdgePage",
    "RemovedFurnitureLine",
    "furniture_kind",
    "raw_page_lines",
    "running_title_kind",
    "strip_nonbody_page_furniture",
    "strip_page_furniture",
    "strip_raw_edge_furniture",
]
