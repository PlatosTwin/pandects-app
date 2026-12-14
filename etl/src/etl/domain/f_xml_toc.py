# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
"""Format a printed table of contents the way a browser shows it, and find its running lines."""

import copy
import functools
import html as html_lib
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, PreformattedString, Tag

from etl.domain.page_furniture import (
    furniture_kind,
    running_title_kind,
)


XML_INVALID_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


def _strip_xml_invalid_control_chars(text: str) -> str:
    return XML_INVALID_CONTROL_CHAR_RE.sub("", text)


def _normalize_toc_cell_text(text: str) -> str:
    text = _strip_xml_invalid_control_chars(text)
    text = text.replace("\u00a0", " ").replace("\xa0", " ")
    text = re.sub(r"[\u200B\u200C\u200D\u200E\u200F\u202A-\u202E\u2060\uFEFF]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _toc_visible_text(tag: Tag) -> str:
    return _normalize_toc_cell_text(tag.get_text(separator=" ", strip=False))


def _split_toc_page_label(text: str) -> list[str]:
    normalized = _normalize_toc_cell_text(text)
    if not normalized:
        return []

    prefix_match = re.match(
        r"^(?P<head>(?:TABLE OF CONTENTS|Table of Contents|CONTENTS|Contents)(?:\s+\([^)]+\))?)\s+Page\s+(?P<rest>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if prefix_match:
        return [
            prefix_match.group("head").strip(),
            "Page",
            prefix_match.group("rest").strip(),
        ]

    if not normalized.endswith(" Page"):
        return [normalized]

    heading = normalized[: -len(" Page")].strip()
    if not heading:
        return [normalized]

    heading_like = (
        re.search(r"\bTABLE OF CONTENTS\b", heading, flags=re.IGNORECASE)
        or re.fullmatch(r"CONTENTS(?:\s+\(CONTINUED\))?", heading, flags=re.IGNORECASE)
        or re.fullmatch(
            r"TABLE OF CONTENTS(?:\s+\(CONTINUED\))?",
            heading,
            flags=re.IGNORECASE,
        )
    )
    if heading_like:
        return [heading, "Page"]

    return [normalized]


def _append_toc_text_block(blocks: list[str], text: str) -> None:
    blocks.extend(_split_toc_page_label(text))


def _remove_toc_nonvisible_nodes(soup: BeautifulSoup) -> None:
    for comment in soup.find_all(string=lambda node: isinstance(node, Comment)):
        _ = comment.extract()
    for tag in soup.find_all(["script", "style", "noscript", "template"]):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        if tag.decomposed:
            continue
        style = str(tag.get("style") or "").lower().replace(" ", "")
        hidden = (
            tag.has_attr("hidden")
            or str(tag.get("aria-hidden") or "").lower() == "true"
            or "display:none" in style
            or "visibility:hidden" in style
        )
        if hidden:
            tag.decompose()


def _format_toc_flat_row(text: str, *, line_width: int) -> str:
    text = _normalize_toc_cell_text(text)
    match = re.match(r"^(.*?)(?:\s+)(\d+|[ivxlcdm]+)$", text, flags=re.IGNORECASE)
    if not match:
        return text
    left = match.group(1).strip()
    page = match.group(2).strip()
    left = re.sub(
        r"^(Section\s+\d+(?:\.\d+)*)\s+",
        lambda m: m.group(1).ljust(14),
        left,
    )
    if len(left) + 2 + len(page) >= line_width:
        return f"{left}  {page}"
    return f"{left}{' ' * (line_width - len(left) - len(page))}{page}"


def _format_toc_table_row(cells: list[Tag], *, line_width: int) -> str | None:
    parts = [_toc_visible_text(cell) for cell in cells]
    parts = [part for part in parts if part]
    if not parts:
        return None

    if len(parts) == 1:
        return parts[0]

    page = parts[-1] if re.fullmatch(r"[ivxlcdmIVXLCDM]+|\d+[A-Za-z]?", parts[-1]) else ""
    left_parts = parts[:-1] if page else parts

    if len(left_parts) >= 2 and re.fullmatch(r"\d+(?:\.\d+)*[A-Za-z]?", left_parts[0]):
        prefix = left_parts[0].ljust(8)
        title = " ".join(left_parts[1:])
    else:
        prefix = ""
        title = " ".join(left_parts)

    left = f"{prefix}{title}".rstrip()
    if not page:
        return left

    if len(left) + 2 + len(page) >= line_width:
        return f"{left}  {page}"
    return f"{left}{' ' * (line_width - len(left) - len(page))}{page}"


def _toc_direct_block_texts(cell: Tag) -> list[str]:
    blocks: list[str] = []
    for child in cell.find_all(["div", "p"], recursive=False):
        text = _toc_visible_text(child)
        if text:
            blocks.append(text)
    if blocks:
        return blocks
    text = _toc_visible_text(cell)
    return [text] if text else []


def _format_toc_parallel_cell_rows(cells: list[Tag], *, line_width: int) -> list[str]:
    if len(cells) < 2:
        return []

    page_blocks = _toc_direct_block_texts(cells[-1])
    if len(page_blocks) <= 1:
        return []
    if not page_blocks or not all(
        re.fullmatch(r"\d+|[ivxlcdm]+", page, flags=re.IGNORECASE)
        for page in page_blocks
    ):
        return []

    left_blocks: list[str] = []
    for cell in cells[:-1]:
        left_blocks.extend(_toc_direct_block_texts(cell))

    if len(left_blocks) <= len(page_blocks):
        return []

    pages = [""] * (len(left_blocks) - len(page_blocks)) + page_blocks
    lines: list[str] = []
    for left, page in zip(left_blocks, pages):
        if page:
            lines.append(_format_toc_flat_row(f"{left} {page}", line_width=line_width))
        else:
            lines.append(left)
    return lines


def _without_nested_table_rows(cell: Tag, table: Tag) -> Tag:
    """A cell without the rows of its own table that are nested inside it.

    html.parser does not close an open <td> when the next <tr> starts, so the
    rows after an unclosed cell become its descendants. The table loops render
    those rows on their own, so the cell's text must leave them out.
    """
    if not any(tr.find_parent("table") is table for tr in cell.find_all("tr")):
        return cell
    trimmed = copy.copy(cell)
    for tr in trimmed.find_all("tr"):
        # The copy is detached, so a row of the cell's own table has no table above it.
        if not tr.decomposed and tr.find_parent("table") is None:
            tr.decompose()
    return trimmed


def _table_row_cells(tr: Tag, table: Tag) -> list[Tag]:
    return [
        _without_nested_table_rows(cell, table)
        for cell in tr.find_all(["td", "th"], recursive=False)
    ]


def _toc_table_to_lines(table: Tag, *, line_width: int) -> list[str]:
    lines: list[str] = []
    for tr in table.find_all("tr"):
        cells = _table_row_cells(tr, table)
        if not cells:
            continue
        parallel_lines = _format_toc_parallel_cell_rows(cells, line_width=line_width)
        if parallel_lines:
            lines.extend(parallel_lines)
            continue
        row = _format_toc_table_row(cells, line_width=line_width)
        if row:
            lines.append(row)
    return lines


def _toc_style_map(tag: Tag) -> dict[str, str]:
    parsed: dict[str, str] = {}
    style = str(tag.get("style") or "")
    for part in style.split(";"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        parsed[key.strip().lower()] = value.strip().lower()
    return parsed


def _looks_like_positioned_toc_row(tag: Tag) -> bool:
    if tag.name != "div":
        return False
    styles = _toc_style_map(tag)
    if styles.get("overflow") != "hidden":
        return False
    if styles.get("position") != "relative":
        return False
    text = _toc_visible_text(tag)
    if not re.search(r"\s(?:\d+|[ivxlcdm]+)$", text, flags=re.IGNORECASE):
        return False
    return bool(
        re.match(
            r"^(ARTICLE|Section|\d+(?:\.\d+)*)\b",
            text,
            flags=re.IGNORECASE,
        )
    )


def _positioned_toc_rows(soup: BeautifulSoup, *, line_width: int) -> list[tuple[Tag, list[str]]]:
    """Each positioned TOC row with its line; a repeated row keeps no line of its own."""
    rows: list[tuple[Tag, list[str]]] = []
    seen: set[str] = set()
    for row in soup.find_all(_looks_like_positioned_toc_row):
        text = _toc_visible_text(row)
        if text in seen:
            rows.append((row, []))
            continue
        seen.add(text)
        rows.append((row, [_format_toc_flat_row(text, line_width=line_width)]))
    return rows


def _toc_heading_blocks(soup: BeautifulSoup) -> list[str]:
    blocks: list[str] = []
    for p in soup.find_all("p"):
        text = _toc_visible_text(p)
        if not text:
            continue
        split_text = _split_toc_page_label(text)
        if split_text and re.fullmatch(
            r"Table of Contents|TABLE OF CONTENTS|Contents|CONTENTS",
            split_text[0],
        ):
            blocks.extend(split_text[:2])
        elif text == "Page":
            _append_toc_text_block(blocks, text)
        if len(blocks) >= 2:
            break
    return blocks


def _content_toc_tables(soup: BeautifulSoup, *, line_width: int) -> list[tuple[Tag, list[str]]]:
    """The tables that hold TOC entries, each with its lines."""
    content_tables: list[tuple[Tag, list[str]]] = []
    for table in soup.find_all("table"):
        lines = _toc_table_to_lines(table, line_width=line_width)
        if not lines:
            continue
        entry_lines = [
            line
            for line in lines
            if re.search(
                r"\b(?:ARTICLE|Section|SECTION|\d+(?:\.\d+)+)\b",
                line,
                flags=re.IGNORECASE,
            )
        ]
        reference_lines = [
            line
            for line in lines
            if re.search(
                r"\s(?:\d+|Preamble|Recitals|Section\s+\d|Article\s+\d)$",
                line,
                flags=re.IGNORECASE,
            )
        ]
        if len(entry_lines) >= 3 or (len(lines) >= 5 and len(reference_lines) >= 3):
            content_tables.append((table, lines))
    return content_tables


# Blocks that hold printed TOC text outside the entry tables or rows: the exhibit
# and schedule lists and index headings printed after the last entry, and article
# headings printed between entry tables.
_TOC_TEXT_BLOCK_TAGS = (
    "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "center", "blockquote", "pre", "dt", "dd",
)
_TOC_ENTRY_START_RE = re.compile(r"(?:ARTICLE|Article|SECTION|Section)\s+(?:\d+|[IVXLC]+)\b")
# Roman page numbers: "iii", "- iv -", "ii.", "II".
_TOC_ROMAN_PAGE_RE = re.compile(r"[-\u2013\u2014(\s]*(?:[ivxlc]{1,12}|[IVXLC]{1,12})\s*\.?[-\u2013\u2014)\s]*")
_TOC_LABEL_RE = re.compile(
    r"(?:(?:table\s+of\s+)?contents\s*)?(?:\(?continued\)?\s*)?(?:page|pages|page\s+no\.?)?",
    re.IGNORECASE,
)
# Column headings alone: "Section Description", "Exhibit Title Page".
_TOC_COLUMN_HEADER_RE = re.compile(
    r"(?:(?:sections?|articles?|exhibits?|schedules?|annex|description|title|page|no\.?|number|document|tab)\s*){2,4}",
    re.IGNORECASE,
)
# A page label at the end of a footer: "Ref: SLRB 1136588 Page 3", "3.5.2022page (ii)",
# "Page | ii", "Page ii of iv"; "(CONTINUED ON NEXT PAGE)" and "[Remainder of page intentionally left blank]".
_TOC_PAGE_LABEL_END_RE = re.compile(
    r"(?<![A-Za-z])page\s*[|:\-\u2013]*\s*\(?(?:\d{1,3}|[ivxlc]{1,6})\)?(?:\s+of\s+(?:\d{1,3}|[ivxlc]{1,6}))?\s*$"
    r"|^\(?continued\s+on\s+(?:the\s+)?next\s+page\)?$"
    r"|^\[?\s*(?:the\s+)?remainder\s+of\s+(?:this\s+)?page\b",
    re.IGNORECASE,
)
_TOC_LONG_NUMBER_RE = re.compile(r"\d{5,}")
# Doc IDs inside a line ("#4854-0942-8064v43", "SL1 3716757v12") and Word field codes.
_TOC_DOC_ID_RE = re.compile(
    r"\d{4}-\d{4}-\d{4}|\d{5,}\s?v\.?\s?\d{1,4}\b|DOCVARIABLE|DOCPROPERTY|SWDocID|MERGEFORMAT"
)
# Exhibit page labels ("A-ii", "E-B1") and lines without a letter ("()", "________", "2 84").
_TOC_LABELED_PAGE_RE = re.compile(r"[A-Z]{1,2}-(?:[ivxlcIVXLC]{1,6}|[A-Z]?\d{1,3})|[^A-Za-z]+")
# The note that the TOC is not part of the agreement ("1 The Table of Contents is not a part of this Agreement.").
_TOC_EXECUTION_BANNER_RE = re.compile(r"\bexecution\s+(?:version|copy)\b", re.IGNORECASE)
# A trailing page label, left off when a running header or footer is compared across pages
# or read as a running title: " iii", " 12", " -ii-", " (iv)", " A-3", "-i".
_TOC_TRAILING_PAGE_RE = re.compile(
    r"(?:\s+|(?<=[A-Za-z])-)[-\u2013\u2014(]*\s*(?:[ivxlc]{1,7}|[IVXLC]{1,7}|\d{1,3}|[A-Z]{1,2}-\d{1,3})\s*[-\u2013\u2014).]*$"
)
# A TOC page label: "ToC-i", "Contents - 3", "Index - iv", "A- ii", "2 of 42", "P AGE 3", "i v".
_TOC_PAGE_TAG_RE = re.compile(
    r"(?:toc|contents?|index|[A-Z]{1,2})?\s*[-\u2013]\s*(?:[ivxlc]{1,7}|\d{1,3})"
    r"|(?:toc|contents?)\s*(?:[ivxlc]{1,7}|\d{1,3})"
    r"|(?:page\s+)?(?:[ivxlc]{1,7}|\d{1,3})\s+of\s+(?:[ivxlc]{1,7}|\d{1,3})"
    r"|p\s?a\s?g\s?e\s*[-:|]?\s*(?:[ivxlc]{1,7}|\d{1,3})"
    r"|(?:[ivxlc]\s){1,6}[ivxlc]"
    r"|(?:[ivxlc]{1,7}|\d{1,3})\s*\(\s*(?:[ivxlc]{1,7}|\d{1,3})\s*\)",
    re.IGNORECASE,
)
# A page label that marks a running title: " iii", " -ii-", " (iv)", "-i". A plain arabic number
# or an "A-3" label is not one: "Credit Agreement 75" and "Merger Agreement A-3" are index rows.
_TOC_TITLE_PAGE_RE = re.compile(
    r"(?:\s+|(?<=[A-Za-z])-)(?:[-\u2013\u2014(]+\s*(?:[ivxlc]{1,7}|[IVXLC]{1,7}|\d{1,3})\s*[-\u2013\u2014).]*"
    r"|(?=[ivxlc])c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})\.?)$"
)
# A leading page label: "(i) SHARE PURCHASE AGREEMENT".
_TOC_LEADING_PAGE_RE = re.compile(r"^\((?:[ivxlc]{1,7}|[IVXLC]{1,7}|\d{1,3})\)\s+")
# An agreement preamble that starts on a TOC-labeled page; the page's TOC ends before it.
# Not applied to a line that opens with a list label ("Exhibit B Form of ..., by and among ...").
_TOC_PREAMBLE_RE = re.compile(
    r"^\s*THIS\b.{0,160}\bAGREEMENT\b|\bby\s+and\s+(?:among|between)\b|\bis\s+(?:made|entered\s+into)\s+(?:as\s+of|by|on)\b",
)
_TOC_NOT_PART_RE = re.compile(r"(?:table\s+of\s+contents|headings).{0,40}\bnot\s+(?:a\s+)?part\s+of\s+this\s+agreement", re.IGNORECASE)
# A paragraph of prose, not a TOC line; the page's TOC ends before it.
_TOC_PROSE_CHARS = 300
# A word, for telling a doc ID from a line of text: letters only, not a roman numeral or "page".
_TOC_WORD_TOKEN_RE = re.compile(r"[A-Za-z]{3,}[.,;:]?")
_TOC_ROMAN_TOKEN_RE = re.compile(r"[ivxlcIVXLC]+[.,;:]?")


def _toc_word_count(text: str) -> int:
    return sum(
        1
        for token in text.split()
        if _TOC_WORD_TOKEN_RE.fullmatch(token)
        and _TOC_ROMAN_TOKEN_RE.fullmatch(token) is None
        and token.rstrip(".,;:").lower() != "page"
    )
# SEC filing legends and confidential-treatment notes; the lines after one on the page continue it.
# A filing reference ends the extras on any line; the other words ("confidential", "omitted",
# "copyright") only on a line that is not a listed item ("Exhibit I Form of Copyright Assignment",
# "A-7 [Intentionally Omitted]").
_TOC_FILING_LEGEND_RE = re.compile(
    r"rule\s+24b-2|regulation\s+s-k|item\s+601|securities\s+and\s+exchange\s+commission"
    r"|\[\s*\*+\s*\]|^\*|furnish(?:ed)?\s+supplementally|\bthe\s+sec\s+upon\s+request\b",
    re.IGNORECASE,
)
_TOC_LEGEND_WORD_RE = re.compile(r"\bconfidential\b|\bomitted\b|\bomissions?\b|\bcopyright\b", re.IGNORECASE)
# A listed exhibit, schedule or annex: "Exhibit A ...", "Annex B ...", "A-1 Form of ...", "A. Voting Agreement",
# "EXHIBITG ...".
_TOC_LIST_ITEM_RE = re.compile(
    r"(?:exhibits?|schedules?|annex(?:es)?|appendix|appendices|attachments?)\b|(?-i:EXHIBIT[A-Z0-9]{1,3}\b)"
    r"|[A-Z](?:-\d{1,2})?[.:)]?\s",
    re.IGNORECASE,
)
# A list item labeled at its end ("Escrow Agreement Exhibit A", "Management Agreement B") or a
# list heading ending in the list's name ("Asset Purchase Agreement Exhibits").
_TOC_TRAILING_LIST_LABEL_RE = re.compile(
    r"(?:\b(?i:exhibit|schedule|annex|appendix|attachment)\s*[A-Z0-9][A-Za-z0-9.()\-]{0,6}"
    r"|(?<![-\u2013\u2014(])\s[A-Z](?:-\d{1,2})?"
    r"|\b(?i:exhibits|schedules|annexes|appendices|attachments))\s*:?$"
)
# A listed item: a list word with its label ("Exhibit A", "EXHIBITG", "Schedule 1.1(a)", "Schedule I [**]"),
# or a capital letter label ("A-7 [Intentionally Omitted]", "B. Option Agreement", "C \u2013 NETWORK ...").
_TOC_LABELED_ITEM_RE = re.compile(
    r"(?i:exhibits?|schedules?|annex(?:es)?|appendix|appendices|attachments?)\s+"
    r"(?:[A-Z]{1,2}(?:-?\d{1,3})?|[IVX]{1,5}|\d{1,3}(?:\.\d{1,3})*(?:\([a-z0-9]{1,4}\))*)(?![A-Za-z0-9])"
    r"|EXHIBIT[A-RT-Z0-9](?:-?\d{1,3})?(?![A-Za-z0-9])"
    r"|(?P<letter>[A-Z](?:-\d{1,2})?)(?P<sep>[.:)]|\s+[-\u2013\u2014])?\s+(?![a-z])"
)
# A list heading: "EXHIBITS", "Schedules:", "SCHEDULES *", "CONFIDENTIAL SCHEDULES", "Exhibits and Annexes",
# "ANCILLARY DOCUMENTS".
_TOC_LIST_HEADING_RE = re.compile(
    r"(?:(?:confidential|disclosure|company|sellers?|buyer|purchaser|parent|ancillary|other|list\s+of|index\s+of|table\s+of)\s+)*"
    r"(?:exhibits?|schedules?|annex(?:es)?|appendix|appendices|attachments?|documents)"
    r"(?:\s*(?:,|and|&)\s*(?:exhibits?|schedules?|annex(?:es)?|appendices|attachments?))*\s*[:*]*",
    re.IGNORECASE,
)
# A filing note written as a sentence ("* Exhibits A-C ... have been omitted in reliance on Item 601").
_TOC_LEGEND_SENTENCE_RE = re.compile(
    r"\b(?:have|has|are|is|were|was)\s+(?:been\s+)?(?:omitted|filed|redacted)\b|\bagrees?\s+to\s+furnish\b"
    r"|\bfurnish(?:ed)?\s+supplementally\b|\bin\s+reliance\s+on\b|\bupon\s+request\b",
    re.IGNORECASE,
)
# A labeled item anywhere in a line, for an exhibit list printed as one paragraph.
_TOC_INLINE_ITEM_RE = re.compile(
    r"(?i:exhibit|schedule|annex)\s+(?:[A-Z]{1,2}(?:-?\d{1,3})?|\d{1,3}(?:\.\d{1,3})*(?:\([a-z0-9]{1,4}\))*)(?![A-Za-z0-9])"
)
# A numbered TOC entry row: "3.27 Certain Business Relationships", "1.1. Certain Definitions".
_TOC_NUMBERED_ENTRY_RE = re.compile(r"\d{1,2}\.\d{1,3}\.?\s+[A-Z(\[]")
# A defined-terms index row: a term and its section reference ("Confidential Information 1.1").
_TOC_INDEX_ROW_RE = re.compile(
    r"[A-Z\u201c\"][^.;:]{0,80}?\s(?:\d{1,2}(?:\.\d{1,3})*(?:\([a-z0-9]{1,4}\))*|[A-Z]-\d{1,3}|Preamble|Recitals?)"
)
# A lone filing exhibit number ("Exhibit 2.1", "EXHIBIT 10.1") printed above a contents page.
_TOC_FILING_EXHIBIT_RE = re.compile(r"(?i:exhibit)\s+\d{1,3}\.\d{1,3}")
# The spaced-out contents title ("T ABLE OF C ONTENTS") and "[ End of Table of Contents ]".
_TOC_END_LABEL_RE = re.compile(r"\[?\s*end\s+of\s+(?:the\s+)?table\s+of\s+contents\s*\]?", re.IGNORECASE)
_TOC_NAME_RUN_WORD_RE = re.compile(r"\b(?:Schedules?|Exhibits?|Annex(?:es)?)\b")
_TOC_SENTENCE_MARK_RE = re.compile(
    r"[.;]\s|\b(?:shall|will|have|has|are|is|been|pursuant|hereto|herein|thereof)\b", re.IGNORECASE
)


def _toc_is_name_run(text: str) -> bool:
    """A paragraph of list names ending in their list word ("Financial Statements Schedule Contracts Schedule ...")."""
    return len(_TOC_NAME_RUN_WORD_RE.findall(text)) >= 3 and _TOC_SENTENCE_MARK_RE.search(text) is None


# A leading bracket, bullet or asterisk before a listed item.
_TOC_ITEM_LEAD_RE = re.compile(r"^[\[(\u2022\u00b7*\s]+")


def _toc_is_list_line(text: str) -> bool:
    """A listed item, a list heading or a TOC entry heading: the shapes a tail is made of."""
    stripped = _TOC_ITEM_LEAD_RE.sub("", text).strip()
    if not stripped or _TOC_LEGEND_SENTENCE_RE.search(text) is not None:
        return False
    if (
        _TOC_ENTRY_START_RE.match(stripped) is not None
        or _TOC_NUMBERED_ENTRY_RE.match(stripped) is not None
        or _TOC_LIST_HEADING_RE.fullmatch(stripped) is not None
    ):
        return True
    if _TOC_FILING_LEGEND_RE.search(text) is None and (
        _TOC_INDEX_ROW_RE.fullmatch(stripped) is not None or _toc_is_name_run(stripped)
    ):
        # An index row ("Confidential Information 1.1") or a run of list names ("Contracts Schedule
        # Assets Schedule ...").
        return True
    legend = _TOC_LEGEND_WORD_RE.search(stripped) is not None or _TOC_FILING_LEGEND_RE.search(text) is not None
    match = _TOC_LABELED_ITEM_RE.match(stripped)
    if match is not None:
        # "A CONFIDENTIAL TREATMENT REQUEST HAS BEEN FILED" is a sentence, not item A;
        # "I Separation Agreement \u2013 [OMITTED]" is item I.
        rest = stripped[match.end():]
        return not (
            match.group("letter") in ("A", "I")
            and not match.group("sep")
            and legend
            and not rest.startswith("[")
            and re.search(r"[a-z]", rest) is None
        )
    if len(_TOC_INLINE_ITEM_RE.findall(stripped)) >= 2:
        return True
    return not legend and _TOC_TRAILING_LIST_LABEL_RE.search(stripped.rstrip("]*) ")) is not None


# Only list words: "A MERGER SUB" and "ARTICLE I THE MERGER" are not small caps.
_TOC_SMALL_CAPS_SPLIT_RE = re.compile(
    r"\b([EASLI]) (?=(?:XHIBIT|CHEDULE|NNEX|PPENDI|TTACHMENT|IST|NDEX|ISCLOSURE)[A-Z]*\b)"
)


def _toc_opens_leading(text: str) -> bool:
    """A line that opens the extras printed before a page's first entry element: an ARTICLE/Section
    heading, a numbered entry row, a list heading or a listed exhibit. A cover title, a party line, a
    bare capital-letter label ("A MERGER SUB, INC.") or an index-shaped line does not."""
    # Small caps printed as a capital and the rest: "E XHIBITS", "S CHEDULE 2.1(a)".
    stripped = _TOC_SMALL_CAPS_SPLIT_RE.sub(r"\1", _TOC_ITEM_LEAD_RE.sub("", text).strip())
    if stripped and _TOC_ENTRY_START_RE.match(stripped) is not None:
        # "ARTICLE 8 [INTENTIONALLY OMITTED] 46" is an entry, not a legend.
        return True
    if not stripped or _toc_is_legend(text) or _TOC_LEGEND_SENTENCE_RE.search(text) is not None:
        return False
    if (
        _TOC_NUMBERED_ENTRY_RE.match(stripped) is not None
        or _TOC_LIST_HEADING_RE.fullmatch(stripped) is not None
        or len(_TOC_INLINE_ITEM_RE.findall(stripped)) >= 2
        or _toc_is_name_run(stripped)
    ):
        return True
    match = _TOC_LABELED_ITEM_RE.match(stripped)
    if match is not None:
        return match.group("letter") is None
    return _TOC_TRAILING_LIST_LABEL_RE.search(stripped.rstrip("]*) ")) is not None


# A form page's initials line ("Initial Here:"): the footer it opens is not TOC text.
_TOC_INITIALS_RE = re.compile(r"\s*initials?(?:\s+here)?\s*:?[\s_]*", re.IGNORECASE)


def _toc_is_legend(text: str) -> bool:
    return (
        _TOC_FILING_LEGEND_RE.search(text) is not None
        or _TOC_LEGEND_WORD_RE.search(text) is not None
        or _TOC_INITIALS_RE.fullmatch(text) is not None
    )


def _toc_is_prose(text: str) -> bool:
    """A paragraph of prose or an agreement preamble: the page's extras end before it."""
    return len(text) > _TOC_PROSE_CHARS or _TOC_PREAMBLE_RE.search(text) is not None


# Words that make a title-cased line a heading or a note rather than a running title:
# "Purchaser Schedules to Asset Purchase Agreement", "Delivered contemporaneously with this Agreement".
_TOC_NOT_RUNNING_TITLE_RE = re.compile(
    r"\b(?:to|referred|delivered|contemporaneously|list|schedules|exhibits|annexes|this)\b", re.IGNORECASE
)
_TOC_UPPER_ROMAN_RE = re.compile(r"(?=[IVXLC])C{0,3}(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")


def _toc_is_labeled_title(text: str) -> bool:
    """A running title with an uppercase roman page label ("Merger Agreement I")."""
    match = re.fullmatch(r"(.+?)\s+([IVXLC]{1,4})", text)
    return (
        match is not None
        and _TOC_UPPER_ROMAN_RE.fullmatch(match.group(2)) is not None
        and _TOC_NOT_RUNNING_TITLE_RE.search(match.group(1)) is None
        and running_title_kind(match.group(1).strip()) == "title"
    )


def _toc_is_heading_continuation(text: str) -> bool:
    """An all-caps line wrapped under an ARTICLE heading ("REPRESENTATIONS AND WARRANTIES", "OF THE SELLER")."""
    return (
        len(text) <= 100
        and re.search(r"[A-Z]", text) is not None
        and re.search(r"[a-z]", text) is None
        and not _toc_is_bare_title(text)
    )


def _toc_is_bare_title(text: str) -> bool:
    """A bare agreement title ("Stock Purchase Agreement") or a deal-named footer ("Project Grease -
    share purchase agreement 1"). Furniture only as the first or last extra on a page: inside a list
    it is an item."""
    if (
        _TOC_LIST_ITEM_RE.match(text) is not None
        or _TOC_ENTRY_START_RE.match(text) is not None
        or _TOC_TRAILING_LIST_LABEL_RE.search(text) is not None
        or "form of" in text.lower()
        or _TOC_NOT_RUNNING_TITLE_RE.search(text) is not None
    ):
        return False
    if running_title_kind(text) == "title":
        return True
    tail = re.split(r"\s[-\u2013\u2014]\s", _TOC_TRAILING_PAGE_RE.sub("", text).strip())
    return len(tail) > 1 and running_title_kind(tail[-1].strip()) == "title"


# The line the agreement's own text opens with on a first body page that still carries a TOC tail.
_BODY_OPENING_RE = re.compile(
    r"^\s*(?:WHEREAS\b|W\s*I\s*T\s*N\s*E\s*S\s*S\s*E\s*T\s*H|WITNESSETH|RECITALS?\b|Recitals?\s*:?\s*$|BACKGROUND\s*:?\s*$)"
    r"|^\s*(?:THIS|This)\b.{0,160}\bA(?:GREEMENT|greement)\b"
    r"|\bA(?:GREEMENT|greement)\b.{0,80}\((?:the|this)\s+[\x22\u201c]"
    r"|\bdated\s+as\s+of\b.{0,60}\b(?:by\s+and\s+)?(?:among|between)\b"
)
_TOC_TAIL_CLAUSE_RE = re.compile(r"\b(?:shall|hereby|WHEREAS|means|desires?)\b|\((?:the|collectively)\b")
_TOC_DOT_LEADER_RE = re.compile(r"(?:\.\s?){4,}|_{4,}")
# Index rows flattened onto one line: "\u201cEnvironmental Laws\u201d \u2014 Section 3.19(f)(ii) \u201cEnvironmental ...".
_TOC_FLAT_INDEX_RE = re.compile(r"[\u201d\x22]\s*[-\u2013\u2014]+\s*(?:Sections?|Articles?|Preamble|Recitals?)\b")
_TOC_TAIL_NUMBER_RE = re.compile(r"(?<![\w.,])\d{1,3}(?:\.\d{1,3})*(?:\([a-z0-9]{1,4}\))*(?![\w,])")
_TOC_QUOTED_LABEL_ITEM_RE = re.compile(r"(?:Exhibit|Schedule|Annex)\s+[\x22\u201c]")
_TOC_TAIL_MAX_PAGES = 3
_TOC_TAIL_MIN_WORDS = 5
_TOC_TAIL_SHORT_WORDS = 14
_TOC_TAIL_LIST_ITEM_WORDS = 8


def _toc_tail_line(line: str, in_list: bool = False) -> bool:
    """A contents, index or exhibit-list line, flat or not. A clause sentence never is one."""
    text = line.strip()
    if _TOC_TAIL_CLAUSE_RE.search(text) is not None:
        return False
    if _TOC_DOT_LEADER_RE.search(text) is not None or _TOC_FLAT_INDEX_RE.search(text) is not None:
        return True
    words = len(text.split())
    numbers = len(_TOC_TAIL_NUMBER_RE.findall(text))
    if _toc_is_list_line(text) or _TOC_QUOTED_LABEL_ITEM_RE.match(text) is not None:
        # A lettered recital reads as a list item: a long line must carry its entries.
        return (
            words <= _TOC_TAIL_SHORT_WORDS
            or numbers >= 2
            or len(_TOC_INLINE_ITEM_RE.findall(text)) >= 2
            or _toc_is_name_run(text)
        )
    if in_list and words <= _TOC_TAIL_LIST_ITEM_WORDS and text.istitle() and text[-1:].isalpha():
        return True  # an unlabeled item inside an exhibit list: "Integration Cost Schedule"
    # Index rows flattened onto one line: "Merger 8 Regulatory Authority 68 Merger Sub 8 ...".
    return numbers >= 3 and words <= numbers * 6 and _TOC_TAIL_NUMBER_RE.search(text[-8:]) is not None


def leading_toc_tail_lines(page_texts: list[str]) -> list[int]:
    """How many leading lines of the first body pages are the end of the table of contents.

    The last TOC page often also holds the preamble, so it is labeled body and its TOC lines
    serve as agreement text before Article 1; a page or two may be all TOC. Every line above
    the preamble must then be a TOC line or page furniture, and there must be a real entry
    among them, not a lone filing banner ("Exhibit 2(B)"). Nothing moves if a heading tag or
    any other line comes first, or if the preamble is not reached. Returns one count per page,
    ending at the preamble's page, or [].
    """
    entry_words = 0
    counts: list[int] = []
    for page_text in page_texts[:_TOC_TAIL_MAX_PAGES]:
        lines = page_text.split("\n")
        for i, line in enumerate(lines):
            text = line.strip()
            if not text or re.fullmatch(r"<page>[^<]*</page>", text):
                continue
            if "<" in text and re.search(r"</?(?:article|section|page|pageUUID)>", text):
                return []
            following = next((later.strip() for later in lines[i + 1 :] if later.strip()), "")
            if _BODY_OPENING_RE.search(text) is not None or (
                _toc_is_bare_title(text) and _BODY_OPENING_RE.search(following) is not None
            ):
                return [*counts, i] if entry_words >= _TOC_TAIL_MIN_WORDS else []
            if _toc_extra_is_furniture(text) or _toc_is_heading_continuation(text):
                continue
            if not _toc_tail_line(text, in_list=entry_words > 0):
                return []
            entry_words += len(text.split())
        counts.append(len(lines))
    return []


def _toc_extra_is_furniture(text: str) -> bool:
    """A page number, a doc ID, a banner, a running title, or a "TABLE OF CONTENTS"/"Page" label."""
    if (
        furniture_kind(text) is not None
        or _TOC_ROMAN_PAGE_RE.fullmatch(text) is not None
        or _TOC_LABEL_RE.fullmatch(text) is not None
        or _TOC_COLUMN_HEADER_RE.fullmatch(text) is not None
        or _TOC_PAGE_LABEL_END_RE.search(text) is not None
        or _TOC_LABELED_PAGE_RE.fullmatch(text) is not None
        or _TOC_DOC_ID_RE.search(text) is not None
        or _TOC_NOT_PART_RE.search(text) is not None
        or _TOC_EXECUTION_BANNER_RE.search(text) is not None
        or _TOC_PAGE_TAG_RE.fullmatch(text) is not None
        or _TOC_FILING_EXHIBIT_RE.fullmatch(text) is not None
        or _TOC_END_LABEL_RE.fullmatch(text) is not None
        or re.sub(r"\s+", "", text).casefold() in ("tableofcontents", "contents", "tableofcontents(continued)")
    ):
        return True
    if _TOC_LONG_NUMBER_RE.search(text) is not None and _toc_word_count(text) < 2:
        return True
    if (
        _TOC_LIST_ITEM_RE.match(text) is not None
        or _TOC_ENTRY_START_RE.match(text) is not None
        or _TOC_TRAILING_LIST_LABEL_RE.search(text) is not None
        or "form of" in text.lower()
    ):
        return False
    # A running title with a page label ("... Agreement -ii-", "... AGREEMENT iii"), or as one part
    # of a piped footer ("Share sale agreement | Slinger Bag, Inc."). A bare title is judged by its
    # place on the page (_toc_is_bare_title).
    titled = _TOC_TITLE_PAGE_RE.sub("", text).strip()
    if titled != text and _toc_word_count(titled) >= 2 and running_title_kind(titled) == "title":
        return True
    return "|" in text and any(running_title_kind(part.strip()) == "title" for part in text.split("|"))


def _toc_strip_page_label(line: str) -> str:
    """The line without a leading "(i)" or trailing page label, when at least two words are left."""
    stripped = _TOC_TRAILING_PAGE_RE.sub("", _TOC_LEADING_PAGE_RE.sub("", line)).strip()
    return stripped if _toc_word_count(stripped) >= 2 else line


def toc_repeat_key(line: str) -> str:
    """A TOC line without its trailing page label, for finding running headers and footers."""
    return _toc_strip_page_label(_normalize_toc_cell_text(line)).casefold()


def _toc_candidate_blocks(
    soup: BeautifulSoup,
    entry_elements: list[Tag],
    *,
    line_width: int,
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """The text blocks around the TOC entry elements, in document order, unfiltered.

    Returns (position, lines) pairs, where position is the number of entry
    elements that come before the block. Leaf text blocks and tables outside
    every table and entry element count, and so does the own text of a container
    that also holds a block, a table or an entry (an unclosed ``<p>`` after the
    entry table on EDGAR pages): each run of it between those children is a
    block, with a line per ``<br>``.
    """
    entry_ids = {id(el) for el in entry_elements}
    candidates = soup.find_all([*_TOC_TEXT_BLOCK_TAGS, "table"])
    # Elements inside an entry or a table; elements that hold an entry or a block.
    inside: set[int] = set()
    for el in (*entry_elements, *soup.find_all("table")):
        inside.update(id(d) for d in el.descendants if isinstance(d, Tag))
    holds_entry: set[int] = set()
    for el in entry_elements:
        holds_entry.update(id(parent) for parent in el.parents)
    holds_block: set[int] = set()
    for el in candidates:
        for parent in el.parents:
            if id(parent) in holds_block:
                break
            holds_block.add(id(parent))
    # Document order of every tag, so container runs merge with the blocks in place.
    order = {id(el): index for index, el in enumerate(soup.find_all(True))}
    entry_order = sorted(order.get(id(el), -1) for el in entry_elements)
    # The order key is a float: a container run can sit between two tags.
    blocks: list[tuple[float, int, tuple[str, ...]]] = []
    position = 0
    for el in candidates:
        if id(el) in entry_ids:
            position += 1
            continue
        if id(el) in inside or id(el) in holds_entry:
            continue
        if el.name == "table":
            lines = _toc_table_to_lines(el, line_width=line_width)
        else:
            if id(el) in holds_block:
                continue
            text = _toc_visible_text(el)
            lines = [text] if text else []
        if lines:
            blocks.append((order[id(el)], position, tuple(lines)))
    containers = [
        el for el in [soup, *soup.find_all(True)]
        if id(el) not in entry_ids and id(el) not in inside and el.name != "table"
        and (el is soup or id(el) in holds_block or id(el) in holds_entry)
    ]
    for container in containers:
        for index, lines in _toc_container_runs(container, entry_ids, holds_block, holds_entry, order):
            # A run sits after the children that come before it; index is its first node's order.
            before = sum(1 for entry in entry_order if entry < index)
            blocks.append((index, before, lines))
    blocks.sort(key=lambda block: block[0])
    return tuple((position, lines) for _, position, lines in blocks)


def _toc_container_runs(
    container: Tag,
    entry_ids: set[int],
    holds_block: set[int],
    holds_entry: set[int],
    order: dict[int, int],
) -> list[tuple[float, tuple[str, ...]]]:
    """The own text of a container that holds blocks or entries: the runs of its strings and
    block-free inline children between those children, split at ``<br>``. Each run carries a
    document-order index just after the tag that precedes it."""
    runs: list[tuple[float, tuple[str, ...]]] = []
    lines: list[str] = []
    current: list[str] = []
    anchor = order.get(id(container), -1) + 0.5
    start: float | None = None

    def end_line() -> None:
        text = _normalize_toc_cell_text("".join(current))
        if text:
            lines.append(text)
        current.clear()

    def flush() -> None:
        nonlocal start
        end_line()
        if lines:
            runs.append((start if start is not None else anchor, tuple(lines)))
        lines.clear()
        start = None

    for child in container.children:
        if isinstance(child, NavigableString):
            if isinstance(child, PreformattedString):
                continue
            if start is None and str(child).strip():
                start = anchor
            current.append(str(child))
            continue
        if not isinstance(child, Tag):
            continue
        if child.name == "br":
            end_line()
            continue
        if (
            id(child) in entry_ids
            or id(child) in holds_block
            or id(child) in holds_entry
            or child.name == "table"
            or child.name in _TOC_TEXT_BLOCK_TAGS
        ):
            flush()
            last = child.find_all(True)
            anchor = order.get(id(last[-1] if last else child), -1) + 0.5
            continue
        if start is None and child.get_text().strip():
            start = anchor
        inline = "".join(
            "\n" if isinstance(node, Tag) and node.name == "br" else str(node)
            for node in child.descendants
            if (isinstance(node, Tag) and node.name == "br")
            or (isinstance(node, NavigableString) and not isinstance(node, PreformattedString))
        )
        for part_index, part in enumerate(inline.split("\n")):
            if part_index:
                end_line()
            current.append(part)
    flush()
    return runs


def _toc_heads_a_list(text: str, following: tuple[str, ...] | list[str]) -> bool:
    """A list heading whose next printed line is a listed item that is not itself a heading."""
    if _TOC_LIST_HEADING_RE.fullmatch(_TOC_ITEM_LEAD_RE.sub("", text)) is None:
        return False
    for line in following:
        nxt = line.strip()
        if not nxt or _toc_extra_is_furniture(nxt):
            continue
        return _toc_is_list_line(nxt) and _TOC_LIST_HEADING_RE.fullmatch(_TOC_ITEM_LEAD_RE.sub("", nxt)) is None
    return False


def _select_toc_extras(
    candidates: tuple[tuple[int, tuple[str, ...]], ...],
    drop_keys: frozenset[str] = frozenset(),
) -> list[tuple[int, list[str]]]:
    """The printed extras among the candidate blocks.

    Furniture lines and lines whose repeat key is in drop_keys are left out, and so
    is a bare agreement title that is the first or last extra on the page. A filing
    legend, a paragraph of prose or an agreement preamble after the first entry
    element ends the extras of the page (the lines after a legend continue it), and
    before the first entry element a block counts only from the first one that opens
    with an ARTICLE or Section heading.
    """
    extras: list[tuple[int, list[str]]] = []
    leading_open = False
    in_legend = False
    under_heading = False
    for position, block_lines in candidates:
        lines: list[str] = []
        for index, line in enumerate(block_lines):
            text = line.strip()
            if not text or _toc_extra_is_furniture(text):
                continue
            # An ARTICLE/Section heading and the all-caps lines wrapped under it are never running
            # repeats, nor is a list heading printed over listed items (a list continued on the next page).
            protected = (
                _TOC_ENTRY_START_RE.match(text) is not None
                or (under_heading and _toc_is_heading_continuation(text))
                or _toc_heads_a_list(text, block_lines[index + 1 :])
            )
            under_heading = protected
            if not protected and toc_repeat_key(line) in drop_keys:
                continue
            lines.append(line)
        if not lines:
            continue
        if position == 0 and not leading_open:
            # Before the first entry element the extras open at the first ARTICLE/Section heading,
            # numbered entry row, list heading or listed exhibit, not at a cover title or party line.
            start = next((i for i, line in enumerate(lines) if _toc_opens_leading(line.strip())), None)
            if start is None:
                continue
            lines = lines[start:]
            leading_open = True
        kept: list[str] = []
        stop = False
        for line in lines:
            text = line.strip()
            listed = _toc_is_list_line(text)
            if in_legend:
                # The lines after a legend continue it, up to the next listed item or list heading
                # ("The following Exhibits have been omitted:" and the list under it).
                if not listed:
                    continue
                in_legend = False
            if not listed and _toc_is_legend(text):
                in_legend = True
                continue
            if not listed and _toc_is_prose(text):
                if position == 0:
                    continue
                stop = True
                break
            kept.append(line)
            if _TOC_FILING_LEGEND_RE.search(text) is not None:
                # An item that carries a filing note ("Exhibit A - ... Omitted pursuant to Item 601").
                in_legend = True
        if kept:
            extras.append((position, kept))
        if stop:
            break
    # One bare title at either end of the page's extras is a running header or footer.
    flat = [line for _, block in extras for line in block]
    for end, neighbor in ((0, 1), (-1, -2)):
        if not extras:
            break
        line = extras[end][1][end].strip()
        beside = flat[neighbor].strip() if len(flat) > 1 else ""
        if end == -1 and _TOC_LIST_HEADING_RE.fullmatch(_TOC_ITEM_LEAD_RE.sub("", beside)) is not None:
            # The only item under a list heading ("ANCILLARY DOCUMENTS" / "... Agreement Proposal Letter").
            continue
        if _toc_is_bare_title(line) or (
            _toc_is_labeled_title(line) and _TOC_TRAILING_LIST_LABEL_RE.search(beside) is None
        ):
            del extras[end][1][end]
            if not extras[end][1]:
                del extras[end]
            flat = [line for _, block in extras for line in block]
    return extras


def _merge_toc_entries_and_extras(
    entries: list[list[str]],
    extras: list[tuple[int, list[str]]],
    *,
    separate_entries: bool,
) -> list[str]:
    """Entry lines and printed extras in document order.

    A "Page" or "TABLE OF CONTENTS" label that opens the first entry lines stays the
    page's first line, ahead of the extras printed before the entries, so the edge pass
    still reads it as the page's column header."""
    merged: list[str] = []
    extra_index = 0
    if entries and extras and extras[0][0] == 0:
        first = entries[0]
        lead = 0
        while lead < len(first) and (
            _TOC_LABEL_RE.fullmatch(first[lead].strip()) is not None
            or _TOC_COLUMN_HEADER_RE.fullmatch(first[lead].strip()) is not None
        ) and first[lead].strip():
            lead += 1
        if lead:
            merged.extend(first[:lead])
            entries = [first[lead:], *entries[1:]]
    for entry_index, lines in enumerate(entries + [[]]):
        while extra_index < len(extras) and extras[extra_index][0] <= entry_index:
            merged.extend(extras[extra_index][1])
            extra_index += 1
        if entry_index == len(entries):
            break
        if separate_entries and entry_index and lines:
            merged.append("")
        merged.extend(lines)
    return merged


def _wrap_toc_long_lines(text: str, *, line_width: int) -> str:
    import textwrap

    wrapped: list[str] = []
    for line in text.splitlines():
        item_splits = re.split(
            r"\s+(?=(?:Exhibit|Schedule)\s+[A-Z0-9])",
            line,
            flags=re.IGNORECASE,
        )
        if len(item_splits) >= 3:
            for item in item_splits:
                wrapped.extend(
                    textwrap.wrap(
                        item,
                        width=line_width,
                        subsequent_indent="    ",
                        break_long_words=False,
                        break_on_hyphens=False,
                    )
                )
            continue
        if len(line) <= line_width:
            wrapped.append(line)
            continue
        if len(line) <= 180 and re.search(
            r"\s(?:\d+|[ivxlcdm]+)$", line, flags=re.IGNORECASE
        ):
            wrapped.append(line)
            continue
        wrapped.extend(
            textwrap.wrap(
                line,
                width=line_width,
                subsequent_indent="    ",
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
    return "\n".join(wrapped)


@dataclass(frozen=True)
class _TocPage:
    """A TOC page parsed once: its entries and the candidate blocks around them,
    or, for a page without entries, its finished text."""

    entries: tuple[tuple[str, ...], ...]
    separate_entries: bool
    heading_blocks: tuple[str, ...]
    candidates: tuple[tuple[int, tuple[str, ...]], ...]
    text: str | None


@functools.lru_cache(maxsize=128)
def _parse_toc_page(raw_html: str, line_width: int) -> _TocPage:
    soup = BeautifulSoup(raw_html, "html.parser")
    _remove_toc_nonvisible_nodes(soup)

    positioned_rows = _positioned_toc_rows(soup, line_width=line_width)
    if any(lines for _, lines in positioned_rows):
        return _TocPage(
            entries=tuple(tuple(lines) for _, lines in positioned_rows),
            separate_entries=False,
            heading_blocks=tuple(_toc_heading_blocks(soup)),
            candidates=_toc_candidate_blocks(soup, [row for row, _ in positioned_rows], line_width=line_width),
            text=None,
        )

    content_tables = _content_toc_tables(soup, line_width=line_width)
    if content_tables:
        return _TocPage(
            entries=tuple(tuple(lines) for _, lines in content_tables),
            separate_entries=True,
            heading_blocks=tuple(_toc_heading_blocks(soup)),
            candidates=_toc_candidate_blocks(soup, [table for table, _ in content_tables], line_width=line_width),
            text=None,
        )

    return _TocPage(entries=(), separate_entries=False, heading_blocks=(), candidates=(),
                    text=_toc_fallback_text(soup, line_width=line_width))


def toc_page_extra_lines(raw_html: str, *, line_width: int = 120) -> list[str]:
    """The printed extras format_toc_html_like_screen would add to this TOC page."""
    page = _parse_toc_page(raw_html, line_width)
    return [line for _, lines in _select_toc_extras(page.candidates) for line in lines]


def repeated_toc_extra_keys(raw_pages: list[str]) -> frozenset[str]:
    """Keys of extras printed on two or more TOC pages: running headers and footers."""
    counts: dict[str, int] = {}
    for raw_html in raw_pages:
        for key in {toc_repeat_key(line) for line in toc_page_extra_lines(raw_html)}:
            counts[key] = counts.get(key, 0) + 1
    return frozenset(key for key, count in counts.items() if count >= 2 and key)


_RAW_BLOCK_TAG_RE = re.compile(
    r"<\s*/?\s*(?:p|div|br|tr|td|th|table|li|h[1-6]|center|blockquote|pre|dt|dd|hr)\b[^>]*>", re.IGNORECASE
)
_RAW_SCRIPT_RE = re.compile(r"(?is)<(script|style)\b.*?</\1\s*>|<!--.*?-->")
_RAW_TAG_RE = re.compile(r"<[^>]+>")
# Document names: a trailing extra that names a document is a list item, not a footer.
_TOC_DOCUMENT_WORD_RE = re.compile(
    r"\b(?:agreements?|forms?|certificates?|schedules?|exhibits?|annex(?:es|ure)?|letters?|plans?|deeds?|notes?"
    r"|consents?|opinions?|bylaws|charter|articles|policy|instrument|guarant(?:y|ee)|lease|license|statement)\b",
    re.IGNORECASE,
)
_RAW_EDGE_LINES = 6


def _raw_edge_lines(raw_html: str) -> frozenset[str]:
    """The first and last few printed lines of a raw HTML page, each squashed to letters and digits."""
    text = _RAW_TAG_RE.sub("", _RAW_BLOCK_TAG_RE.sub("\n", _RAW_SCRIPT_RE.sub("", raw_html)))
    lines = [_squash_edge_line(html_lib.unescape(line)) for line in text.split("\n")]
    lines = [line for line in lines if line]
    return frozenset([*lines[:_RAW_EDGE_LINES], *lines[-_RAW_EDGE_LINES:]])


def _squash_edge_line(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def edge_footer_toc_keys(toc_raw_pages: list[str], other_raw_pages: list[str]) -> frozenset[str]:
    """Keys of the trailing extras of a TOC page (not listed, not naming a document) that the
    agreement prints as a whole line at the top or bottom edge of at least half its pages: a
    firm footer ("Gilbert + Tobin"). An article title or index heading that also starts a few
    body pages is not one."""
    candidates: dict[str, str] = {}
    for raw_html in toc_raw_pages:
        for line in reversed(toc_page_extra_lines(raw_html)[-4:]):
            text = re.sub(r"\s+", " ", line).strip()
            if (
                _toc_is_list_line(text)
                or _TOC_DOCUMENT_WORD_RE.search(text) is not None
                or not 4 <= len(text) <= 60
            ):
                break
            candidates[text.casefold()] = toc_repeat_key(line)
    if not candidates:
        return frozenset()
    edges = [_raw_edge_lines(raw_html) for raw_html in [*toc_raw_pages, *other_raw_pages]]
    needed = max(3, (len(edges) + 1) // 2)
    keys = set()
    for folded, key in candidates.items():
        squashed = _squash_edge_line(folded)
        if squashed and sum(1 for lines in edges if squashed in lines) >= needed:
            keys.add(key)
    return frozenset(keys)


def format_toc_html_like_screen(
    raw_html: str, *, line_width: int = 120, drop_keys: frozenset[str] = frozenset()
) -> str:
    page = _parse_toc_page(raw_html, line_width)
    if page.text is not None:
        return page.text
    lines = _merge_toc_entries_and_extras(
        [list(lines) for lines in page.entries],
        _select_toc_extras(page.candidates, drop_keys),
        separate_entries=page.separate_entries,
    )
    blocks = [*page.heading_blocks, "\n".join(lines)]
    return _wrap_toc_long_lines("\n\n".join(blocks).strip(), line_width=line_width)


def _toc_fallback_text(soup: BeautifulSoup, *, line_width: int) -> str:
    blocks: list[str] = []
    for child in (soup.body or soup).find_all(recursive=False):
        if child.name == "table":
            table_lines = _toc_table_to_lines(child, line_width=line_width)
            if table_lines:
                blocks.append("\n".join(table_lines))
            continue
        if child.find("table"):
            for descendant in child.find_all(["div", "p", "table"], recursive=False):
                if descendant.name == "table":
                    table_lines = _toc_table_to_lines(descendant, line_width=line_width)
                    if table_lines:
                        blocks.append("\n".join(table_lines))
                else:
                    text = _toc_visible_text(descendant)
                    if text:
                        _append_toc_text_block(blocks, text)
            continue
        text = _toc_visible_text(child)
        if text:
            _append_toc_text_block(blocks, text)

    if not blocks:
        text = soup.get_text(separator="\n", strip=False)
        text = "\n".join(_normalize_toc_cell_text(line) for line in text.splitlines())
        return _wrap_toc_long_lines(
            re.sub(r"\n{3,}", "\n\n", text).strip(),
            line_width=line_width,
        )

    return _wrap_toc_long_lines("\n\n".join(blocks).strip(), line_width=line_width)
