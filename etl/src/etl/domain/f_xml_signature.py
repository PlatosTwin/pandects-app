# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
"""Format signature pages the way a browser shows them."""

import re
import unicodedata

from bs4 import BeautifulSoup
from bs4.element import NavigableString, PageElement, PreformattedString, Tag

from etl.domain.f_xml_toc import (
    _normalize_toc_cell_text,  # pyright: ignore[reportPrivateUsage]
    _remove_toc_nonvisible_nodes,  # pyright: ignore[reportPrivateUsage]
    _strip_xml_invalid_control_chars,  # pyright: ignore[reportPrivateUsage]
    _table_row_cells,  # pyright: ignore[reportPrivateUsage]
)


SIGNATURE_FIELD_LABEL_RE = re.compile(r"^(?P<label>By|Name|Title|Its):?$", re.IGNORECASE)
# Joins a label cell printed without a colon ("By" | "/s/ Jane Doe") to its value
# cell, so the row still reads as a field; it is served as a space.
_SIGNATURE_LABEL_CELL_JOIN = "\ue000"
SIGNATURE_FIELD_WITH_VALUE_RE = re.compile(
    r"^(?P<label>By|Name|Title|Its)(?P<sep>:\s*|\ue000)(?P<value>.+)$",
    re.IGNORECASE,
)
SIGNATURE_FIELD_NON_VALUE_RE = re.compile(
    (
        r"^(?:\[|\(|signature page\b|address:|facsimile:|email:|attention:|ein:|"
        r"aggregate\b|name in which\b|you must\b)"
    ),
    re.IGNORECASE,
)
SIGNATURE_VALUE_RE = re.compile(r"^(?:/s/|s/|_+)", re.IGNORECASE)
SIGNATURE_ENTITY_SUFFIX_RE = re.compile(
    (
        r"\b(?:INC\.?|INCORPORATED|CORP\.?|CORPORATION|LLC|L\.L\.C\.|LTD\.?|"
        r"LIMITED|COMPANY|CO\.|LP|L\.P\.|PTE\.?\s+LTD\.?|AG|S\.A\.|PLC|"
        r"HOLDINGS?)\.?,?$"
    ),
    re.IGNORECASE,
)
SIGNATURE_HTML_STRUCTURAL_TAGS = {"div", "p", "table", "tr", "td", "th"}
# Inline elements: EDGAR writes small caps as "I<small>N</small> W<small>ITNESS</small>"
# and splits words across font runs ("Na<font>me:</font>"), so an inline boundary
# between two letters is no word gap.
SIGNATURE_HTML_INLINE_TAGS = {
    "a", "abbr", "b", "big", "cite", "code", "del", "em", "font", "i", "ins",
    "kbd", "mark", "q", "s", "samp", "small", "span", "strike", "strong", "sub",
    "sup", "tt", "u", "var",
}
# An inline element styled to take its own room ("padding-right:107pt",
# "display:inline-block;width:36pt") is laid out like a separate cell. "float: none"
# and "display: inline" leave the element in the text flow.
SIGNATURE_HTML_SPACED_STYLE_RE = re.compile(
    (
        r"(?:^|;)\s*(?:padding|margin|width|position|float\s*:\s*(?:left|right)|"
        r"display\s*:\s*(?:block|inline-block|table|flex))"
    ),
    re.IGNORECASE,
)
# An entity name in caps ("CAMERON CAPITAL CORPORATION", "ACME PARTNERS, INC., as
# general partner ...") opens a signer block, so it is no field's value.
SIGNATURE_ENTITY_TOKEN_RE = re.compile(
    (
        r"(?<!\bTHE )\b(?:INC|INCORPORATED|CORP|CORPORATION|LLC|L\.L\.C|LTD|LIMITED|COMPANY|"
        r"LP|L\.P|LLP|L\.L\.P|PLC|N\.V|B\.V|S\.A|GMBH|HOLDINGS)(?![\w-])\.?"
    )
)
SIGNATURE_SENTENCE_MIN_WORDS = 12
# A value that opens with an office ("Executive Vice President, ...", "GENERAL
# PARTNER OF ACME HOLDINGS LP") is a title, not a sentence or an entity.
SIGNATURE_TITLE_LEAD_RE = re.compile(
    (
        r"^(?:(?:senior|executive|group|first|second)\s+)*(?:vice\s+)?"
        r"(?:president|chief\b|ceo\b|cfo\b|coo\b|manager\b|"
        r"managing\s+(?:member|director|partner)|general\s+partner|general\s+counsel|"
        r"sole\s+member|member\b|director\b|secretary|treasurer|trustee|authori[sz]ed\b|"
        r"attorney|chairman|chair\b|officer|partner\b|principal\b|controller)(?![\w'’])"
    ),
    re.IGNORECASE,
)
# "in his capacity as ...", "solely in its capacity as ...", "as Sellers' Representative".
SIGNATURE_CAPACITY_LEAD_RE = re.compile(
    r"^(?:(?:solely\s+)?in\s+(?:his|her|its|their)\s+capacity|as\s)",
    re.IGNORECASE,
)
# "ACME FUND GP, LLC, ITS GENERAL PARTNER": an intermediate signer is a By: value.
SIGNATURE_INTERMEDIATE_SIGNER_RE = re.compile(
    (
        r"\b(?:its|as)\s+(?:sole\s+|general\s+|managing\s+)?"
        r"(?:general\s+partner|manager|managing\s+member|sole\s+member|member|trustee|attorney)"
    ),
    re.IGNORECASE,
)
# A party-role header ("PURCHASER:", "SELLERS:") or a bare page number ("51").
SIGNATURE_NON_FIELD_VALUE_RE = re.compile(r"[A-Z][A-Z'’&,. ()-]{1,40}:|\d{1,3}")
_SIGNATURE_SOFT_BREAK = "\x00"
# A soft break between two printed characters (whitespace on either side already
# makes the gap).
_SIGNATURE_INLINE_JOIN_RE = re.compile(r"(?<=(\S))\x00+(?=(\S))")
_SIGNATURE_CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯豈-﫿]")


def _signature_letters_join(left: str, right: str) -> str:
    """Join two letters of the same script; keep the gap at a Latin/CJK change."""
    left_cjk = _SIGNATURE_CJK_RE.match(left) is not None
    right_cjk = _SIGNATURE_CJK_RE.match(right) is not None
    return "" if left_cjk == right_cjk else _SIGNATURE_SOFT_BREAK


def _signature_inline_join(match: re.Match[str]) -> str:
    """Join text across an inline-element boundary the way a browser renders it.

    An inline boundary adds no space: "/<small>S</small>/" reads "/S/",
    "BRISTOL<font>-MYERS</font>" reads "BRISTOL-MYERS", "STOCKHOLDERS<font>’</font>"
    reads "STOCKHOLDERS’", "10.<font>9</font>" reads "10.9". Letters in any script
    ("Fran<font>çois</font>") join, except at a Latin/CJK change. Punctuation joins
    its neighbor, except that a label's colon keeps its gap ("Name:<font>Jane
    Doe</font>") and an underscore blank stays apart from the word beside it
    ("DiModica<u>____</u>"). A digit beside a letter or digit keeps the gap, and so
    does a conformed "/s/" before the signer's name ("/s/<u>Jane Doe</u>"), which the
    page text prints as "/s/ Jane Doe".
    """
    left, right = match.group(1), match.group(2)
    if left == "/" and right.isalpha():
        before = match.string[max(match.start(1) - 12, 0):match.start(1) + 1].replace(_SIGNATURE_SOFT_BREAK, "")
        if before[-3:].lower() == "/s/" and not before[-4:-3].isalnum():
            return _SIGNATURE_SOFT_BREAK
    if left.isalpha() and right.isalpha():
        return _signature_letters_join(left, right)
    if left == ":":
        return _SIGNATURE_SOFT_BREAK
    if (left == "_" and right.isalnum()) or (right == "_" and left.isalnum()):
        return _SIGNATURE_SOFT_BREAK
    if unicodedata.category(left)[0] in "PS" or unicodedata.category(right)[0] in "PS":
        return ""
    return _SIGNATURE_SOFT_BREAK


# EDGAR navigation links such as <a href="#toc">BACK</a> at the top of a page.
SIGNATURE_HTML_NAV_LINK_TEXT_RE = re.compile(r"(?:back|return\s+to\s+top)", re.IGNORECASE)


def _signature_is_inline(tag: Tag) -> bool:
    if tag.name not in SIGNATURE_HTML_INLINE_TAGS:
        return False
    return SIGNATURE_HTML_SPACED_STYLE_RE.search(str(tag.get("style") or "")) is None


def _signature_raw_text(node: PageElement, parts: list[str]) -> None:
    """Append a node's text, with a gap around block elements and line breaks
    and a soft break around inline elements."""
    if isinstance(node, NavigableString):
        # Comments, doctypes, CDATA and processing instructions are not visible.
        if not isinstance(node, PreformattedString):
            parts.append(str(node))
        return
    if not isinstance(node, Tag):
        return
    boundary = _SIGNATURE_SOFT_BREAK if _signature_is_inline(node) else " "
    parts.append(boundary)
    for child in node.children:
        _signature_raw_text(child, parts)
    parts.append(boundary)


def _signature_nodes_text(nodes: list[PageElement]) -> str:
    """Visible text of nodes; a soft break between letters joins them and is a space elsewhere."""
    parts: list[str] = []
    for node in nodes:
        _signature_raw_text(node, parts)
    text = _SIGNATURE_INLINE_JOIN_RE.sub(_signature_inline_join, "".join(parts))
    return _normalize_toc_cell_text(text.replace(_SIGNATURE_SOFT_BREAK, " "))


def _signature_visible_text(tag: Tag) -> str:
    return _signature_nodes_text([tag])


def _signature_text_lines(text: str) -> list[str]:
    text = _strip_xml_invalid_control_chars(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200B\u200C\u200D\u200E\u200F\u202A-\u202E\u2060\uFEFF]", "", text)
    return [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.splitlines()]


def _normalize_signature_punctuation_spacing(text: str) -> str:
    text = re.sub(r"[^\S\r\n]+([,.;:)\]])", r"\1", text)
    return re.sub(r"([(\[])[^\S\r\n]+", r"\1", text)


def _signature_table_row_text(tr: Tag, table: Tag) -> str | None:
    cells = _table_row_cells(tr, table)
    if not cells:
        return None

    parts = [_signature_visible_text(cell) for cell in cells]
    parts = [part for part in parts if part]
    if not parts:
        return ""

    # A label cell ("By", "Name:") keeps its printed case and colon. One printed
    # without a colon is joined so the row still reads as a field.
    label_match = SIGNATURE_FIELD_LABEL_RE.fullmatch(parts[0])
    if label_match is not None and len(parts) > 1 and not parts[0].endswith(":"):
        return f"{parts[0]}{_SIGNATURE_LABEL_CELL_JOIN}{' '.join(parts[1:])}"
    return " ".join(parts)


def _signature_table_to_lines(table: Tag) -> list[str]:
    lines: list[str] = []
    for tr in table.find_all("tr"):
        row_text = _signature_table_row_text(tr, table)
        if row_text is None:
            continue
        lines.append(row_text)
    return lines


def _signature_html_blocks(node: Tag) -> list[str]:
    """Text blocks of a node, in order.

    Loose text and inline elements that sit directly in a container next to its
    tables or paragraphs form a block of their own. EDGAR pages often leave a
    <p> unclosed before a <table>, so html.parser nests the table inside the
    paragraph, and the opening "IN WITNESS WHEREOF" sentence is loose text in
    that <p>.
    """
    blocks: list[str] = []
    inline_run: list[PageElement] = []

    def flush_inline_run() -> None:
        if inline_run:
            text = _signature_nodes_text(inline_run)
            if text:
                blocks.append(text)
            inline_run.clear()

    for child in node.children:
        if not isinstance(child, Tag):
            if isinstance(child, NavigableString) and not isinstance(child, PreformattedString):
                inline_run.append(child)
            continue

        if child.name == "table":
            flush_inline_run()
            table_lines = _signature_table_to_lines(child)
            if table_lines:
                blocks.append("\n".join(table_lines))
            continue

        has_structural_children = any(
            grandchild.name in SIGNATURE_HTML_STRUCTURAL_TAGS
            for grandchild in child.find_all(recursive=False)
        )
        if _signature_is_inline(child) and not has_structural_children:
            inline_run.append(child)
            continue

        flush_inline_run()
        if has_structural_children:
            blocks.extend(_signature_html_blocks(child))
            continue

        text = _signature_visible_text(child)
        if text:
            blocks.append(text)
    flush_inline_run()
    return blocks


def _remove_signature_nav_links(soup: BeautifulSoup) -> None:
    """Drop internal navigation links whose only text is BACK, Back or Return to top."""
    for link in list(soup.find_all("a")):
        if link.decomposed:
            continue
        href = str(link.get("href") or "").strip()
        if not href.startswith("#"):
            continue
        text = _normalize_toc_cell_text(link.get_text(separator=" ", strip=False))
        if SIGNATURE_HTML_NAV_LINK_TEXT_RE.fullmatch(text):
            link.decompose()


def format_signature_html_like_screen(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")
    _remove_toc_nonvisible_nodes(soup)
    _remove_signature_nav_links(soup)

    blocks = _signature_html_blocks(soup.body or soup)
    if not blocks:
        text = soup.get_text(separator="\n", strip=False)
        text = "\n".join(_normalize_toc_cell_text(line) for line in text.splitlines())
        normalized_text = _normalize_signature_punctuation_spacing(
            re.sub(r"\n{3,}", "\n\n", text).strip()
        )
        return format_signature_text_like_screen(normalized_text)

    normalized_blocks = _normalize_signature_punctuation_spacing(
        "\n\n".join(blocks).strip()
    )
    return format_signature_text_like_screen(normalized_blocks)


def _looks_like_signature_entity_fragment(line: str) -> bool:
    if (
        not line
        or SIGNATURE_FIELD_LABEL_RE.fullmatch(line)
        or SIGNATURE_FIELD_WITH_VALUE_RE.match(line)
    ):
        return False
    letters = [ch for ch in line if ch.isalpha()]
    if not letters:
        return False
    uppercase_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
    return uppercase_ratio >= 0.65


def _should_join_signature_entity_lines(left: str, right: str) -> bool:
    if not _looks_like_signature_entity_fragment(left):
        return False
    if not _looks_like_signature_entity_fragment(right):
        return False
    if SIGNATURE_ENTITY_SUFFIX_RE.search(left):
        return False
    return bool(SIGNATURE_ENTITY_SUFFIX_RE.search(right))


def _signature_starts_entity(line: str) -> bool:
    """True for a line that opens with an entity name in caps."""
    # An office lead is a title only with "of" or "for" ("GENERAL PARTNER OF ACME LP");
    # "PRINCIPAL FINANCIAL GROUP, INC." is an entity.
    if SIGNATURE_TITLE_LEAD_RE.match(line) and re.search(r"\b(?:of|for)\b", line, re.IGNORECASE):
        return False
    words = line.split()
    head = " ".join(words[:8])
    letters = [ch for ch in head if ch.isalpha()]
    if len(letters) < 4:
        return False
    if sum(1 for ch in letters if ch.isupper()) / len(letters) < 0.8:
        return False
    return SIGNATURE_ENTITY_TOKEN_RE.search(head) is not None


def _signature_looks_like_sentence(line: str) -> bool:
    if re.match(r"in\s+witness\b", line, re.IGNORECASE):
        return True
    if (
        line[:1].islower()
        or SIGNATURE_CAPACITY_LEAD_RE.match(line)
        or SIGNATURE_TITLE_LEAD_RE.match(line)
    ):
        return False
    words = line.split()
    if len(words) < SIGNATURE_SENTENCE_MIN_WORDS:
        return False
    return sum(1 for word in words if word[:1].islower()) >= 4


def _is_signature_by_label(line: str) -> bool:
    match = SIGNATURE_FIELD_LABEL_RE.fullmatch(line) or SIGNATURE_FIELD_WITH_VALUE_RE.match(line)
    return bool(match) and match.group("label").lower() == "by"


def _signature_next_line(lines: list[str], start_index: int) -> tuple[str, int] | None:
    """The next non-empty line, unless it is a bare label or a known non-value."""
    index = start_index
    while index < len(lines) and not lines[index]:
        index += 1
    if index >= len(lines):
        return None

    value = lines[index]
    if (
        not value
        or SIGNATURE_FIELD_LABEL_RE.fullmatch(value)
        or SIGNATURE_FIELD_NON_VALUE_RE.search(value)
    ):
        return None
    return value, index


def _signature_line_starts_next_block(
    lines: list[str], index: int, label: str | None
) -> bool:
    """True when lines[index] is not the value of an empty field label.

    That is another field with its value, a party-role header, a page number,
    a sentence, or an entity name in caps that starts the next signer block.
    """
    value = lines[index]
    if (
        SIGNATURE_FIELD_WITH_VALUE_RE.match(value)
        or SIGNATURE_NON_FIELD_VALUE_RE.fullmatch(value)
        or _signature_looks_like_sentence(value)
    ):
        return True
    if not _signature_starts_entity(value):
        return False
    if label is None or label.lower() != "by":
        return True
    # "By:" may name an intermediate signer ("By: ACME GP LLC, its general
    # partner"), unless the entity is followed by its own "By:" line.
    if SIGNATURE_INTERMEDIATE_SIGNER_RE.search(value):
        return False
    next_index = index + 1
    while next_index < len(lines) and not lines[next_index]:
        next_index += 1
    return next_index < len(lines) and _is_signature_by_label(lines[next_index])


def _signature_continuation_value(
    lines: list[str], start_index: int, label: str | None = None
) -> tuple[str, int] | None:
    """The value on the next non-empty line for an empty field label, or None."""
    candidate = _signature_next_line(lines, start_index)
    if candidate is None or _signature_line_starts_next_block(lines, candidate[1], label):
        return None
    return candidate


def format_signature_text_like_screen(text: str) -> str:
    lines = _signature_text_lines(text)
    formatted: list[str] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        if not line:
            if formatted and formatted[-1]:
                formatted.append("")
            index += 1
            continue

        if (
            index + 1 < len(lines)
            and _should_join_signature_entity_lines(line, lines[index + 1])
        ):
            line = f"{line} {lines[index + 1]}"
            index += 1

        # Labels keep their printed case and colon: the source's "By", "by:" or
        # "NAME:" is served as printed, never normalized to "By:" / "Name:".
        label_match = SIGNATURE_FIELD_LABEL_RE.fullmatch(line)
        if label_match:
            label = line
            candidate = _signature_next_line(lines, index + 1)
            if candidate is not None:
                value, value_index = candidate
                if _signature_line_starts_next_block(
                    lines, value_index, label_match.group("label")
                ):
                    # The field is empty; the next line opens something else.
                    formatted.append(label)
                    index += 1
                    continue
                formatted.append(f"{label} {value}")
                index = value_index + 1
                continue

        field_value_match = SIGNATURE_FIELD_WITH_VALUE_RE.match(line)
        if field_value_match:
            label = field_value_match.group("label")
            if field_value_match.group("sep").startswith(":"):
                label += ":"
            formatted.append(f"{label} {field_value_match.group('value').strip()}")
            index += 1
            continue

        if line.lower() == "by":
            continuation = _signature_continuation_value(lines, index + 1, "by")
            if continuation is not None:
                value, value_index = continuation
                if SIGNATURE_VALUE_RE.search(value):
                    formatted.append(f"{line} {value}")
                    index = value_index + 1
                    continue

        formatted.append(line)
        index += 1

    text = "\n".join(formatted).replace(_SIGNATURE_LABEL_CELL_JOIN, " ")
    return re.sub(r"\n{3,}", "\n\n", text).strip()
