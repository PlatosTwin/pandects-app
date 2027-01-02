# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false
import re
from bisect import bisect_right
import xml.dom.minidom
import xml.etree.ElementTree as ET
import uuid
from dataclasses import dataclass
from typing import Any
from datetime import date
from xml.parsers.expat import ExpatError

from etl.domain.edgar_sgml import strip_edgar_sgml
from etl.domain.f_xml_signature import (
    format_signature_html_like_screen,
    format_signature_text_like_screen,
)
from etl.domain.f_xml_toc import (
    _strip_xml_invalid_control_chars,  # pyright: ignore[reportPrivateUsage]
    edge_footer_toc_keys,
    format_toc_html_like_screen,
    leading_toc_tail_lines,
    repeated_toc_extra_keys,
)
from etl.domain.g_sections import clean_article_title
from etl.domain.g_sections import clean_section_title
from etl.domain.heading_titles import article_title_number
from etl.domain.heading_titles import normalize_glued_article_title
from etl.domain.heading_titles import normalize_glued_section_title
from etl.domain.inline_tag_splits import InlineSplitEvidence
from etl.domain.page_furniture import (
    RawEdgePage,
    strip_nonbody_page_furniture,
    strip_page_furniture,
    strip_raw_edge_furniture,
)
from etl.domain.page_joins import JoinPage, join_across_pages
from etl.domain.raw_block_joins import join_raw_block_splits
from etl.domain.raw_spaces import agreement_printed_words, heading_id_titles, restore_page_text
from etl.domain.txt_underlines import strip_inline_underlines


@dataclass
class XMLData:
    """Data structure for XML output."""

    agreement_uuid: str
    xml: str
    version: int


@dataclass
class XMLGenerationFailure:
    """A recoverable XML generation error for one agreement."""

    agreement_uuid: str
    error: str


def get_uuid(x: str) -> str:
    """Generate a UUID5 hash from the input string."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, x))


def make_section_uuid(
    agreement_uuid: str,
    article_title_normed: str | None,
    section_title_normed: str | None,
    article_order: int | None,
    section_order: int | None,
) -> str:
    parts = [
        agreement_uuid,
        article_title_normed or "",
        section_title_normed or "",
        str(-1 if article_order is None else article_order),
        str(-1 if section_order is None else section_order),
    ]
    return get_uuid("\x1f".join(parts))


def add_metadata_nodes(
    root: ET.Element,
    agreement_uuid: str,
    filing_date: date,
    url: str,
    source_format: str,
) -> ET.Element:
    metadata = ET.SubElement(root, "metadata")
    ET.SubElement(metadata, "agreementUuid").text = agreement_uuid
    ET.SubElement(metadata, "filingDate").text = filing_date.strftime("%Y-%m-%d")
    ET.SubElement(metadata, "url").text = url
    ET.SubElement(metadata, "sourceFormat").text = source_format
    return metadata


# Case-sensitive, so it matches only the lowercase tags that tagging writes.
# xml_tag_repairs.SECTION_TAG_RE and xml_hard_rules.TAGGED_SECTION_TAG_RE
# match the same tag but ignore case.
SECTION_TAG_RE = re.compile(r"<section>(.*?)</section>", re.DOTALL)
# A heading whose own number is three or more levels deep ("11.1.4 Escrow",
# "Section 2.3.1."), anchored at the start of the title so a section that only
# mentions one ("Section 11.11. Disbursements from Section 11.1.4 Escrow
# Account") keeps its tag.
SUBSECTION_NUMBER_RE = re.compile(
    r"^\s*(?:(?:Section|SECTION|section|Sec\.|SEC\.|§)\s*)?\d+\.\d+\.\d+(?:\.\d+)*(?!\d)"
)
INLINE_MARKER_RE = re.compile(r"(<pageUUID>.*?</pageUUID>|<page>.*?</page>)", re.DOTALL)


def strip_subsection_section_tags(tagged_text: str) -> str:
    """
    Remove <section> tags from subsection headings like 1.2.3 or 1.2.3.4.

    Only a title that starts with such a number is unwrapped; a section title
    that merely mentions one ("Section 11.11. Disbursements from Section
    11.1.4 Escrow Account") keeps its tag.

    Args:
        tagged_text: Tagged text that may include <section> headings.

    Returns:
        Tagged text with subsection <section> tags removed.
    """

    def replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        if SUBSECTION_NUMBER_RE.match(inner):
            return inner
        return match.group(0)

    return SECTION_TAG_RE.sub(replace, tagged_text)


def _iter_line_fragments(text_block: str) -> list[str]:
    fragments: list[str] = []
    for line in text_block.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        parts = INLINE_MARKER_RE.split(stripped_line)
        for part in parts:
            if part and part.strip():
                fragments.append(part.strip())
    return fragments


# The period that ends a printed heading, left behind when the tagger closed the
# heading tag before it ("<section>7.02 Access to Information</section>." or the
# period alone on the next line, also after a page break when the heading ends a
# page). Not an ellipsis and not a decimal (".5%").
_LEADING_PAGE_MARKERS_RE = re.compile(r"(?:\s*<page>[^<]*</page>|\s*<pageUUID>[^<]*</pageUUID>)*\s*")
# The period may also be glued to the first enumerator (".(a) The Company ...")
# or to the first word (".In the event ..."), never to a digit (".5%").
_ORPHAN_HEADING_PERIOD_RE = re.compile(
    r"\.(?!\.)(?=[ \t]*(?:\n|<|$)|[ \t]+\S|\([a-zA-Z0-9]{1,4}\)\s|[A-Z][a-z])"
)

# A space the page text put before punctuation at an inline-tag boundary
# ("<u>Counterparts</u><font></font>." reads "Counterparts ."). The mark must
# follow a printed character on the same line and end a word: a space, a
# closing quote or bracket, or the end of the text comes next, so a mark that
# opens a number (" .5%", "1 ,000", "10 : 30") or a word (" .NET") stays. An
# ellipsis (" . . .") stays, and so does a mark after another mark of the set
# or at the start of a line (a lone "." enumerator), and so does a spaced mark
# between two numbers ("10 : 30", "Section 3 . 2") or after a letter-spaced
# word ("W I T N E S S E T H :").
_SPACE_BEFORE_PUNCTUATION_RE = re.compile(
    r"(?<=([^\s.,;:]))[ \t]+([.,;:])(?=\s|$|[)\]\"”’])(?![ \t]*\.)"
)
_NEXT_PRINTED_CHAR_RE = re.compile(r"\s*(\S)")
_LETTER_SPACED_TAIL_RE = re.compile(r"(?<!\S)(?:\S ){2,}\S$")


def _tighten_punctuation(match: re.Match[str]) -> str:
    start = match.start()
    if _LETTER_SPACED_TAIL_RE.search(match.string, max(start - 80, 0), start) is not None:
        return match.group(0)
    if match.group(1).isdigit():
        following = _NEXT_PRINTED_CHAR_RE.match(match.string, match.end())
        if following is not None and following.group(1).isdigit():
            return match.group(0)
    return match.group(2)


def tighten_space_before_punctuation(text: str) -> str:
    """Remove the space an inline-tag boundary left before "." "," ";" or ":"."""
    if " " not in text and "\t" not in text:
        return text
    return _SPACE_BEFORE_PUNCTUATION_RE.sub(_tighten_punctuation, text)


def _drop_orphan_heading_period(content: str) -> str:
    """Drop a lone "." that opens the text right after an article or section heading.

    A section's own text never starts with a bare period; it is the heading's
    terminator. Page markers before it stay; the rest of the content is unchanged.
    """
    if "." not in content[:400]:
        return content
    markers = _LEADING_PAGE_MARKERS_RE.match(content)
    start = markers.end() if markers is not None else 0
    if _ORPHAN_HEADING_PERIOD_RE.match(content, start) is None:
        return content
    return content[:start] + content[start + 1:].lstrip(" \t")


# The headings convert_to_xml reads, and the page markers that place them on a page.
_HEADING_TAG_RE = re.compile(r"<(article|section)>(.*?)</\1>", re.DOTALL)
_PAGE_UUID_MARKER_RE = re.compile(r"<pageUUID>(.*?)</pageUUID>", re.DOTALL)

# A definition line opens with a quoted term followed by "means", "shall mean"
# or "shall have the meaning" (A), or with two quoted terms joined by "or", or a
# quoted term and up to five more words, before that verb (B).
_DEFINITION_LINE_A_RE = re.compile(
    r'^[\u201C\u201D"]'  # opening curly or straight quote
    + r'[^"\u201C\u201D]+'  # the term itself
    + r'[\u201C\u201D"]\s+'  # closing quote + space
    + r"(?:mean|means|shall have the meaning|shall mean)\b",
    re.IGNORECASE,
)
_DEFINITION_LINE_B_RE = re.compile(
    r"""(?xi)                       # case‐insensitive, verbose
    (?:                             # two alternatives:
      [\u201C\u201D"]               #   opening curly or straight quote
      ([^"\u201C\u201D]+)           #   term1
      [\u201C\u201D"]               #   closing quote
      \s+or\s+
      [\u201C\u201D"]               #   opening quote for term2
      ([^"\u201C\u201D]+)           #   term2
      [\u201C\u201D"]               #   closing quote
      \s+
      (?:mean|means|shall\ mean|shall\ have\ the\ meaning)
    |
      [\u201C\u201D"]               #   opening quote
      ([^"\u201C\u201D]+)           #   term
      [\u201C\u201D"]               #   closing quote
      (?:\s+\S+){0,5}               #   up to 4 words
      \s+
      (?:mean|means|shall\ mean|shall\ have\ the\ meaning)
    )
    \b""",
    re.IGNORECASE | re.VERBOSE,
)
_DEFINITION_TERM_RE = re.compile(r'^[\u201C\u201D"]([^"\u201C\u201D]+)[\u201C\u201D"]')


def _add_text_node(parent: ET.Element, classified: str, text: str) -> None:
    """Add one line fragment as a <pageUUID>, <page>, <definition> or <text> child.

    ``classified`` decides the element kind; the element holds ``text`` (the same
    fragment after any rejoins that must not change its kind).
    """
    if re.fullmatch(r"<pageUUID>.*?</pageUUID>", classified, re.DOTALL):
        m_uuid = re.search(r"<pageUUID>(.*?)</pageUUID>", classified, re.DOTALL)
        pu = ET.SubElement(parent, "pageUUID")
        pu.text = m_uuid.group(1).strip() if m_uuid else classified
    elif re.fullmatch(r"<page>.*?</page>", classified, re.DOTALL):
        m_page = re.search(r"<page>(.*?)</page>", classified, re.DOTALL)
        p = ET.SubElement(parent, "page")
        p.text = m_page.group(1).strip() if m_page else classified
    elif _DEFINITION_LINE_A_RE.match(classified) or _DEFINITION_LINE_B_RE.match(classified):
        # The first quoted term, lowercased, is the definition's term.
        m_term = _DEFINITION_TERM_RE.match(text)
        term_val = m_term.group(1).lower() if m_term else ""
        d = ET.SubElement(parent, "definition", standardID="<placeholder>", term=term_val)
        d.text = text
    else:
        t = ET.SubElement(parent, "text")
        t.text = text


def _add_body_text_nodes(
    parent: ET.Element, text_block: str, inline_splits: InlineSplitEvidence | None
) -> None:
    """Add a body text block's fragments, with the punctuation tightened and split ordinals rejoined."""
    for stripped in _iter_line_fragments(text_block):
        # The element kind is decided on the text before split ordinals and
        # possessives are rejoined, so the rejoin never turns a <text> into
        # a <definition>; the element keeps the rejoined text.
        joined = stripped
        if not stripped.startswith("<page"):
            stripped = tighten_space_before_punctuation(stripped)
            joined = inline_splits.join(stripped) if inline_splits is not None else stripped
        _add_text_node(parent, stripped, joined)


def _add_text_nodes_simple(parent: ET.Element, text_block: str) -> None:
    """Add a text block's fragments as they are (front matter, contents, sig and back pages)."""
    for stripped in _iter_line_fragments(text_block):
        _add_text_node(parent, stripped, stripped)


def convert_to_xml(
    tagged_text: str,
    agreement_uuid: str,
    filing_date: date,
    url: str,
    source_format: str,
    inline_splits: InlineSplitEvidence | None = None,
    id_tagged_text: str | None = None,
) -> str:
    """
    Convert text with <article>...</article> and <section>...</section> headings
    into a proper XML hierarchy.

    Process:
    - Wraps any leading text (before the first <article>) in <recitals>/<text>/<definition>/<page> blocks
    - Wraps all <article>…</article> elements inside a top-level <body> element
    - Standalone <page>…</page> lines become <page> elements

    Args:
        tagged_text: Text containing article and section tags.
        agreement_uuid: UUID of the agreement.
        filing_date: Date of the filing.
        url: URL of the source document.
        source_format: Format of the source document.
        inline_splits: The agreement's raw body HTML; when given, ordinals and
            possessives an inline-tag boundary split ("15 th", "Broker’ s") are
            rejoined where the raw confirms it.
        id_tagged_text: The same text before whitespace-only fixes; when its
            headings line up with ``tagged_text``'s, ids hash its titles, so the
            fixes do not move served ids.

    Returns:
        XML string representation of the document.
    """
    # Find all <article> or <section> headings and their positions.
    # We infer each heading's source page UUID from the first page marker that
    # appears after the heading start in the flattened body text.
    matches = list(_HEADING_TAG_RE.finditer(tagged_text))
    id_titles = heading_id_titles(id_tagged_text, matches) if id_tagged_text is not None else None
    page_uuid_markers = [
        (m.start(), m.group(1).strip())
        for m in _PAGE_UUID_MARKER_RE.finditer(tagged_text)
        if m.group(1).strip()
    ]
    marker_positions = [marker_pos for marker_pos, _ in page_uuid_markers]

    def heading_page_uuid(heading_start: int) -> str | None:
        if not page_uuid_markers:
            return None
        # The first marker after the heading start, else the last marker.
        index = bisect_right(marker_positions, heading_start)
        return page_uuid_markers[min(index, len(page_uuid_markers) - 1)][1]

    root = ET.Element("document", uuid=agreement_uuid)

    # Add metadata
    _ = add_metadata_nodes(root, agreement_uuid, filing_date, url, source_format)

    # 1) Leading text → <frontMatter>
    first_pos = matches[0].start() if matches else len(tagged_text)
    leading = tagged_text[:first_pos].strip()
    if leading:
        rec = ET.SubElement(root, "frontMatter")
        _add_body_text_nodes(rec, leading, inline_splits)

    # 2) Create <body> wrapper and then process articles/sections into it
    body = ET.SubElement(root, "body")
    current_article = None
    article_uuid_title = ""
    used_article_uuid_titles: set[str] = set()
    section_count = 0
    article_count = 0
    previous_article_number: int | None = None

    for i, m in enumerate(matches):
        tag = m.group(1)
        raw_title = m.group(2).strip()
        title = " ".join(raw_title.split())
        # Restore the space a glued heading lost ("ARTICLE IVREPRESENTATIONS",
        # "Section 5.1Closing"); the title is otherwise the printed text.
        if tag == "article":
            title = normalize_glued_article_title(
                title,
                previous_article_number + 1 if previous_article_number is not None else None,
            )
            parsed_number = article_title_number(title)
            if parsed_number is not None:
                previous_article_number = parsed_number
        else:
            title = normalize_glued_section_title(title)
        # Ids hash the titles as they were before the punctuation is tightened
        # and split ordinals and possessives are rejoined (and before the
        # raw-backed space fixes), so none of these fixes moves served ids.
        uuid_title = title if id_titles is None else id_titles[i]
        title = tighten_space_before_punctuation(title)
        if inline_splits is not None:
            title = inline_splits.join(title)
        source_page_uuid = heading_page_uuid(m.start())

        _, end = m.span()
        next_start = matches[i + 1].start() if i + 1 < len(matches) else len(tagged_text)
        content = _drop_orphan_heading_period(tagged_text[end:next_start].strip())

        if tag == "article":
            article_count += 1
            article_title_normed = clean_article_title(title)
            article_uuid_title = uuid_title
            # A second article with the same heading adds its order, so each has its own id.
            article_uuid = get_uuid(
                "\x1f".join([agreement_uuid, uuid_title, str(article_count)])
                if uuid_title in used_article_uuid_titles
                else agreement_uuid + uuid_title
            )
            used_article_uuid_titles.add(uuid_title)

            article_attrs = {
                "title": title,
                "uuid": article_uuid,
                "order": str(article_count),
                "standardId": "<placeholder>",
            }
            if source_page_uuid is not None:
                article_attrs["pageUUID"] = source_page_uuid
            current_article = ET.SubElement(body, "article", attrib=article_attrs)

            section_count = 0
            if content:
                _add_body_text_nodes(current_article, content, inline_splits)

        else:  # section
            # If no current article, attach section directly under body.
            container = current_article if current_article is not None else body

            section_count += 1
            article_title_normed = (
                clean_article_title(article_uuid_title)
                if current_article is not None
                else ""
            )
            section_title_normed = clean_section_title(uuid_title)
            section_attrs = {
                "title": title,
                "uuid": make_section_uuid(
                    agreement_uuid,
                    article_title_normed,
                    section_title_normed,
                    article_count if current_article is not None else None,
                    section_count,
                ),
                "order": str(section_count),
                "standardId": "<placeholder>",
            }
            if source_page_uuid is not None:
                section_attrs["pageUUID"] = source_page_uuid
            sec = ET.SubElement(container, "section", attrib=section_attrs)
            if content:
                _add_body_text_nodes(sec, content, inline_splits)

    # Note: trailing text after the final heading remains within the last article/section's content.

    # Pretty-print with encoding in header
    rough = ET.tostring(root, "utf-8")
    return rough


def collapse_text_into_definitions(xml_str: str) -> str:
    """
    Move <text> elements into preceding <definition> elements and ensure proper structure.

    Process:
    1. Moves <text> (and the relevant <page>/<pageUUID>) into the preceding <definition>.
    2. Ensures that any free text directly inside a <definition> is wrapped in its own <text> tag,
       so <definition> contains only <text>, <page>, and <pageUUID> children.

    Args:
        xml_str: XML string to process.

    Returns:
        Processed XML string.
    """
    root = ET.fromstring(xml_str)

    def process_container(parent: ET.Element) -> None:
        """Process a container element to move text into definitions."""
        children = list(parent)
        for idx, child in enumerate(children):
            if child.tag != "definition":
                continue

            def_elem = child
            # Locate next <definition> or end
            next_def_idx = next(
                (
                    k
                    for k in range(idx + 1, len(children))
                    if children[k].tag == "definition"
                ),
                len(children),
            )
            segment = children[idx + 1 : next_def_idx]

            # Find any <text> in the segment
            text_indices = [i for i, el in enumerate(segment) if el.tag == "text"]
            if not text_indices:
                continue

            last_text_idx = max(text_indices)
            # Choose elements to move: all <text>, plus any <page>/<pageUUID> at or before last text
            to_move = [
                el
                for i, el in enumerate(segment)
                if el.tag == "text"
                or (el.tag in ("page", "pageUUID") and i <= last_text_idx)
            ]

            # Move them under the definition
            for el in to_move:
                parent.remove(el)
                def_elem.append(el)

    # First pass: collapse relevant <text>/<page>/<pageUUID> into definitions
    for elem in root.iter():
        process_container(elem)

    # Second pass: wrap any free-floating text inside <definition> into its own <text> tag
    for def_elem in root.iter("definition"):
        # Wrap leading text
        if def_elem.text and def_elem.text.strip():
            txt = def_elem.text
            new = ET.Element("text")
            new.text = txt
            def_elem.insert(0, new)
        def_elem.text = None

        # Wrap tails after children
        for child in list(def_elem):
            if child.tail and child.tail.strip():
                txt = child.tail
                new = ET.Element("text")
                new.text = txt
                idx = list(def_elem).index(child)
                def_elem.insert(idx + 1, new)
            child.tail = None

    return ET.tostring(root, encoding="unicode")


def _has_text_value(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


_BLOCK_JOIN_PAGE_TYPES = frozenset({"body", "front_matter", "back_matter"})


def _xml_page_text(row: Any, *, toc_drop_keys: frozenset[str] = frozenset()) -> str:
    tagged_output = row.get("tagged_output")
    gold_label = row.get("gold_label")
    source_page_type = (
        gold_label if _has_text_value(gold_label) else row.get("source_page_type")
    )
    if (
        source_page_type == "toc"
        and bool(row.get("source_is_html"))
        and _has_text_value(row.get("raw_page_content"))
    ):
        formatted_toc = format_toc_html_like_screen(
            str(row.get("raw_page_content")), drop_keys=toc_drop_keys
        )
        if formatted_toc.strip():
            return _strip_xml_invalid_control_chars(formatted_toc)
    if (
        source_page_type == "sig"
        and bool(row.get("source_is_html"))
        and _has_text_value(row.get("raw_page_content"))
    ):
        formatted_signature_html = format_signature_html_like_screen(
            str(row.get("raw_page_content"))
        )
        if formatted_signature_html.strip():
            return _strip_xml_invalid_control_chars(formatted_signature_html)
    if (
        source_page_type == "sig"
        and bool(row.get("source_is_html"))
        and _has_text_value(tagged_output)
    ):
        formatted_signature = format_signature_text_like_screen(str(tagged_output))
        if formatted_signature.strip():
            return _strip_xml_invalid_control_chars(formatted_signature)
    page_text = (
        _strip_xml_invalid_control_chars(str(tagged_output))
        if _has_text_value(tagged_output)
        else ""
    )
    source_is_html = row.get("source_is_html")
    raw_page_content = row.get("raw_page_content")
    if (
        page_text
        and source_page_type in _BLOCK_JOIN_PAGE_TYPES
        and source_is_html is not None
        and source_is_html == source_is_html
        and bool(source_is_html)
        and _has_text_value(raw_page_content)
    ):
        # Lines the HTML extraction split inside one printed block (blank
        # lines inside a <p>, top-level text of a page cut mid-block).
        page_text = join_raw_block_splits(page_text, str(raw_page_content)).text
    source_is_txt = row.get("source_is_txt")
    # NULL can arrive as None or NaN (truthy), so test the value, not bool(NaN).
    if page_text and source_is_txt is not None and source_is_txt == source_is_txt and bool(source_is_txt):
        # Underline dash lines that the reflow fused into sentences. Sig pages
        # keep theirs: a dash line there is a signature line.
        raw_page_content = row.get("raw_page_content")
        if source_page_type != "sig" and _has_text_value(raw_page_content):
            page_text = strip_inline_underlines(page_text, str(raw_page_content)).text
        # Pages from old EDGAR .txt filings carry SGML markup (<TABLE>, <S>,
        # <C>, <PAGE>, the <DOCUMENT> header) and text-table rule lines.
        page_order = row.get("page_order")
        page_text = strip_edgar_sgml(
            page_text,
            page_type=str(source_page_type) if _has_text_value(source_page_type) else None,
            page_order=int(page_order) if page_order is not None and page_order == page_order else None,
        )
    return page_text


def _html_raw_pages(rows: Any) -> list[str]:
    """The raw HTML of the rows that come from HTML sources."""
    if "raw_page_content" not in rows.columns:
        return []
    return [
        str(r["raw_page_content"])
        for _, r in rows.iterrows()
        # NULL can arrive as None or NaN (truthy), so test the value, not bool(NaN).
        if r.get("source_is_html") is not None
        and r.get("source_is_html") == r.get("source_is_html")
        and bool(r.get("source_is_html"))
        and _has_text_value(r.get("raw_page_content"))
    ]


def _toc_running_extra_keys(toc_rows: Any, other_rows: Any = None) -> frozenset[str]:
    """Extras printed on two or more HTML TOC pages (running headers and footers), and trailing
    extras the agreement prints at the edge of two or more of its other pages, stay out."""
    raw_pages = _html_raw_pages(toc_rows)
    keys = repeated_toc_extra_keys(raw_pages) if len(raw_pages) >= 2 else frozenset()
    if other_rows is not None and raw_pages:
        keys = keys | edge_footer_toc_keys(raw_pages, _html_raw_pages(other_rows))
    return keys


def _body_inline_split_evidence(body_rows: Any) -> InlineSplitEvidence | None:
    """The raw HTML of the HTML body pages, or None when there is none."""
    raw_pages = _html_raw_pages(body_rows)
    return InlineSplitEvidence(raw_pages) if raw_pages else None


def _strip_raw_edge_furniture(groups: list[tuple[Any, list[str]]]) -> list[list[str]]:
    """Run ``strip_raw_edge_furniture`` over all of an agreement's pages in page order.

    ``groups`` pairs each zone's rows with its page texts (after the other rules);
    returns the texts per group, in the same order."""
    entries: list[tuple[int, int, int, Any, str]] = []
    for group_index, (rows, texts) in enumerate(groups):
        for position, (row, text) in enumerate(zip(rows.to_dict("records"), texts)):
            order = row.get("page_order")
            entries.append((int(order) if order is not None and order == order else -1, group_index, position, row, text))
    if any(entry[0] < 0 for entry in entries):
        # Without a page order on every page, keep the zones in document order.
        entries = [(index, *entry[1:]) for index, entry in enumerate(entries)]
    entries.sort(key=lambda entry: entry[:3])
    pages = [
        RawEdgePage(
            text=text,
            raw=str(row.get("raw_page_content")) if _has_text_value(row.get("raw_page_content")) else None,
            is_html=bool(row.get("source_is_html")) and row.get("source_is_html") == row.get("source_is_html"),
            page_order=order,
            zone=str(row.get("_xml_page_type")),
        )
        for order, _, _, row, text in entries
    ]
    stripped = strip_raw_edge_furniture(pages).page_texts
    out = [list(texts) for _, texts in groups]
    for (_, group_index, position, _, _), text in zip(entries, stripped):
        out[group_index][position] = text
    return out


def _restore_raw_spaces(groups: list[tuple[Any, list[str]]]) -> list[list[str]]:
    """Run ``restore_page_text`` over each zone's page texts (rows paired with texts)."""
    records = [rows.to_dict("records") for rows, _ in groups]
    printed_words = agreement_printed_words([row for zone in records for row in zone])
    return [
        [restore_page_text(text, row, printed_words) for row, text in zip(zone, texts)]
        for zone, (_, texts) in zip(records, groups)
    ]


def _join_cut_paragraphs(rows: Any, texts: list[str]) -> list[str]:
    """Run ``join_across_pages`` over one zone's page texts (in page order)."""
    pages = [
        JoinPage(
            text=text,
            raw=str(row.get("raw_page_content")) if _has_text_value(row.get("raw_page_content")) else None,
            is_html=row.get("source_is_html") == row.get("source_is_html") and bool(row.get("source_is_html")),
            page_order=int(row["page_order"]) if row.get("page_order") == row.get("page_order") and row.get("page_order") is not None else None,
        )
        for row, text in zip(rows.to_dict("records"), texts)
    ]
    return join_across_pages(pages).page_texts


def _ordered_pages(temp: Any) -> Any:
    """One agreement's rows in page order, with ``_xml_page_type`` (the gold label when set)."""
    # Preserve order
    if "page_order" in temp.columns:
        temp = temp.sort_values(by=["page_order", "page_uuid"], kind="stable")
    else:
        temp = temp.sort_values(by=["page_uuid"], kind="stable")
    temp["_xml_page_type"] = temp["source_page_type"]
    if "gold_label" in temp.columns:
        gold_label_mask = temp["gold_label"].map(_has_text_value)
        temp.loc[gold_label_mask, "_xml_page_type"] = temp.loc[
            gold_label_mask, "gold_label"
        ]
    return temp


def _move_toc_tail(body_rows: Any, body_page_texts: list[str], body_id_texts: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Cut the end of the TOC printed above the preamble off the first body pages.

    Returns the body page texts, the body id texts and the cut blocks (each with its page marker).
    """
    toc_tail_blocks: list[str] = []
    toc_tail_counts = leading_toc_tail_lines(body_page_texts)
    if toc_tail_counts:
        body_page_texts, body_id_texts = list(body_page_texts), list(body_id_texts)
    for page_index, line_count in enumerate(toc_tail_counts):
        if not line_count:
            continue
        page_lines = body_page_texts[page_index].split("\n")
        tail = "\n".join(page_lines[:line_count])
        toc_tail_blocks.append(f"{tail}<pageUUID>{body_rows['page_uuid'].to_list()[page_index]}</pageUUID>")
        body_page_texts[page_index] = "\n".join(page_lines[line_count:])
        id_page_lines = body_id_texts[page_index].split("\n")
        if len(id_page_lines) == len(page_lines):
            body_id_texts[page_index] = "\n".join(id_page_lines[line_count:])
    return body_page_texts, body_id_texts, toc_tail_blocks


def _append_body(
    root: ET.Element,
    body_rows: Any,
    body_page_texts: list[str],
    body_id_texts: list[str],
    agreement_uuid: str,
    announcement_date: date,
    url: str,
    source_format: str,
) -> None:
    """Parse the body pages' headings into articles and sections under a new <body>."""
    body_el = ET.SubElement(root, "body")
    body_text = "\n".join(
        f"{page_text}<pageUUID>{page_uuid}</pageUUID>"
        for page_text, page_uuid in zip(body_page_texts, body_rows["page_uuid"].to_list())
    )
    body_text = strip_subsection_section_tags(body_text)
    body_id_text = strip_subsection_section_tags(
        "\n".join(
            f"{page_text}<pageUUID>{page_uuid}</pageUUID>"
            for page_text, page_uuid in zip(body_id_texts, body_rows["page_uuid"].to_list())
        )
    )
    tmp_xml = convert_to_xml(
        body_text,
        agreement_uuid,
        announcement_date,
        url,
        source_format,
        inline_splits=_body_inline_split_evidence(body_rows),
        **({} if body_id_text == body_text else {"id_tagged_text": body_id_text}),
    )
    tmp_root = ET.fromstring(tmp_xml)
    # Include any leading content that appeared before the first heading within body pages
    fm_tmp = tmp_root.find("frontMatter")
    if fm_tmp is not None:
        for child in list(fm_tmp):
            body_el.append(child)
    # Merge parsed body (articles/sections spanning pages)
    body_tmp = tmp_root.find("body")
    if body_tmp is not None:
        for child in list(body_tmp):
            body_el.append(child)


def _agreement_xml(agreement_uuid: str, temp: Any) -> str:
    """The pretty-printed XML of one agreement from its ordered rows."""
    url = temp["url"].to_list()[0]
    announcement_date = temp["filing_date"].to_list()[0]
    source_format = "html" if temp["source_is_html"].to_list()[0] else "txt"

    root = ET.Element("document", uuid=agreement_uuid)
    _ = add_metadata_nodes(root, agreement_uuid, announcement_date, url, source_format)

    # Containers by page type
    fm_rows = temp[temp["_xml_page_type"] == "front_matter"]
    toc_rows = temp[temp["_xml_page_type"] == "toc"]

    # body (preserve page order; parse headings across all body pages)
    body_rows = temp[temp["_xml_page_type"] == "body"]
    body_source_texts = [_xml_page_text(r) for _, r in body_rows.iterrows()]
    body_strip = strip_page_furniture(body_source_texts)

    # sigPages and backMatter: page numbers and confirmed body furniture
    # come off the page edges (they are rendered page by page).
    nonbody_rows = temp[temp["_xml_page_type"].isin(["sig", "back_matter"])]
    nonbody_texts = strip_nonbody_page_furniture(
        [_xml_page_text(r) for _, r in nonbody_rows.iterrows()],
        [int(o) for o in nonbody_rows["page_order"].to_list()] if "page_order" in nonbody_rows.columns
        else list(range(len(nonbody_rows))),
        body_page_texts=body_source_texts,
        body_page_orders=[int(o) for o in body_rows["page_order"].to_list()] if "page_order" in body_rows.columns
        else list(range(len(body_rows))),
        body_removed=body_strip.removed,
        page_types=nonbody_rows["_xml_page_type"].to_list(),
    )

    # Then the furniture the filed pages print at their edges, on all of them. The TOC
    # texts are the tail-selected ones (running extras repeated across TOC pages stay out).
    toc_drop_keys = _toc_running_extra_keys(toc_rows, temp[temp["_xml_page_type"] != "toc"])
    fm_texts, toc_texts, body_page_texts, nonbody_texts = _strip_raw_edge_furniture(
        [
            (fm_rows, [_xml_page_text(r) for _, r in fm_rows.iterrows()]),
            (toc_rows, [_xml_page_text(r, toc_drop_keys=toc_drop_keys) for _, r in toc_rows.iterrows()]),
            (body_rows, body_strip.page_texts),
            (nonbody_rows, nonbody_texts),
        ]
    )
    # Spaces the filed page prints between glued words (and none beside a
    # split hyphen); ids keep hashing the titles as they were.
    body_id_texts = body_page_texts
    fm_texts, toc_texts, body_page_texts, nonbody_texts = _restore_raw_spaces(
        [(fm_rows, fm_texts), (toc_rows, toc_texts), (body_rows, body_page_texts), (nonbody_rows, nonbody_texts)]
    )
    # Paragraphs a page break cut; the page markers stay in order after them.
    body_page_texts = _join_cut_paragraphs(body_rows, body_page_texts)
    nonbody_text_by_uuid = dict(zip(nonbody_rows["page_uuid"].to_list(), nonbody_texts))

    # The end of the TOC printed above the preamble on the first body pages goes back
    # to the TOC zone, where it stays right before the body in reading order.
    body_page_texts, body_id_texts, toc_tail_blocks = _move_toc_tail(body_rows, body_page_texts, body_id_texts)

    # frontMatter and tableOfContents
    for rows, texts, container_name in (
        (fm_rows, fm_texts, "frontMatter"),
        (toc_rows, toc_texts, "tableOfContents"),
    ):
        is_toc = container_name == "tableOfContents"
        if rows.empty and not (is_toc and toc_tail_blocks):
            continue
        container_el = ET.SubElement(root, container_name)
        page_blocks = [
            f"{text}<pageUUID>{page_uuid}</pageUUID>" for text, page_uuid in zip(texts, rows["page_uuid"].to_list())
        ]
        if is_toc:
            page_blocks += toc_tail_blocks
        _add_text_nodes_simple(container_el, "\n".join(page_blocks))

    if not body_rows.empty:
        _append_body(root, body_rows, body_page_texts, body_id_texts, agreement_uuid, announcement_date, url, source_format)

    for page_type, container_name in (("sig", "sigPages"), ("back_matter", "backMatter")):
        rows = temp[temp["_xml_page_type"] == page_type]
        if rows.empty:
            continue
        container_el = ET.SubElement(root, container_name)
        text_block = "\n".join(
            f"{nonbody_text_by_uuid[r['page_uuid']]}<pageUUID>{r['page_uuid']}</pageUUID>"
            for _, r in rows.iterrows()
        )
        _add_text_nodes_simple(container_el, text_block)

    xml_str = ET.tostring(root, encoding="unicode")
    xml_str = collapse_text_into_definitions(xml_str)
    xml_str = xml.dom.minidom.parseString(xml_str).toprettyxml(indent="  ")
    return xml_str


def generate_xml(
    df: Any, version_map: dict[str, int] | None = None
) -> tuple[list[XMLData], list[XMLGenerationFailure]]:
    """
    Generate XML data from a DataFrame.

    Args:
        df: DataFrame containing agreement data.
        version_map: Optional dict mapping agreement_uuid to version number.
                    If not provided, defaults to version 1 for all.

    Returns:
        A tuple:
        - list of successfully generated XMLData objects
        - list of recoverable per-agreement XML generation failures
    """
    staged_xml = []
    failures = []
    if version_map is None:
        version_map = {}

    agreement_uuids = df["agreement_uuid"].unique().tolist()
    # One pass over the frame. A null uuid has no group; its empty frame fails
    # below as before.
    rows_by_uuid = {key: rows for key, rows in df.groupby("agreement_uuid", sort=False)}
    for agreement_uuid in agreement_uuids:
        try:
            temp = _ordered_pages(rows_by_uuid.get(agreement_uuid, df.iloc[:0]).copy())
            xml_str = _agreement_xml(agreement_uuid, temp)
        except (ET.ParseError, ExpatError) as error:
            failures.append(
                XMLGenerationFailure(agreement_uuid=agreement_uuid, error=str(error))
            )
            continue

        # Get version from map or default to 1
        version = version_map.get(agreement_uuid, 1)

        staged_xml.append(
            XMLData(
                agreement_uuid=agreement_uuid,
                xml=xml_str,
                version=version,
            )
        )

    return staged_xml, failures
