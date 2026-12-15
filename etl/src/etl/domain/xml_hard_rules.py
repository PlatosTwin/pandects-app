"""Hard rules that decide whether an agreement XML tree is valid."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Tuple

from etl.domain.roman import roman_to_int


TAG_TREE_SKIP_TAGS = {"text", "page", "definition", "pageUUID"}
XML_REASON_XML_PARSE_FAILURE = "xml_parse_failure"
XML_REASON_TAG_TREE_RENDER_FAILURE = "tag_tree_render_failure"
XML_REASON_LLM_INVALID = "llm_invalid"
XML_REASON_MISSING_BODY = "missing_body"
XML_REASON_BODY_HAS_NO_STRUCTURAL_CHILDREN = "body_has_no_structural_children"
XML_REASON_BODY_STARTS_NON_ARTICLE = "body_starts_non_article"
XML_REASON_BODY_CONTAINS_NON_ARTICLE_CHILDREN = "body_contains_non_article_children"
XML_REASON_BODY_HAS_NO_ARTICLES = "body_has_no_articles"
XML_REASON_TOO_FEW_ARTICLES = "too_few_articles"
XML_REASON_FIRST_ARTICLE_NOT_ONE = "first_article_not_one"
XML_REASON_SECTION_TITLE_INVALID_NUMBERING = "section_title_invalid_numbering"
XML_REASON_SECTION_ARTICLE_MISMATCH = "section_article_mismatch"
XML_REASON_SECTION_NON_SEQUENTIAL = "section_non_sequential"
XML_REASON_TOO_MANY_EMPTY_ARTICLES = "too_many_empty_articles"
XML_REASON_ARTICLES_OUT_OF_ORDER = "articles_out_of_order"
XML_REASON_ARTICLE_NUMBER_GAP = "article_number_gap"
XML_REASON_SIG_PAGE_BODY_TEXT = "sig_page_body_text"
SIG_PAGE_WITNESS_RE = re.compile(
    r"I\s*N\s+W\s*I\s*T\s*N\s*E\s*S\s*S\s+W\s*H\s*E\s*R\s*E\s*O\s*F", re.IGNORECASE
)
SIG_PAGE_NON_BODY_LINE_RE = re.compile(
    r"docusign|remainder\s+of|intentionally|confiden|omitted|redact|"
    r"\bSEC\b|securities\s+and\s+exchange|\bpage\s+\d|table\s+of\s+contents|execution\s+(?:version|copy)|"
    r"notary|before\s+me|acknowledg",
    re.IGNORECASE,
)
# "Counterpart" and "signature page" mark a caption ("Counterpart Signature Page to the
# Merger Agreement") only on a line with no operative verb; the final Counterparts
# provision ("This Agreement may be executed in counterparts ...") is body text.
SIG_PAGE_CAPTION_WORD_RE = re.compile(r"signature\s+page|counterpart", re.IGNORECASE)
SIG_PAGE_OPERATIVE_VERB_RE = re.compile(r"\b(?:shall|will|may|hereby)\b", re.IGNORECASE)
SIG_PAGE_PROVISION_WORD_RE = re.compile(
    r"\b(?:shall|will|may|is|are|be|been|has|have|hereunder|hereby)\b|(?i:\bthis\s+Agreement\b)"
)
ARTICLE_NUMBER_RE = re.compile(
    r"^\s*(?:ARTICLE\s+([IVXLCDM]+|\d+)|(?:SECTION\s+)?(\d+))(?=\b|[\s.:)\-])",
    re.IGNORECASE,
)
ARTICLE_A_NUMBER_RE = re.compile(
    r"^\s*(?:ARTICLE\s+(?P<article_number>[IVXLCDM]+|\d+)A|(?:SECTION\s+)?(?P<numeric_number>\d+)A)(?=\b|[\s.:)\-])",
    re.IGNORECASE,
)
# Handles separator variants of A-suffix articles: III-A, III.A, V(B), 3 C.
# The space-letter form (3 C, II A.) counts as a suffix only when the letter,
# optionally followed by a period, ends the title or is followed by whitespace
# and a word that starts the title. That keeps it from matching the first letter
# of a following word ("3 CONDITIONS"), an abbreviation ("10 U.S. EMPLOYMENT"),
# a placeholder ("VII N/A") or an ampersand term ("10 R&W INSURANCE").
ARTICLE_A_VARIANT_RE = re.compile(
    r"^\s*ARTICLE\s+(?P<number>[IVXLCDM]+|\d+)"
    r"(?:"
    r"[-.](?P<dash>[A-Z])(?=\b|[\s.:)\-]|$)"
    r"|\((?P<paren>[A-Z])\)(?=\b|[\s.:)\-]|$)"
    r"|[ \t]+(?P<space>[A-Z])(?=\.?(?:\s*$|\s+[^\W_]|\s+[(\"'\u201c\u2018\[]))"
    r")",
    re.IGNORECASE,
)
# Small caps split off a word's first letter ("ARTICLE V R EPRESENTATIONS"); see
# _space_letter_is_split_title_word. Case-sensitive: small caps extract as capitals.
ARTICLE_SPLIT_TITLE_FRAGMENT_RE = re.compile(r"[ \t]+(?P<fragment>[^\W\d_]{2,})(?![^\W\d_])")
ARTICLE_LATER_SPLIT_WORD_RE = re.compile(
    # The lookbehind anchors "before" at a word start, so a long letter run can't backtrack quadratically.
    r"(?<![^\W\d_])(?P<before>[^\W\d_]*)\s(?P<letter>[^\W\d_])[ \t]+(?P<fragment>[^\W\d_]{2,})(?![^\W\d_])"
)
# A lone capital that stands on its own in a title, not a split word: "CLASS B SHARES",
# "SERIES A", "PLAN B", "S CORPORATION", and the words "A" and "I".
ARTICLE_STANDALONE_LETTERS = frozenset({"A", "I", "S"})
ARTICLE_STANDALONE_LETTER_PREFIXES = frozenset({"CLASS", "SERIES", "PLAN"})
# A single-word title whose letter plus fragment makes a word this long is a split
# ("N ON-COMPETITION" -> "NON", "A RBITRATION", "F INANCING", "S EVERABILITY").
ARTICLE_SPLIT_SINGLE_WORD_MIN_LEN = 6
# Words that open article titles in the corpus (most frequent first words, plus the
# words they pair with, and the party and scope nouns a suffix article is titled by:
# "III B PURCHASERS"), used to tell a small-caps split from a letter suffix.
ARTICLE_TITLE_WORDS = frozenset(
    """
    ACCESS ACQUISITION ACTIONS ADDITIONAL ADJUSTMENT ADJUSTMENTS AGREEMENT AGREEMENTS
    AMENDMENT AMENDMENTS ANNOUNCEMENTS ARRANGEMENT ASSETS ASSIGNMENT ASSUMPTION BANKRUPTCY
    BENEFIT BENEFITS BOARD BUYER BUYERS CAPITAL CERTAIN CERTIFICATE CLOSING COMPANY
    COMPLETION CONDITIONS CONDUCT CONFIDENTIALITY CONSIDERATION CONSTRUCTION CONVERSION
    COSTS COUNTERPARTS COVENANTS DEFINED DEFINITIONS DELIVERIES DELIVERY DESCRIPTION
    DIRECTORS DISPUTE DISPUTES EFFECT EFFECTS EMPLOYEE EMPLOYEES EMPLOYMENT ENTIRE
    ENVIRONMENTAL ESCROW EXCHANGE EXPENSES FURTHER GENERAL GOVERNANCE GOVERNING GUARANTEE
    GUARANTY INDEMNIFICATION INDEMNITY INSURANCE INTERIM INTERPRETATION INVALIDITY JOINT
    LIABILITY LIMITATIONS MATTERS MERGER MERGERS MISCELLANEOUS MUTUAL NOTICES OBLIGATIONS
    OFFER OTHER PARENT PARTIES PAYMENT PAYMENTS POST PRE PROVISIONS PURCHASE PURCHASER
    DELETED OMITTED RESERVED
    ACQUIRER ACQUIRERS ACQUIROR ACQUIRORS DISCLAIMERS GUARANTOR GUARANTORS HOLDCO
    INDEMNITIES MEMBERS PARTNERS PURCHASERS RECITALS SHAREHOLDERS SPONSOR SPONSORS SUB
    SUBSIDIARIES TARGET
    REGISTRATION REGULATORY REMEDIES REPRESENTATION REPRESENTATIONS RESTRICTIVE RIGHTS
    SALE SECTION SELLER SELLERS SHARE SHARES SPECIFIC STOCKHOLDER STOCKHOLDERS SURVIVAL
    TAX TAXES TERM TERMINATION TERMS THE THIRD TITLE TRANSACTIONS TRANSFER TRANSFERS
    TREATMENT WAIVER WAIVERS WARRANTIES
    """.split()
)
# A section number may follow "Section", "Sections" or a section sign ("§4.9", "§ 4.9").
SECTION_NUMBER_RE = re.compile(
    r"^\s*(?:SECTIONS?\s+|§\s*)?(?P<article>\d+)A?\s*\.\s*(?P<section>\d+)",
    re.IGNORECASE,
)
SECTION_LETTER_SUFFIX_RE = re.compile(r"-?[A-Z](?![A-Za-z])")
TOC_SECTION_NUMBER_RE = re.compile(
    r"(?<!\d)(?:SECTIONS?\s+|§\s*)?(?P<article>\d+)A?\s*\.\s*(?P<section>\d+)(?!\s*\.\s*\d)",
    re.IGNORECASE,
)
SECTION_NONSEQ_DETAIL_RE = re.compile(
    r"Non-sequential section number in article (?P<title>.+?): expected (?P<expected>\d+), found (?P<found>\d+)\."
)
# The same pattern as xml_tag_repairs.SECTION_TAG_RE (any case); f_xml.SECTION_TAG_RE
# is case-sensitive.
TAGGED_SECTION_TAG_RE = re.compile(r"<section>(.*?)</section>", re.IGNORECASE | re.DOTALL)
TAGGED_STRUCTURAL_TAG_RE = re.compile(
    r"<(?P<tag>article|section)>(?P<title>.*?)</(?P=tag)>",
    re.IGNORECASE | re.DOTALL,
)
BARE_ARTICLE_MARKER_RE = re.compile(
    r"^\s*ARTICLE\s+(?P<number>[IVXLCDM]+|\d+)\.?\s*$",
    re.IGNORECASE,
)
SPLIT_SECTION_NUMBER_DIGIT_RE = re.compile(
    (
        r"^\s*(?P<label>(?:SECTION|Section)\s+)?(?P<article>\d+)(?P<dot>\s*\.\s*)"
        r"(?P<head>\d+)(?P<gap>\s+)(?P<tail>\d+)(?P<after>\s+.+)$"
    ),
    re.DOTALL,
)
SPLIT_ARTICLE_NUMBER_DIGIT_RE = re.compile(
    (
        r"^\s*(?P<label>(?:SECTION|Section)\s+)(?P<head>\d+)(?P<gap>\s+)"
        r"(?P<tail>\d+)(?P<dot>\s*\.\s*)(?P<section>\d+)(?P<after>(?:\s+.+|$))$"
    ),
    re.DOTALL,
)
OMITTED_EMPTY_ARTICLE_RE = re.compile(
    r"(?:\b(?:intentionally\s+)?(?:omitted|deleted|reserved)\b|\*{3,})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class XMLHardRuleViolation:
    reason_code: str
    reason_detail: str
    page_uuids: Tuple[str, ...]


# Four article-number parsers, kept apart because they accept different titles:
# - here: "ARTICLE <n>", "SECTION <n>" or a bare leading number, with any Roman
#   letters I-M, and an "A" suffix read as the base number ("ARTICLE IIIA" is 3);
# - xml_tag_repairs._article_title_number: "ARTICLE <n>" only, any Roman letters;
# - heading_titles.article_title_number: "ARTICLE <n>" with strict Roman numerals
#   I to XXXIX only;
# - reader_index.ARTICLE_NUM: also "PART", a single letter and spelled-out numbers.
def extract_article_number(title: str) -> int | None:
    match = ARTICLE_NUMBER_RE.match(title)
    if match is None:
        a_match = ARTICLE_A_NUMBER_RE.match(title)
        if a_match is None:
            return None
        token = a_match.group("article_number") or a_match.group("numeric_number")
        if token is None:
            return None
        if token.isdigit():
            return int(token)
        return roman_to_int(token)
    else:
        token = match.group(1) or match.group(2)
    if token is None:
        return None
    if token.isdigit():
        return int(token)
    return roman_to_int(token)


def _extract_article_number_from_elem(article_elem: ET.Element) -> int | None:
    title = article_elem.attrib.get("title", "")
    parsed = extract_article_number(title)
    if parsed is not None:
        return parsed
    order = article_elem.attrib.get("order")
    if order and order.isdigit():
        return int(order)
    return None


def _space_letter_is_split_title_word(title: str, v_match: re.Match[str]) -> bool:
    """Whether a space-letter "suffix" is really the first letter of a small-caps title
    word that extraction split off ("ARTICLE V R EPRESENTATIONS").

    It is a split when the uppercase fragment after the letter ("EPRESENTATIONS",
    "ÉFINITIONS") is not itself a known article-title word and any of these holds:
      - the letter joined to it is a known article-title word ("REPRESENTATIONS");
      - the title is that one word and the joined word is long ("A RBITRATION",
        "N ON-COMPETITION");
      - a later word in the title is split the same way ("... AND W ARRANTIES"), not
        counting a standalone letter ("CLASS B SHARES", "S CORPORATION").
    Real suffixes ("3 C REPRESENTATIONS", "3 A REPRESENTATIONS", "IV A",
    "II A. REPRESENTATIONS", "4 B HOLDCO CLASS B SHARES") still parse.
    """
    letter = v_match.group("space")
    if letter is None:
        return False
    fragment = ARTICLE_SPLIT_TITLE_FRAGMENT_RE.match(title, v_match.end())
    if fragment is None:
        return False
    word = fragment.group("fragment")
    if word != word.upper() or word in ARTICLE_TITLE_WORDS:
        return False
    letter = letter.upper()
    if f"{letter}{word}" in ARTICLE_TITLE_WORDS:
        return True
    rest = title[v_match.end():].strip().rstrip(".:;,")
    if (
        re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)*", rest)
        and rest == rest.upper()
        and len(letter + rest.replace("-", "")) >= ARTICLE_SPLIT_SINGLE_WORD_MIN_LEN
    ):
        return True
    # Small caps usually split every word: "R EPRESENTATIONS AND W ARRANTIES".
    for later in ARTICLE_LATER_SPLIT_WORD_RE.finditer(title, fragment.end()):
        later_letter, later_word = later.group("letter"), later.group("fragment")
        if (
            later_letter.isupper()
            and later_letter not in ARTICLE_STANDALONE_LETTERS
            and later.group("before").upper() not in ARTICLE_STANDALONE_LETTER_PREFIXES
            and later_word == later_word.upper()
            and later_word not in ARTICLE_TITLE_WORDS
        ):
            return True
    return False


def _article_sort_key(title: str) -> float | None:
    """Return a sortable float for an article title.

    Plain articles (I, II, 3) map to their integer value.
    A-suffix articles map to base + 0.5 — this covers all four forms:
      - no separator:  IIIA, 3A        (ARTICLE_A_NUMBER_RE)
      - hyphen/dot:    III-A, III.A    (ARTICLE_A_VARIANT_RE)
      - parenthesised: V(B), V(C)      (ARTICLE_A_VARIANT_RE)
      - space-letter:  3 C, 3 D        (ARTICLE_A_VARIANT_RE)
    Returns None when the title cannot be parsed.
    """
    a_match = ARTICLE_A_NUMBER_RE.match(title)
    if a_match is not None:
        token = a_match.group("article_number") or a_match.group("numeric_number")
        if token is None:
            return None
        base = int(token) if token.isdigit() else roman_to_int(token)
        if base is None:
            return None
        return base + 0.5
    v_match = ARTICLE_A_VARIANT_RE.match(title)
    if v_match is not None and not _space_letter_is_split_title_word(title, v_match):
        token = v_match.group("number")
        base = int(token) if token.isdigit() else roman_to_int(token)
        if base is None:
            return None
        return base + 0.5
    match = ARTICLE_NUMBER_RE.match(title)
    if match is not None:
        token = match.group(1) or match.group(2)
        if token is None:
            return None
        n = int(token) if token.isdigit() else roman_to_int(token)
        if n is None:
            return None
        return float(n)
    return None


def extract_section_numbers(title: str) -> Tuple[int, int] | None:
    match = SECTION_NUMBER_RE.match(title)
    if not match:
        return None
    suffix = title[match.end() :].lstrip()
    if suffix.startswith(".") and len(suffix) > 1 and suffix[1].isdigit():
        return None
    article_num = int(match.group("article"))
    section_num = int(match.group("section"))
    return article_num, section_num


def _section_title_has_letter_suffix(title: str) -> bool:
    """Whether the section number carries a letter suffix (4.3A, 4.3-A), as an inserted
    section does. The letter must stand alone, so "4.3Additional" (a glued title) is
    not a suffix, and a parenthesized letter ("8.03(A) Indemnification") is the section's
    first clause, not an inserted section."""
    match = SECTION_NUMBER_RE.match(title)
    if match is None:
        return False
    return SECTION_LETTER_SUFFIX_RE.match(title, match.end()) is not None


def _article_uses_local_one_section_numbering(section_children: List[ET.Element]) -> bool:
    if not section_children:
        return False
    for expected_section_num, section_elem in enumerate(section_children, start=1):
        parsed_numbers = extract_section_numbers(section_elem.attrib.get("title", ""))
        if parsed_numbers != (1, expected_section_num):
            return False
    return True


def _article_title_marks_intentionally_empty(title: str) -> bool:
    return OMITTED_EMPTY_ARTICLE_RE.search(title) is not None


def bare_article_marker_number(title: str) -> int | None:
    match = BARE_ARTICLE_MARKER_RE.match(title)
    if match is None:
        return None
    token = match.group("number")
    if token.isdigit():
        return int(token)
    return roman_to_int(token)


def _article_has_substantive_non_section_content(article_elem: ET.Element) -> bool:
    for node in article_elem.iter():
        if node.tag in {"page", "pageUUID"}:
            continue
        text_value = (node.text or "").strip()
        if text_value:
            return True
        tail_value = (node.tail or "").strip()
        if tail_value:
            return True
    return False


def _article_text_starts_with_section_heading(
    article_elem: ET.Element,
    *,
    article_num: int | None,
) -> bool:
    if article_num is None:
        return False
    heading_pattern = re.compile(
        rf"^\s*(?:SECTIONS?\s+)?{article_num}\s*\.\s*\d+\s*\.?(?:\s+|$)",
        re.IGNORECASE,
    )
    for node in article_elem.iter():
        if node.tag in {"page", "pageUUID", "section"}:
            continue
        text_value = (node.text or "").strip()
        if text_value and heading_pattern.match(text_value):
            return True
        tail_value = (node.tail or "").strip()
        if tail_value and heading_pattern.match(tail_value):
            return True
    return False


def _iter_nonempty_text_nodes(root: ET.Element) -> List[str]:
    values: List[str] = []
    for node in root.iter():
        if node.tag == "pageUUID":
            continue
        text_value = (node.text or "").strip()
        if text_value:
            values.append(text_value)
        tail_value = (node.tail or "").strip()
        if tail_value:
            values.append(tail_value)
    return values


def extract_toc_section_sequences(root: ET.Element) -> Dict[int, List[int]]:
    toc = root.find("tableOfContents")
    if toc is None:
        return {}
    sequences: Dict[int, List[int]] = {}
    toc_text = "\n".join(_iter_nonempty_text_nodes(toc))
    for match in TOC_SECTION_NUMBER_RE.finditer(toc_text):
        article_num = int(match.group("article"))
        section_num = int(match.group("section"))
        sequences.setdefault(article_num, []).append(section_num)
    return sequences


def extract_body_section_sequences(root: ET.Element) -> Dict[int, List[int]]:
    body = root.find("body")
    if body is None:
        return {}
    sequences: Dict[int, List[int]] = {}
    for article_elem in [child for child in list(body) if child.tag == "article"]:
        article_num = _extract_article_number_from_elem(article_elem)
        if article_num is None:
            continue
        article_sequence: List[int] = []
        for section_elem in [child for child in list(article_elem) if child.tag == "section"]:
            section_title = section_elem.attrib.get("title", "")
            parsed_numbers = extract_section_numbers(section_title)
            if parsed_numbers is None:
                continue
            section_article_num, section_num = parsed_numbers
            if section_article_num != article_num:
                continue
            article_sequence.append(section_num)
        if article_sequence:
            sequences[article_num] = article_sequence
    return sequences


def extract_body_page_uuid_article_map(root: ET.Element) -> Dict[str, Tuple[int, ...]]:
    body = root.find("body")
    if body is None:
        return {}
    page_articles: Dict[str, List[int]] = {}
    for article_elem in [child for child in list(body) if child.tag == "article"]:
        article_num = _extract_article_number_from_elem(article_elem)
        if article_num is None:
            continue
        article_page_uuids = _merge_page_uuid_targets(
            _collect_page_uuids(article_elem),
            *[_collect_page_uuids(section_elem) for section_elem in list(article_elem) if section_elem.tag == "section"],
        )
        for page_uuid in article_page_uuids:
            article_nums = page_articles.setdefault(page_uuid, [])
            if article_num not in article_nums:
                article_nums.append(article_num)
    return {
        page_uuid: tuple(article_nums)
        for page_uuid, article_nums in page_articles.items()
    }


def article_number_from_title(title: str) -> int | None:
    """Public alias for parsing the leading article number from a title string."""
    return extract_article_number(title)


def section_heading_first_page_uuid(
    root: ET.Element,
    *,
    article_num: int,
    section_num: int,
) -> str | None:
    """First pageUUID inside the body's `(article_num, section_num)` section, or
    None if no section in that article carries that section number."""
    body = root.find("body")
    if body is None:
        return None
    for article_elem in [child for child in list(body) if child.tag == "article"]:
        if _extract_article_number_from_elem(article_elem) != article_num:
            continue
        for section_elem in [child for child in list(article_elem) if child.tag == "section"]:
            parsed = extract_section_numbers(section_elem.attrib.get("title", ""))
            if parsed != (article_num, section_num):
                continue
            page_uuids = _collect_page_uuids(section_elem)
            return page_uuids[0] if page_uuids else None
    return None


def article_heading_first_page_uuid(
    root: ET.Element,
    *,
    article_num: int,
) -> str | None:
    """First pageUUID inside the body's article element for `article_num`, or
    None if the article isn't present."""
    body = root.find("body")
    if body is None:
        return None
    for article_elem in [child for child in list(body) if child.tag == "article"]:
        if _extract_article_number_from_elem(article_elem) != article_num:
            continue
        page_uuids = _collect_page_uuids(article_elem)
        return page_uuids[0] if page_uuids else None
    return None


def toc_consistent_article_numbers(root: ET.Element) -> set[int]:
    toc_sequences = extract_toc_section_sequences(root)
    body_sequences = extract_body_section_sequences(root)
    consistent_articles: set[int] = set()
    for article_num, body_sequence in body_sequences.items():
        toc_sequence = toc_sequences.get(article_num)
        if toc_sequence is None:
            continue
        if toc_sequence == body_sequence:
            consistent_articles.add(article_num)
    return consistent_articles


def toc_has_matching_local_gap(
    toc_sequences: Dict[int, List[int]],
    *,
    article_num: int | None,
    expected_section_num: int,
    found_section_num: int,
) -> bool:
    if article_num is None or found_section_num <= expected_section_num:
        return False
    toc_sequence = toc_sequences.get(article_num)
    if not toc_sequence:
        return False
    skipped = set(range(expected_section_num, found_section_num))
    if any(section_num in skipped for section_num in toc_sequence):
        return False
    if expected_section_num == 1:
        return found_section_num in toc_sequence
    previous_section_num = expected_section_num - 1
    return any(
        previous == previous_section_num and current == found_section_num
        for previous, current in zip(toc_sequence, toc_sequence[1:])
    )


def _collect_page_uuids(root: ET.Element) -> Tuple[str, ...]:
    attr_uuid = (
        root.attrib.get("pageUUID")
        or root.attrib.get("page_uuid")
        or root.attrib.get("sourcePageUUID")
    )
    if attr_uuid is not None:
        attr_uuid = attr_uuid.strip()
        if attr_uuid:
            return (attr_uuid,)
    page_uuids: List[str] = []
    seen: set[str] = set()
    for node in root.iter("pageUUID"):
        text_val = (node.text or "").strip()
        if not text_val:
            continue
        if text_val in seen:
            continue
        seen.add(text_val)
        page_uuids.append(text_val)
    return tuple(page_uuids)


def _section_title_has_additional_numbering(title: str) -> bool:
    match = SECTION_NUMBER_RE.match(title)
    if match is None:
        return False
    suffix = title[match.end() :]
    return re.search(r"\b(?:SECTIONS?\s+)?\d+\s*\.\s*\d+\b", suffix, re.IGNORECASE) is not None


def _merge_page_uuid_targets(*page_uuid_groups: Tuple[str, ...]) -> Tuple[str, ...]:
    merged: List[str] = []
    seen: set[str] = set()
    for group in page_uuid_groups:
        for page_uuid in group:
            if page_uuid in seen:
                continue
            seen.add(page_uuid)
            merged.append(page_uuid)
    return tuple(merged)


def _section_title_mentions_number(
    title: str,
    *,
    article_num: int,
    section_num: int,
) -> bool:
    match = SECTION_NUMBER_RE.match(title)
    search_text = title[match.end():] if match is not None else title
    return _section_number_search_pattern(article_num, section_num).search(search_text) is not None


def _section_number_search_pattern(article_num: int, section_num: int) -> re.Pattern[str]:
    pattern = rf"(?<![\d.])(?:SECTIONS?\s+)?{article_num}\s*\.\s*0*{section_num}"
    pattern += r"(?!\s*\.\s*\d)(?=\b|[\s.;:,\)\]\-])"
    return re.compile(pattern, re.IGNORECASE)


def _section_body_mentions_number(
    section_elem: ET.Element,
    *,
    article_num: int,
    section_num: int,
) -> bool:
    pattern = _section_number_search_pattern(article_num, section_num)
    for node in section_elem.iter():
        if node.tag in {"page", "pageUUID"}:
            continue
        text_value = (node.text or "").strip()
        if text_value and pattern.search(text_value):
            return True
    return False


def _section_body_number_mention_page_uuids(
    section_elem: ET.Element,
    *,
    article_num: int,
    section_num: int,
) -> Tuple[str, ...]:
    pattern = _section_number_search_pattern(article_num, section_num)
    page_uuids: List[str] = []

    def add_page_uuids(values: Tuple[str, ...]) -> None:
        for page_uuid in values:
            if page_uuid not in page_uuids:
                page_uuids.append(page_uuid)

    for idx, child in enumerate(list(section_elem)):
        if child.tag in {"page", "pageUUID"}:
            continue
        mention_found = False
        for node in child.iter():
            if node.tag in {"page", "pageUUID"}:
                continue
            text_value = (node.text or "").strip()
            if text_value and pattern.search(text_value):
                mention_found = True
                break
        tail_value = (child.tail or "").strip()
        if tail_value and pattern.search(tail_value):
            mention_found = True
        if mention_found:
            add_page_uuids(_nearest_page_uuid_for_child(section_elem, idx))

    return tuple(page_uuids)


def _text_starts_with_article_heading(text_value: str, article_num: int) -> bool:
    if extract_article_number(text_value) != article_num:
        return False
    return extract_section_numbers(text_value) is None


def _nearest_page_uuid_for_child(parent: ET.Element, child_index: int) -> Tuple[str, ...]:
    children = list(parent)
    child_page_uuids = _collect_page_uuids(children[child_index])
    if child_page_uuids:
        return child_page_uuids

    for following in children[child_index + 1 :]:
        if following.tag == "pageUUID":
            page_uuid = (following.text or "").strip()
            if page_uuid:
                return (page_uuid,)

    for previous in reversed(children[:child_index]):
        if previous.tag == "pageUUID":
            page_uuid = (previous.text or "").strip()
            if page_uuid:
                return (page_uuid,)

    return _collect_page_uuids(parent)


def _article_heading_page_uuids_in_section(
    section_elem: ET.Element,
    *,
    article_num: int,
) -> Tuple[str, ...]:
    page_uuids: List[str] = []
    for idx, child in enumerate(list(section_elem)):
        if child.tag in {"page", "pageUUID"}:
            continue
        text_value = (child.text or "").strip()
        if not text_value or not _text_starts_with_article_heading(text_value, article_num):
            continue
        for page_uuid in _nearest_page_uuid_for_child(section_elem, idx):
            if page_uuid not in page_uuids:
                page_uuids.append(page_uuid)
    return tuple(page_uuids)


def _toc_marker_page_uuids_in_section(section_elem: ET.Element) -> Tuple[str, ...]:
    page_uuids: List[str] = []
    for idx, child in enumerate(list(section_elem)):
        if child.tag in {"page", "pageUUID"}:
            continue
        text_value = (child.text or "").strip()
        if not text_value or re.search(r"\btable\s+of\s+contents\b", text_value, re.IGNORECASE) is None:
            continue
        for page_uuid in _nearest_page_uuid_for_child(section_elem, idx):
            if page_uuid not in page_uuids:
                page_uuids.append(page_uuid)
    return tuple(page_uuids)


def _target_section_article_mismatch_page_uuids(
    *,
    previous_section_elem: ET.Element | None,
    section_article_num: int,
    section_page_uuids: Tuple[str, ...],
) -> Tuple[str, ...]:
    if previous_section_elem is None:
        return section_page_uuids
    previous_article_heading_page_uuids = _article_heading_page_uuids_in_section(
        previous_section_elem,
        article_num=section_article_num,
    )
    previous_toc_marker_page_uuids = _toc_marker_page_uuids_in_section(previous_section_elem)
    return _merge_page_uuid_targets(
        previous_article_heading_page_uuids,
        previous_toc_marker_page_uuids,
        section_page_uuids,
    )


def _iter_body_number_search_values(root: ET.Element) -> List[str]:
    body = root.find("body")
    if body is None:
        return []
    values: List[str] = []
    for node in body.iter():
        if node.tag == "pageUUID":
            continue
        title = node.attrib.get("title")
        if title:
            values.append(title)
        text_value = (node.text or "").strip()
        if text_value:
            values.append(text_value)
        tail_value = (node.tail or "").strip()
        if tail_value:
            values.append(tail_value)
    return values


def _body_mentions_section_number(
    root: ET.Element,
    *,
    article_num: int,
    section_num: int,
) -> bool:
    pattern = _section_number_search_pattern(article_num, section_num)
    return any(pattern.search(value) is not None for value in _iter_body_number_search_values(root))


MAX_ABSENT_SECTION_SKIP = 2


def _expected_or_skipped_section_numbers_absent_from_agreement(
    root: ET.Element,
    *,
    article_num: int | None,
    expected_section_num: int,
    found_section_num: int,
) -> bool:
    """Excuse a short forward skip (one or two numbers) that the agreement never mentions.

    A repeated or backward number, or a longer jump, is never excused this way: those are
    misprints (4.44 for 4.4), restarts (10.01 after 10.10) or bogus headings, and the
    right number is often absent precisely because the heading carries the wrong one.
    """
    if article_num is None:
        return False
    if found_section_num <= expected_section_num:
        return False
    if found_section_num - expected_section_num > MAX_ABSENT_SECTION_SKIP:
        return False
    return all(
        not _body_mentions_section_number(
            root,
            article_num=article_num,
            section_num=section_num,
        )
        for section_num in range(expected_section_num, found_section_num)
    )


def _target_section_non_sequential_page_uuids(
    *,
    previous_section_elem: ET.Element | None,
    current_section_elem: ET.Element,
    section_title: str,
    section_article_num: int,
    expected_section_num: int,
    found_section_num: int,
    current_page_uuids: Tuple[str, ...],
    previous_page_uuids: Tuple[str, ...],
) -> Tuple[str, ...]:
    """
    Target the page most likely to contain the root cause of a numbering gap.

    When numbering jumps forward, the preceding section is often the malformed one
    that absorbed the missing heading during tagging/OCR. For duplicates or
    backward jumps, the current section is still the better target.
    """
    if _section_title_has_additional_numbering(section_title) or _section_title_mentions_number(
        section_title,
        article_num=section_article_num,
        section_num=expected_section_num,
    ):
        return current_page_uuids
    if found_section_num > expected_section_num and previous_page_uuids:
        previous_mention_page_uuids = (
            _section_body_number_mention_page_uuids(
                previous_section_elem,
                article_num=section_article_num,
                section_num=expected_section_num,
            )
            if previous_section_elem is not None
            else ()
        )
        previous_mentions_expected = bool(previous_mention_page_uuids)
        current_mentions_expected = _section_body_mentions_number(
            current_section_elem,
            article_num=section_article_num,
            section_num=expected_section_num,
        )
        if previous_mentions_expected and not current_mentions_expected:
            return previous_mention_page_uuids
        if previous_mentions_expected and current_mentions_expected:
            return _merge_page_uuid_targets(previous_mention_page_uuids, current_page_uuids)
        if current_mentions_expected:
            return current_page_uuids
        return _merge_page_uuid_targets(previous_page_uuids, current_page_uuids)
    return current_page_uuids


def _article_number_gap_violations(articles: List[ET.Element]) -> List[XMLHardRuleViolation]:
    """Flag adjacent whole-number articles whose numbers skip (Article 8 then Article 10).

    An untagged article heading folds the whole article into the previous one, and the
    tree still passes the order check. A-suffix articles (III-A) neither open nor close
    a gap; an article whose title doesn't parse resets the check, since it may be the
    missing number.

    One violation is emitted per missing number, so a repair that restores an article
    in the middle of a gap (8, 12 -> 8, 10, 12) lowers the count instead of splitting
    one violation into two. No skip is excused by the missing number's absence: folded
    headings take too many forms ("5. Indemnification.", "A RTICLE V", "ARTICLE FIVE")
    to prove a number absent, so a genuine source skip is hand-accepted.
    """
    violations: List[XMLHardRuleViolation] = []
    previous: Tuple[int, ET.Element] | None = None
    for article_elem in articles:
        key = _article_sort_key(article_elem.attrib.get("title", ""))
        if key is None:
            previous = None
            continue
        if key != float(int(key)):
            continue
        article_num = int(key)
        if previous is not None and article_num > previous[0] + 1:
            previous_num, previous_elem = previous
            missing_numbers = list(range(previous_num + 1, article_num))
            missing = ", ".join(str(n) for n in missing_numbers)
            page_uuids = _merge_page_uuid_targets(
                _collect_page_uuids(previous_elem),
                _collect_page_uuids(article_elem)[:1],
            )
            for _ in missing_numbers:
                violations.append(
                    XMLHardRuleViolation(
                        reason_code=XML_REASON_ARTICLE_NUMBER_GAP,
                        reason_detail=(
                            f"Article number gap: {article_elem.attrib.get('title', '')[:200]!r} follows "
                            f"{previous_elem.attrib.get('title', '')[:200]!r}; missing {missing}."
                        ),
                        page_uuids=page_uuids,
                    )
                )
        previous = (article_num, article_elem)
    return violations


def _sig_page_texts(root: ET.Element) -> List[Tuple[str, str]]:
    """(text, page_uuid) for each page in <sigPages>, in document order."""
    sig_pages = root.find("sigPages")
    if sig_pages is None:
        return []
    pages: List[Tuple[str, str]] = []
    lines: List[str] = [sig_pages.text or ""]
    for child in list(sig_pages):
        if child.tag == "pageUUID":
            pages.append(("\n".join(lines), (child.text or "").strip()))
            lines = [child.tail or ""]
            continue
        lines.append("".join(child.itertext()))
        lines.append(child.tail or "")
    return pages


def _provision_lines_before_witness(text: str) -> List[str]:
    """Lines before IN WITNESS WHEREOF that read like agreement provisions.

    Captions, legends, DocuSign ids and notary blocks are skipped; what's left is a
    sentence with a verb, which on a signature page means the body's last provision
    was labeled as part of the signature page.
    """
    witness = SIG_PAGE_WITNESS_RE.search(text)
    if witness is None:
        return []
    provision_lines: List[str] = []
    for raw_line in text[: witness.start()].split("\n"):
        line = raw_line.strip()
        if not re.search(r"[a-z]", line) or SIG_PAGE_NON_BODY_LINE_RE.search(line):
            continue
        if SIG_PAGE_CAPTION_WORD_RE.search(line) and not SIG_PAGE_OPERATIVE_VERB_RE.search(line):
            continue
        if re.fullmatch(r"\[.*\]|\(.*\)", line):
            continue
        if (
            len(line.split()) >= 6
            and re.search(r"[.;:]$", line)
            and SIG_PAGE_PROVISION_WORD_RE.search(line)
        ):
            provision_lines.append(line)
    return provision_lines


def _sig_page_body_text_violations(root: ET.Element) -> List[XMLHardRuleViolation]:
    for text, page_uuid in _sig_page_texts(root):
        if SIG_PAGE_WITNESS_RE.search(text) is None:
            continue
        provision_lines = _provision_lines_before_witness(text)
        if not provision_lines:
            return []
        return [
            XMLHardRuleViolation(
                reason_code=XML_REASON_SIG_PAGE_BODY_TEXT,
                reason_detail=(
                    "Signature page carries agreement text before IN WITNESS WHEREOF: "
                    f"{provision_lines[0][:200]!r}."
                ),
                page_uuids=(page_uuid,) if page_uuid else (),
            )
        ]
    return []


def find_hard_rule_violations(root: ET.Element) -> List[XMLHardRuleViolation]:
    violations: List[XMLHardRuleViolation] = []
    toc_sequences = extract_toc_section_sequences(root)
    toc_consistent_articles = toc_consistent_article_numbers(root)
    body = root.find("body")
    if body is None:
        return [
            XMLHardRuleViolation(
                reason_code=XML_REASON_MISSING_BODY,
                reason_detail="Missing <body>.",
                page_uuids=(),
            )
        ]

    body_children = [child for child in list(body) if child.tag not in TAG_TREE_SKIP_TAGS]
    if not body_children:
        return [
            XMLHardRuleViolation(
                reason_code=XML_REASON_BODY_HAS_NO_STRUCTURAL_CHILDREN,
                reason_detail="<body> has no structural children.",
                page_uuids=(),
            )
        ]

    if body_children[0].tag != "article":
        violations.append(
            XMLHardRuleViolation(
                reason_code=XML_REASON_BODY_STARTS_NON_ARTICLE,
                reason_detail="<body> must start with <article>.",
                page_uuids=_collect_page_uuids(body_children[0]),
            )
        )
    if any(child.tag != "article" for child in body_children):
        violations.append(
            XMLHardRuleViolation(
                reason_code=XML_REASON_BODY_CONTAINS_NON_ARTICLE_CHILDREN,
                reason_detail="<body> contains non-article structural elements.",
                page_uuids=_collect_page_uuids(body),
            )
        )

    articles = [child for child in body_children if child.tag == "article"]
    if not articles:
        violations.append(
            XMLHardRuleViolation(
                reason_code=XML_REASON_BODY_HAS_NO_ARTICLES,
                reason_detail="<body> has no articles.",
                page_uuids=_collect_page_uuids(body),
            )
        )
        return violations

    if len(articles) < 5:
        violations.append(
            XMLHardRuleViolation(
                reason_code=XML_REASON_TOO_FEW_ARTICLES,
                reason_detail=f"Too few articles: found {len(articles)}, minimum required is 5.",
                page_uuids=_collect_page_uuids(body),
            )
        )

    first_article_num = _extract_article_number_from_elem(articles[0])
    if first_article_num != 1:
        violations.append(
            XMLHardRuleViolation(
                reason_code=XML_REASON_FIRST_ARTICLE_NOT_ONE,
                reason_detail="First body article is not Article I/1.",
                page_uuids=_collect_page_uuids(articles[0]),
            )
        )

    prev_key: float | None = None
    for article_elem in articles:
        article_title = article_elem.attrib.get("title", "")
        key = _article_sort_key(article_title)
        if key is None:
            continue
        # Allow multiple A-suffix sub-articles at the same base (e.g. III-A, III-B
        # or V(B), V(C)) — their keys are equal non-integers (base + 0.5).
        # Still flag duplicate integer keys, which indicate truly repeated articles.
        is_a_suffix = key != float(int(key))
        out_of_order = prev_key is not None and (
            key < prev_key or (key == prev_key and not is_a_suffix)
        )
        if out_of_order:
            violations.append(
                XMLHardRuleViolation(
                    reason_code=XML_REASON_ARTICLES_OUT_OF_ORDER,
                    reason_detail=f"Article out of order: {article_title[:200]!r} (key {key}) follows key {prev_key}.",
                    page_uuids=_collect_page_uuids(article_elem),
                )
            )
        else:
            prev_key = key

    violations.extend(_article_number_gap_violations(articles))

    empty_article_count = 0
    empty_article_page_uuids: List[str] = []
    for article_elem in articles:
        article_title = article_elem.attrib.get("title", "")
        article_num = _extract_article_number_from_elem(article_elem)
        section_children = [c for c in list(article_elem) if c.tag == "section"]
        if not section_children:
            if _article_title_marks_intentionally_empty(article_title):
                continue
            if (
                _article_has_substantive_non_section_content(article_elem)
                and not _article_text_starts_with_section_heading(
                    article_elem,
                    article_num=article_num,
                )
            ):
                continue
            empty_article_count += 1
            for page_uuid in _collect_page_uuids(article_elem):
                if page_uuid not in empty_article_page_uuids:
                    empty_article_page_uuids.append(page_uuid)
            continue

        expected_section_num = 1
        previous_section_elem: ET.Element | None = None
        previous_section_page_uuids: Tuple[str, ...] = ()
        uses_local_one_section_numbering = _article_uses_local_one_section_numbering(
            section_children
        )
        for section_elem in section_children:
            section_title = section_elem.attrib.get("title", "")
            section_page_uuids = _collect_page_uuids(section_elem)
            parsed_numbers = extract_section_numbers(section_title)
            if parsed_numbers is None:
                violations.append(
                    XMLHardRuleViolation(
                        reason_code=XML_REASON_SECTION_TITLE_INVALID_NUMBERING,
                        reason_detail=f"Section title is not a valid numbered section: {section_title[:200]!r} in article {article_title[:200]!r}.",
                        page_uuids=section_page_uuids,
                    )
                )
                continue

            section_article_num, section_num = parsed_numbers
            local_one_numbering_mismatch = (
                article_num is not None
                and article_num != 1
                and section_article_num == 1
                and uses_local_one_section_numbering
            )
            if (
                article_num is not None
                and section_article_num != article_num
                and not local_one_numbering_mismatch
            ):
                mismatch_page_uuids = _target_section_article_mismatch_page_uuids(
                    previous_section_elem=previous_section_elem,
                    section_article_num=section_article_num,
                    section_page_uuids=section_page_uuids,
                )
                violations.append(
                    XMLHardRuleViolation(
                        reason_code=XML_REASON_SECTION_ARTICLE_MISMATCH,
                        reason_detail=f"Section {section_article_num}.{section_num} does not match article {article_num} ({article_title[:200]!r}).",
                        page_uuids=mismatch_page_uuids,
                    )
                )
            if _section_title_has_letter_suffix(section_title):
                # An inserted section (4.3A after 4.3) sits outside the numbering:
                # it neither checks nor advances the counter.
                pass
            elif section_num != expected_section_num:
                toc_suppresses_nonseq = (
                    article_num in toc_consistent_articles
                    or toc_has_matching_local_gap(
                        toc_sequences,
                        article_num=article_num,
                        expected_section_num=expected_section_num,
                        found_section_num=section_num,
                    )
                )
                agreement_absence_suppresses_nonseq = _expected_or_skipped_section_numbers_absent_from_agreement(
                    root,
                    article_num=article_num,
                    expected_section_num=expected_section_num,
                    found_section_num=section_num,
                )
                if not toc_suppresses_nonseq and not agreement_absence_suppresses_nonseq:
                    violations.append(
                        XMLHardRuleViolation(
                            reason_code=XML_REASON_SECTION_NON_SEQUENTIAL,
                            reason_detail=f"Non-sequential section number in article {article_title[:200]!r}: expected {expected_section_num}, found {section_num}.",
                            page_uuids=_target_section_non_sequential_page_uuids(
                                previous_section_elem=previous_section_elem,
                                current_section_elem=section_elem,
                                section_title=section_title,
                                section_article_num=section_article_num,
                                expected_section_num=expected_section_num,
                                found_section_num=section_num,
                                current_page_uuids=section_page_uuids,
                                previous_page_uuids=previous_section_page_uuids,
                            ),
                        )
                    )
                expected_section_num = section_num + 1
            else:
                expected_section_num += 1
            previous_section_elem = section_elem
            previous_section_page_uuids = section_page_uuids

    if empty_article_count > 1:
        violations.append(
            XMLHardRuleViolation(
                reason_code=XML_REASON_TOO_MANY_EMPTY_ARTICLES,
                reason_detail=f"Too many empty articles: found {empty_article_count}, maximum allowed is 1.",
                page_uuids=tuple(empty_article_page_uuids),
            )
        )
    violations.extend(_sig_page_body_text_violations(root))
    return violations
