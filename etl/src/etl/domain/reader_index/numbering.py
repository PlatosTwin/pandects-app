# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""Roman numerals and printed section numbers."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET



# _roman_to_int reads any run of i, v, x, l and c in either case and does not check
# that the numeral is well formed ("iiii" is 4). Callers match a strict pattern first
# (_ROMAN_NUM, _LOWER_ROMANS, GLUED_ARTICLE). The other Roman parsers in domain/
# (heading_titles, xml_hard_rules, xml_tag_repairs, page_furniture/nonbody) apply other
# rules. This one stays separate, because a change here changes reader payloads.
_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}


def _roman_to_int(s: str) -> int | None:
    s = s.lower()
    if not s or any(ch not in _ROMAN for ch in s):
        return None
    total, prev = 0, 0
    for ch in reversed(s):
        v = _ROMAN[ch]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total


# I-XXXIX: a bare "L" or "C" leading a dotted number is a French code article
# ("Article L.233-3") or a lettered section ("Section C.6"), not a Roman article
_ROMAN_NUM = r"(?:X{0,3}(?:IX|IV|V?I{1,3}|V)|X{1,3})"
_ROMAN_LEAD = re.compile(r"^(" + _ROMAN_NUM + r")(?=\.\d)")


def _deroman(num: str) -> str:
    """'VIII.2(e)' is '8.2(e)': a Roman article number leading a dotted section number."""
    m = _ROMAN_LEAD.match(num)
    n = _roman_to_int(m.group(1)) if m else None
    return f"{n}{num[m.end():]}" if m and n else num


# "Section VIII.2": some agreements number sections under their Roman article number
SECTION_NUM = re.compile(
    r"^\s*(?:Section|SECTION|Sec\.|§)?\s*(\d+[A-Z]?(?:\.\d+[A-Z]?)+|" + _ROMAN_NUM + r"(?:\.\d+[A-Z]?)+|\d+[A-Z]?)\.?(?=\s|$)",
)


def _norm_num(num: str) -> str:
    """'7.02' and '7.2' collide; letters like 5A are kept."""
    parts = []
    for p in num.split("."):
        m = re.match(r"0*(\d+)([A-Z]?)$", p)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else p)
    return ".".join(parts)


def _roman_scheme(root: ET.Element) -> bool:
    """Whether the body numbers its sections "VIII.2": at least three, and most of its sections. A stray
    "I.1" section (an embedded plan) or lettered articles ("C.1" among "A.1", "B.1") are not a scheme."""
    body = root.find("body")
    titles = [sec.get("title") or "" for sec in body.iter("section")] if body is not None else []
    roman = sum(1 for t in titles if (m := SECTION_NUM.match(t)) and _ROMAN_LEAD.match(m.group(1)))
    return roman >= 3 and roman * 2 > len(titles)


def _section_num(title: str, roman: bool) -> tuple[str, str] | None:
    """(key, label) of a section title's number, or None when it has none. "VIII.2" counts only in a
    Roman scheme."""
    m = SECTION_NUM.match(title)
    if not m or (not roman and _ROMAN_LEAD.match(m.group(1))):
        return None
    return _section_key(m.group(1))


def _section_key(printed: str) -> tuple[str, str]:
    """(key, label): "VIII.2" is keyed "8.2", like the article it sits in, and keeps its printed label."""
    key = _norm_num(_deroman(printed))
    return key, (printed if _ROMAN_LEAD.match(printed) else key)
