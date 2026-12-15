# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""Outline: articles, sections, paragraphs and attachments, with their printed numbers."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from etl.domain.reader_index.numbering import (
    _ROMAN_NUM,
    _deroman,
    _norm_num,
    _roman_scheme,
    _roman_to_int,
    _section_num,
)
from etl.domain.reader_index.texts import _Text



# "III. REPRESENTATIONS AND WARRANTIES" is article III too: a Roman number (I-XXXIX), a period and a capital,
# with no "ARTICLE" before it, still goes to group 1
ARTICLE_NUM = re.compile(
    r"^\s*(?:(?:ARTICLE|Article|PART|Part|SECTION|Section)\s+|(?=" + _ROMAN_NUM + r"\.\s+[A-Z]))([IVXLC]+|\d+|[A-Z])\b"
    + r"|^\s*(\d+)\s*[.:]?\s+\D",
)
# A paragraph that opens with one or more enumerators: "(a)", "(a)(i)", "(ii) ..."
ENUM_PREFIX = re.compile(r"^\s*((?:\([A-Za-z0-9]{1,6}\)\s*)+)")
ENUM_TOKEN = re.compile(r"\(([A-Za-z0-9]{1,6})\)")
# "5.16.1 ..." or "Section 5.16.1 ...": a paragraph numbered as a dotted subsection
DECIMAL_PARA = re.compile(r"^\s*(?:(?:Section|SECTION|Sec\.|§)\s*)?(\d+(?:\.\d+){2,})\.?\s")
# "A. No Solicitation." opening a paragraph: a lettered group of the section's "(a)" paragraphs,
# cited as "Section 5.3A(a)" or "Section 5.3(A)(a)"
GROUP_PARA = re.compile(r"^\s*([A-Z])\.\s+\S")
# "VIII.2.1 ...": a dotted paragraph under a Roman article number (Roman schemes only)
ROMAN_DECIMAL_PARA = re.compile(r"^\s*(?:(?:Section|SECTION|Sec\.|§)\s*)?(" + _ROMAN_NUM + r"(?:\.\d+){2,})\.?\s")
# "1.1 ..." opening a paragraph: a section the XML parse left untagged
SECTION_PARA = re.compile(r"^\s*\d+\.\d+[.\s]")
ATTACHMENT_HEADING = re.compile(
    r"^(EXHIBIT|Exhibit|ANNEX|Annex|SCHEDULE|Schedule|APPENDIX|Appendix)\s+([A-Z0-9][A-Z0-9.\-]*)\b"
)

# the enumerators of an attachment heading's number: "Annex 2.02(a)", "Schedule 1.1(b)(ii)"
ATTACHMENT_ENUMS = re.compile(r"(?:\([A-Za-z0-9]{1,6}\))+")

_LOWER_ROMANS = frozenset(
    "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx".split()
)


def _enum_kind(tok: str) -> str:
    if tok.isdigit():
        return "digit"
    if tok.islower():
        return "roman" if tok in _LOWER_ROMANS else "alpha"
    return "ROMAN" if tok.lower() in _LOWER_ROMANS and len(tok) > 1 else "ALPHA"


def _enum_ordinal(tok: str) -> int:
    kind = _enum_kind(tok)
    if kind == "digit":
        return int(tok)
    if kind in ("roman", "ROMAN"):
        return _roman_to_int(tok.upper()) or 0
    return ord(tok.lower()[0]) * 10 + len(tok)  # (a) < (b) < (aa)


def _follows(prev: tuple[str, str], tok: str) -> bool:
    """Whether enumerator `tok` is the next sibling after `prev` (kind, token)."""
    pk, ptok = prev
    if pk == "alpha" and len(ptok) == 1 and len(tok) == 1 and tok.islower():
        return ord(tok) == ord(ptok) + 1  # "(h)" then "(i)" is alpha
    if _enum_kind(tok) != pk:
        return False
    step = 10 if pk in ("alpha", "ALPHA") else 1
    return _enum_ordinal(tok) == _enum_ordinal(ptok) + step


def _classify_tokens(tokens: list[str], prev_by_level: list[tuple[str, str]], doubled: bool = False) -> list[str]:
    """Pick alpha vs roman for ambiguous single letters (i, v, x) using the
    previous sibling at the same level. With `doubled` (a run-on section, R3), also for doubled letters (D2)."""
    kinds = []
    for depth, tok in enumerate(tokens):
        k = _enum_kind(tok)
        if tok in ("i", "v", "x") and depth < len(prev_by_level):
            pk, ptok = prev_by_level[depth]
            if pk == "alpha" and len(ptok) == 1 and ord(tok) == ord(ptok) + 1:
                k = "alpha"
        # D2: "(ii)" right after a "(hh)" paragraph is the next doubled letter, not a roman item under (hh),
        # unless it is the next item of a roman list open below (hh) ("(i)" then "(ii)"); the same for "(xx)" after
        # "(ww)" and "(iii)" after "(hhh)". Only in a run-on section, whose paragraphs then take position letters:
        # elsewhere a paragraph keyed "(ii)" competes with the roman items "(ii)" of a clause list ("clause (ii)
        # above") and makes them ambiguous.
        elif doubled and k == "roman" and len(tok) > 1 and len(set(tok)) == 1 and depth < len(prev_by_level):
            pk, ptok = prev_by_level[depth]
            below = prev_by_level[depth + 1] if depth + 1 < len(prev_by_level) else None
            roman_next = below is not None and below[0] == "roman" and _enum_ordinal(tok) == _enum_ordinal(below[1]) + 1
            if pk == "alpha" and len(ptok) == len(tok) and len(set(ptok)) == 1 and ord(tok[0]) == ord(ptok[0]) + 1 and not roman_next:
                k = "alpha"
        kinds.append(k)
    return kinds


@dataclass
class _Node:
    id: str
    kind: str  # article | section | sub | attachment
    label: str
    title: str
    anchor: dict[str, Any]
    children: list[_Node] = field(default_factory=list)
    inferred: bool = False  # the number comes from _positional_numbers, not from the printed heading

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "kind": self.kind, "label": self.label, "title": self.title, "anchor": self.anchor}
        if self.inferred:
            out["inferred"] = True  # only then, so the payloads of other agreements do not change
        if self.children:
            out["children"] = [c.to_json() for c in self.children]
        return out


@dataclass
class _Outline:
    roots: list[_Node] = field(default_factory=list)
    articles: dict[str, list[_Node]] = field(default_factory=dict)  # "4" -> nodes
    sections: dict[str, list[_Node]] = field(default_factory=dict)  # "7.2" -> nodes
    subs: dict[str, _Node] = field(default_factory=dict)  # "7.2(b)(ii)" -> node
    # Keys of numbered articles with no <section> inside: a flat agreement's
    # "Section 2." items, tagged as articles. Their "(a)" paragraphs are subsections.
    flat_articles: set[str] = field(default_factory=set)
    # (container, ordinal) of paragraphs that became dotted subsection nodes ("5.16.1 ...")
    numbered_paras: set[tuple[str, int]] = field(default_factory=set)
    attachments: dict[str, _Node] = field(default_factory=dict)  # "exhibit a" -> node
    # attachment node id -> the content words of its title ("EXHIBIT L" + "Form of Stockholder Representation Letter")
    attachment_words: dict[str, set[str]] = field(default_factory=dict)
    attachment_titles: dict[str, str] = field(default_factory=dict)  # the same title lines as text (_ENTITY_NAME)
    groups: set[str] = field(default_factory=set)  # lettered group keys: "8.1(A)"
    dup_subs: set[str] = field(default_factory=set)  # paragraph keys printed as their own paragraph twice (D1)
    roman_sections: bool = False  # most sections are numbered "VIII.2" (_roman_scheme): "Section VIII.2(e)" resolves
    para_labels: dict[str, str] = field(default_factory=dict)  # "8.2.1" -> printed "VIII.2.1"
    # the body writes "this Section 8" inside "ARTICLE VIII": its bare "Section N" can mean article N (_self_cites_article)
    self_cited_articles: bool = False
    # container -> (ordinal, depth, key) of its paragraph nodes, built on first use (_nearest_scope)
    para_index: dict[str, list[tuple[int, int, str]]] | None = None
    # R1: section uuid -> the section's own text before its first paragraph node ("Parent shall (i) file ... and (ii) pay")
    lead_text: dict[str, str] = field(default_factory=dict)
    lead_spans: dict[str, list[tuple[int, int]]] = field(default_factory=dict)  # reference spans in lead_text (_lead_loose)
    ids: set[str] = field(default_factory=set)
    unnumbered_sections: int = 0
    positional_sections: int = 0  # sections numbered by position (_positional_numbers)

    def unique_id(self, base: str) -> str:
        if base not in self.ids:
            self.ids.add(base)
            return base
        n = 2
        while f"{base}~{n}" in self.ids:
            n += 1
        self.ids.add(f"{base}~{n}")
        return f"{base}~{n}"


def _lettered_groups(texts: list[str]) -> bool:
    """Whether a section is split into lettered groups "A.", "B.", ... of its own "(a)" paragraphs.

    The groups run A, B, C from the first, at least two of them; "A." comes before any enumerated
    paragraph, and each group's list starts over at (a), (1) or (A), or at (i) unless that (i) only
    continues an (h) or runs on to (j). An "A." list nested inside "(n)" is not a group.
    """
    letters: list[str] = []
    expect_first = False  # the paragraph after a group header, if enumerated, opens a list
    last_alpha = ""  # "(i)" right after "(h)" continues the list rather than starting one
    opened_with_i = False  # a group whose list goes "(i)", "(j)" is an alpha list run on from the last group
    for txt in texts:
        gm = GROUP_PARA.match(txt)
        if gm:
            letters.append(gm.group(1))
            expect_first = True
            continue
        pm = ENUM_PREFIX.match(txt)
        if not pm:
            continue
        if not letters:
            return False
        tok = ENUM_TOKEN.findall(pm.group(1))[0]
        if expect_first and not (tok in ("a", "1", "A") or (tok == "i" and last_alpha != "h")):
            return False
        if opened_with_i and tok == "j":
            return False
        opened_with_i = expect_first and tok == "i"
        expect_first = False
        if len(tok) == 1 and tok.islower():
            last_alpha = tok
    return len(letters) >= 2 and "".join(letters) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(letters)]


_LETTER_TOKEN = re.compile(r"[a-z]{1,4}")
_INLINE_A = re.compile(r"\(a\)")
# "Section 3.02(d)", "3.2 (d)": a citation of a section's lettered paragraph (the vote in _runon_letters)
_PARA_CITE = re.compile(r"(?<![\w.])((?:\d+|[IVXLC]+)\.\d+)\s?\(([a-z]{1,3})\)")
# "... of the Credit Agreement", "Item 5.02(e)": a citation of another document, which does not vote
_OTHER_DOC_AFTER = re.compile(r"(?:\([a-z0-9]{1,6}\))*\s+(?:of|under|in)\s+(?:the\s+)?(?!this\b|hereof\b)[A-Z]")
_OTHER_DOC_BEFORE = re.compile(r"\b(?:Item|Rule|Regulation)\s+$")


def _is_roman_item(tok: str) -> bool:
    """A roman numeral of two or more letters ("ii", "xxi", "xliv"); single letters stay letters (c, d, l)."""
    return tok in _LOWER_ROMANS or (len(tok) > 1 and set(tok) <= set("ivxl") and _roman_to_int(tok.upper()) is not None)


RUNON_MIN_SECTIONS = 3  # an agreement needs this many sections that continue the letters exactly (_runon_letters)


def _letter_succ(tok: str) -> set[str]:
    """The letters that can follow paragraph letter `tok`: "c" -> "d", "z" -> "aa", "hh" -> "ii", "ab" -> "ac"."""
    if not _LETTER_TOKEN.fullmatch(tok):
        return set()
    out: set[str] = set()
    if len(set(tok)) == 1:  # "a", "hh", "zzz": the next letter, doubled as often
        out.add(chr(ord(tok[0]) + 1) * len(tok) if tok[0] != "z" else "a" * (len(tok) + 1))
    if len(tok) == 2:  # "aa", "ab", ... "az", "ba"
        out.add(tok[0] + chr(ord(tok[1]) + 1) if tok[1] != "z" else (chr(ord(tok[0]) + 1) + "a" if tok[0] != "z" else "aaa"))
    return out


def _letter_rank(tok: str) -> int:
    """Order of a paragraph letter: a..z, then aa/ab.. or aa/bb.., then aaa (both two-letter styles compare)."""
    if len(tok) == 1:
        return ord(tok) - 96
    if len(set(tok)) == 1:
        return 26 * (len(tok) - 1) + ord(tok[0]) - 96
    return 26 + (ord(tok[0]) - 97) * 26 + ord(tok[1]) - 96


def _position_letter(k: int) -> str:
    """The k-th paragraph letter (1-based): a..z, then aa, bb, ..."""
    return chr(96 + (k - 1) % 26 + 1) * ((k - 1) // 26 + 1)


def _runon_letters(
    root: ET.Element, by_el: dict[ET.Element, _Text], num_of: Callable[[ET.Element], str | None]
) -> dict[ET.Element, tuple[str, dict[str, str]]]:
    """R3: sections whose paragraph letters continue the letters of the section before ("(d)" opens Section 3.2).

    The filing lost its list restarts. A section qualifies when its first lettered paragraph is the exact successor
    of the last letter of the nearest earlier lettered section, and its own text before that paragraph prints no
    inline "(a)" (a list that began in the section's lead-in). An agreement counts only with at least
    RUNON_MIN_SECTIONS such sections; then any section of it whose first letter ranks above the last letter before
    it (a gap) qualifies too, unless that letter is a roman numeral. Every lettered paragraph of the section must
    belong to the run (a roman item may sit between); a section with a stray letter, or one that opens a roman
    list "(i)", "(ii)", breaks the run. Last, the agreement's own citations vote: when more "N.M(x)" citations of
    these sections fit only the printed letters than fit only the position letters, the drafters cited the
    printed letters, and nothing changes. `num_of` gives a section's number. Returns section -> (the letter before
    the run, printed -> position letter).
    """
    exact: list[ET.Element] = []
    runs: dict[ET.Element, tuple[str, list[str]]] = {}
    prev_last: str | None = None
    body = root.find("body")
    for sec in body.iter("section") if body is not None else ():
        texts = [tn.text for t_el in sec.iter("text") if (tn := by_el.get(t_el)) is not None]
        if _lettered_groups(texts) or any(DECIMAL_PARA.match(t) for t in texts):
            continue
        toks: list[str] = []
        lead: list[str] = []
        for t in texts:
            pm = ENUM_PREFIX.match(t)
            if pm:
                toks.append(ENUM_TOKEN.findall(pm.group(1))[0])
            elif not toks:
                lead.append(t)
        if not toks or not _LETTER_TOKEN.fullmatch(toks[0]):
            continue  # no lettered paragraphs: the run goes on past this section
        t0 = toks[0]
        if t0 in _LOWER_ROMANS and len(toks) > 1 and toks[1] in _LOWER_ROMANS and _roman_to_int(toks[1].upper()) == (_roman_to_int(t0.upper()) or 0) + 1:
            prev_last = None  # "(i)", "(ii)": a roman list opens the section
            continue
        chain = [t0]
        for prev, tok in zip(toks, toks[1:]):
            # "(ii)" right after a roman "(i)" item (not the run's own last letter) continues that roman list
            roman_next = (
                tok in _LOWER_ROMANS and prev in _LOWER_ROMANS and prev != chain[-1]
                and _roman_to_int(tok.upper()) == (_roman_to_int(prev.upper()) or 0) + 1
            )
            if tok in _letter_succ(chain[-1]) and not roman_next:
                chain.append(tok)
        strays = [tok for tok in toks if _LETTER_TOKEN.fullmatch(tok) and tok not in chain and not _is_roman_item(tok)]
        inline_a = any(_INLINE_A.search(t) for t in lead)
        if t0 != "a" and prev_last is not None and not inline_a and not strays:
            if t0 in _letter_succ(prev_last):
                exact.append(sec)
                runs[sec] = (prev_last, chain)
            elif _letter_rank(t0) > _letter_rank(prev_last) and t0 not in _LOWER_ROMANS:
                runs[sec] = (prev_last, chain)
        # after "(a)", "(c)" the run's last letter is unknown; a nested list "(a)".."(p)" under "(t)" ranks below the run
        prev_last = None if any(_letter_rank(tok) > _letter_rank(t0) for tok in strays) else chain[-1]
    if len(exact) < RUNON_MIN_SECTIONS:
        return {}
    maps = {sec: (before, {tok: _position_letter(i + 1) for i, tok in enumerate(chain)}) for sec, (before, chain) in runs.items()}
    letters: dict[str, tuple[set[str], set[str]] | None] = {}  # section number -> (printed, position letters)
    for sec, (_, remap) in maps.items():
        if (num := num_of(sec)) is not None:
            letters[num] = None if num in letters else (set(remap), set(remap.values()))  # a number twice: no vote
    only_printed = only_position = 0
    for tn in by_el.values():
        if tn.region != "body":
            continue
        for m in _PARA_CITE.finditer(tn.text):
            if _OTHER_DOC_AFTER.match(tn.text, m.end()) or _OTHER_DOC_BEFORE.search(tn.text, 0, m.start()):
                continue
            got = letters.get(_norm_num(_deroman(m.group(1))))
            if got:
                printed, position = m.group(2) in got[0], m.group(2) in got[1]
                only_printed += printed and not position
                only_position += position and not printed
    return {} if only_printed > only_position else maps


# "this Section 4.2" inside a section, "this Article IV" inside an article: the text's own statement of the number
THIS_SECTION = re.compile(r"\bthis\s+(?:Section|SECTION)\s+(\d+[A-Z]?\.\d+[A-Z]?)(?![\d.]*\d)")
THIS_ARTICLE = re.compile(r"\bthis\s+(?:Article|ARTICLE)\s+([IVXLC]+|\d+)\b")


@dataclass
class _Positional:
    """Section numbers taken from the text and from position, for headings that print no usable number."""

    sections: dict[ET.Element, str] = field(default_factory=dict)  # section element -> "4.2"
    keys: set[str] = field(default_factory=set)
    # Article element -> its number, only when the article headings cannot be used (then no other article counts)
    articles: dict[ET.Element, str] = field(default_factory=dict)
    printed: set[ET.Element] = field(default_factory=set)  # sections whose printed number stands
    fits: int = 0  # fixed points that sit where counting from the fixed point before them puts them
    misfits: int = 0  # fixed points that do not


def _printed_article_key(title: str, expected: int) -> tuple[str, str] | None:
    """(key, raw) of an article title's printed number."""
    m = ARTICLE_NUM.match(title)
    raw = (m.group(1) or m.group(2)) if m else _glued_roman(title, expected)
    if not raw and (sm := SPELLED_ARTICLE.match(title)):
        # L3: "ARTICLE ONE", "Article Twelve" is article 1, article 12
        return str(_SPELLED.index(sm.group(1).lower()) + 1), sm.group(1)
    if not raw:
        return None
    as_int = _roman_to_int(raw) if not raw.isdigit() else None
    return (str(as_int) if as_int else raw).upper(), raw


def _majority(values: list[str]) -> str | None:
    """The value that more than half of `values` share."""
    if not values:
        return None
    top, n = Counter(values).most_common(1)[0]
    return top if n * 2 > len(values) else None


def _count_between(n: int, fixed: dict[int, int]) -> tuple[dict[int, int], set[int], int, int]:
    """Numbers for items 0..n-1 of which some have a fixed number. A run of other items is counted on from the
    fixed number before it (from 1 at the start); a run with a fixed number after it must end exactly one below
    that number, else the run gets nothing.

    Returns (number per item that got one, the items of the run after the last fixed number, fits, misfits).
    """
    out: dict[int, int] = dict(fixed)
    run: list[int] = []
    prev = fits = misfits = 0
    for i in range(n):
        if i not in fixed:
            run.append(i)
            continue
        if fixed[i] == prev + len(run) + 1:
            fits += 1
            out.update({r: prev + j for j, r in enumerate(run, 1)})
        else:
            misfits += 1
        prev, run = fixed[i], []
    out.update({r: prev + j for j, r in enumerate(run, 1)})
    return out, set(run), fits, misfits


def _collect_articles(body: ET.Element) -> list[tuple[ET.Element, list[ET.Element]]]:
    """Each article in the body with the sections inside it, in document order."""
    arts: list[tuple[ET.Element, list[ET.Element]]] = []

    def collect(el: ET.Element, owner: list[ET.Element] | None) -> None:
        for child in el:
            if child.tag == "article":
                arts.append((child, []))
                collect(child, arts[-1][1])
            elif child.tag == "section":
                if owner is not None:
                    owner.append(child)
            elif child.tag != "text":
                collect(child, owner)

    collect(body, None)
    return arts


def _plan_positions(
    arts: list[tuple[ET.Element, list[ET.Element]]],
    keys: list[str | None],
    printed: dict[ET.Element, str],
    count: Counter[str],
    said: dict[ET.Element, str | None],
    said_count: Counter[str],
) -> _Positional:
    """Section numbers for articles numbered `keys`, from fixed points and counting between them."""
    out = _Positional()
    tail: list[tuple[ET.Element, str]] = []
    fixed_keys: set[str] = set()
    lone: set[ET.Element] = set()
    per_article: list[tuple[str, list[ET.Element], dict[int, int], set[int]]] = []
    for (_, secs), key in zip(arts, keys):
        if not key:
            continue
        own = re.compile(re.escape(key) + r"\.(\d+)")
        fixed: dict[int, int] = {}
        for i, sec in enumerate(secs):
            num = printed.get(sec)
            if num and count[num] == 1 and (m := own.fullmatch(num)):
                fixed[i] = int(m.group(1))
                out.printed.add(sec)
                fixed_keys.add(num)
        per_article.append((key, secs, fixed, set()))
    for key, secs, fixed, stated in per_article:
        own = re.compile(re.escape(key) + r"\.(\d+)")
        for i, sec in enumerate(secs):
            num = said[sec]
            if i not in fixed and num and said_count[num] == 1 and num not in fixed_keys and (m := own.fullmatch(num)):
                fixed[i] = int(m.group(1))
                stated.add(i)
        # A stated number that counting agrees with from nowhere (not from the article's start, not from another
        # fixed point) is either left by an earlier draft ("this Section 3.5" in the sixth section) or follows a
        # section missing from the XML. Its section gets no number, but it still stops the count around it.
        for i in stated:
            if fixed[i] != i + 1 and not any(fixed[j] - fixed[i] == j - i for j in fixed if j != i):
                lone.add(secs[i])
    for key, _, fixed, _ in per_article:
        fixed_keys.update(f"{key}.{n}" for n in fixed.values())
    for key, secs, fixed, stated in per_article:
        numbers, after_last, fits, misfits = _count_between(len(secs), fixed)
        if fixed and secs[max(fixed)] in lone:
            after_last = set()  # nothing is counted on from a stated number that nothing agrees with
            numbers = {i: n for i, n in numbers.items() if i <= max(fixed)}
        # Printed numbers that follow each other say nothing about counting; a stated or a counted one does
        checked = [i for i in fixed if i in stated or (i > 0 and i - 1 not in fixed)]
        good = sum(1 for i in checked if numbers.get(i - 1, 0) == fixed[i] - 1 or (i == 0 and fixed[i] == 1))
        out.fits += good
        out.misfits += len(checked) - good
        for i, n in numbers.items():
            sec, num = secs[i], f"{key}.{n}"
            if sec in out.printed or sec in lone or (i not in fixed and num in fixed_keys):
                continue
            if i in after_last:
                tail.append((sec, num))
            elif num not in out.keys:
                out.sections[sec] = num
                out.keys.add(num)
    if out.fits >= 2 and out.misfits * 5 <= out.fits:
        for sec, num in tail:
            if num not in out.keys:
                out.sections[sec] = num
                out.keys.add(num)
    return out


def _printed_article_keys(arts: list[tuple[ET.Element, list[ET.Element]]]) -> list[str | None]:
    """Each article's printed number, when it is a digit key that no earlier article printed."""
    by_print: list[str | None] = []
    seen: set[str] = set()
    last = 0
    for art, _ in arts:
        pk = _printed_article_key(art.get("title") or "", last + 1)
        key = pk[0] if pk and pk[0].isdigit() and pk[0] not in seen else None
        if key:
            seen.add(key)
            last = int(key)
        by_print.append(key)
    return by_print


def _article_numbers_from_text(
    arts: list[tuple[ET.Element, list[ET.Element]]], by_el: dict[ET.Element, _Text], said: dict[ET.Element, str | None], by_print: list[str | None]
) -> list[str | None]:
    """Article numbers taken from the text: stated numbers, printed ones that agree with them, and counting."""
    # Article numbers from the text
    stated_art: list[str | None] = []
    for art, secs in arts:
        named = [n.split(".")[0] for sec in secs if (n := said[sec])]
        for t in art.iter("text"):
            if t in by_el:
                for m in THIS_ARTICLE.finditer(by_el[t].text):
                    as_int = _roman_to_int(m.group(1)) if not m.group(1).isdigit() else int(m.group(1))
                    if as_int:
                        named.append(str(as_int))
        top = _majority(named)
        stated_art.append(top if top and top.isdigit() else None)
    stated_n = Counter(k for k in stated_art if k)
    printed_n = Counter(k for k in by_print if k)
    fixed_art: dict[int, int] = {}
    for i, key in enumerate(stated_art):
        if key and stated_n[key] == 1:
            fixed_art[i] = int(key)
    stated_pts = sorted(fixed_art.items())
    for i, key in enumerate(by_print):
        if i in fixed_art or not key or printed_n[key] != 1 or stated_n[key]:
            continue
        # A printed article number stands only where counting from the stated ones agrees with it ("1 ARTICLE",
        # "3 ARTICLE", "5 ARTICLE" printed for Articles I, II, III does not)
        before = [p for p in stated_pts if p[0] < i]
        after = [p for p in stated_pts if p[0] > i]
        if before and int(key) != before[-1][1] + i - before[-1][0]:
            continue
        if after and int(key) != after[0][1] - (after[0][0] - i):
            continue
        fixed_art[i] = int(key)
    numbers, after_last, _, _ = _count_between(len(arts), fixed_art)
    # As with sections: a stated article number that counting agrees with from nowhere ("this Section 14.1" left in
    # Article XIII by an earlier draft) numbers neither its article nor the articles counted on from it
    for i, _ in stated_pts:
        if fixed_art[i] != i + 1 and not any(fixed_art[j] - fixed_art[i] == j - i for j in fixed_art if j != i):
            numbers.pop(i, None)
            if i == max(fixed_art):
                for j in after_last:
                    numbers.pop(j, None)
    twice = {n for n, c in Counter(numbers.values()).items() if c > 1}
    by_text: list[str | None] = [str(numbers[i]) if i in numbers and numbers[i] not in twice else None for i in range(len(arts))]
    return by_text


def _positional_numbers(root: ET.Element, by_el: dict[ET.Element, _Text], roman: bool) -> _Positional:
    """Numbers for sections whose headings lost them ("Section i.. Merger.", "Closing.", ".1 Consideration", or
    "Section 1.1" printed in every article).

    Fixed points come first. A printed "N.M" in Article N that no other section prints stands. A section with no
    such heading that says "this Section N.M" about itself (in most of its "this Section" phrases, and as the only
    section to say so) is Section N.M. Between fixed points the sections are counted: the k-th after Section N.M
    is N.(M+k), but only when the count arrives exactly one below the next fixed point. Otherwise a section is
    missing or extra in the XML, and that stretch gets no numbers.

    The stretch after an article's last fixed point (or a whole article with none) has no such check. It is
    numbered only when the agreement shows that counting works in it: at least two self-stated numbers sit where
    the count puts them, and at most one in five does not.

    When the printed article numbers do not get that far (an article prints no usable number, or most printed
    section numbers do not fit the article they sit in), the same is tried with article numbers taken from the
    text: an article is the one its sections name ("this Section 4.2", "this Article IV"), a unique printed number
    stands otherwise, and the articles between are counted like sections. That numbering replaces the printed one
    only if the check above then passes.
    """
    pos = _Positional()
    body = root.find("body")
    if body is None:
        return pos
    arts = _collect_articles(body)
    if not arts:
        return pos
    printed: dict[ET.Element, str] = {}
    count: Counter[str] = Counter()
    said: dict[ET.Element, str | None] = {}
    for _, secs in arts:
        for sec in secs:
            sn = _section_num(sec.get("title") or "", roman)
            if sn:
                printed[sec] = sn[0]
                count[sn[0]] += 1
            said[sec] = _majority(
                [_norm_num(m.group(1)) for t in sec.iter("text") if t in by_el for m in THIS_SECTION.finditer(by_el[t].text)]
            )
    said_count = Counter(v for v in said.values() if v)

    by_print = _printed_article_keys(arts)
    pos = _plan_positions(arts, by_print, printed, count, said, said_count)
    if (pos.fits >= 2 and pos.misfits * 5 <= pos.fits) or len(arts) < 3:
        return pos
    # Every article prints its own number and most printed section numbers stand in it: the printed numbers do
    # get that far. A few "this Section 6.6" phrases that count one article less are stale drafting, not lost numbers.
    if all(by_print) and 2 * len(pos.printed) > len(printed):
        return pos

    # Article numbers from the text
    by_text = _article_numbers_from_text(arts, by_el, said, by_print)
    if by_text == by_print:
        return pos
    alt = _plan_positions(arts, by_text, printed, count, said, said_count)
    if alt.fits >= 2 and alt.misfits * 5 <= alt.fits:
        alt.articles = {art: key for (art, _), key in zip(arts, by_text) if key}
        return alt
    return pos


def _add_subs(
    ol: _Outline, by_el: dict[ET.Element, _Text], el: ET.Element, num: str, uuid: str, node: _Node, run: tuple[str, dict[str, str]] | None = None
) -> None:
    """Subsection nodes under `node` from the numbered paragraphs inside `el`.

    `run` (R3, _runon_letters): the letter before this section's run-on letters and the printed -> position map.
    The section's own paragraph letters then follow position ("(d)" is key "3.2(a)"), and those nodes are inferred.
    """
    seed, remap = run if run else (None, {})

    def make_key(stk: list[tuple[str, str]]) -> tuple[str, bool]:
        if remap and base == num and stk and stk[0][0] == "alpha" and stk[0][1] in remap:
            return base + f"({remap[stk[0][1]]})" + "".join(f"({tk})" for _, tk in stk[1:]), True
        return base + "".join(f"({tk})" for _, tk in stk), False
    stack: list[tuple[str, str]] = []  # (kind, token) per level
    base = num  # the latest dotted paragraph ("5.16.1") owns the "(a)" paragraphs after it
    outer: list[tuple[str, str]] = []  # the section-level stack from before the first dotted paragraph
    foreign = False  # after a dotted paragraph numbered for another section: record nothing
    groups = _lettered_groups([tn.text for t_el in el.iter("text") if (tn := by_el.get(t_el))])
    for t_el in el.iter("text"):
        tn = by_el.get(t_el)
        if tn is None:
            continue
        txt = tn.text
        dm = DECIMAL_PARA.match(txt) or (ROMAN_DECIMAL_PARA.match(txt) if ol.roman_sections else None)
        # "Section 5.12.5 of the Company Disclosure Schedule sets forth ...": a schedule item, not paragraph 5.12.5
        if dm and DISCLOSURE.match(txt[dm.end() :]):
            dm = None
        if dm:
            key = _norm_num(_deroman(dm.group(1)))
            if key != dm.group(1):
                ol.para_labels.setdefault(key, dm.group(1))
            foreign = not key.startswith(num + ".")
            if foreign:
                continue
            if key in ol.subs:
                ol.dup_subs.add(key)
            else:
                sub = _Node(ol.unique_id(f"s{key}"), "sub", key, txt.strip()[:80], {"s": uuid, "t": tn.t})
                ol.subs[key] = sub
                node.children.append(sub)
                ol.numbered_paras.add((uuid, tn.t))
            if base == num:
                outer = stack
            base, stack = key, []
            continue
        if foreign:
            continue
        gm = GROUP_PARA.match(txt) if groups and base == num else None
        if gm:
            key = f"{num}({gm.group(1)})"
            if key in ol.subs:
                ol.dup_subs.add(key)
            else:
                sub = _Node(ol.unique_id(f"s{key}"), "sub", key, txt.strip()[:80], {"s": uuid, "t": tn.t})
                ol.subs[key] = sub
                node.children.append(sub)
            ol.groups.add(key)
            stack = [("GROUP", gm.group(1))]
            continue
        pm = ENUM_PREFIX.match(txt)
        if not pm:
            continue
        tokens = ENUM_TOKEN.findall(pm.group(1))
        # "(b)" after "(a) ...: 5.16.1 ... 5.16.2 ..." continues the section's own list
        og = 1 if outer and outer[0][0] == "GROUP" else 0
        if (
            base != num
            and len(outer) > og
            and _follows(outer[og], tokens[0])
            and not (stack and _follows(stack[0], tokens[0]))
        ):
            base, stack = num, outer[: og + 1]
        g = 1 if stack and stack[0][0] == "GROUP" else 0  # the group letter stays above every level
        # R3: a run-on section's first "(i)" continues the letter before it ("(h)"), so it is not a roman item
        kinds = _classify_tokens(tokens, stack[g:] if stack or seed is None or base != num else [("alpha", seed)], bool(remap))
        level = next((i for i, (k, _) in enumerate(stack) if i >= g and k == kinds[0]), len(stack))
        stack = stack[:level]
        for i, (k, tok) in enumerate(zip(kinds, tokens)):
            stack.append((k, tok))
            key, by_position = make_key(stack)
            if key in ol.subs:
                if i == len(tokens) - 1:  # this paragraph's own number again ("(e)" twice), not "(a)(i)" after "(a)"
                    ol.dup_subs.add(key)
                continue
            parent_key = key[: key.rfind("(")]
            parent_node = ol.subs.get(parent_key, node)
            sub = _Node(ol.unique_id(f"s{key}"), "sub", key, txt.strip()[:80], {"s": uuid, "t": tn.t}, inferred=by_position)
            ol.subs[key] = sub
            parent_node.children.append(sub)


def _add_attachments(ol: _Outline, root: ET.Element, by_el: dict[ET.Element, _Text]) -> None:
    """Attachment nodes ("EXHIBIT C", "Annex 2.02(a)") from the back matter headings, with their title words."""
    back = root.find("backMatter")
    if back is not None:
        titled: _Node | None = None  # the last attachment heading, while its title may go on in the next text
        for t_el in back.iter("text"):
            tn = by_el.get(t_el)
            if tn is None:
                continue
            txt = tn.text.strip()
            m = ATTACHMENT_HEADING.match(txt)
            if titled is not None:
                if not m and len(txt) < 120 and _title_line(txt):  # "EXHIBIT C" then "FORM OF TAX CERTIFICATES"
                    ol.attachment_words[titled.id] |= _content_words(txt)
                    ol.attachment_titles[titled.id] = ol.attachment_titles.get(titled.id, "") + "\n" + txt
                titled = None
            if not m or len(txt) >= 120:
                continue
            num = m.group(2).lower().rstrip(".")
            key = f"{m.group(1).lower()} {num}"
            # "Annex 2.02(a)" keeps its enumerators, so "Annex 2.02(a)" and "Annex 2.02(b)" are two attachments;
            # a bare "Annex 2.02" still finds the first of them
            em = ATTACHMENT_ENUMS.match(txt, m.end(2)) if not m.group(2).endswith(".") else None
            enums = em.group(0) if em else ""
            full = key + enums.lower()
            if full in ol.attachments:  # the same attachment again (a list of exhibits, then the exhibit): more title
                titled = ol.attachments[full]
                ol.attachment_words[titled.id] |= _content_words(txt[m.end(2) :])
                ol.attachment_titles[titled.id] = ol.attachment_titles.get(titled.id, "") + "\n" + txt
                continue
            node = _Node(ol.unique_id("x-" + full.replace(" ", "-")), "attachment", num.upper() + enums, txt, {"s": tn.s, "t": tn.t})
            ol.attachments[full] = node
            _ = ol.attachments.setdefault(key, node)
            ol.roots.append(node)
            ol.attachment_words[node.id] = _content_words(txt[m.end(2) :])
            ol.attachment_titles[node.id] = txt
            titled = node


def _drop_duplicate_subs(ol: _Outline) -> None:
    # Subsections of a duplicated section or flat item can't say which copy they belong to
    dup = [n + "." for n, v in ol.sections.items() if len(v) > 1] + [n + "(" for n, v in ol.sections.items() if len(v) > 1]
    dup += [k + "(" for k in ol.flat_articles if len(ol.articles[k]) > 1]
    if dup:
        prefixes = tuple(dup)
        ol.subs = {k: v for k, v in ol.subs.items() if not k.startswith(prefixes)}
        ol.groups = {k for k in ol.groups if k in ol.subs}


def _inherit_inferred(ol: _Outline) -> None:
    # R2: a paragraph node under an inferred section or article carries the inferred number in its label ("1.2(a)")
    stack = [(n, False) for n in ol.roots]
    while stack:
        n, inherited = stack.pop()
        if n.kind == "sub" and inherited:
            n.inferred = True
        stack.extend((c, n.inferred) for c in n.children)


def _build_outline(root: ET.Element, by_el: dict[ET.Element, _Text]) -> _Outline:
    ol = _Outline()
    ol.roman_sections = _roman_scheme(root)
    pos = _positional_numbers(root, by_el, ol.roman_sections)
    ol.positional_sections = len(pos.sections)
    runon = _runon_letters(
        root, by_el, lambda sec: pos.sections.get(sec) or ((_section_num(sec.get("title") or "", ol.roman_sections) or (None,))[0])
    )
    renumbered: dict[ET.Element, tuple[str, str] | None] = {}  # body sections, once any number is inferred

    def add_section(sec: ET.Element, parent: list[_Node]) -> None:
        stitle = sec.get("title") or ""
        uuid = sec.get("uuid")
        inferred = pos.sections.get(sec)
        sn = (inferred, inferred) if inferred else _section_num(stitle, ol.roman_sections)
        # A printed number that an inferred one took, or one printed under articles numbered by position
        if sn and not inferred and (sn[0] in pos.keys or (pos.articles and sec not in pos.printed)):
            sn = None
        if pos.sections:
            renumbered[sec] = sn
        if not sn or not uuid:
            ol.unnumbered_sections += 1
            return
        num, label = sn
        node = _Node(ol.unique_id(f"s{num}"), "section", label, stitle, {"s": uuid}, inferred=bool(inferred))
        parent.append(node)
        ol.sections.setdefault(num, []).append(node)
        if len(ol.sections[num]) > 1:
            return  # duplicate number after a bad parse: no subsection targets either
        n0 = len(ol.subs)
        _add_subs(ol, by_el, sec, num, uuid, node, runon.get(sec))
        first = min((n.anchor["t"] for n in list(ol.subs.values())[n0:] if "t" in n.anchor), default=None)
        lead = [tn.text for t_el in sec.iter("text") if (tn := by_el.get(t_el)) is not None and (first is None or tn.t < first)]
        if lead:
            ol.lead_text[uuid] = " ".join(lead)
        printed = {num: label} | {k: v for k, v in ol.para_labels.items() if k.startswith(num + ".")}
        if any(k != v for k, v in printed.items()):
            prefixes = sorted(printed, key=len, reverse=True)
            relabel = list(node.children)
            while relabel:  # "8.2(e)" is shown as printed, "VIII.2(e)"; a printed "8.2.1" paragraph keeps its number
                sub = relabel.pop()
                for p in prefixes:
                    if sub.label == p or sub.label.startswith(p + "("):
                        sub.label = printed[p] + sub.label[len(p) :]
                        break
                relabel.extend(sub.children)

    last_article: list[int] = [0]

    def walk(el: ET.Element, parent: list[_Node]) -> None:
        for child in el:
            if child.tag == "article":
                title = child.get("title") or ""
                uuid = child.get("uuid")
                if pos.articles:
                    pk = (pos.articles[child], pos.articles[child]) if child in pos.articles else None
                else:
                    pk = _printed_article_key(title, last_article[0] + 1)
                if pk and uuid:
                    key, raw = pk
                    if key.isdigit():
                        last_article[0] = int(key)
                    node = _Node(ol.unique_id(f"a{key}"), "article", raw, title, {"s": uuid}, inferred=bool(pos.articles))
                    parent.append(node)
                    ol.articles.setdefault(key, []).append(node)
                    # flat: no <section> inside, and no "1.1 ..." paragraphs a parse left untagged
                    if (
                        key.isdigit()
                        and child.find(".//section") is None
                        and not any(
                            SECTION_PARA.match(by_el[t].text) for t in child.iter("text") if t in by_el
                        )
                    ):
                        ol.flat_articles.add(key)
                        if len(ol.articles[key]) == 1:
                            _add_subs(ol, by_el, child, key, uuid, node)
                    walk(child, node.children)
                else:
                    walk(child, parent)
            elif child.tag == "section":
                add_section(child, parent)
            elif child.tag != "text":
                walk(child, parent)

    body = root.find("body")
    if body is not None:
        walk(body, ol.roots)
    if renumbered:  # the texts of those sections: "clause (b)" and a term's "in Section ..." go by the new number
        for tn in by_el.values():
            if tn.section_el in renumbered:
                tn.section_key, tn.section_label = renumbered[tn.section_el] or (None, None)

    _add_attachments(ol, root, by_el)
    _drop_duplicate_subs(ol)
    _inherit_inferred(ol)
    return ol


GLUED_ARTICLE = re.compile(r"^\s*(?:ARTICLE|Article)\s+([IVXLC]+)[A-Z]")


# heading_titles._split_glued_roman fixes the same glued heading in the XML builder,
# with other rules: it also splits off the title and checks the title words. The two
# stay apart because their acceptance rules differ.
def _glued_roman(title: str, expected: int) -> str | None:
    """'ARTICLE VIISURVIVAL' (a missing space in the source): accept the roman
    prefix only when it is the next article number in sequence."""
    m = GLUED_ARTICLE.match(title)
    if not m:
        return None
    letters = m.group(1)
    for n in range(len(letters), 0, -1):
        if _roman_to_int(letters[:n]) == expected:
            return letters[:n]
    return None


def _container_label(tn: _Text) -> str:
    """Where a span lives, for the redaction teaser ("Defined in Section 1.1")."""
    if tn.section_key:
        return f"Section {tn.section_label or tn.section_key}"
    return tn.region


# Patterns and helpers that the outline shares with cross-reference resolution (xrefs.py)
DISCLOSURE = re.compile(
    # "of the Seller’s Disclosure Letter", "item 1 of the ...", "Disclosure ----- Schedule" across a page break;
    # "of Seller’s Disclosure Schedule": a possessive name with no article (the same opening as OTHER_DOC)
    # R5: not a bankruptcy court's "Disclosure Statement Order" or the "Debtors’ Disclosure Statement"
    r"^\s*(?:\([^)]*\)\s*)*(?:item\s+\d+\s+)?(?:of|to|in|under)\s+(?:(?:the|such|any|each)\s+|(?=[A-Z][\w\-]*[’']s\s))"
    + r"(?!(?:[A-Z][\w\-’']*\s+){0,3}?Debtors?(?:[’']s?)?\s+Disclosure\s+Statement)"
    + r"(?:[A-Z][\w\-’']*\s+){0,4}(?:(?i:disclosure[\s\-–—_]+(?:schedules?|letter|memorandum|statements?))|Schedules)\b(?![\s\-–—_]+Order\b)"
    # R5: "Section A of Power Disclosure Letter": one or two capitalized words and no article
    + r"|^\s*(?:\([^)]*\)\s*)*(?:of|to|in|under)\s+(?:[A-Z][\w\-]*\s+){1,2}(?i:disclosure[\s\-–—_]+(?:schedules?|letter|memorandum))\b"
    # "of the Company Schedule of Exceptions"; not "this Article VI to such Schedule of Exceptions" (its own article)
    + r"|^\s*(?:\([^)]*\)\s*)*(?:of|in|on)\s+(?:(?:the|such|any|each)\s+|(?=[A-Z][\w\-]*[’']s\s))(?:[A-Z][\w\-’']*\s+){0,4}Schedule\s+of\s+Exceptions\b",
)
_SPELLED: tuple[str, ...] = tuple("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())
# "Article Three"
SPELLED_ITEM = re.compile(r"(" + "|".join(w.capitalize() + "|" + w.upper() for w in _SPELLED) + r")\b")
# "ARTICLE ONE": an article title that spells its number
SPELLED_ARTICLE = re.compile(r"^\s*(?:ARTICLE|Article)\s+" + SPELLED_ITEM.pattern)


# words that name no particular document, so a shared one says nothing about which attachment is meant
_TITLE_STOPWORDS = frozenset(
    "form forms exhibit exhibits annex annexes schedule schedules appendix appendices attached hereto agreement "
    "agreements letter letters document documents copy omitted intentionally page pages follow following "
    "this that with from into such each party parties hereof herein thereof between among amended restated "
    "company parent buyer seller purchaser merger closing corporation corp limited holding "
    # drafting words that name no document (0.10.0 reads: "second", "subject", "stock", "corp" and "asset" made the
    # only bad links)
    "first second third fourth subject stock share number certain matter period time term date amount section "
    "article other general provision applicable respect asset effective".split()
)
_TITLE_VERB = re.compile(r"\b(?:is|are|was|were|be|been|shall|will|may|made|entered|has|have|hereby|sets?)\b", re.I)


def _title_line(text: str) -> bool:
    """X1: the line after "EXHIBIT D" is its title when it is all capitals, starts with "Form(s) of", or has 12
    words or fewer, no final period and no sentence verb. "This Escrow Agreement ... is made as follows." is text."""
    s = text.strip()
    letters = [c for c in s if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return True
    if re.match(r"\[?\s*forms?\s+of\b", s, re.I):
        return True
    return len(s.split()) <= 12 and not s.endswith(".") and _TITLE_VERB.search(s) is None


def _content_words(text: str) -> set[str]:
    """Lowercase words of four letters or more, a plural "s" removed, without _TITLE_STOPWORDS."""
    words = {w[:-1] if w.endswith("s") and not w.endswith("ss") else w for w in re.findall(r"[a-z]{4,}", text.lower())}
    return words - _TITLE_STOPWORDS - {w[:-1] for w in _TITLE_STOPWORDS if w.endswith("s")}
