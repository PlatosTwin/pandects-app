# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""Defined terms: declarations and the forms their uses take."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from etl.domain.reader_index.texts import _INDEXED_REGIONS, _Text



_Q_OPEN = "“\""
_Q_CLOSE = "”\""
_TERM = r"[A-Z0-9$][^“”\"]{0,80}?"
# Run declarations: a run of quoted terms ('"Tax" or "Taxes"', '"Liberty Media Affiliate," "Affiliate
# of Liberty Media" and similar phrases') before a keyword declares each of them. Quotes are paired
# first (_quoted_spans), then the run is walked back from the keyword, so matching stays linear.
# "Foo" means / shall mean / is defined as / as used herein, also after a short qualifier
# ('"Affiliate" of any Person means', '"Material Adverse Effect" on the Company means')
DEF_MEANS_KW = re.compile(r"(?:shall\s+)?(?:means?\b|is defined(?!\s+in\b)|as used herein|refers?\s+to\b)")
# ('"Beneficial Owner" and derivatives thereof, with respect to any Shares, mean', '"X" or "Y," or a
# variation thereof, means', '"KNOWLEDGE" with respect to (i) the Company means', '"X" as of any time shall mean')
_MEANS_GAP = re.compile(
    r"\s*(?:\([^)]*\)\s*)?(?:,\s*)?(?:(?:and|or)\s+(?:a\s+)?(?:derivatives?|variations?)\s+thereof\s*,?\s*)?(?:as\s+used\s+(?:in\s+this\s+Agreement|herein)\s*,?\s*)?"
    + r"(?:(?:when\s+used\s+)?(?:of|on|for|in relation to|in respect of|with respect to|on or with respect to|as applied to|as of)\s+(?:[^“”\".;:()]|\([a-z0-9]{1,4}\)){1,60}?,?\s+)?"
)
# '"Expenses" includes ...' opening a paragraph (or a definition item) is a definition
DEF_INCLUDES_KW = re.compile(r"(?:shall\s+)?includes?\b|shall\s+include\b")
_ITEM_START = re.compile(r"^\s*(?:\([A-Za-z0-9]{1,4}\)\s*|[A-Za-z0-9]{1,3}[.)]\s+)?$")
# "Controlled" and "Controlling" have correlative meanings; the terms "X" and "Y" have meanings
# that correspond to the foregoing
DEF_CORRELATIVE_KW = re.compile(
    r"(?:shall\s+)?(?:have|has)\s+(?:the\s+)?(?:correlative|correlated|corresponding|meanings?\s+(?:that\s+)?correspond)"
)
_CORRELATIVE_GAP = re.compile(r"\s*,?\s*")
_RUN_JOIN = re.compile(r"\s*,?\s*(?:(?:or|and|and/or)\s+)?")
_RUN_TAIL = re.compile(r",?\s+(?:and|or)\s+similar\s+(?:phrases|terms|expressions)(?:\s+used\s+in\s+this\s+Agreement)?")
_RUN_LOOKBACK = 120
_REFERENCES_TO = re.compile(r"\breferences?\b[^.;“”\"]{0,60}\bto\s+(?:the\s+)?$")


# "U.S.", "Vandalia Corp.": the final period belongs to the term
_ABBREV_END = re.compile(r"(?:\b[A-Z]\.[A-Z]\.|\b(?:Corp|Inc|Co|Ltd|Bros|L\.P|N\.A|S\.A)\.)$")


def _quoted_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of the inside of each quoted phrase. Curly quotes pair by direction; straight
    quotes pair in order. A trailing comma or period inside the quotes is not part of the phrase."""
    spans: list[tuple[int, int]] = []
    open_at: int | None = None
    for i, ch in enumerate(text):
        # "(c) ”Knowledge” of any person": a closing curly quote used to open, after a space and before a capital
        opens_right = ch == "”" and open_at is None and (i == 0 or text[i - 1] in " (\t") and text[i + 1 : i + 2].isupper()
        if ch == "“" or (ch == '"' and open_at is None) or opens_right:
            open_at = i + 1
        elif (ch == "”" or ch == '"') and open_at is not None:
            end = i
            while end > open_at and text[end - 1] in ",." and not _ABBREV_END.search(text, open_at, end):
                end -= 1
            if 0 < end - open_at <= 80:
                spans.append((open_at, end))
            open_at = None
    return spans


def _run_before(text: str, spans: list[tuple[int, int]], pos: int, gap: re.Pattern[str]) -> list[tuple[int, int]]:
    """The run of quoted spans that ends just before ``pos``, joined by commas, "or" and "and"."""
    i = next((k for k in range(len(spans) - 1, -1, -1) if spans[k][1] < pos), None)
    if i is None:
        return []
    # skip a trailing comma/period and the closing quote
    between = text[spans[i][1] : pos].lstrip(",.")[1:]
    m_tail = _RUN_TAIL.match(between)
    if m_tail:
        between = between[m_tail.end() :]
    if len(between) > _RUN_LOOKBACK or not gap.fullmatch(between):
        return []
    run = [spans[i]]
    while i > 0:
        prev = spans[i - 1]
        # text between the previous closing quote and this opening quote
        trail = text[prev[1] : prev[1] + 1]
        joint = text[prev[1] : spans[i][0] - 1].lstrip(",.")[1:]
        # a period inside the quotes ends the sentence; bare whitespace joins only '"X," "Y"'
        comma = trail == "," or joint.lstrip().startswith(",")
        if trail == "." or not _RUN_JOIN.fullmatch(joint) or (not joint.strip() and not comma):
            break
        run.insert(0, prev)
        i -= 1
    # a letter or digit right before the first opening quote means the quotes are mispaired
    first_open = run[0][0] - 1
    if first_open > 0 and (text[first_open - 1].isalnum()):
        return []
    return run


# (the "Company"), (each, a "Party"), (collectively, the "Sellers"), ("Parent")
DEF_PAREN = re.compile(
    rf"\(\s*(?:(?:together|collectively|individually|each|each of which|any such|such|hereinafter|herein)[^{_Q_OPEN})]*?\s+)?(?:the\s+|a\s+|an\s+|this\s+)?[{_Q_OPEN}]({_TERM})[{_Q_CLOSE}](?:\s*(?:or|and)\s+(?:the\s+|a\s+|an\s+)?[{_Q_OPEN}]({_TERM})[{_Q_CLOSE}])?\s*\)",
)
# (the entity so determined, the "EBITDA Expert"), (jointly, a "Parent Corporate Event")
DEF_PAREN_LEADIN = re.compile(rf"\(\s*[^()“”\"]{{1,80}}?,\s*(?:the|a|an)\s+[{_Q_OPEN}]({_TERM})[{_Q_CLOSE}]\s*\)")
# a quoted term inside a parenthetical that ends with a quoted term: "(the time ... being the
# "Effective Time")", "(the "Cash Consideration" and together with ..., the "Merger Consideration")"
_PAREN_TAIL_TERM = re.compile(rf"[{_Q_OPEN}][^{_Q_OPEN}{_Q_CLOSE}]{{1,80}}[,.]?[{_Q_CLOSE}]\s*$")
_PAREN_TERM = re.compile(
    rf"(?:^|(?<=[\s,(]))(?:(\w+)\s+)?(?:the|a|an|this)\s+[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}]|^\s*[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}]"
    + rf"|(?<=[\s,(])(?:collectively|together|individually)\s*,?\s+[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}]"
)
# '(a "Certificate", it being understood ...)': a parenthetical that opens with a declared term and runs on
DEF_PAREN_RUNON = re.compile(rf"\(\s*(?:the|a|an|each)\s+[{_Q_OPEN}]({_TERM})[,]?[{_Q_CLOSE}]\s*,\s*(?:it\s+being|which|provided|in\s+each\s+case|including|it\s+is)\b")
# "the X" after these words refers to a term ("as defined in the "Credit Agreement"", "together
# with the "Common Exchange Ratio"") rather than declaring it
_PAREN_REF_WORDS = frozenset("of in under to by with from for into on at pursuant per than".split())
_PAREN_MAX = 400
# referred to herein as "Compaq Broad Plans", being referred to herein as the "Merger Effective Time"
DEF_AS = re.compile(rf"\b(?:(?:referred\s+(?:to\s+)?|defined\s+)(?:herein\s+|hereinafter\s+|below\s+|in\s+this\s+Agreement\s+)?as|(?:herein\s+)?called(?:\s+herein)?)\s+(?:the\s+|a\s+|an\s+)?[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}]")
# '... referred to herein as the "Balance Sheet" and the date thereof as the "Balance Sheet Date"',
# '... referred to herein as a "Material Contract" and collectively, the "Material Contracts"'
_AS_MORE = re.compile(
    rf"\s*(?:,\s*)?(?:and|or)\s+(?:[^.;“”\"]{{0,80}}?\bas\s+|(?:collectively|together|individually|each)\s*,?\s*)(?:the\s+|a\s+|an\s+)?[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}]"
)
# the term "Material Adverse Effect," when used ..., means; not "the use of the term "X" in Section 6.2"
DEF_THE_TERM = re.compile(
    rf"\b(?i:the\s+term)\s+[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}](?:\s*or\s+[{_Q_OPEN}][^{_Q_OPEN}{_Q_CLOSE}]{{1,80}}[{_Q_CLOSE}])?\s*,?\s*(?:(?:when|as)\s+used\b[^.;]{{0,160}}?,?\s*)?(?:shall\s+)?(?:means?\b|refers?\s+to\b|includes?\b|include\b)"
)
# 'As used herein, a "Tax Protection Agreement" is an agreement ...', 'The "Parent Measurement Price"
# shall be the ...': a sentence that opens on a quoted term and says what it is
DEF_IS = re.compile(
    rf"(?:^|(?<=[.;:]\s)|(?<=herein,\s)|(?<=Agreement,\s))(?:The|the|A|An|a|an)\s+[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}]\s+(?:is|shall\s+be|will\s+be)\s+(?:an?|the|its)\s"
)
# Unquoted glossary entries, "Business Day: any day other than ...": counted only in a container with
# at least _COLON_GLOSSARY_MIN of them, so a stray "Note: ..." is never a term
COLON_ENTRY = re.compile(r"^\s*((?:[A-Z0-9][\w&.’'/\-]*|of|and|or|the|to|for|in|on|by)(?:\s+(?:[A-Z0-9][\w&.’'/\-]*|of|and|or|the|to|for|in|on|by)){0,8}):\s+\S")
_COLON_GLOSSARY_MIN = 5
_DEFS_TITLE = re.compile(r"defin|interpretation|glossary", re.IGNORECASE)
# words that name parts of a document: 'the terms "Article", "Section" and "Exhibit" refer to ...' sets a
# reading rule, and treating them as terms would mark every cross-reference as a term use
_DOC_PART_WORDS = frozenset(
    (
        "article articles section sections subsection subsections clause clauses paragraph paragraphs subparagraph "
        + "schedule schedules exhibit exhibits annex annexes appendix appendices recital recitals part parts preamble"
    ).split()
)
_NOTICE_LABELS = frozenset(
    "attention attn facsimile facsimile no fax fax no telephone telephone no phone tel e-mail email by name title address copy copies with a copy to telecopy telecopier date re note its".split()
    + ["facsimile no", "telephone no", "fax no", "with a copy to", "e-mail address"]
)
# All references to "$" or "dollar" are to U.S. dollars
DEF_REFERENCES = re.compile(
    rf"\breferences?\s+(?:[^“”\".;]{{0,40}}?\s+)?to\s+[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}](?:\s*,?\s*(?:or|and)\s+[{_Q_OPEN}]([^{_Q_OPEN}{_Q_CLOSE}]{{1,80}}?)[,.]?[{_Q_CLOSE}])?\s+(?:are|is|shall\s+be|means?)\b"
)
# "Foo" has the meaning set forth in Section 3.2 / is defined in Section 3.2
DEF_POINTER = re.compile(
    rf"[{_Q_OPEN}]({_TERM})[{_Q_CLOSE}]\s*(?:shall\s+)?(?:has|have|is)\s+(?:the\s+meanings?\s+(?:set\s+forth|given|ascribed|assigned|specified)\s+(?:to\s+(?:it|such term|them)\s+)?in|defined\s+in)\s+(Section|Article|Exhibit|Schedule|Annex)\s+([0-9A-Z.()]*[0-9A-Z)])",
)
# "Buyer" shall have the meaning set forth in the introductory paragraph / the Preamble / the Parent
# Charter: a pointer whose target is not a numbered provision
DEF_POINTER_OTHER = re.compile(
    rf"[{_Q_OPEN}]({_TERM})[,.]?[{_Q_CLOSE}]\s*(?:shall\s+)?(?:has|have)\s+the\s+meanings?\s+(?:set\s+forth|given|ascribed|assigned|specified|provided)"
    + r"(?:\s+(?:to\s+(?:it|such\s+term|them)|thereto|therefor))?\s+(?:in|on|by)\s+(?:the\s+)?([^.;“”\"]{1,60}?)\s*(?:hereto|hereof)?\s*[.;]?\s*$"
)


_SO_CALLED = re.compile(r"so[\s-]called\s+[“\"]$", re.IGNORECASE)
_NUMBER_LIKE = re.compile(r"[\d$.,%\s]+")
# a quoted section title after its number, 'Section 2.3 ("Capitalization, Etc.")', is not a declaration
_TITLE_AFTER_NUMBER = re.compile(r"\b(?:Sections?|Articles?)\s+[\dIVXLC][\w.()]*\s*\(\s*[“\"]$")


def _is_term(t: str, doc_part_ok: bool = False) -> bool:
    """A declared term starts with a capital, a digit or a symbol ("$"), or is a lowercase-first
    acronym with an internal capital ("cGMP"). Lowercase words ("dollars", "control") are not terms."""
    if not t or ";" in t or (t != "$" and _NUMBER_LIKE.fullmatch(t)) or (t.casefold() in _DOC_PART_WORDS and not doc_part_ok):
        return False
    if t[0].isupper() or t[0].isdigit() or t[0] == "$":
        return True
    return " " not in t and any(ch.isupper() for ch in t[1:])


def _paren_terms(text: str) -> list[tuple[str, int, int]]:
    """Terms declared inside parentheticals that end with a quoted term."""
    out: list[tuple[str, int, int]] = []
    stack: list[int] = []
    for i, ch in enumerate(text):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            start = stack.pop()
            body = text[start + 1 : i]
            if len(body) > _PAREN_MAX or not _PAREN_TAIL_TERM.search(body):
                continue
            for m in _PAREN_TERM.finditer(body):
                g = next(k for k in (2, 3, 4) if m.group(k))
                if m.group(1) and m.group(1).lower() in _PAREN_REF_WORDS:
                    continue
                out.append((m.group(g).strip(), start + 1 + m.start(g), start + 1 + m.end(g)))
    return out


# Glossary layout: 'Acquisition Proposal. "Acquisition Proposal" shall mean ...'. The
# leading heading repeats the term; it is not a use. f_xml.py does not tag these
# as <definition> yet (design decision 11.5), so the enricher catches them here.
GLOSSARY_ENTRY = re.compile(rf"^\s*([A-Z0-9][^“”\".]{{0,80}}?)\.\s+[{_Q_OPEN}]([^{_Q_CLOSE}]+)[{_Q_CLOSE}]")

_KIND_RANK = {"element": 0, "means": 1, "paren": 2, "pointer": 3}

# Single-word terms that are ordinary English words. They get low confidence, no
# sentence-initial matches, and the reader hides them by default (decision 11.7).
COMMON_WORD_TERMS = frozenset(
    """
    action actions affiliate affiliates agreement agreements assets business code contract
    contracts damages day days effect employee employees law laws liabilities liability losses
    material notice order orders party parties person persons plan plans property representatives
    securities shares sub subsidiary subsidiaries tax taxes term transactions year
    """.split()
)


@dataclass
class _Decl:
    term: str
    kind: str
    tn: _Text
    start: int
    end: int
    pointer: str | None = None
    doc_part_ok: bool = False


def _collect_declarations(root: ET.Element, texts: list[_Text], by_el: dict[ET.Element, _Text]) -> list[_Decl]:
    found: list[_Decl] = []
    for d in root.iter("definition"):
        first = d.find("text")
        tn = by_el.get(first) if first is not None else None
        if tn is None:
            continue
        m = re.match(rf"\s*[{_Q_OPEN}]([^{_Q_CLOSE}]+)[{_Q_CLOSE}]", tn.text)
        if m:
            # a glossary pointer wrapped in <definition> ("X" has the meaning set forth in ...) is
            # still a pointer
            pm = DEF_POINTER.match(tn.text.lstrip())
            om = DEF_POINTER_OTHER.match(tn.text.lstrip())
            if pm:
                found.append(_Decl(m.group(1).strip(), "pointer", tn, m.start(1), m.end(1), f"{pm.group(2)} {pm.group(3)}"))
            elif om:
                found.append(_Decl(m.group(1).strip(), "pointer", tn, m.start(1), m.end(1), om.group(2).strip()))
            else:
                found.append(_Decl(m.group(1).strip(), "element", tn, m.start(1), m.end(1)))
    for tn in texts:
        if tn.region not in _INDEXED_REGIONS:
            continue
        pointer_starts: set[int] = set()
        for m in DEF_POINTER.finditer(tn.text):
            pointer_starts.add(m.start())
            found.append(_Decl(m.group(1).strip(), "pointer", tn, m.start(1), m.end(1), f"{m.group(2)} {m.group(3)}"))
        off = len(tn.text) - len(tn.text.lstrip())
        om = DEF_POINTER_OTHER.match(tn.text, off)
        if om:
            pointer_starts.add(off)
            found.append(_Decl(om.group(1).strip(), "pointer", tn, om.start(1), om.end(1), om.group(2).strip()))
        # a run of quoted terms before "means" or "have correlative meanings" declares each of them
        spans = _quoted_spans(tn.text)
        for kw, gap in ((DEF_MEANS_KW, _MEANS_GAP), (DEF_CORRELATIVE_KW, _CORRELATIVE_GAP)):
            for m in kw.finditer(tn.text):
                run = _run_before(tn.text, spans, m.start(), gap)
                if run and run[0][0] - 1 in pointer_starts:
                    continue
                # 'references in this Agreement to the "X" and the "Y" shall refer to ...' is a reading rule
                if run and _REFERENCES_TO.search(tn.text, max(0, run[0][0] - 80), run[0][0] - 1):
                    continue
                for a, b in run:
                    # '"Exhibits" means the exhibits listed ...' defines a document part on purpose
                    own = len(run) == 1 and m.group(0).rstrip().endswith(("mean", "means")) and bool(_ITEM_START.match(tn.text[: a - 1]))
                    found.append(_Decl(tn.text[a:b].strip(), "means", tn, a, b, doc_part_ok=own))
            for m in DEF_INCLUDES_KW.finditer(tn.text):
                run = _run_before(tn.text, spans, m.start(), _MEANS_GAP)
                lead = tn.text[: run[0][0] - 1] if len(run) == 1 else ""
                if len(run) == 1 and (_ITEM_START.match(lead) or re.search(r"[.;:]\s+$", lead)):
                    a, b = run[0]
                    found.append(_Decl(tn.text[a:b].strip(), "means", tn, a, b))
        for m in DEF_PAREN.finditer(tn.text):
            for g in (1, 2):
                if m.group(g):
                    found.append(_Decl(m.group(g).strip(), "paren", tn, m.start(g), m.end(g)))
        for term, a, b in _paren_terms(tn.text):
            found.append(_Decl(term, "paren", tn, a, b))
        for m in DEF_PAREN_RUNON.finditer(tn.text):
            found.append(_Decl(m.group(1).strip(), "paren", tn, m.start(1), m.end(1)))
        for m in DEF_PAREN_LEADIN.finditer(tn.text):
            found.append(_Decl(m.group(1).strip(), "paren", tn, m.start(1), m.end(1)))
        for m in DEF_AS.finditer(tn.text):
            found.append(_Decl(m.group(1).strip(), "paren", tn, m.start(1), m.end(1)))
            pos = m.end()
            while (more := _AS_MORE.match(tn.text, pos)) is not None:
                found.append(_Decl(more.group(1).strip(), "paren", tn, more.start(1), more.end(1)))
                pos = more.end()
        for m in DEF_THE_TERM.finditer(tn.text):
            found.append(_Decl(m.group(1).strip(), "means", tn, m.start(1), m.end(1)))
        for m in DEF_IS.finditer(tn.text):
            found.append(_Decl(m.group(1).strip(), "means", tn, m.start(1), m.end(1)))
        for m in DEF_REFERENCES.finditer(tn.text):
            # only symbols ("$", "US$"): 'references to "Schedules" shall be to ...' and 'each reference
            # to "Chairman of the Board" shall be amended' are not definitions
            for g in (1, 2):
                if m.group(g) and not m.group(g)[0].isalpha():
                    found.append(_Decl(m.group(g).strip(), "means", tn, m.start(g), m.end(g)))
    colon: dict[str, list[tuple[_Text, re.Match[str]]]] = {}
    # only inside a body section titled as definitions: charter articles ("FIRST: The name ..."),
    # signature blocks ("By:", "Name:") and form fields use the same layout
    defs_sections = {el.get("uuid") for el in root.iter("section") if _DEFS_TITLE.search(el.get("title") or "")}
    for tn in texts:
        if tn.region == "body" and tn.s in defs_sections and (m := COLON_ENTRY.match(tn.text)) and m.group(1)[0].isupper():
            colon.setdefault(tn.s, []).append((tn, m))
    for entries in colon.values():
        # notice blocks ("Attention:", "Facsimile No.:", "By:") repeat a few labels with short values
        entries = [(tn, m) for tn, m in entries if m.group(1).strip().rstrip(".").casefold() not in _NOTICE_LABELS and len(tn.text) - m.end(1) >= 30]
        if len({m.group(1).strip() for _, m in entries}) >= _COLON_GLOSSARY_MIN:
            found.extend(_Decl(m.group(1).strip(), "means", tn, m.start(1), m.end(1)) for tn, m in entries)
    # one declaration per (term, text node), the strongest kind wins
    best: dict[tuple[str, str, int], _Decl] = {}
    for d in found:
        if d.kind == "paren" and _TITLE_AFTER_NUMBER.search(d.tn.text, max(0, d.start - 40), d.start):
            continue
        # 'the so-called "Big Four"' names something; it defines nothing
        if _SO_CALLED.search(d.tn.text, max(0, d.start - 12), d.start):
            continue
        # "$" is the one single-character term (rubric v1.2)
        if not (2 <= len(d.term) <= 80 or d.term == "$") or not _is_term(d.term, d.doc_part_ok):
            continue
        k = (d.term, d.tn.s, d.tn.t)
        if k not in best or _KIND_RANK[d.kind] < _KIND_RANK[best[k].kind]:
            best[k] = d
    decls = list(best.values())
    # pointers only stand in for terms with no real declaration
    real = {d.term for d in decls if d.kind != "pointer"}
    return [d for d in decls if d.kind != "pointer" or d.term not in real]


_SMALL_WORDS = frozenset("a an and as at by for in of on or the to with".split())


def _title_variants(term: str) -> list[str]:
    """Older filings declare "COMPANY" or "HSR ACT" and write "the Company" and "the HSR Act"."""
    if not (term.isupper() and len(term) > 3 and any(ch.isalpha() for ch in term)):
        return []
    words = term.split(" ")
    titled = [w if not w.isalpha() else (w.lower() if i and w.lower() in _SMALL_WORDS else w.capitalize()) for i, w in enumerate(words)]
    out = [" ".join(titled)]
    if len(words) > 1 and len(words[0]) <= 4:
        out.append(" ".join([words[0], *titled[1:]]))  # "HSR Act", "SEC Reports"
    return out


def _number_forms(term: str) -> list[str]:
    forms = []
    if term.endswith("y") and len(term) > 2 and term[-2] not in "aeiou":
        forms.append(term[:-1] + "ies")
    # a plural term ("Acquired Employees") is also used in the singular
    if term.endswith("ies") and len(term) > 4:
        forms.append(term[:-3] + "y")
    elif re.search(r"(?:x|ch|sh)es$", term) and len(term) > 5 and term[-3].islower():
        forms.append(term[:-2])  # "Taxes" -> "Tax"
    elif term.endswith("ses") and len(term) > 5 and term[-4].islower():
        forms.extend([term[:-1], term[:-2]])  # "Causes" -> "Cause", "Annual Bonuses" -> "Annual Bonus"
    elif term.endswith("s") and not term.endswith("ss") and len(term) > 3 and term[-2].islower():
        forms.append(term[:-1])
    return forms


def _term_forms(term: str) -> list[str]:
    forms = [term, *_number_forms(term)]
    for v in _title_variants(term):
        forms.extend([v, *_number_forms(v)])
    return forms


def _term_regex(forms: dict[str, int]) -> re.Pattern[str] | None:
    # a declared document part ("Exhibits" means ...) is still not matched: every "Schedule 2.2" would become a use
    alts = sorted((re.escape(f) for f in forms if len(f) >= 2 and f.casefold() not in _DOC_PART_WORDS), key=len, reverse=True)
    if not alts:
        return None
    # longest first; plural, "(s)" and possessive forms; case-sensitive
    return re.compile(
        r"(?<![\w“\"])(" + "|".join(alts) + r")(?:\(s\)|s|es)?(?:’s|'s|’|')?(?![\w”\"])"
    )


PROPER_NAME_ACT = re.compile(r"\s+Act\b")
PROPER_NAME_LAW = re.compile(r"\s+(?:Law|Code)\b")
PROPER_NAME_BEFORE = re.compile(r"\b(?:Trust|Bank|Investment)\s+$")
_CAP_WORD_BEFORE = re.compile(r"\b[A-Z][a-z]+\s+$")


def _in_proper_name(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 20) : start]
    if PROPER_NAME_ACT.match(text, end) or (" " not in text[start:end] and PROPER_NAME_BEFORE.search(before)):
        return True
    return bool(PROPER_NAME_LAW.match(text, end) and _CAP_WORD_BEFORE.search(before) and not _sentence_initial(text, start - len(before.split()[-1]) - 1))


_ENUM_ONLY = re.compile(r"^\s*(?:\([A-Za-z0-9]{1,6}\)\s*)*$")


def _sentence_initial(text: str, start: int) -> bool:
    prefix = text[:start].rstrip()
    return not prefix or prefix[-1] in ".:;!?" or bool(_ENUM_ONLY.match(prefix))
