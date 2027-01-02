# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""Cross-references: finding references in text and resolving them against the outline."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from etl.domain.reader_index.numbering import _ROMAN_LEAD, _ROMAN_NUM, _deroman, _norm_num, _roman_to_int
from etl.domain.reader_index.texts import _Text
from etl.domain.reader_index.outline import (
    DISCLOSURE,
    ENUM_PREFIX,
    ENUM_TOKEN,
    SPELLED_ITEM,
    _Node,
    _Outline,
    _SPELLED,
    _content_words,
    _enum_kind,
    _enum_ordinal,
)



STATUTE = re.compile(
    # "Section 4 para 1 and 2 AWG": German statutes cite paragraphs as "para"
    r"^\s*para\.?\s+\d|"
    + r"^\s*(?:\([^)]*\)\s*)*,?\s*(?:of|under|pursuant to)\s+(?:the\s+)?(?:[A-Z]{3,6}\b|Code|DGCL|Exchange Act|Securities Act|HSR Act|ERISA|Treasury Regulations?|Regulation|Rule|Delaware|General Corporation Law|Investment Company Act|Internal Revenue Code|(?:[A-Z][A-Za-z]+\s+){1,4}(?:Act|Law|Code|Statutes?)\b|(?:[A-Z][A-Za-z]+\s+){0,3}(?:1[89]|20)\d\d\s+Act\b|Title)",
)
DISCLOSURE_BEFORE = re.compile(r"(?i:disclosure)\s+(?:Schedules?|Letter|Memorandum)\s*$")
LOWER_HEAD_OTHER = re.compile(r"^[\d:.()A-Za-z]*\s*(?:\([^)]*\)\s*)*,?\s*(?:of|under|pursuant\s+to)\s+(?:the\s+|such\s+|its\s+|their\s+)?(?!this\b|Agreement\b|hereof\b)[A-Z]")
OCR_COMMA = re.compile(r",(\d{2})(?![\d,])")
# "Section 1. 6(c)", "Section 1 .6": a space typed or scanned into the section number. The second part
# is one whole number on the same line, and what follows must not make it a count ("Section 4. 15 days
# after ...") or a deeper number ("Section 4. 4.2 Covenants", where a heading follows the end of a sentence).
_ENUMS = r"((?:\s?\([A-Za-z0-9]{1,6}\))*)"
_NOT_A_COUNT = (
    r"(?![\dA-Za-z]|\.\d|\s+(?i:(?:business|calendar|trading)\s+)?"
    r"(?i:days?|months?|years?|hours?|weeks?|percent|shares?|million|billion|[ap]\.m\.|or\s+more)(?![A-Za-z])|\s*%)"
)
SPLIT_DOT = re.compile(r"(?:\.[^\S\n]+|[^\S\n]\.[^\S\n]*)(\d{1,3}[A-Z]?)" + _ENUMS + _NOT_A_COUNT)
# "Section 9. 0 3(a)", "Section 2.0 4": the space falls after the zero of 9.03 or 2.04. No section number
# ends in ".0", so a single digit after the space completes it.
ZERO_SPLIT = re.compile(r"[^\S\n](\d)" + _ENUMS + _NOT_A_COUNT)
# "-3" right after "1.368" (no space): the rest of a regulation number. "Sections 2.1-2.5" is still a range.
REG_HYPHEN = re.compile(r"[\-‑]\d+[A-Z]?(?:\s?\([A-Za-z0-9]{1,6}\))*(?![\d\-‑]|\.\d)")
COLON_NUMBER = re.compile(r":\d")
LEFTOVER_ITEMS = re.compile(r"^(?:\s*,?\s*(?:and/or|and|or)?\s*\([A-Za-z0-9]{1,6}\))+")
INCLUSIVE = re.compile(r"^\s*,?\s*inclusive\s*,?(?=\s*(?:of|to|in|under|hereof)\b)")
ATTACHMENT_TAIL = re.compile(r"^\s*(?:\([^)]*\)\s*)*(?:of|in|to)\s+(?:the\s+|this\s+)?(?:Schedules?|Part|Annex|Appendix|Exhibit)\s+[A-Z0-9IVX]")
# L5: "Section 2 of Exhibit B to the Escrow Agreement", "item 3 of Annex A to the Commitment Letter": an attachment
# of another document. "of Schedule 1 to the Company Disclosure Schedule" is the disclosure schedule.
OTHER_ATTACHMENT_TAIL = re.compile(
    r"^\s*(?:\([^)]*\)\s*)*(?:of|in|to)\s+(?:the\s+|this\s+)?(?:Exhibit|Schedule|Annex|Appendix|Part)\s+\S+\s+(?:of|to)\s+(?:the|such|its)\s+"
    + r"(?!(?:Merger\s+)?Agreement\b)(?:[A-Z][\w\-’']*\s+){0,5}(?:Letter|Agreement|Announcement|Plan|Indenture|Schedules?|Memorandum)\b"
)
SELF_DOC = re.compile(r"^\s*(?:\([^)]*\)\s*)*(?:of|to|in|under)\s+(?:the|this)\s+Agreement\b")
SELF_DOC_FROM_EXHIBIT = re.compile(r"^\s*(?:\([^)]*\)\s*)*(?:of|to|in|under)\s+(?:the|this)\s+(?:Merger\s+)?Agreement\b")
OTHER_DOC = re.compile(
    # "of the Company's Amended and Restated Certificate", "of Parent's Credit Agreement": a possessive name
    r"^\s*(?:\([^)]*\)\s*)*(?:of|to|in|under)\s+(?:(?:the|such|any|each)\s+|(?=[A-Z][\w\-]*[’']s\s))(?!Agreement\b)(?:[A-Z][\w\-]*(?:[’']s?)?\s+){0,5}(?:Agreement|Letter|Plan|Certificate|Charter|Bylaws|Indenture|Note|Schedule|Statement|Articles)\b"
    + r"|^\s*(?:\([^)]*\)\s*)*(?:of|to|in)\s+(?:the|its|their|such)\s+(?:[a-z]+\s+){0,3}(?:bylaws|by-laws|charter|certificate of incorporation|articles of incorporation|operating agreement)\b"
    + r"|^\s*(?:\([^)]*\)\s*)*(?:of|to|in)\s+(?:the|its|their|such)\s+(?:[A-Z][\w\-]*[’']s?\s+)?(?:Amended\s+and\s+Restated\s+)?(?:Articles|Certificate)\s+of\s+(?:Incorporation|Association|Organization)\b",
)
# Self markers: "this Section 6.3" and "Section 6.3 hereof" name the document's own section
THIS_BEFORE = re.compile(r"(?i:\bthis)\s+$")
HEREOF_TAIL = re.compile(r"^\s*(?:\([^)]*\)\s*)*,?\s*(?:hereof|herein|hereunder)\b")
# "Section 14a-13 of the Exchange Act": an Act named after the reference. A verb before it means the Act
# belongs to the rest of the sentence ("Section 6.3 shall not apply to filings under the Securities Act").
ACT_LATER = re.compile(r"\bof\s+(?:the\s+)?(?:[A-Z][\w .\-()]{2,60}|(?:1[89]|20)\d\d\s+)\bAct\b")
_VERB = re.compile(r"\b(?:shall|will|is|are|must|may|would|should|was|were|has|have|be|been)\b")


# Tails that keep a reference in this agreement: none at all, "hereof", "of this Agreement", "above", "below"
_SELF_TAIL = re.compile(
    r"^[\s,]*(?:\([^)]*\)\s*)*,?\s*(?:here(?:of|to|in|under)\b|(?:of|to|in|under)\s+(?:this|the)\s+Agreement\b)"
    + r"|(?i:^[\s,]*(?:above|below|hereinabove|hereinbelow|preceding|following)\b)"
)
# Tails that name something else: "of Revenue Procedure 2004-53", "of this Article", "to the Disclosure Letter",
# "thereof"; and OCR continuations of the number ("Section 7.l", "Section 7,05", "Section 1-3")
_OTHER_TAIL = re.compile(
    r"^[\s,]*(?:\([^)]*\)\s*)*,?\s*(?:(?:of|under|pursuant\s+to)\s|there(?:of|to|in|under)\b"
    + r"|(?:to|in)\s+(?:this\s+(?!Agreement\b)\w|(?:the|such|any|each|its|their)\s+[A-Z]|(?:Exhibit|Annex|Schedule|Appendix|Part)\s))"
    + r"|^(?:[.,]{1,2}\s?\d|\.l|-\d)"
    # "9 U.S.C., Section 1 et seq.": a statute; "Section 5f.103-1(c)": a letter glued to the number
    + r"|^[\s,]*et\.?\s+seq\b|^[A-Za-z]\.\d"
)


# "clause (iii) of paragraph 2 of Annex C of the Commitment Letter", "clause (ii) of the Credit Agreement":
# "clause (i) thereto": a clause of something other than this agreement's section
CLAUSE_OF_OTHER = re.compile(
    r"^\s*(?:\([^)]*\)\s*)*,?\s*there(?:of|to|in|under)\b"
    + r"|^[^.;]{0,80}?\b(?:of|under|in)\s+(?:(?:the|such|any|each|its|their)\s+(?!Agreement\b)(?:[A-Z][\w\-’']*\s+){0,5}"
    + r"(?:Agreement|Letter|Plan|Certificate|Charter|Bylaws|Indenture|Note|Schedule|Statement|Articles|Act|Code|Regulations?)\b"
    + r"|(?:paragraph|Annex|Exhibit|Schedule|Appendix)\s)"
)
# "clause (ii) of subparagraph (a) above", "clause (B) of paragraph (b)(i)": the clause sits under a named
# enumerator of the same section. Not when that enumerator belongs to something named after it ("of paragraph (a)
# of Exhibit B", "of clause (a) thereof"): then the clause gets no nearest-scope tie-break either.
_NAMED_ENUM = r"^\s*,?\s*(?:of|in|under)\s+(?:the\s+)?(?:sub-?)?(?:paragraph|clause|section)\s*((?:\([A-Za-z0-9]{1,6}\)\s?)++)"
NAMED_ENUM = re.compile(_NAMED_ENUM)
PARENT_ENUM = re.compile(_NAMED_ENUM + r"(?!\s*,?\s*(?:of|in|under|to|there(?:of|to|in|under))\b)")


def _plain_tail(tail: str) -> bool:
    return bool(_SELF_TAIL.match(tail)) or not _OTHER_TAIL.match(tail)


def _act_later(tail: str) -> bool:
    m = ACT_LATER.search(tail[:70])
    return m is not None and not _VERB.search(tail, 0, m.end())


# "Code Section 409A", "Treasury Regulations Section 1.368-2"
AUTHORITY_BEFORE = re.compile(r"(?:\b(?:Code|Regulations?|Reg\.|ERISA|Act|Rules?|Treas\.|Treasury|Statute|Law|IRC|U\.S\.C\.|C\.F\.R\.|CFR|Regs\.)|§)\s*$")
SEC_FORM = re.compile(r"^(?:\d{2}[A-Z](?:-\d+)?|TO|13E-3)$")
# lowercase "section 3.5" and "article VI" are references too (rubric v1.4 lists the head words, not their case)
# "Section 6.4Section 6.3(a)": a head glued to the number before it still starts a reference
REF_HEAD = re.compile(r"(?<![A-Za-z])(Sections?|Articles?|SECTIONS?|ARTICLES?|sections?|articles?|Exhibits?|Schedules?|Annex(?:es)?|Appendix|Appendices|clauses?|paragraphs?)\s+(?=[\dIVXLC(A-Z])")
# a letter suffix ("2.4A", "Section 409Aof") is not the start of a glued head ("6.4Section 6.3(a)")
_SUFFIX = r"(?:[A-Z](?!ections?\b|ECTIONS?\b|rticles?\b|RTICLES?\b|chedules?\b|xhibits?\b|nnex))"
GLUED_HEAD = re.compile(r"(?:Sections?|SECTIONS?|Articles?|ARTICLES?|Schedules?|Exhibits?|Annex)\b")
# L6: "K&S", "D&O", "U.S." after a head are names, not "Section K" or "Schedule U". A Roman item followed by ".X."
# is a reference ("Article IV.B.4", "Section I.E.1 above"), so only "&" stops it, and not "&" before another Roman
# number: "Article I&II" is articles I and II (R4).
REF_ITEM = re.compile(r"(\d+" + _SUFFIX + r"?(?:-\d+)?(?:\.\d+" + _SUFFIX + r"?)*(?:\s?\([A-Za-z0-9]{1,6}\))*|[IVXLC]+\b(?!&(?![IVXLC]+\b))|[A-Z]\b(?!&|\.[A-Z]\.)(?:-\d+)?|\([A-Za-z0-9]{1,6}\)(?:\([A-Za-z0-9]{1,6}\))*)")
# "Section VIII.2(e)": tried first for section, article, clause and paragraph heads only ("Exhibit C.2" is Exhibit C)
ROMAN_ITEM = re.compile(r"(" + _ROMAN_NUM + r"(?:\.\d+" + _SUFFIX + r"?)+(?:\s?\([A-Za-z0-9]{1,6}\))*)")
# "Exhibit C-1", "Exhibit I-1": tried first for attachment heads, so the label is not Roman "C" plus a range "-1"
ATTACHMENT_ITEM = re.compile(r"([A-Z]-\d+)\b")
# "(other than Sections 1.1, 6.2 (a)), 6.6 (f)": a list can step out of the parenthetical it started in
RELATIVE_FOLLOW = re.compile(
    r"\s*(?:[,;.)]|$)|\s+(?:and|or|of|through|to|hereof|hereto|herein|thereof|above|below|shall|will|is|are|has|have|was|were|would|may|applies|apply)\b"
)
# "Sections 4.1 (Organization; Subsidiaries), 4.2 (Authority) and 4.7": a caption or other parenthetical
# (not an enumerator) may follow each item
REF_JOIN = re.compile(r"(?:\s*\((?![A-Za-z0-9]{1,6}\))[^()]{2,200}\))?(?:\s*(?:\)?,\s*(?:and|or)?\s*|\s+(?:and|or|through|to|and/or)\s+|\s*[\-–]\s*))")
# "clause (ii) of Section 4.2"; also "clauses (A)-(D) of, the foregoing Section 5.2(a)" and, after a list,
# "clauses (i) through (xiii) or clause (xvi) of Section 4.12(a)"
QUALIFIED = re.compile(
    r"(?:\s*,?\s*(?:and|or|and/or)\s+clauses?\s+\([A-Za-z0-9]{1,6}\)(?:\s*(?:through|to|[\-–])\s*\([A-Za-z0-9]{1,6}\))?)?"
    + r"\s*,?\s+(?:of|in)\s*,?\s+(?:the\s+foregoing\s+|this\s+)?[Ss]ection\s+((?:\d+|" + _ROMAN_NUM + r"(?=\.\d))[A-Z]?(?:\.[^\S\n]?\d+[A-Z]?)*(?:\([A-Za-z0-9]{1,6}\))*)")
SECTION_TARGET = re.compile(r"(\d+[A-Z]?(?:\.\d+[A-Z]?)*)((?:\([A-Za-z0-9]+\))*)$")

_HEAD_NORM = {"annexe": "annex", "appendice": "appendix"}
_IN_DOCUMENT_HEADS = frozenset({"section", "article", "clause", "paragraph"})
# "Sections 8.2 and 9.1 thereof", but not "Section 3.22 (except for paragraph (g) thereof)": there the "thereof"
# sits inside a parenthetical about Section 3.22 itself, so a skipped parenthetical may not hold another "("
THEREOF_AFTER = re.compile(r"^\s*(?:\([^()]*\)\s*)*,?\s*thereof\b")
# The section printed after a clause list the run did not take whole: "clauses (i) through (xxi) of Section 6.3(b)",
# "clauses (D), (E) and (J), of Section 8.2(b)", "clause (x) of the fourth sentence of Section 5.2",
# "clause (A) in the proviso of Section 9.01(b)(i)", "clauses (i) through (vii) above of this Section 12.5(a)"
_E = r"\([A-Za-z0-9]{1,6}\)"
# The item repeat is possessive and holds no inner repeat: "clause (a) (b) (c) ... (k) are paid" failed after
# exponential backtracking (each space between items could go to several \s). The rest starts "of" or "in", never
# "(", so the items never need to give anything back. Each run of spaces is taken possessively by one \s*+, since
# what follows it never starts with a space; three \s* in a row made a long run of spaces cubic.
LATE_QUALIFIED = re.compile(
    r"(?:\s*+(?:,\s*+)?(?:(?:and/or|and|or|through|to|[\-–])\s*+)?(?:clauses?\s+|paragraphs?\s+)?" + _E + r")*+"
    + r"\s*+(?:,\s*+)?(?:(?:above|below)\s+)?(?:in\s+each\s+case\s*+(?:,\s*+)?)?(?:of|in)\s+"
    + r"(?:the\s+(?:(?:first|second|third|fourth|fifth|sixth|last|final|penultimate|preceding|introductory|lead-in)\s+)?"
    + r"(?:sentence|paragraph|proviso|provisos)\s+(?:of|in|to)\s+)?(?:this\s+)?[Ss]ection\s+"
    + r"((?:\d+|" + _ROMAN_NUM + r"(?=\.\d))[A-Z]?(?:\.\d+[A-Z]?)+(?:\([A-Za-z0-9]{1,6}\))*)"
)


def _late_qualifier(text: str, pos: int) -> re.Match[str] | None:
    """The section that a clause run names after the rest of its list, unless that section is another document's."""
    m = LATE_QUALIFIED.match(text, pos)
    if m is None or m.end() - pos > 300:
        return None
    after = text[m.end() : m.end() + 90]
    if STATUTE.match(after) or OTHER_DOC.match(after) or DISCLOSURE.match(after) or ATTACHMENT_TAIL.match(after):
        return None
    return m


_PAREN_PAIR = re.compile(r"\([^()]*\)")
_THEREOF_SECTION = re.compile(r"(?:\d+|" + _ROMAN_NUM + r")\.\d")


def _thereof_section(run: list[_Ref], text: str, start: int, last_sec: list[_Ref] | None) -> list[_Ref] | None:
    """"Section 6.01(a) (other than clauses (iii) and (xx) thereof)", "Section 5.8 shall be enforceable as provided
    in clause (d) thereof": a clause run whose "thereof" means the section of this agreement printed just before.
    The gap between them stays in one sentence, within 160 characters, and names nothing (no capitalized word once
    whole parentheticals such as captions are dropped). Returns the section run a later "thereof" may use."""
    if run[0].head not in ("clause", "paragraph"):
        return run if run[0].head == "section" and not run[0].qualified else None
    sec = last_sec[-1] if last_sec else None
    if sec is None or run[0].detail != "other_document" or sec.status or not _THEREOF_SECTION.match(sec.target):
        return last_sec
    gap = text[sec.end : start]
    bare = _PAREN_PAIR.sub("", _PAREN_PAIR.sub("", gap))
    if len(gap) > 160 or re.search(r"[.;]", bare) or re.search(r"[A-Z][a-z]", bare):
        return last_sec
    for r in run:
        if r.target.startswith("("):
            r.head, r.target, r.status, r.detail = "section", sec.target + r.target, "", ""
            r.base_end, r.qualified = r.start, True
    return last_sec


@dataclass
class _Ref:
    head: str
    target: str
    start: int  # span over the printed reference
    end: int
    base_end: int  # end of the bare number ("6.3" in "6.3(g)"), for section fallback
    relative: bool = False
    status: str = ""
    detail: str = ""
    qualified: bool = False  # "clause (ii) of Section 4.2": the section is printed next to it
    lead: bool = False  # the first item of its run: it prints its own head ("Section 8")
    this_before: bool = False  # "this Section 8"
    plain_tail: bool = False  # no tail naming anything but this agreement, and no OCR continuation (".9", "-3")
    other_tail: bool = False  # "clause (iii) of paragraph 2 of Annex C of the Commitment Letter"
    tail: str = ""  # the text after the run (90 characters, stray items dropped), shared by its members
    self_marker: bool = False  # "this Section 6.3", "Section 6.3 hereof" (body only, rule 10)
    after: str = ""  # the text from the end of this item to 60 characters past the end of its run
    parent_enum: str = ""  # "clause (ii) of subparagraph (a) above": "(a)", the paragraph that holds the clause
    own_para: bool = False  # B1: "this clause (b)" resolved to the paragraph that holds it
    para_fallback: bool = False  # D1: "Section 6.4(e)(ii)" fell back to paragraph 6.4(e); the span keeps "(e)(ii)"
    loose: int = -1  # B3: how often the item occurs in its paragraph outside every reference and the leading number


def _section_range_end(base: str, hyphen: str, before: str) -> str | None:
    """L8: "7.16" and "-17" make the range end "7.17" when the tail is a larger number with as many digits as the
    base's last part and no authority precedes ("Treasury Regulations Section 1.368-2" stays one number)."""
    m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})", base)
    tm = re.match(r"[\-‑](\d+)(?![A-Z])", hyphen)  # what follows the digits ("(Taxes)", "(a)") stays in the tail
    if not m or not tm or AUTHORITY_BEFORE.search(before):
        return None
    last, end = m.group(2), tm.group(1)
    if len(end) != len(last) or int(end) <= int(last):
        return None
    return f"{m.group(1)}.{end}"


def _extend_last_item(run: list[_Ref], text: str, pos: int, hm: re.Match[str], head: str) -> int | None:
    """Mend the run's last item when the text at `pos` continues its number. Returns the new position, or None
    when nothing continues it."""
    # "Section 4,02": a comma typed for the period
    if (cm := OCR_COMMA.match(text, pos)) and re.fullmatch(r"\d+", run[-1].target):
        last = run[-1]
        last.target, last.end, last.base_end = f"{last.target}.{cm.group(1)}", cm.end(), cm.end()
        return cm.end()
    # "Section 1.368-3", "Section 1.1502-6(a)": a regulation number, not "1.368" and a list member "3".
    # The whole number fits no section, so it stays unresolved unless its tail makes it external.
    if re.fullmatch(r"\d+[A-Z]?(?:\.\d+[A-Z]?)+", run[-1].target) and (rm := REG_HYPHEN.match(text, pos)):
        last = run[-1]
        end = _section_range_end(last.target, rm.group(0), text[max(0, hm.start() - 40) : hm.start()]) if head == "section" else None
        stop = rm.start() + 1 + len(end.split(".")[1]) if end else 0
        # "Section 1.1-5 of the Disclosure Schedule" is one schedule item, numbered "1.1-5"
        if end and not DISCLOSURE.match(LEFTOVER_ITEMS.sub("", text[stop : stop + 90], count=1)):
            # L8: "Sections 7.16-17 (Taxes)" is a range, 7.16 through 7.17; the second member prints only "17"
            run.append(_Ref(head, end, rm.start() + 1, stop, stop))
            return stop
        last.target, last.end = last.target + re.sub(r"\s", "", rm.group(0)), rm.end()
        return rm.end()
    # "Section 1. 6(c)", "Section 9. 0 3(a)": a space inside the number; the reference is to
    # Section 1.6(c) and Section 9.03(a)
    if head == "section" and not run[-1].relative:
        last, sm, sep = run[-1], None, ""
        if re.fullmatch(r"\d+", last.target):
            sm, sep = SPLIT_DOT.match(text, pos), "."
        elif re.fullmatch(r"\d+\.0", last.target):
            sm = ZERO_SPLIT.match(text, pos)
        if sm:
            last.target = f"{last.target}{sep}{sm.group(1)}" + re.sub(r"\s", "", sm.group(2))
            last.end, last.base_end = sm.end(), sm.end(1)
            return sm.end()
    return None


def _relative_member(run: list[_Ref], text: str, pos: int, item_pos: int, im: re.Match[str], item: str, head: str) -> _Ref | None:
    """The relative member "(c)" that continues the run, or None when the run ends before it."""
    # a relative member "(c)" only continues the run when the previous item ends in
    # an enumerator of the same kind: "414(b), (c)" yes; "7.6(b), (ii) Everest" no
    prev = run[-1].target if run else ""
    pm = re.search(r"\(([A-Za-z0-9]{1,6})\)$", prev)
    tok_m = ENUM_TOKEN.match(item)
    if not pm or tok_m is None or _enum_kind(pm.group(1)) != _enum_kind(tok_m.group(1)):
        return None
    # "Section 3.2(d), or (b) the termination": a list moves forward; (b) after (d) is a new item.
    # Outside a range it moves in small steps: "Section 9.2(b) or (y) to the extent" is an
    # inline (x)/(y) pair, and "Section 5.1(d)(i)), and (ii)" leaves the parenthetical
    gap = _enum_ordinal(tok_m.group(1)) - _enum_ordinal(pm.group(1))
    joiner = text[pos:item_pos]
    if gap <= 0 or (gap > 30 and not re.search(r"through|to|[\-–]", joiner)) or ")" in joiner:
        return None
    # "Section 8.1 (d), or (y) Section 8.1 (c)", "Section 7.08(d)), (e) by taking": an item that
    # opens a phrase is an inline enumerator, not a list member
    if not RELATIVE_FOLLOW.match(text, im.end()):
        return None
    return _Ref(head, prev[: pm.start()] + item, im.start(), im.end(), im.start(), relative=True)


def _collect_run(text: str, hm: re.Match[str], head: str) -> tuple[list[_Ref], int]:
    """The items printed after the head `hm` ("Sections 3.1, 3.2(a) and (b)"), and the position after the last."""
    pos = hm.end()
    run: list[_Ref] = []
    first = True
    while True:
        item_pos = pos
        if run and (mended := _extend_last_item(run, text, pos, hm, head)) is not None:
            pos = mended
            continue
        if not first:
            jm = REF_JOIN.match(text, pos)
            if not jm:
                break
            item_pos = jm.end()
        # only consume a joiner when an item follows it: in "Section 3.14(a) to the Disclosure
        # Schedule" the "to" belongs to the tail, not to a range
        im = (ROMAN_ITEM if head in _IN_DOCUMENT_HEADS else ATTACHMENT_ITEM).match(text, item_pos) or REF_ITEM.match(text, item_pos)
        if not im and head == "article":
            im = SPELLED_ITEM.match(text, item_pos)
        if not im:
            break
        item = re.sub(r"\s", "", im.group(1))  # "6.2 (a)" is "6.2(a)"
        if item[-1].isdigit() and GLUED_HEAD.match(text, im.end()):
            break  # "Section 6.4Section 6.3(a)": the number runs into the next reference
        if not first and item.startswith("("):
            member = _relative_member(run, text, pos, item_pos, im, item, head)
            if member is None:
                break
            run.append(member)
            pos = im.end()
            continue
        bm = re.match(r"(?:\d+|" + _ROMAN_NUM + r"(?=\.\d))[A-Z]?(?:\.\d+[A-Z]?)*", item)
        base_end = im.start() + (bm.end() if bm else len(item))
        run.append(_Ref(head, item, hm.start() if first else im.start(), im.end(), base_end))
        pos = im.end()
        first = False
    return run, pos


def _run_tail(text: str, pos: int) -> str:
    """The 90 characters after a run, without the stray items and words that hide what the run cites."""
    # "Section 1.3.22. of the Company Disclosure Letter": a stray period before the tail
    tail = re.sub(r"^\.(?=\s+(?:of|to|in|under)\b)", "", text[pos : pos + 90])
    # "Section 4.14(b), (c), (m) or (o) of the Code": items the run did not take still lead to the tail
    tail = LEFTOVER_ITEMS.sub("", tail, count=1)
    # "Sections 2.2 to 2.5, inclusive, of the Distribution Agreement": the tail follows the "inclusive"
    return INCLUSIVE.sub("", tail, count=1)


def _run_status(
    text: str, hm: re.Match[str], pos: int, tail: str, before: str, in_exhibit: bool, back: bool, self_marker: bool
) -> tuple[str, str]:
    """(status, detail) of a run from the words around it. An empty status is a reference into this agreement;
    an empty detail leaves each item's own."""
    lower_head = hm.group(1) in ("section", "sections", "article", "articles")
    self_doc = (SELF_DOC_FROM_EXHIBIT if in_exhibit else SELF_DOC).match(tail)
    if COLON_NUMBER.match(text, pos):
        # "articles 7:17 DCC", "section 2:107a": civil-code numbering, never this agreement's
        return "external", ""
    if AUTHORITY_BEFORE.search(before):
        return "external", ""
    if DISCLOSURE.match(tail):
        return "disclosure_schedule", ""
    if lower_head and DISCLOSURE_BEFORE.search(before):
        # "Seller Disclosure Schedule section 3.4(c)"; an index table's "Company Disclosure Schedule Section 2"
        # names a term and where it is defined
        return "disclosure_schedule", ""
    if not self_doc and not self_marker and (
        STATUTE.match(tail)
        or OTHER_DOC.match(tail)
        or (ACT_LATER.search(tail[:70]) is not None if back else _act_later(tail))
        # a lowercase "section 9 of the Decree", "article 15 of the DCC" is how other documents and foreign
        # statutes are cited; this agreement's own sections are capitalized or "of this Agreement"
        or (lower_head and LOWER_HEAD_OTHER.match(tail))
    ):
        return "external", ""
    if THEREOF_AFTER.match(tail):
        # "Sections 8.2 and 9.1 thereof": the sections of a document named just before
        return "unresolved", "other_document"
    if not self_marker and (om := OTHER_ATTACHMENT_TAIL.match(tail)):
        return ("disclosure_schedule" if re.search(r"(?i:disclosure)|Schedules?$", om.group(0)) else "external"), ""
    if ATTACHMENT_TAIL.match(tail):
        # "paragraph 3 of Schedule 2", "Section 2 of Exhibit B": the attachment's own numbering
        return "unresolved", "attachment_local"
    if in_exhibit and not self_doc:
        # an exhibit's bare "Section 2.1" usually means its own paragraphs; those
        # need attachment segmentation (Phase 4), so do not guess
        return "unresolved", ""
    return "", ""


def _qualify_clauses(run: list[_Ref], text: str, pos: int, tail: str) -> None:
    """"clause (ii) of Section 4.2": a clause or paragraph run whose section is printed next to it becomes a
    section reference."""
    qm = QUALIFIED.match(tail)
    qm = qm or (_late_qualifier(text, pos) if run[0].head in ("clause", "paragraph") else None)
    if qm and run[0].head in ("clause", "paragraph"):
        for r in run:
            if r.target.startswith("(") and not r.status:
                # "clause (ii) of Section 4. 2": the section number may carry a stray space
                r.head, r.target = "section", re.sub(r"\s", "", qm.group(1)) + r.target
                r.base_end = r.start  # never fall back on a clause-only span
                r.qualified = True


def _find_refs(text: str, in_exhibit: bool, back: bool = False) -> list[_Ref]:
    # back: the text is in back matter, where "this Section 6.3" is an attached document's own section, so the
    # self markers and the verb guard do not apply there (2026-11-20 corpus read: 24 of 26 such links were wrong)
    refs: list[_Ref] = []
    prev_run: list[_Ref] = []
    prev_end: int | None = None
    prev_self = False
    # a paragraph with three or more all-caps heads is a table of contents, often of another document
    caps_toc = sum(1 for m in REF_HEAD.finditer(text) if m.group(1).isupper()) >= 3
    last_sec: list[_Ref] | None = None  # the latest section run, for a clause run's "thereof"
    for hm in REF_HEAD.finditer(text):
        # an all-caps "ARTICLE VII" that opens the paragraph is a heading, not a reference
        if hm.group(1).isupper() and (caps_toc or not text[: hm.start()].strip()):
            continue
        head = hm.group(1).lower().rstrip("s")
        head = _HEAD_NORM.get(head, head)
        run, pos = _collect_run(text, hm, head)
        if not run:
            continue
        tail = _run_tail(text, pos)
        before = text[max(0, hm.start() - 40) : hm.start()]
        # "this Section 6.3", "Section 6.3 hereof": the document's own section, whatever the sentence names later
        self_marker = not back and bool(THIS_BEFORE.search(before) or HEREOF_TAIL.match(tail))
        status, detail = _run_status(text, hm, pos, tail, before, in_exhibit, back, self_marker)
        for r in run:
            r.status = status
            if detail:
                r.detail = detail
            if status == "unresolved" and not r.detail:
                r.detail = "exhibit_local"
        _qualify_clauses(run, text, pos, tail)
        last_sec = _thereof_section(run, text, hm.start(), last_sec)
        for r in run:
            if r.head == "schedule" and SEC_FORM.match(r.target):
                r.status = "external"
        # "Section 355 or Section 361 of the Code": a run joined to an external run is external too
        # "Section 3.2(a) or Section 3.2(b) of the Company Schedules": the same for disclosure schedules
        # A "this Section 6.3" run keeps its own status: "this Section 6.3 or Section 13 of the Exchange Act"
        if (
            prev_run
            and prev_end is not None
            and not prev_self
            and run[0].status in ("external", "disclosure_schedule")
            and re.fullmatch(r"\s*(?:,\s*)?(?:and|or|and/or)?\s*", text[prev_end : hm.start()])
        ):
            for r in prev_run:
                r.status = run[0].status
        pm = PARENT_ENUM.match(tail)
        other_tail = CLAUSE_OF_OTHER.match(tail) is not None or (pm is None and NAMED_ENUM.match(tail) is not None)
        for r in run:
            r.other_tail = other_tail
            r.parent_enum = re.sub(r"\s", "", pm.group(1)) if pm else ""
            r.tail, r.self_marker, r.after = tail, self_marker, text[r.end : pos + 60]
        run[0].lead = True
        run[0].this_before = THIS_BEFORE.search(before) is not None
        run[0].plain_tail = _plain_tail(tail)
        prev_run, prev_end, prev_self = run, pos, self_marker
        refs.extend(run)
    return refs


def _in_one_group(ol: _Outline, base: str, subs: str) -> _Node | None:
    """"Section 2.14(t)" in a section split into lettered groups: the one group that has a (t)."""
    hits = [ol.subs[k] for g in ol.groups if g.startswith(base + "(") and (k := g + subs) in ol.subs]
    return hits[0] if len(hits) == 1 else None


# "VI. CONDITIONS" (a Roman article title without the word) is cited "Article VI" too, never a bare "Section 6"
_ARTICLE_WORD = re.compile(r"^\s*(?:ARTICLE|Article|PART|Part)\b|^\s*" + _ROMAN_NUM + r"\.\s")


def _section_style_article(ol: _Outline, key: str) -> bool:
    """Article `key` can be cited as "Section 8": its heading prints "SECTION 8" or "8.", or it is flat."""
    return key in ol.flat_articles or not any(_ARTICLE_WORD.match(a.title) for a in ol.articles[key])


def _para_index(ol: _Outline) -> dict[str, list[tuple[int, int, str]]]:
    """Section uuid -> (paragraph ordinal, depth, key) of its paragraph nodes, sorted; built on first use."""
    if ol.para_index is None:
        ol.para_index = {}
        for key, node in ol.subs.items():
            if "t" in node.anchor:
                ol.para_index.setdefault(node.anchor["s"], []).append((node.anchor["t"], key.count("("), key))
        for v in ol.para_index.values():
            v.sort()
    return ol.para_index


def _own_paragraph(ref: _Ref, ol: _Outline, tn: _Text, t: str) -> _Node | None:
    """B1: "this clause (b)" inside a paragraph that opens with "(b)": the node anchored at that paragraph whose key
    ends in "(b)". None unless the paragraph's own leading enumerators include the item and exactly one node fits."""
    if not ref.lead or not ref.this_before or not re.fullmatch(r"\([A-Za-z0-9]{1,6}\)", t):
        return None
    pm = ENUM_PREFIX.match(tn.text)
    if pm is None or t[1:-1] not in ENUM_TOKEN.findall(pm.group(1)):
        return None
    keys = [key for pt, _, key in _para_index(ol).get(tn.s, []) if pt == tn.t and key.endswith(t) and key not in ol.groups]
    return ol.subs[keys[0]] if len(keys) == 1 else None


# B2: "clauses (v) or (vi) of the definition of Permitted Liens", "clause (i) of Rule 13a-15", "of the Code": the
# clause belongs to a definition, a rule or a statute, not to the paragraph that holds the reference
_DEF_OR_RULE_TAIL = re.compile(
    r"^\s*(?:\([^()]*\)\s*)*,?\s*(?:of|in|under|to)\s+(?:the\s+|such\s+|that\s+|any\s+)?(?:(?:definitions?|defined\s+terms?|terms?|meaning)\b|[\"“]|(?:Rule|Regulations?|Code|Act)\b)"
)


def _definitions_scope_ok(ref: _Ref, ol: _Outline, tn: _Text, target: str, key_by_id: dict[str, str], decl_ts: dict[str, list[int]]) -> bool:
    """B2: a clause resolved in a definitions section keeps its link when the reference sits in a paragraph the outline
    recorded, the target's parent is a paragraph (not the section) in that paragraph's own scope chain, no definition
    paragraph (one that declares a term and opens with no item number) lies between the target and the reference, and
    no tail names a definition, a rule or another document."""
    key = key_by_id.get(target)
    if key is None or ref.other_tail or _DEF_OR_RULE_TAIL.match(ref.tail) or not tn.section_key:
        return False
    if not any(pt == tn.t for pt, _, _ in _para_index(ol).get(tn.s, [])):
        return False
    # a later definition's "(c)" repeats a key the outline already holds, so the node may belong to another definition
    # ("sub-paragraphs (b) or (c) above" went to the "Control" definition's (c), 2026-11-21 read)
    tt = ol.subs[key].anchor.get("t")
    if tt is None or ol.subs[key].anchor.get("s") != tn.s:
        return False
    lo, hi = min(tt, tn.t), max(tt, tn.t)
    if any(lo < d <= hi for d in decl_ts.get(tn.s, ())):
        return False
    parent = key[: key.rfind("(")]
    return parent != tn.section_key and _nearest_scope(ol, tn, tn.section_key, [key]) == key


# B3 guard: a section named later in the same clause may qualify the items ("clauses (a) and (b) and, solely with
# respect to ..., clauses (d) and (e) of Section 3.02")
_LATER_SECTION = re.compile(r"[^.;]{0,200}?\b(?:of|in|under)\s+(?:this\s+)?(?:Section|Article)\s+\d")


def _self_link(ref: _Ref, node: _Node, tn: _Text, t: str) -> bool:
    """B3 guard: the node is anchored at the reference's own paragraph, that paragraph's leading enumerators include
    the item, and no "this" comes before the reference (B1 handles "this clause (b)")."""
    if ref.this_before or node.anchor.get("s") != tn.s or node.anchor.get("t") != tn.t:
        return False
    pm = ENUM_PREFIX.match(tn.text)
    return pm is not None and t[1:-1] in ENUM_TOKEN.findall(pm.group(1))


# B3 (T1): "clause (a) of the preceding sentence", "of the first proviso", "clause (a) of such letter": the item belongs
# to a sentence, a proviso or another document, not to a paragraph node. B3 only; B2 keeps _DEF_OR_RULE_TAIL.
_B3_OTHER_TAIL = re.compile(
    r"^\s*(?:\([^()]*\)\s*)*,?\s*(?:(?:of|in|under)\s+the\s+(?:[\w\-]+\s+){0,2}(?:sentences?|provisos?|paragraphs?)\b|of\s+such\s+[a-z])"
)
# T1: "Section 4.2 (a) the Company shall": a spaced last item followed by a lowercase word opens an inline list
_SPACED_LAST_ITEM = re.compile(r"[\dA-Z]\s+(\([A-Za-z0-9]{1,6}\))$")  # "4.2 (a)", "IV (a)"; not a qualified "clause (o)"
_LOWER_WORD_NEXT = re.compile(r"\s+[a-z]")


def _ref_spans(found: list[_Ref], text: str) -> list[tuple[int, int]]:
    """The spans of the references in a text. A section or article reference whose spaced last item is followed by a
    lowercase word ("Section 4.2 (a) the Company shall do X") ends before that item: the item is an inline enumerator."""
    spans = []
    for r in found:
        end = r.end
        if r.head in ("section", "article") and not r.qualified and (m := _SPACED_LAST_ITEM.search(text, r.start, r.end)) and _LOWER_WORD_NEXT.match(text, r.end):
            end = m.start(1)
        spans.append((r.start, end))
    return spans


def _count_outside(text: str, t: str, spans: list[tuple[int, int]]) -> int:
    """How often item `t` ("(a)") occurs in `text` outside every span."""
    n, i = 0, text.find(t)
    while i >= 0:
        if not any(a <= i and i + len(t) <= b for a, b in spans):
            n += 1
        i = text.find(t, i + 1)
    return n


def _lead_loose(ol: _Outline, section_uuid: str, t: str) -> bool:
    """Whether a section's own lead-in (its text before the first paragraph node) holds item `t` outside every
    reference: "The Company shall not (a) sell assets or (b) incur debt" yes, "Subject to Section 6.4(i)" no."""
    lead = ol.lead_text.get(section_uuid, "")
    if t not in lead:
        return False
    if section_uuid not in ol.lead_spans:
        ol.lead_spans[section_uuid] = _ref_spans(_find_refs(lead, in_exhibit=False), lead)
    return _count_outside(lead, t, ol.lead_spans[section_uuid]) >= 1


def _mark_loose(found: list[_Ref], text: str) -> None:
    """B3: for each bare clause item, count its occurrences in the paragraph outside every reference span and outside
    the paragraph's leading enumerators ("(a)(ii)" opening the paragraph)."""
    items = {r.target for r in found if r.head in ("clause", "paragraph") and r.target.startswith("(")}
    if not items:
        return
    spans = _ref_spans(found, text)
    pm = ENUM_PREFIX.match(text)
    if pm:
        spans.append((0, pm.end()))
    loose = {t: _count_outside(text, t, spans) for t in items}
    for r in found:
        if r.head in ("clause", "paragraph") and r.target in loose:
            r.loose = loose[r.target]


def _nearest_scope(ol: _Outline, tn: _Text, cur: str, cands: list[str]) -> str | None:
    """"clause (ii)" with several (ii) in the section: the one whose parent is the paragraph that holds the
    reference, or one of that paragraph's ancestors. None unless exactly one candidate is left."""
    here = [key for t, _, key in _para_index(ol).get(tn.s, []) if t <= tn.t]
    chain = {cur}
    k = here[-1] if here else ""
    while k:
        chain.add(k)  # "5.16.1(b)", then "5.16.1"
        k = k[: k.rfind("(")] if "(" in k else ""
    keep = [c for c in cands if c[: c.rfind("(")] in chain]
    return keep[0] if len(keep) == 1 else None


_SELF_SECTION_CITE = re.compile(r"(?i:\bthis\s+section)\s+\d")


def _self_cites_article(texts: list[_Text], ol: _Outline) -> bool:
    """Whether the body writes "this Section 8" inside a section 8.x of an "ARTICLE VIII" (no section 8): such an
    agreement calls its articles "Section N", so its bare "Section N" may link to article N (census: 27 of 30)."""
    for tn in texts:
        if tn.region != "body" or not tn.section_key or not _SELF_SECTION_CITE.search(tn.text):
            continue
        art = _norm_num(tn.section_key.split(".", 1)[0])
        if art not in ol.articles or ol.sections.get(art) or _section_style_article(ol, art):
            continue
        for r in _find_refs(tn.text, in_exhibit=False):
            if r.lead and r.this_before and r.head == "section" and not r.status and re.fullmatch(r"\d+", r.target) and _norm_num(r.target) == art:
                return True
    return False


def _self_cited_article(ref: _Ref, ol: _Outline, tn: _Text) -> bool:
    """A body "Section 8" that prints its head, in an agreement that cites its articles that way, with no tail naming
    another document and no OCR continuation of the number. Back matter never qualifies."""
    return ol.self_cited_articles and tn.region == "body" and ref.head == "section" and ref.lead and ref.plain_tail


_LARGE_BARE = re.compile(r"(\d+)[A-Z]?")
# "Section 409A", "Section 262", "Section 338(h)(10)": a bare number this large with no node of its own is a
# statute or another document (2026-11-20 census: 79 of 79 read). "Section 13" or "Section 16" of the Exchange
# Act stays unresolved: small numbers are too often the agreement's own articles.
_LARGE_BARE_MIN = 40


# L9 guard: "of Section 6.01.(a)", "of this Section 8.4 (b)": the qualifier continues past the number QUALIFIED read
_QUALIFIER_GOES_ON = re.compile(r"[^.;]{0,80}?\b[Ss]ection\s+\d+[A-Z]?(?:\.\d+[A-Z]?)*(?:\.\s?|\s)\(")


def _is_large_bare_number(ref: _Ref, ol: _Outline, base: str, subs: str) -> bool:
    """A bare "Section N", "Section N(a)" or "Section NA" with N >= 40 and no section, subsection or article N."""
    m = _LARGE_BARE.fullmatch(base)
    if ref.head != "section" or m is None or int(m.group(1)) < _LARGE_BARE_MIN:
        return False
    keys = {base, m.group(1)}
    return not any(k in ol.articles or k in ol.sections or k in ol.subs or (k + subs) in ol.subs for k in keys)


# L1: "Section 2.3 of the Escrow Agreement", "Article 5 under the Plan": a tail that names something other than this
# agreement, its own attachments or an article ("Section 9.5 of Article IX" is a charter's or bylaws' own numbering)
NAMED_OTHER_TAIL = re.compile(
    r"^\s*(?:\([^()]*\)\s*)*(?:of|under|pursuant\s+to)\s+(?:the\s+|such\s+|its\s+|their\s+)?"
    + r"(?!this\b|Agreement\b|hereof\b|Merger\s+Agreement\b|(?:Exhibit|Annex|Schedule|Appendix|Part|Article)\b)[A-Z]"
)


# R3: "Section 4.7 of the Company", "of Parent": the tail names a party, and no document of that party follows
_PARTY_ONLY_TAIL = re.compile(
    r"^\s*(?:\([^()]*\)\s*)*(?:of|under|pursuant\s+to)\s+(?:the\s+)?"
    + r"(?:Company|Parent|Buyers?|Sellers?|Purchasers?|Acquirors?|Acquirers?|Merger\s+Sub|Merger\s+Subsidiary|Guarantors?|Investors?|Stockholders?|Shareholders?)"
    # not "of the Company 423 Plan", "of the Parent/HIM Agreement", "of the Company’s Bylaws"
    + r"(?![\w\-’'/&]|\s*[/&]|\s+(?:[A-Z0-9]|of\b))"
)


def _names_other(ref: _Ref) -> bool:
    """L1: the run's tail names another document or a statute, and no self marker says it is this agreement's. Not for a
    qualified clause ("clause (a) of Section 4.2 and Section 4.2 ...": the tail is the section's, R3) or a tail that
    names only a party ("Section 4.7 of the Company", R3)."""
    t = ref.tail
    if ref.qualified:
        # judge the text after the printed section: "clause (a) of Section 4.2 of the Escrow Agreement" still names one
        qm = QUALIFIED.match(t)
        if qm is None:
            return False
        t = t[qm.end() :]
        if ref.head in ("section", "article", "clause") and THEREOF_AFTER.match(t):
            return True  # "clause (i) of Section 16 thereof": the section of a document named before
    return (
        ref.head in ("section", "article", "clause")
        and not _PARTY_ONLY_TAIL.match(t)
        and not ref.self_marker
        and NAMED_OTHER_TAIL.match(t) is not None
        and not (DISCLOSURE.match(t) or ATTACHMENT_TAIL.match(t) or THEREOF_AFTER.match(t))
    )


# L2: what may follow a bare Roman "Section VIII" that means article VIII. Not "Section IX B", "Section I(1)",
# "Section IX.D"; and nothing in the rest of the clause names another document ("Section II of that certain
# valuation report", "Sections I and II of Exhibit I", "Section IX and X of the Stipulated Order")
_ROMAN_BARE_NEXT = re.compile(r"(?![\-(\w]|\.\S|\s+[A-Z]\b)")
_ROMAN_OTHER_LATER = re.compile(
    r"\b(?:of|under|in|to|pursuant\s+to)\s+(?:that\s+certain\b|(?:the|such|its|their|any)\s+(?!Agreement\b)[A-Z]|(?:Exhibit|Annex|Schedule|Appendix|Part)\b|[A-Z][\w\-]*[’']s\s)"
)


def _roman_section_article(ref: _Ref, ol: _Outline, tn: _Text) -> _Node | None:
    """L2: a body "Section VIII" (bare Roman) is article VIII when that article's heading opens "SECTION" or the
    reference reads "this Section VIII", and nothing after it names another document."""
    if tn.region != "body" or ref.head != "section" or not re.fullmatch(r"[IVXLC]+", ref.target):
        return None
    n = _roman_to_int(ref.target)
    arts = ol.articles.get(str(n)) if n else None
    if not arts or len(arts) != 1 or not _ROMAN_BARE_NEXT.match(ref.after):
        return None
    # the heading prints the Roman number too: "4. Escrow Accounts" under a Roman "Section IV" part is not it
    # (2026-11-20 corpus read: 5 of 30 such links were wrong)
    if not re.fullmatch(r"[IVXLC]+", arts[0].label):
        return None
    if not (re.match(r"\s*(?:SECTION|Section)\b", arts[0].title) or ref.this_before):
        return None
    clause = re.split(r"[;]|\.(?:\s|$)", ref.after, maxsplit=1)[0]
    if not _plain_tail(ref.tail) or _ROMAN_OTHER_LATER.search(clause):
        return None
    return arts[0]


# document nouns that may tie a sub-exhibit to its parent only together with a word that names the subject:
# "Certificate of Merger ... Exhibit A-1" is not "EXHIBIT A / FORM OF ... CERTIFICATE OF INCORPORATION"
_GENERIC_DOC_NOUNS = frozenset("certificate agreement letter notice opinion plan schedule statement consent release note".split())
_SUFFIXED_LABEL = re.compile(r"([A-Z0-9][A-Z0-9.]*)-\d+")
_SENTENCE_END = re.compile(r"[.;](?=\s|$)")
# a name before a capitalized entity suffix ("Acme Holdings", "Sarcos Corp."): a party, not the subject of a document
# ("Stockholders holding at least 95%" is no name)
_ENTITY_NAME = re.compile(
    r"\b([A-Z][A-Za-z]+)\s+(?=[A-Z])(?i:holdings?|inc\b|incorporated|llc|l\.l\.c|corp\b|corporation|ltd|limited|l\.p|lp\b|partners|group|bancorp|co\b|company)"
)


def _attachment_parent(ref: _Ref, ol: _Outline, tn: _Text, t: str) -> _Node | None:
    """X1: "Exhibit L-1 or L-2" where the filing has one heading "Exhibit L" that holds both forms.

    Only when the filing has no "Exhibit L-m" at all (then the printed forms are filed under their own numbers) and
    the sentence names the parent's subject: "a stockholder representation letter ... Exhibit L-1" and "Exhibit L /
    Form of Stockholder Representation Letter". Without that check the parent is often another document: "a sublease
    in the form of Exhibits L-1 and L-2" filed as K-1 and K-2 next to "Exhibit L / Tax-Exempt Bond Agreement", or a
    license agreement's own Exhibit C under an agreement whose Exhibits C-1 to C-3 were not filed (0.10.0 read:
    20 of 32 such 0.9.0 parent links right, 18 of 18 right with the check; dry run over the corpus: 57 body links
    added, all read, 54 better, 3 neutral, none worse).

    The shared words must include one that is neither a generic document noun (_GENERIC_DOC_NOUNS) nor a party
    name before an entity suffix (_ENTITY_NAME). Review: "certificate" alone, "acme" of "Acme Holdings" and
    "effective" of "Effective Time" each tied a wrong parent; on the 57 body links the test keeps 50 of 54 better
    ones and the 3 neutral ones (it drops 4 tax-certificate links tied only by "certificate").
    """
    m = _SUFFIXED_LABEL.fullmatch(t.upper())
    if not m:
        return None
    base = f"{ref.head} {m.group(1).lower()}"
    parent = ol.attachments.get(base)
    if parent is None or any(k.startswith(base + "-") for k in ol.attachments):
        return None
    words = ol.attachment_words.get(parent.id)
    if not words:
        return None
    # the reference's own sentence: back to the last ". " or "; " and on to the next
    left = tn.text[max(0, ref.start - 300) : ref.start]
    ends = list(_SENTENCE_END.finditer(left))
    left = left[ends[-1].end() :] if ends else left
    right = tn.text[ref.end : ref.end + 300]
    if (e := _SENTENCE_END.search(right)) is not None:
        right = right[: e.start()]
    names = {w.lower() for w in _ENTITY_NAME.findall(tn.text + "\n" + ol.attachment_titles.get(parent.id, ""))}
    names |= {w[:-1] for w in names if w.endswith("s")}
    tie = (words & _content_words(left + " " + right)) - _GENERIC_DOC_NOUNS - names
    return parent if tie else None


def _resolve_missing_section(ref: _Ref, ol: _Outline, tn: _Text, base: str, subs: str, dotted_article: bool) -> tuple[str, str | None, list[str] | None]:
    """A section reference whose number has no section node: a paragraph, a lettered group, an article or nothing."""
    if base + subs in ol.subs:
        return "resolved", ol.subs[base + subs].id, None
    if base in ol.subs:  # "Section 5.16.1(c)" where 5.16.1 has no paragraph (c)
        return "section_fallback", ol.subs[base].id, None
    # "Section 8.1A(d)" with no section 8.1A: paragraph (d) of group "A." in Section 8.1
    gm = re.fullmatch(r"(\d+(?:\.\d+)+)([A-Z])", base)
    if gm and len(ol.sections.get(gm.group(1), [])) == 1:
        group = f"{gm.group(1)}({gm.group(2)})"
        if group in ol.groups and group + subs in ol.subs:
            return "resolved", ol.subs[group + subs].id, None
        if group in ol.groups:
            return "section_fallback", ol.subs[group].id, None
    # "Section 8" in agreements whose top level is "SECTION 8" (or "8."), or a flat item.
    # Under "ARTICLE VIII" with sections 8.1, 8.2, a bare "Section 8" is a statute, another
    # document or an exhibit's own section, and seldom the article (0.8.0 sample: 3 of 28 right).
    if "." not in base and not subs and base in ol.articles and (_section_style_article(ol, base) or _self_cited_article(ref, ol, tn)):
        arts = ol.articles[base]
        if len(arts) > 1:
            return "ambiguous", None, [a.id for a in arts]
        return "resolved", arts[0].id, None
    # "Section 2(c)" in a flat agreement whose item 2 has no paragraph (c) of its own
    if "." not in base and subs and base in ol.flat_articles and len(ol.articles[base]) == 1:
        if (one := _in_one_group(ol, base, subs)) is not None:
            return "resolved", one.id, None
        return "section_fallback", ol.articles[base][0].id, None
    # L4: "Article 3.2.11" with no node falls back to the longest dotted section prefix that exists ("3.2"),
    # when nothing follows the run ("as are granted by Article 5.12" of a foreign code has no such prefix)
    if dotted_article and base.count(".") >= 2 and _plain_tail(ref.tail):
        parts = base.split(".")
        for k in range(len(parts) - 1, 1, -1):
            pre = ".".join(parts[:k])
            if pre in ol.subs:
                return "section_fallback", ol.subs[pre].id, None
            if len(ol.sections.get(pre, [])) == 1:
                return "section_fallback", ol.sections[pre][0].id, None
    if _is_large_bare_number(ref, ol, base, subs) or _names_other(ref):
        return "external", None, None
    return "unresolved", None, None


def _resolve_qualified(ref: _Ref, ol: _Outline, tn: _Text, base: str, subs: str, nodes: list[_Node]) -> tuple[str, str | None, list[str] | None]:
    """A clause printed with its section ("clause (ii) of Section 4.2") where the section has no such paragraph."""
    # L9: "clauses (i) through (xxiii) of this Section 6.4" where (i) sits under 6.4(a): the one descendant
    # of the printed section that ends in the clause
    # Not when the clause is an inline item of the reference's own paragraph ("the foregoing clauses (i)-(iii)
    # in this Section 2.6"), or the printed section goes on past the part read ("Section 6.01.(a)",
    # "Section 8.4 (b) (i)"): 2 of 30 such links in the first corpus read went to the wrong paragraph
    inline = tn.section_key == base and tn.text.count(subs) >= 2
    # R1: "clause (i) of Section 6.4" where 6.4 opens "Parent shall (i) file ... and (ii) pay": the lead-in's
    # own item, not the one paragraph deeper down that ends in "(i)"
    # T2: only outside the lead-in's own references ("Subject to Section 6.4(i), Parent shall:" is not an item)
    inline = inline or _lead_loose(ol, nodes[0].anchor.get("s", ""), subs)
    if re.fullmatch(r"\([A-Za-z0-9]+\)", subs) and not inline and not _QUALIFIER_GOES_ON.match(ref.tail):
        deep = [k for k in ol.subs if k.startswith(base + "(") and k.endswith(subs) and k not in ol.groups]
        if len(deep) == 1:
            return "resolved", ol.subs[deep[0]].id, None
    # "clauses (i) through (v) of Section 3.4(c)" with no paragraph-level target: link the
    # deepest printed ancestor that exists, which the reader sees named right there
    parts = re.findall(r"\([A-Za-z0-9]+\)", subs)
    for k in range(len(parts) - 1, 0, -1):
        anc = ol.subs.get(base + "".join(parts[:k])) or _in_one_group(ol, base, "".join(parts[:k]))
        if anc is not None:
            return "section_fallback", anc.id, None
    return "section_fallback", nodes[0].id, None


def _resolve_section(ref: _Ref, ol: _Outline, tn: _Text, t: str, dotted_article: bool) -> tuple[str, str | None, list[str] | None]:
    m = SECTION_TARGET.match(t)
    if not m:
        if (art := _roman_section_article(ref, ol, tn)) is not None:
            return "resolved", art.id, None
        # L1 for a number no section can have ("Section 1.368-2(g) of the Treasury regulations")
        return ("external" if _names_other(ref) else "unresolved"), None, None
    base = _norm_num(m.group(1))
    subs = m.group(2)
    nodes = ol.sections.get(base)
    if not nodes:
        return _resolve_missing_section(ref, ol, tn, base, subs, dotted_article)
    if len(nodes) > 1:
        return "ambiguous", None, [n.id for n in nodes]
    if not subs:
        return "resolved", nodes[0].id, None
    sub = ol.subs.get(base + subs)
    if sub is not None:
        return "resolved", sub.id, None
    if (one := _in_one_group(ol, base, subs)) is not None:
        return "resolved", one.id, None
    if ref.qualified:
        return _resolve_qualified(ref, ol, tn, base, subs, nodes)
    if ref.base_end <= ref.start and not ref.relative:
        return "unresolved", None, None
    # D1: "Section 6.4(e)(ii)" where (ii) is an item inside paragraph 6.4(e): the deepest printed ancestor
    # paragraph that has a node, not the section. Every level down to it must be a single, ungrouped paragraph
    # (a lettered group "8.1(A)" or a key printed twice in its section could be another paragraph).
    # Not for relative items ("Sections 10.2(a), (e)(ii)"): their own head is not printed with them.
    if not ref.relative:
        parts = re.findall(r"\([A-Za-z0-9]+\)", subs)
        best = None
        for k in range(1, len(parts)):
            key = base + "".join(parts[:k])
            if key not in ol.subs or key in ol.groups or key in ol.dup_subs:
                break
            best = ol.subs[key]
        if best is not None:
            ref.para_fallback = True
            return "section_fallback", best.id, None
    # "Sections 10.2(a), (b) and (c)" with no subsection targets: the printed section is right there
    return "section_fallback", nodes[0].id, None


def _resolve_article(ref: _Ref, ol: _Outline, t: str) -> tuple[str, str | None, list[str] | None]:
    key = t.split(".", 1)[0] if _ROMAN_LEAD.match(t) else t  # "Article IV.2" outside a Roman scheme
    key = key.upper()
    as_int = _SPELLED.index(t.lower()) + 1 if t.lower() in _SPELLED else _roman_to_int(key)
    key = str(as_int) if as_int else key
    arts = ol.articles.get(key)
    if not arts:
        return ("external" if _names_other(ref) else "unresolved"), None, None
    if len(arts) > 1:
        return "ambiguous", None, [a.id for a in arts]
    return "resolved", arts[0].id, None


def _resolve_attachment(ref: _Ref, ol: _Outline, tn: _Text, t: str) -> tuple[str, str | None, list[str] | None]:
    node = ol.attachments.get(f"{ref.head} {t.lower()}")
    if node is not None:
        return "resolved", node.id, None
    if (parent := _attachment_parent(ref, ol, tn, t)) is not None:
        return "resolved", parent.id, None
    if ref.head == "schedule" and re.fullmatch(r"\d+(?:\.\d+)+(?:\([A-Za-z0-9]+\))*", t):
        return "disclosure_schedule", None, None
    return "unlocated_attachment", None, None


def _resolve_clause(ref: _Ref, ol: _Outline, tn: _Text, t: str, sec_text: str) -> tuple[str, str | None, list[str] | None]:
    cur = tn.section_key
    if (own := _own_paragraph(ref, ol, tn, t)) is not None:
        # B1: "all personal property described in this clause (b)" inside paragraph (b): its own leading "(b)"
        # made the count below call it an inline item
        ref.own_para = True
        return "resolved", own.id, None
    # B3: "except as set forth in clause (b) below", printed twice, is not an inline item; the item counts as inline
    # only when it occurs outside every reference and the paragraph's own leading number, or the tail names a
    # definition, a rule or another document ("clause (i) of the definition of ..."), or a section is named later in
    # the same clause ("clauses (a) and (b) and, solely ..., clauses (d) and (e) of Section 3.02")
    old_inline = tn.text.count(t) >= 2
    # T1: also when the tail names a sentence, a proviso or "such letter", or the section's own lead-in lists the
    # item inline ("The Company shall not (a) sell assets or (b) incur debt")
    if (
        ref.loose >= 0 and not ref.other_tail and not _DEF_OR_RULE_TAIL.match(ref.tail) and not _B3_OTHER_TAIL.match(ref.tail)
        and not _LATER_SECTION.match(tn.text, ref.end) and not _lead_loose(ol, tn.s, t)
    ):
        inline = ref.loose >= 1
    else:
        inline = old_inline
    relaxed = old_inline and not inline  # B3 lifted the old count: it may add a link, never an "ambiguous"
    if t.startswith("(") and inline:
        # "clauses (i) and (iii) through (v)" inside a paragraph that enumerates (i)...(v)
        # itself, typical of definitions: the items are inline, not subsections
        ref.detail = "inline"
        return "unresolved", None, None
    if cur and t.startswith("("):
        cands = [k for k in ol.subs if k.startswith(cur + "(") and k.endswith(t) and k not in ol.groups]
        chosen: str | None = None
        if len(cands) == 1:
            chosen = cands[0]
        elif len(cands) > 1:
            if ref.parent_enum:
                # the tail names the clause's parent: take that parent's clause, never the nearest one
                hits = [k for k in cands if k[: k.rfind("(")].endswith(ref.parent_enum)]
                if len(hits) == 1:
                    chosen = hits[0]
            elif not ref.other_tail:
                chosen = _nearest_scope(ol, tn, cur, cands)
        if chosen is not None:
            if relaxed and _self_link(ref, ol.subs[chosen], tn, t):
                # B3 guard: a bare "clause (a)" inside paragraph (a), with no "this", that would link the paragraph
                # to itself: "such paragraphs (a) or (b)" meant Annex I's, "a combination of clauses (a) and (b)" the
                # sentence's own alternatives (2026-11-21 read). Keep the old inline reading.
                ref.detail = "inline"
                return "unresolved", None, None
            return "resolved", ol.subs[chosen].id, None
        if len(cands) > 1:
            if relaxed:
                ref.detail = "inline"
                return "unresolved", None, None
            return "ambiguous", None, [ol.subs[k].id for k in cands]
    if t.startswith("(") and sec_text.count(t) >= 2:
        # an inline enumeration in the same section ("(i) ... (ii) ... clause (i) above");
        # recorded, but there is no paragraph-level target to link yet
        ref.detail = "inline"
    return "unresolved", None, None


def _resolve(ref: _Ref, ol: _Outline, tn: _Text, sec_text: str) -> tuple[str, str | None, list[str] | None]:
    """Returns (status, target id, ambiguous candidates)."""
    if ref.status == "unresolved" and ref.detail == "exhibit_local" and _names_other(ref):
        # L1 in back matter: an attachment's "Section 2.3 of the Escrow Agreement" is external when the main
        # agreement has no such node either ("Section 2.1 of the Purchase Agreement" may be the main agreement's)
        probe = replace(ref, status="", detail="")
        if _resolve(probe, ol, tn, sec_text)[0] == "external":
            ref.detail = ""
            return "external", None, None
    if ref.status:
        return ref.status, None, None
    t = ref.target
    if ol.roman_sections and ref.head in ("section", "clause", "article"):
        t = _deroman(t)  # "Section VIII.2(e)" is section 8.2(e)
    # UK drafting: "clause 9.4" is a section and "clause 5" a top-level clause.
    # Numbered "paragraph" references usually point into schedules, so they stay unlinked.
    numbered_clause = ref.head == "clause" and t[:1].isdigit()
    # "Article 2.1" in agreements that call their sections articles, when there is no article "2.1"
    dotted_article = ref.head == "article" and re.match(r"\d+\.\d", t) is not None
    if ref.head == "section" or numbered_clause or dotted_article:
        return _resolve_section(ref, ol, tn, t, dotted_article)
    if ref.head == "article":
        return _resolve_article(ref, ol, t)
    if ref.head in ("exhibit", "schedule", "annex", "appendix"):
        return _resolve_attachment(ref, ol, tn, t)
    if ref.head in ("clause", "paragraph"):
        return _resolve_clause(ref, ol, tn, t, sec_text)
    return "unresolved", None, None
