# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""The payload: builds the reader index for one agreement XML and its table row."""

from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from typing import Any

from etl.domain.reader_index.texts import _INDEXED_REGIONS, _Text, _collect_texts, text_hash
from etl.domain.reader_index.outline import (
    ATTACHMENT_HEADING,
    ENUM_PREFIX,
    _Node,
    _Outline,
    _build_outline,
    _container_label,
)
from etl.domain.reader_index.definitions import (
    COMMON_WORD_TERMS,
    GLOSSARY_ENTRY,
    _Q_CLOSE,
    _Q_OPEN,
    _Decl,
    _collect_declarations,
    _in_proper_name,
    _sentence_initial,
    _term_forms,
    _term_regex,
)
from etl.domain.reader_index.xrefs import (
    THIS_BEFORE,
    _IN_DOCUMENT_HEADS,
    _Ref,
    _definitions_scope_ok,
    _find_refs,
    _mark_loose,
    _resolve,
    _self_cites_article,
)



# ENRICHER_VERSION is stored on every reader_index row and is part of the
# reader's ETag. The 12_reader_index asset (defs/l_reader_index_asset.py) builds
# only latest verified XMLs that have no row at the current version, so a change
# to this package's output reaches stored rows only through a bump. Bump it when a
# change alters the payload of an agreement that already has a row. A bump
# rebuilds every served agreement: about 20 to 30 minutes locally, with no API
# spend. Bump once per release: while a version is not yet on prod, a later change
# can keep it and rebuild only the changed agreements' local rows. A released
# bump gets an entry in bulk/changelog/changelog.yml.
ENRICHER_VERSION = "0.10.0"
# PAYLOAD_SCHEMA is the payload's "schema" field: the shape of the JSON, not its
# content. Raise it only for a shape change that a client built for the old shape
# cannot read.
PAYLOAD_SCHEMA = 1


# 'Awards. "Awards" ...', '"Awards" ...' and a numbered definition, '1.1 "Accounting Principles" ...'
_DECL_START = re.compile(rf"^\s*(?:[A-Z0-9][^“”\".]{{0,80}}?\.\s+|\d{{1,3}}(?:\.\d{{1,3}})+\.?\s+)?[{_Q_OPEN}][A-Z0-9][^{_Q_CLOSE}]{{0,80}}[{_Q_CLOSE}]")
_GLOSSARY_MIN_ENTRIES = 3
_DEFINITIONS_SECTION_MIN_DECLS = 5
# A paragraph that opens with its own number: "Section 4.1 Title", "4.1 Title", "2. Title", "ARTICLE II", and the
# UK "1 DEFINITIONS". A number before a quoted term ("1.1 “Accounting Principles” means") is a numbered
# definition, so it does not count, and neither does a bare "100 Main Street".
OWN_NUMBER = re.compile(
    r"^\s*(?:(?:Section|SECTION|Sec\.|§)\s*\d{1,3}[A-Z]?(?:\.\d{1,3})*\.?|(?:Article|ARTICLE)\s+(?:\d{1,3}|[IVXL]+)\b\.?"
    + r"|\d{1,3}(?:\.\d{1,3})+\.?|\d{1,3}\.|\d{1,2}(?=\s+[A-Z]{3,}\b))\s+(?=[A-Z(])"
)
_OWN_NUMBERING_MIN = 3
_OWN_NUMBERING_RATIO = 5  # at least one numbered paragraph per five definitions
_DOTTED = re.compile(r"\d+\.\d+")
_ATTACHMENT_HEADS = frozenset({"exhibit", "schedule", "annex", "appendix"})
# An index of defined terms, "Acceptable Confidentiality Agreement Section 4.5(a) Additional Amounts Section 6.3(h)
# Agreement Preamble": the places it cites, and the term before each one
INDEX_PLACE = re.compile(
    r"(?:Sections?|§)\s*\d+(?:\.\d+)*[A-Z]?(?:\s?\([A-Za-z0-9]{1,6}\))*|(?:Article|ARTICLE)\s+[IVXLC\d]+\b|Preamble\b|Recitals?\b"
)
_INDEX_TERM = re.compile(r"[A-Z0-9$“\"][\w’'&/\-.,“”\"$]*(?:\s+[\w’'&/\-.,“”\"$]+){0,9}")
_INDEX_SMALL = frozenset("a an and as at by for in of on or the to under with".split())
_INDEX_MIN_PAIRS = 4


def _index_pairs(text: str) -> int:
    """How many "Term Section N.M" pairs a paragraph holds. The text before each cited place must be a short
    capitalized term: "Closing Date", "Certificate of Merger", but not "as set forth in" or "(Capitalization),"."""
    pairs, prev = 0, 0
    for m in INDEX_PLACE.finditer(text):
        chunk = text[prev : m.start()].strip()
        prev = m.end()
        # a term that ends in a page number ("Definitions 1", "Term D-39") is a table-of-contents line
        if not _INDEX_TERM.fullmatch(chunk) or chunk.endswith(",") or re.search(r"(?:^|\s)(?:[A-Z]-)?\d+$", chunk):
            continue
        words = chunk.split()
        if words[-1].lower() in _INDEX_SMALL or any(not (w[0].isupper() or not w[0].isalpha() or w in _INDEX_SMALL) for w in words):
            continue
        pairs += m.group(0)[0] in "S§"  # "Preamble" and "Article II" separate entries; only sections count
    return pairs


# A heading title after a section number: "Section 9.1 Amendments; Waivers.", "Section 8. Fees and Expenses.",
# "Section 1.1 Definitions 1" (with a page number), or the whole paragraph. "Section 2.1 The Company shall" is not.
_TITLE_WORD = r"[A-Z][\w’'&/\-]*[,;]?"
_TITLE_SMALL = r"(?:of|and|or|the|to|for|in|on|by|with|a|an|upon|from|its|their|not|no)"
_TITLE = rf"{_TITLE_WORD}(?:\s+(?:{_TITLE_WORD}|{_TITLE_SMALL}))*"
BACK_HEADING_TITLE = re.compile(rf"[.:]?\s+(?:[-–—]\s*)?{_TITLE}\s*(?:[.:]|[-–—]|\s(?:[A-Z]{{1,2}}-)?\d{{1,3}}\s*$|$)")
# A mixed-case table-of-contents entry: "Section 1.2 Interpretation 4" before the next entry or the end
BACK_TOC_ENTRY = re.compile(
    rf"(?:Sections?|SECTIONS?|Articles?|ARTICLES?)\s+[\dIVXLC]+(?:\.\d+)*\.?\s+{_TITLE}\.?\s+(?:[A-Z]{{1,2}}-)?\d{{1,3}}(?![\d.])"
    + r"(?=\s+(?:Sections?|SECTIONS?|Articles?|ARTICLES?|Exhibits?|EXHIBITS?|Schedules?|SCHEDULES?|Annex|ANNEX)\b|\s*$)"
)
_BACK_TOC_MIN = 4
# The number at the start of an outline title: "Section 5.4", "ARTICLE VIII", "6.16"
_HEAD_LABEL = re.compile(r"^\s*(?:(?:Section|SECTION|Article|ARTICLE|Sec\.)\s*)?[\dIVXLC]+(?:\.\d+)*\.?\s*")


def _names_main_heading(r: _Ref, ol: _Outline, tn: _Text, sec_text: str, after: str, by_id: dict[str, _Node]) -> bool:
    """Whether a heading-shaped "Section 5.4 Authority; Approval" in back matter prints the title of the agreement's
    own Section 5.4: a list of disclosure schedules or the agreement's table of contents, so a reference after all."""
    if r.status:
        return False
    status, target, _ = _resolve(r, ol, tn, sec_text)
    node = by_id.get(target) if status in ("resolved", "section_fallback") and target else None
    if node is None:
        return False
    a = re.findall(r"[a-z]+", _HEAD_LABEL.sub("", node.title, count=1).lower())
    b = re.findall(r"[a-z]+", after.lower())
    k = min(len(a), len(b), 4)
    return k >= 1 and a[:k] == b[:k] and (k >= 2 or len(a) == len(b) == 1)


# Inside an attachment, "attached hereto as Exhibit A", "Exhibit A hereto", "Annex A of this release" and
# "Schedule 1 of the Company's constitution" name the attachment's own exhibit or another document's
_HERETO_BEFORE = re.compile(r"\bhere(?:to|with)\s+(?:as\s+)?$", re.IGNORECASE)
_HERETO_AFTER = re.compile(r"\s*(?:\([^)]*\)\s*)*,?\s*(?:(?:attached|annexed|appended)\s+)?here(?:to|with)\b", re.IGNORECASE)
_OWN_ATTACHMENT_TAIL = re.compile(r"\s*(?:\([^)]*\)\s*)*(?:of|to)\s+(?:this\s+(?![Aa]greement\b|AGREEMENT\b)[A-Za-z]|the\s+Company['’]s\b)")
_SCHEDULE_HEAD = re.compile(r"(?:SCHEDULE|Schedule)\b")
# A deed or covenant set out in a schedule ("this Deed", "this Tax Covenant") numbers its own clauses
_OWN_DEED = re.compile(r"\b[Tt]his\s+(?:[A-Z][a-z]+\s+)?(?:Deed|deed|Covenant|covenant)\b")
# "clause 2.1 of the Tax Covenant", "clause 4.2 of this Deed": another document; "of this agreement" is not
_OTHER_DOC_TAIL = re.compile(r"\s*(?:\([^)]*\)\s*)*,?\s*(?:of|in|under|to),?\s+(?:this|the)\s+(?![Aa]greement\b|AGREEMENT\b)(?:[A-Z]|deed\b)")
# "clause 2.1 above": the schedule's own paragraph
_ABOVE_BELOW = re.compile(r"\s*(?:\([^)]*\)\s*)*(?:above|below)\b")
# UK drafting cites its own clauses as "clause 9.2"; a US agreement says "Section 9.2" and its schedules' "clause 9.2"
# is something else
_CLAUSE_DOTTED = re.compile(r"\b[Cc]lauses?\s+\d+\.\d")
_SECTION_DOTTED = re.compile(r"\b(?:Sections?|SECTIONS?)\s+\d+\.\d")


@dataclass
class _Segment:
    """A stretch of back matter that starts at an attachment heading (or at the start of back matter)."""

    head: str  # the heading line that opens it, "" before the first one
    glossary: bool = False  # the agreement's own definitions: a bare "Section 5.4" there is the agreement's
    own_numbered: bool = False  # its paragraphs carry their own section numbers: an attached document
    defines_terms: bool = False  # three or more paragraphs open with a quoted term
    deed: bool = False  # it calls itself "this Deed" or "this Covenant": its "clause 2.1" is its own


def _back_segments(texts: list[_Text]) -> dict[int, _Segment]:
    """The segment of each back-matter text, by id().

    Back matter is split at attachment headings. A segment where at least three paragraphs open with a quoted
    term is a glossary for the agreement itself ("Exhibit A: Definitions"), so its bare "Section 5.4" means the
    agreement's Section 5.4, unless at least three of its paragraphs (and one per five definitions) open with their
    own section number. Such a
    segment is an attached document (registration rights, LLC, escrow or voting agreement) that defines its own
    terms, and its bare references are to its own sections. A segment without its own numbering that holds an
    index of defined terms (a paragraph with four or more "Term Section N.M" pairs) is the agreement's as well.
    """
    segments: list[tuple[_Segment, list[_Text]]] = [(_Segment(""), [])]
    for tn in texts:
        if tn.region != "backMatter":
            continue
        txt = tn.text.strip()
        if ATTACHMENT_HEADING.match(txt) and len(txt) < 120:
            segments.append((_Segment(txt), []))
        segments[-1][1].append(tn)
    out: dict[int, _Segment] = {}
    for seg, seg_texts in segments:
        # "Annex 3.7" whose paragraphs are "3.7.1", "3.7.2": the agreement's own Section 3.7 set out at the back,
        # so those numbers are the agreement's, not an attached document's
        hm = ATTACHMENT_HEADING.match(seg.head)
        cont = hm.group(2).rstrip(".") + "." if hm and _DOTTED.fullmatch(hm.group(2).rstrip(".")) else None
        own = sum(1 for tn in seg_texts if OWN_NUMBER.match(tn.text) and not (cont and tn.text.lstrip().startswith(cont)))
        entries = sum(1 for tn in seg_texts if _DECL_START.match(tn.text))
        # the agreement's own glossary can run on into a short unheaded document ("1. Amendment to the Merger
        # Agreement"): a few numbered paragraphs after a hundred definitions do not make it an attached document
        seg.own_numbered = own >= _OWN_NUMBERING_MIN and own * _OWN_NUMBERING_RATIO >= entries
        seg.defines_terms = entries >= _GLOSSARY_MIN_ENTRIES
        seg.deed = any(_OWN_DEED.search(tn.text) for tn in seg_texts)
        # an index of the agreement's defined terms ("Closing Date Section 2.2") cites the agreement too
        index = any(_index_pairs(tn.text) >= _INDEX_MIN_PAIRS for tn in seg_texts)
        seg.glossary = (seg.defines_terms or index) and not seg.own_numbered
        out.update((id(tn), seg) for tn in seg_texts)
    return out


def _printed_after(ol: _Outline, r: _Ref, tn: _Text) -> bool:
    """Whether the attachment an "Exhibit A" names has its heading later in back matter than the reference."""
    node = ol.attachments.get(f"{r.head} {r.target.lower()}")
    return node is not None and node.anchor.get("s") == tn.s and node.anchor.get("t", -1) > tn.t


def _glossary_exhibit_texts(texts: list[_Text]) -> set[int]:
    """Back-matter texts that sit in the agreement's own definitions exhibit (see _back_segments)."""
    return {k for k, seg in _back_segments(texts).items() if seg.glossary}


def _terms_json(decls: list[_Decl]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The payload's terms with their declarations, and the term id of each printed spelling."""
    term_ids: dict[str, int] = {}
    terms_json: list[dict[str, Any]] = []
    folded: dict[str, int] = {}
    for d in decls:
        if d.term not in term_ids:
            k = d.term.casefold()
            same = folded.get(k)
            if same is not None and (d.term.isupper() or terms_json[same]["term"].isupper()):
                # "COMPANY" in an old glossary and (the "Company") in the preamble are one term
                term_ids[d.term] = same
            else:
                term_ids[d.term] = len(terms_json)
                _ = folded.setdefault(k, term_ids[d.term])
                low = " " not in d.term and d.term.lower() in COMMON_WORD_TERMS
                terms_json.append({"id": term_ids[d.term], "term": d.term, "decls": [], "confidence": "low" if low else "high"})
        entry: dict[str, Any] = {"anchor": {"s": d.tn.s, "t": d.tn.t}, "span": d.tn.span(d.start, d.end), "kind": d.kind, "in": _container_label(d.tn)}
        if d.term != terms_json[term_ids[d.term]]["term"]:
            entry["as"] = d.term  # printed spelling, when it differs from the term's
        if d.pointer:
            entry["pointer"] = d.pointer
        terms_json[term_ids[d.term]]["decls"].append(entry)
    return terms_json, term_ids


def _term_uses_row(tn: _Text, rx: re.Pattern[str], forms: dict[str, int], low_ids: set[int]) -> list[list[int]]:
    """`[start, end, term id]` of every term use in one text node."""
    skip_to = 0
    gm = GLOSSARY_ENTRY.match(tn.text)
    if gm and gm.group(1).strip() == gm.group(2).strip():
        skip_to = gm.end(1) + 1
    row: list[list[int]] = []
    for m in rx.finditer(tn.text):
        if m.start() < skip_to:
            continue
        tid = forms[m.group(1)]
        if tid in low_ids and _sentence_initial(tn.text, m.start()):
            continue
        # "Investment Company Act", "General Corporation Law", "Deutsche Bank Trust Company": part of a
        # proper name ("state or local Income Tax Law" still uses "Income Tax")
        if _in_proper_name(tn.text, m.start(), m.end()):
            continue
        row.append([*tn.span(m.start(), m.end()), tid])
    return row


def _payload_stats(
    ol: _Outline, terms_json: list[dict[str, Any]], n_uses: int, status_counts: Counter[str], detail_counts: Counter[str], body_counts: Counter[str]
) -> dict[str, Any]:
    """The payload's counts and rates: terms, term uses, cross-references by status, and the outline's sections."""
    internal = sum(status_counts.values()) - status_counts["external"] - status_counts["disclosure_schedule"]
    linked = status_counts["resolved"] + status_counts["section_fallback"]
    body_internal = sum(body_counts.values()) - body_counts["external"] - body_counts["disclosure_schedule"]
    return {
        "n_terms": len(terms_json),
        "n_term_uses": n_uses,
        "n_xrefs": sum(status_counts.values()),
        "n_xrefs_resolved": linked,
        "n_xrefs_unresolved": status_counts["unresolved"] + status_counts["ambiguous"] + status_counts["unlocated_attachment"],
        "xrefs_by_status": dict(sorted(status_counts.items())),
        "xrefs_by_detail": dict(sorted(detail_counts.items())),
        "exact_rate": round(status_counts["resolved"] / internal, 4) if internal else None,
        "section_level_rate": round(linked / internal, 4) if internal else None,
        "body_exact_rate": round(body_counts["resolved"] / body_internal, 4) if body_internal else None,
        "body_section_level_rate": round((body_counts["resolved"] + body_counts["section_fallback"]) / body_internal, 4) if body_internal else None,
        "sections_numbered": sum(len(v) for v in ol.sections.values()),
        "sections_unnumbered": ol.unnumbered_sections,
        "sections_positional": ol.positional_sections,
        "duplicate_section_numbers": sorted(k for k, v in ol.sections.items() if len(v) > 1),
        "subsections": len(ol.subs),
        "attachments_located": len({n.id for n in ol.attachments.values()}),  # aliases ("annex 2.02") are not nodes
    }


def build_reader_index(xml: str, *, agreement_uuid: str | None = None, xml_version: int | None = None) -> dict[str, Any]:
    root = ET.fromstring(xml)
    texts, by_el = _collect_texts(root)
    ol = _build_outline(root, by_el)
    ol.self_cited_articles = _self_cites_article(texts, ol)

    # terms
    decls = _collect_declarations(root, texts, by_el)
    order = {id(tn): i for i, tn in enumerate(texts)}
    decls.sort(key=lambda d: (order[id(d.tn)], d.start))
    terms_json, term_ids = _terms_json(decls)
    # a declared term keeps its own spelling: "Amtrol Companies" is not a form of "Amtrol Company"
    forms: dict[str, int] = dict(term_ids)
    for term, tid in term_ids.items():
        for f in _term_forms(term):
            _ = forms.setdefault(f, tid)
    low_ids = {t["id"] for t in terms_json if t["confidence"] == "low"}
    rx = _term_regex(forms)

    uses: dict[str, list[list[int]]] = {}
    n_uses = 0
    xrefs: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    detail_counts: Counter[str] = Counter()
    body_counts: Counter[str] = Counter()  # in-document heads, body text only
    sec_text_cache: dict[int, str] = {}

    back_segments = _back_segments(texts)
    body_text = " ".join(t.text for t in texts if t.region == "body")
    n_clauses = len(_CLAUSE_DOTTED.findall(body_text))
    uk_clauses = n_clauses > 0 and n_clauses >= len(_SECTION_DOTTED.findall(body_text))  # a body with neither is not UK drafting
    nodes_by_id: dict[str, _Node] = {}
    stack = list(ol.roots)
    while stack:
        n = stack.pop()
        nodes_by_id[n.id] = n
        stack.extend(n.children)
    # sections holding many declarations: their "(a)", "(i)" items belong to single definitions,
    # so a bare "clause (i)" there is never a subsection of the section
    decl_count = Counter(d.tn.s for d in decls)
    definition_containers = {c for c, n in decl_count.items() if n >= _DEFINITIONS_SECTION_MIN_DECLS}
    key_by_id = {n.id: k for k, n in ol.subs.items()}
    # B2: paragraphs that open with a declared term ("“Control” means"), not an item that declares one in passing
    decl_ts: dict[str, list[int]] = {}
    for d in decls:
        if not ENUM_PREFIX.match(d.tn.text):
            decl_ts.setdefault(d.tn.s, []).append(d.tn.t)
    for tn in texts:
        if tn.region not in _INDEXED_REGIONS:
            continue
        key = f"{tn.s}/{tn.t}"
        if rx is not None:
            row = _term_uses_row(tn, rx, forms, low_ids)
            if row:
                uses[key] = row
                n_uses += len(row)

        if tn.section_el is not None:
            sk = id(tn.section_el)
            if sk not in sec_text_cache:
                sec_text_cache[sk] = " ".join(t.text or "" for t in tn.section_el.iter("text"))
            sec_text = sec_text_cache[sk]
        else:
            sec_text = tn.text
        seg = back_segments.get(id(tn))
        in_exhibit = tn.region == "backMatter" and not (seg is not None and seg.glossary)
        is_heading = ATTACHMENT_HEADING.match(tn.text.strip()) is not None and len(tn.text.strip()) < 120
        lead = len(tn.text) - len(tn.text.lstrip())
        numbered_para = (tn.s, tn.t) in ol.numbered_paras
        back = tn.region == "backMatter"
        found = _find_refs(tn.text, in_exhibit=in_exhibit, back=back)
        _mark_loose(found, tn.text)
        if back and len(BACK_TOC_ENTRY.findall(tn.text)) >= _BACK_TOC_MIN:
            # "Section 1.1 Definitions 1 Section 1.2 Interpretation 4 ...": an attachment's table of contents, unless
            # its titles are the agreement's own (the agreement's contents or a list of its disclosure schedules)
            heads = [r for r in found if r.head in _IN_DOCUMENT_HEADS]
            same = sum(_names_main_heading(r, ol, tn, sec_text, tn.text[r.end : r.end + 120], nodes_by_id) for r in heads)
            if not (same >= 2 and same * 2 >= len(heads)):
                continue
        for r in found:
            if (is_heading or numbered_para) and r.start == lead:
                continue  # the heading "Annex 3.7" or "Section 5.16.1 Payments" itself, not a reference to it
            if (
                back and r.start == lead and r.head in _IN_DOCUMENT_HEADS and BACK_HEADING_TITLE.match(tn.text, r.end)
                and not _names_main_heading(r, ol, tn, sec_text, tn.text[r.end : r.end + 120], nodes_by_id)
            ):
                continue  # "Section 9.1 Amendments." opening a back-matter paragraph: an attachment's own heading
            if (
                r.status == "unresolved" and r.detail == "exhibit_local" and r.head in _ATTACHMENT_HEADS and seg is not None and (seg.defines_terms or not seg.own_numbered)
                and not _OWN_ATTACHMENT_TAIL.match(tn.text, r.end)
                and (not (_HERETO_BEFORE.search(tn.text, 0, r.start) or _HERETO_AFTER.match(tn.text, r.end)) or _printed_after(ol, r, tn))
            ):
                # "Exhibit C", "this Annex I": the exhibit-local rule is for section numbers. An attachment name is the
                # agreement's attachment, except in an attached document with its own numbering (its own exhibits);
                # one that defines terms keeps the glossary reading it had before rule 1 ("this Annex 3.7"). A tail that
                # names another document ("Annex A of this release") keeps the exhibit-local reading, and so does
                # "attached hereto as Exhibit A" unless that attachment is printed after the reference (the
                # attachment's own exhibit, printed next to it); before it, it is the agreement's or the attachment itself
                r.status = r.detail = ""
            if (
                r.status == "unresolved" and r.detail == "exhibit_local" and r.head == "clause" and seg is not None and _SCHEDULE_HEAD.match(seg.head) and _DOTTED.match(r.target)
                and not seg.deed and not THIS_BEFORE.search(tn.text, 0, r.start) and not _OTHER_DOC_TAIL.match(tn.text, r.end)
                and not _ABOVE_BELOW.match(tn.text, r.end) and uk_clauses
            ):
                # UK drafting: a schedule numbers its own items as paragraphs and cites the agreement's "clause 9.2".
                # Not "this clause 9.3" (the schedule's own), a deed or covenant set out in the schedule, or a tail
                # that names another document ("clause 2.1 of the Tax Covenant", "clause 3.1 of, the Primary Policy"), or
                # "clause 2.1 above"; and only when the agreement itself cites "clause N.M" at least as often as "Section N.M"
                r.status = r.detail = ""
            status, target, cands = _resolve(r, ol, tn, sec_text)
            if (
                status == "resolved" and r.head in ("clause", "paragraph") and r.target.startswith("(") and tn.s in definition_containers and not r.own_para
                and not (target and _definitions_scope_ok(r, ol, tn, target, key_by_id, decl_ts))
            ):
                status, target, r.detail = "unresolved", None, "inline"
            # a relative "(b)" or a qualified "clause (ii)" has no printed number of its own: keep its span
            end = r.base_end if status == "section_fallback" and not (r.qualified or r.relative or r.para_fallback) else r.end
            x: dict[str, Any] = {"at": {"s": tn.s, "t": tn.t}, "span": tn.span(r.start, end), "text": tn.text[r.start : end], "status": status}
            if target:
                x["target"] = target
            if cands:
                x["candidates"] = cands
            xrefs.append(x)
            status_counts[status] += 1
            if tn.region == "body" and r.head in _IN_DOCUMENT_HEADS:
                body_counts[status] += 1
            if r.detail:
                detail_counts[r.detail] += 1

    stats = _payload_stats(ol, terms_json, n_uses, status_counts, detail_counts, body_counts)
    return {
        "schema": PAYLOAD_SCHEMA,
        "enricher": ENRICHER_VERSION,
        "agreement_uuid": agreement_uuid or root.get("uuid"),
        "xml_version": xml_version,
        "outline": [n.to_json() for n in ol.roots],
        "terms": terms_json,
        "uses": uses,
        "xrefs": xrefs,
        "stats": stats,
    }


def reader_index_row(xml: str, *, agreement_uuid: str, xml_version: int) -> dict[str, Any]:
    """One `reader_index` table row. The payload is stored gzip-compressed (about
    40 KB instead of 190 KB per agreement) so the API can serve the bytes as-is
    with Content-Encoding: gzip."""
    payload = build_reader_index(xml, agreement_uuid=agreement_uuid, xml_version=xml_version)
    stats = payload["stats"]
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return {
        "agreement_uuid": agreement_uuid,
        "xml_version": xml_version,
        "enricher_version": ENRICHER_VERSION,
        "text_hash": text_hash(xml),
        "payload_gz": gzip.compress(body, mtime=0),
        "n_terms": stats["n_terms"],
        "n_term_uses": stats["n_term_uses"],
        "n_xrefs": stats["n_xrefs"],
        "n_xrefs_resolved": stats["n_xrefs_resolved"],
        "n_xrefs_unresolved": stats["n_xrefs_unresolved"],
        "body_section_level_rate": stats["body_section_level_rate"],
    }
