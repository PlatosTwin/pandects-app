"""Read-only scans for XML defects that pass the hard rules.

"Verified" XML is not proof of correct structure. These scans came out of the
October 2026 audit and the December 2026 ingest, where agents ran them by hand:

- `article_gaps`: the article numbers in the XML skip (IV, then VI). Often a page
  prints the skipped ARTICLE heading untagged, so the whole article sits inside
  the previous one.
- `last_section`: article K ends at section K.m in the XML while a body page
  prints an untagged heading K.(m+1). The last section swallowed the next one.
- `sig_swallow`: the same heading K.(m+1) sits on a page labeled sig, so the end
  of the body went out with the signature pages.

Each scan is a pure function of one agreement's latest XML and its body and sig
pages. `run_scans` loads that data in chunks through a read-only session and
returns one machine-readable result. Nothing in this module writes.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.runtime import Runtime
from etl.agent.state import chunked
from etl.domain.xml_hard_rules import SECTION_NUMBER_RE, article_number_from_title

Finding = dict[str, Any]
Printer = Callable[[str], None]

# The XML averages about 400 KB per agreement, so a chunk of 25 stays near 10 MB.
DEFAULT_CHUNK_SIZE = 25

SKIP_UNKNOWN = "unknown agreement_uuid"
SKIP_NO_XML = "no latest XML"
SKIP_BAD_XML = "latest XML does not parse"

# A tagged heading on a page (<article>..</article>, <section>..</section>) or a
# page marker. The scans blank these spans out (same length, so offsets hold) and
# look for headings that are left: those are the untagged ones.
_TAGGED_SPAN_RE = re.compile(r"<(article|section|page)>.*?</\1>", re.S)
# An article title in the XML: "ARTICLE IV", "Article 4", "ARTICLE NO. 4", "PART II".
_ARTICLE_TITLE_RE = re.compile(r"^\s*(?:ARTICLE|Article|ARTICLE\s*NO\.|PART|Part)\s+([IVXL]+|\d+)\b")
# An article heading at the start of a page line. The numeral ends the line or is
# followed by a title (capital letter, quote or bracket, after optional punctuation),
# so a wrapped cross-reference ("Article III hereof", "Article 3 of") is not a heading.
_ARTICLE_LINE_RE = re.compile(
    r"^[ \t]*(?:ARTICLE|Article)[ \t]+([IVXL]+|\d+)\b"
    + r"(?=[ \t]*[.:\-–—]?[ \t]*(?:\r?$|[A-Z\"“(\[]))",
    re.M,
)
# Text before a line start that ends in "Section" or "§": the line continues a
# cross-reference ("as set forth in Section\n5.8 The Company ..."), not a heading.
_CROSS_REFERENCE_TAIL_RE = re.compile(r"(?:\bSections?|\bSECTIONS?|§)$")
# Larger skips are more often a misread number than a lost heading.
_MAX_ARTICLE_SKIP = 3
_LINE_CHARS = 90


@dataclass(frozen=True)
class PageRow:
    """One body or sig page, with the text the XML builder reads for it."""

    page_uuid: str
    page_order: int
    label: str
    text: str


@dataclass(frozen=True)
class AgreementDoc:
    """What a scan reads for one agreement: the parsed latest XML and its body and sig pages."""

    agreement_uuid: str
    root: ET.Element
    pages: tuple[PageRow, ...]

    @classmethod
    def from_xml(cls, agreement_uuid: str, xml_text: str, pages: Sequence[PageRow] = ()) -> AgreementDoc:
        """Raises `ET.ParseError` when the XML does not parse."""
        ordered = tuple(sorted(pages, key=lambda p: p.page_order))
        return cls(agreement_uuid=agreement_uuid, root=ET.fromstring(xml_text), pages=ordered)


@dataclass(frozen=True)
class Scan:
    name: str
    summary: str
    run: Callable[[AgreementDoc], list[Finding]]


def _finding(
    scan: str,
    agreement_uuid: str,
    kind: str,
    detail: str,
    *,
    article: int | None = None,
    section: str | None = None,
    page: PageRow | None = None,
    page_uuid: str | None = None,
    line: str | None = None,
) -> Finding:
    return {
        "scan": scan,
        "agreement_uuid": agreement_uuid,
        "kind": kind,
        "detail": detail,
        "article": article,
        "section": section,
        "page_uuid": page.page_uuid if page is not None else page_uuid,
        "page_order": page.page_order if page is not None else None,
        "line": line,
    }


def _plain(page_text: str) -> str:
    """The page text with every tagged span blanked out, same length as the input."""
    return _TAGGED_SPAN_RE.sub(lambda m: " " * len(m.group(0)), page_text)


def _numeral_value(token: str) -> int | None:
    # The repo's article-title parser converts the numeral, Roman or Arabic.
    return article_number_from_title(f"ARTICLE {token}")


def _line_at(page_text: str, start: int) -> str:
    return page_text[start : start + _LINE_CHARS].split("\n")[0].strip()


def _body(root: ET.Element) -> ET.Element | None:
    return root.find("body")


# --- article_gaps -------------------------------------------------------------


def _article_title_number(title: str) -> int | None:
    match = _ARTICLE_TITLE_RE.match(title)
    return _numeral_value(match.group(1)) if match else None


def scan_article_gaps(doc: AgreementDoc) -> list[Finding]:
    """Article numbers in the XML that skip by 2 or 3, and where the missing heading is printed.

    Articles whose title has no number are passed over, as in the original scan.
    For each missing number, the first body or sig page that prints that ARTICLE
    heading untagged is the place to fix.
    """
    body = _body(doc.root)
    if body is None:
        return []
    numbered: list[tuple[int, ET.Element]] = []
    for article in body.findall("article"):
        number = _article_title_number(article.attrib.get("title", ""))
        if number:
            numbered.append((number, article))

    plains = [(page, _plain(page.text)) for page in doc.pages]
    findings: list[Finding] = []
    for (before, _), (after, after_elem) in zip(numbered, numbered[1:]):
        if not 1 < after - before <= _MAX_ARTICLE_SKIP:
            continue
        for missing in range(before + 1, after):
            hit = _untagged_article_heading(plains, missing)
            if hit is not None:
                page, line = hit
                findings.append(
                    _finding(
                        "article_gaps",
                        doc.agreement_uuid,
                        "untagged_article_heading",
                        f"The XML skips from article {before} to {after}. Page {page.page_order} "
                        + f"({page.label}) prints the article {missing} heading untagged, so that article "
                        + f"sits inside article {before}. Tag the heading and rebuild the XML.",
                        article=missing,
                        page=page,
                        line=line,
                    )
                )
            else:
                findings.append(
                    _finding(
                        "article_gaps",
                        doc.agreement_uuid,
                        "article_number_gap",
                        f"The XML skips from article {before} to {after}, and no body or sig page prints "
                        + f"an ARTICLE {missing} heading on its own line. Check the source: the heading may "
                        + "be in another form, or the filing skips the number.",
                        article=missing,
                        page_uuid=after_elem.attrib.get("pageUUID"),
                    )
                )
    return findings


def _untagged_article_heading(plains: Sequence[tuple[PageRow, str]], number: int) -> tuple[PageRow, str] | None:
    for page, plain in plains:
        for match in _ARTICLE_LINE_RE.finditer(plain):
            if _numeral_value(match.group(1)) == number:
                return page, _line_at(page.text, match.start())
    return None


# --- last_section and sig_swallow ---------------------------------------------


def _last_sections(root: ET.Element) -> dict[int, str]:
    """For each article number K, the highest section number m in the XML body, as printed.

    Keyed by the section title's own K, as the original scan was. The digits
    keep their printed width ("07"), so the next number is looked for in the
    same form ("08").
    """
    body = _body(root)
    if body is None:
        return {}
    best: dict[int, tuple[int, str]] = {}
    for section in body.iter("section"):
        match = SECTION_NUMBER_RE.match(section.attrib.get("title", ""))
        if match is None:
            continue
        article, digits = int(match.group("article")), match.group("section")
        if int(digits) >= best.get(article, (0, ""))[0]:
            best[article] = (int(digits), digits)
    return {article: digits for article, (_, digits) in best.items()}


def _next_heading_re(article: int, digits: str) -> tuple[str, re.Pattern[str]]:
    following = str(int(digits) + 1).zfill(len(digits))
    pattern = re.compile(
        rf"^[ \t]*(?:Section|SECTION|§)?[ \t]*{article}\.{following}\.?[ \t]+[A-Z\"“][A-Za-z]", re.M
    )
    return f"{article}.{following}", pattern


@dataclass(frozen=True)
class _NextSectionHit:
    article: int
    last: str  # the last section in the XML, as printed ("5.07")
    missing: str  # the untagged heading found on the page ("5.08")
    page: PageRow
    line: str


def _untagged_next_sections(doc: AgreementDoc, *, label: str) -> list[_NextSectionHit]:
    """For each article's last section K.m, the first `label` page that prints K.(m+1) untagged."""
    pages = [(page, _plain(page.text)) for page in doc.pages if page.label == label]
    hits: list[_NextSectionHit] = []
    for article, digits in sorted(_last_sections(doc.root).items()):
        missing, pattern = _next_heading_re(article, digits)
        hit = next(
            (
                (page, match)
                for page, plain in pages
                for match in pattern.finditer(plain)
                if not _continues_cross_reference(plain, match.start())
            ),
            None,
        )
        if hit is not None:
            page, match = hit
            line = _line_at(page.text, match.start())
            hits.append(_NextSectionHit(article, f"{article}.{digits}", missing, page, line))
    return hits


def _continues_cross_reference(plain: str, start: int) -> bool:
    return _CROSS_REFERENCE_TAIL_RE.search(plain[:start].rstrip()) is not None


def scan_last_section(doc: AgreementDoc) -> list[Finding]:
    """A body page prints an untagged heading K.(m+1) after the last section K.m in the XML."""
    return [
        _finding(
            "last_section",
            doc.agreement_uuid,
            "untagged_section_heading",
            f"Article {hit.article} ends at section {hit.last} in the XML, but body page "
            + f"{hit.page.page_order} prints an untagged heading for section {hit.missing}. Its text "
            + f"sits inside section {hit.last}. Tag the heading and rebuild the XML.",
            article=hit.article,
            section=hit.missing,
            page=hit.page,
            line=hit.line,
        )
        for hit in _untagged_next_sections(doc, label="body")
    ]


def scan_sig_swallow(doc: AgreementDoc) -> list[Finding]:
    """A page labeled sig prints an untagged heading K.(m+1) after the last section K.m in the XML."""
    return [
        _finding(
            "sig_swallow",
            doc.agreement_uuid,
            "section_on_sig_page",
            f"Article {hit.article} ends at section {hit.last} in the XML, but page "
            + f"{hit.page.page_order}, labeled sig, prints the heading for section {hit.missing}. The end "
            + "of the body went out with the signature pages. Label the page body (and tag it), "
            + "then rebuild the XML.",
            article=hit.article,
            section=hit.missing,
            page=hit.page,
            line=hit.line,
        )
        for hit in _untagged_next_sections(doc, label="sig")
    ]


SCANS: dict[str, Scan] = {
    "article_gaps": Scan(
        "article_gaps",
        "Article numbers in the XML skip by 2 or 3; names the page that prints the missing heading untagged.",
        scan_article_gaps,
    ),
    "last_section": Scan(
        "last_section",
        "A body page prints an untagged heading K.(m+1) after the article's last section K.m in the XML.",
        scan_last_section,
    ),
    "sig_swallow": Scan(
        "sig_swallow",
        "A page labeled sig prints the heading K.(m+1) after the article's last section K.m in the XML.",
        scan_sig_swallow,
    ),
}


# --- driver -------------------------------------------------------------------


def _xml_rows(conn: Connection, schema: str, uuids: Sequence[str]) -> dict[str, str | None]:
    """Every known uuid in the chunk, with its latest XML or None."""
    query = text(
        f"""
        SELECT a.agreement_uuid, x.xml
        FROM {schema}.agreements a
        LEFT JOIN {schema}.xml x
          ON x.agreement_uuid = a.agreement_uuid
         AND x.latest = 1
        WHERE a.agreement_uuid IN :auuids
        """
    ).bindparams(bindparam("auuids", expanding=True))
    rows = conn.execute(query, {"auuids": tuple(uuids)}).mappings().fetchall()
    # Lowercased, as state.py and steps.py key every uuid.
    return {str(row["agreement_uuid"]).lower(): row["xml"] for row in rows}


def _page_rows(conn: Connection, schema: str, uuids: Sequence[str]) -> dict[str, list[PageRow]]:
    """Body and sig pages, with the text the XML builder reads (`f_xml_asset`):
    the best tagged text for a body page, the processed text for any other page."""
    query = text(
        f"""
        SELECT p.agreement_uuid, p.page_uuid, p.page_order,
               COALESCE(p.gold_label, p.source_page_type) AS label,
               CASE WHEN COALESCE(p.gold_label, p.source_page_type) = 'body'
                    THEN COALESCE(t.tagged_text_gold, t.tagged_text_corrected, t.tagged_text,
                                  p.processed_page_content)
                    ELSE p.processed_page_content END AS page_text
        FROM {schema}.pages p
        LEFT JOIN {schema}.tagged_outputs t ON t.page_uuid = p.page_uuid
        WHERE p.agreement_uuid IN :auuids
          AND COALESCE(p.gold_label, p.source_page_type) IN ('body', 'sig')
        ORDER BY p.agreement_uuid, p.page_order
        """
    ).bindparams(bindparam("auuids", expanding=True))
    by_agreement: dict[str, list[PageRow]] = {}
    for row in conn.execute(query, {"auuids": tuple(uuids)}).mappings().fetchall():
        by_agreement.setdefault(str(row["agreement_uuid"]).lower(), []).append(
            PageRow(
                page_uuid=str(row["page_uuid"]),
                page_order=int(row["page_order"] or 0),
                label=str(row["label"]),
                text=str(row["page_text"] or ""),
            )
        )
    return by_agreement


def run_scans(
    runtime: Runtime,
    agreement_uuids: Sequence[str],
    *,
    scans: Sequence[str] | None = None,
    emit: Printer = print,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Run the named scans (all when None) over the given agreements, read-only.

    Every requested uuid ends in exactly one of `clean`, `skipped` (with the
    reason), or the agreements named by `findings`.
    """
    names = list(SCANS) if scans is None else list(dict.fromkeys(scans))
    if not names:
        raise ValueError(f"no scan named; pass scans=None for all, or name some of: {', '.join(SCANS)}")
    unknown_scans = [name for name in names if name not in SCANS]
    if unknown_scans:
        raise ValueError(f"unknown scan(s): {', '.join(unknown_scans)}; known: {', '.join(SCANS)}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    selected = [SCANS[name] for name in names]
    scope = sorted({uuid.lower() for uuid in agreement_uuids})
    total = len(scope)
    schema = runtime.db.database

    findings: list[Finding] = []
    clean: list[str] = []
    skipped: dict[str, str] = {}
    emit(f"PROGRESS scan 0/{total}")
    with runtime.db.get_engine().connect() as conn:
        _ = conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
        done = 0
        for chunk in chunked(scope, chunk_size):
            xml_by_uuid = _xml_rows(conn, schema, chunk)
            docs_xml: dict[str, str] = {}
            for uuid in chunk:
                if uuid not in xml_by_uuid:
                    skipped[uuid] = SKIP_UNKNOWN
                elif xml_by_uuid[uuid] is None:
                    skipped[uuid] = SKIP_NO_XML
                else:
                    docs_xml[uuid] = str(xml_by_uuid[uuid])
            pages = _page_rows(conn, schema, sorted(docs_xml)) if docs_xml else {}
            for uuid in chunk:
                if uuid not in docs_xml:
                    continue
                try:
                    doc = AgreementDoc.from_xml(uuid, docs_xml[uuid], pages.get(uuid, []))
                except ET.ParseError as exc:
                    skipped[uuid] = f"{SKIP_BAD_XML} ({exc})"
                    continue
                found = [finding for scan in selected for finding in scan.run(doc)]
                if found:
                    findings.extend(found)
                else:
                    clean.append(uuid)
            del xml_by_uuid, docs_xml, pages
            done += len(chunk)
            emit(f"PROGRESS scan {done}/{total} findings={len(findings)} skipped={len(skipped)}")

    by_scan = {name: sum(1 for f in findings if f["scan"] == name) for name in names}
    return {
        "command": "scan",
        "scans": names,
        "counts": {
            "agreements": total,
            "scanned": total - len(skipped),
            "with_findings": len({f["agreement_uuid"] for f in findings}),
            "clean": len(clean),
            "skipped": len(skipped),
            "findings": len(findings),
            "by_scan": by_scan,
        },
        "findings": findings,
        "clean": clean,
        "skipped": skipped,
    }
