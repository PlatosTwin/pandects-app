# pyright: reportAny=false, reportExplicitAny=false
import unittest
from collections.abc import Sequence
from typing import Any, cast
from xml.sax.saxutils import quoteattr

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection

from etl.agent.scans import (
    SCANS,
    SKIP_BAD_XML,
    SKIP_NO_XML,
    SKIP_UNKNOWN,
    AgreementDoc,
    PageRow,
    run_scans,
    scan_article_gaps,
    scan_last_section,
    scan_sig_swallow,
)


def _xml(*articles: tuple[str, Sequence[str]]) -> str:
    """A small agreement XML: each article with its section titles."""
    parts: list[str] = []
    for i, (title, sections) in enumerate(articles, start=1):
        inner = "".join(
            f"<section title={quoteattr(s)} pageUUID=\"p{i}\"><text>Body.</text></section>" for s in sections
        )
        parts.append(f"<article title={quoteattr(title)} pageUUID=\"art-p{i}\">{inner}</article>")
    return "<document><metadata/><body>" + "".join(parts) + "</body></document>"


def _page(text: str, *, order: int = 1, label: str = "body", uuid: str | None = None) -> PageRow:
    return PageRow(page_uuid=uuid or f"page-{order}", page_order=order, label=label, text=text)


def _doc(xml: str, *pages: PageRow, uuid: str = "a1") -> AgreementDoc:
    return AgreementDoc.from_xml(uuid, xml, pages)


class ArticleGapTests(unittest.TestCase):
    def test_skipped_roman_article_with_an_untagged_heading_names_the_page(self) -> None:
        xml = _xml(("ARTICLE I DEFINITIONS", ["1.1 Terms"]), ("ARTICLE II MERGER", []), ("ARTICLE IV COVENANTS", []))
        pages = (
            _page("<article>ARTICLE II</article>\nThe Merger.", order=3),
            _page("text of article two\n  ARTICLE III\nREPRESENTATIONS AND WARRANTIES", order=7, uuid="p-iii"),
        )
        findings = scan_article_gaps(_doc(xml, *pages))
        self.assertEqual(len(findings), 1)
        f = findings[0]
        self.assertEqual((f["scan"], f["kind"], f["article"]), ("article_gaps", "untagged_article_heading", 3))
        self.assertEqual((f["page_uuid"], f["page_order"], f["line"]), ("p-iii", 7, "ARTICLE III"))
        self.assertIn("skips from article 2 to 4", f["detail"])

    def test_a_gap_with_no_printed_heading_points_at_the_next_article(self) -> None:
        xml = _xml(("Article 1", []), ("Article 2", []), ("Article 5 Termination", []))
        findings = scan_article_gaps(_doc(xml, _page("as set out in Article 3 and Article 4 below.")))
        self.assertEqual([(f["kind"], f["article"]) for f in findings], [("article_number_gap", 3), ("article_number_gap", 4)])
        self.assertEqual(findings[0]["page_uuid"], "art-p3")
        self.assertIsNone(findings[0]["page_order"])

    def test_a_heading_on_a_sig_page_counts(self) -> None:
        xml = _xml(("PART I", []), ("PART III", []))
        findings = scan_article_gaps(_doc(xml, _page("ARTICLE 2\nMISCELLANEOUS", label="sig", order=40)))
        self.assertEqual([(f["kind"], f["page_order"]) for f in findings], [("untagged_article_heading", 40)])

    def test_consecutive_articles_give_nothing(self) -> None:
        xml = _xml(("ARTICLE I", []), ("ARTICLE II", []), ("ARTICLE III", []))
        self.assertEqual(scan_article_gaps(_doc(xml, _page("ARTICLE IV\nstray heading text"))), [])

    def test_a_large_skip_and_unnumbered_titles_give_nothing(self) -> None:
        # A skip of more than 3 is more often a misread number; unnumbered titles are passed over.
        xml = _xml(("ARTICLE 1", []), ("Annex", []), ("ARTICLE 2", []), ("ARTICLE 9", []))
        self.assertEqual(scan_article_gaps(_doc(xml, _page("ARTICLE 3\nheading"))), [])

    def test_a_wrapped_cross_reference_is_not_a_heading(self) -> None:
        xml = _xml(("ARTICLE II", []), ("ARTICLE IV", []))
        page = _page("the representations set forth in\nArticle III hereof, and\nArticle III of the Disclosure Letter")
        findings = scan_article_gaps(_doc(xml, page))
        self.assertEqual([f["kind"] for f in findings], ["article_number_gap"])

    def test_a_heading_with_a_title_on_its_line_is_found(self) -> None:
        xml = _xml(("ARTICLE II", []), ("ARTICLE IV", []))
        page = _page("Article III hereof\nARTICLE III. REPRESENTATIONS AND WARRANTIES", order=9)
        findings = scan_article_gaps(_doc(xml, page))
        self.assertEqual([(f["kind"], f["line"]) for f in findings], [("untagged_article_heading", "ARTICLE III. REPRESENTATIONS AND WARRANTIES")])

    def test_a_tagged_heading_split_over_lines_gives_a_gap_not_a_page(self) -> None:
        xml = _xml(("ARTICLE II", []), ("ARTICLE IV", []))
        findings = scan_article_gaps(_doc(xml, _page("<article>\nARTICLE III\nREPRESENTATIONS</article>")))
        self.assertEqual([f["kind"] for f in findings], ["article_number_gap"])

    def test_no_body_element_gives_nothing(self) -> None:
        self.assertEqual(scan_article_gaps(_doc("<document/>")), [])


class LastSectionTests(unittest.TestCase):
    _XML: str = _xml(("ARTICLE V MISCELLANEOUS", ["Section 5.1 Notices", "Section 5.2 Severability"]))

    def test_an_untagged_heading_after_the_last_section_is_found(self) -> None:
        page = _page("<section>Section 5.2 Severability</section> If any term...\n5.3 Governing Law. This Agreement", order=30)
        findings = scan_last_section(_doc(self._XML, page))
        self.assertEqual(len(findings), 1)
        f = findings[0]
        self.assertEqual((f["kind"], f["article"], f["section"], f["page_order"]), ("untagged_section_heading", 5, "5.3", 30))
        self.assertEqual(f["line"], "5.3 Governing Law. This Agreement")
        self.assertIn("ends at section 5.2", f["detail"])

    def test_zero_padded_numbers_keep_their_width(self) -> None:
        xml = _xml(("ARTICLE IX", ["Section 9.07 Expenses", "Section 9.08 Notices"]))
        findings = scan_last_section(_doc(xml, _page("SECTION 9.09 “Counterparts”. This Agreement may")))
        self.assertEqual([(f["section"], f["article"]) for f in findings], [("9.09", 9)])
        self.assertIn("ends at section 9.08", findings[0]["detail"])

    def test_a_tagged_heading_and_cross_references_give_nothing(self) -> None:
        page = _page(
            "<section>Section 5.3 Governing Law</section> text\n"
            + "subject to Section 5.3 hereof\n"
            + "5.3 of the Company Disclosure Letter lists\n"
        )
        self.assertEqual(scan_last_section(_doc(self._XML, page)), [])

    def test_a_tagged_heading_split_over_lines_gives_nothing(self) -> None:
        page = _page("<section>\n5.3 Governing Law\n</section> This Agreement shall be governed")
        self.assertEqual(scan_last_section(_doc(self._XML, page)), [])

    def test_a_cross_reference_wrapped_to_a_new_line_gives_nothing(self) -> None:
        page = _page("as set forth in Section\n5.3 The Company shall\nsubject to §\n  5.3 Parent may")
        self.assertEqual(scan_last_section(_doc(self._XML, page)), [])

    def test_a_heading_after_a_wrapped_cross_reference_is_still_found(self) -> None:
        page = _page("as set forth in Section\n5.3 The Company shall\n5.3 Governing Law. This Agreement", order=31)
        findings = scan_last_section(_doc(self._XML, page))
        self.assertEqual([(f["section"], f["line"]) for f in findings], [("5.3", "5.3 Governing Law. This Agreement")])

    def test_a_section_the_xml_already_has_is_not_reported(self) -> None:
        # The XML builder's repairs can tag a heading that the page text leaves untagged.
        xml = _xml(("ARTICLE V", ["Section 5.1 Notices", "Section 5.2 Severability", "Section 5.3 Governing Law"]))
        self.assertEqual(scan_last_section(_doc(xml, _page("5.3 Governing Law. This Agreement"))), [])

    def test_a_heading_on_a_sig_page_is_left_to_sig_swallow(self) -> None:
        self.assertEqual(scan_last_section(_doc(self._XML, _page("5.3 Governing Law. Text", label="sig"))), [])


class SigSwallowTests(unittest.TestCase):
    _XML: str = _xml(("ARTICLE V", ["Section 5.1 Notices", "Section 5.2 Severability"]))

    def test_a_next_heading_on_a_sig_page_is_found(self) -> None:
        sig = _page("5.3 Counterparts. This Agreement may be executed\nIN WITNESS WHEREOF", order=41, label="sig")
        findings = scan_sig_swallow(_doc(self._XML, _page("body", order=40), sig))
        self.assertEqual(len(findings), 1)
        f = findings[0]
        self.assertEqual((f["scan"], f["kind"], f["section"], f["page_order"]), ("sig_swallow", "section_on_sig_page", "5.3", 41))
        self.assertIn("labeled sig", f["detail"])

    def test_each_article_is_checked(self) -> None:
        xml = _xml(("ARTICLE I", ["1.1 Definitions"]), ("ARTICLE IX", ["Section 9.13 Notices"]))
        sig = _page("§ 9.14 Entire Agreement. This Agreement\n1.2 Other Terms here", label="sig")
        findings = scan_sig_swallow(_doc(xml, sig))
        self.assertEqual([f["section"] for f in findings], ["1.2", "9.14"])

    def test_a_heading_on_a_body_page_is_left_to_last_section(self) -> None:
        self.assertEqual(scan_sig_swallow(_doc(self._XML, _page("5.3 Counterparts. Text"))), [])

    def test_a_cross_reference_wrapped_to_a_new_line_gives_nothing(self) -> None:
        sig = _page("pursuant to Sections\n5.3 The Company shall\nIN WITNESS WHEREOF", label="sig")
        self.assertEqual(scan_sig_swallow(_doc(self._XML, sig)), [])

    def test_a_plain_signature_page_gives_nothing(self) -> None:
        sig = _page("IN WITNESS WHEREOF, the parties have signed.\nBy: /s/ Name\nTitle: Chief Executive Officer", label="sig")
        self.assertEqual(scan_sig_swallow(_doc(self._XML, sig)), [])


class RegistryTests(unittest.TestCase):
    def test_names_and_summaries(self) -> None:
        self.assertEqual(list(SCANS), ["article_gaps", "last_section", "sig_swallow"])
        for name, scan in SCANS.items():
            self.assertEqual(scan.name, name)
            self.assertTrue(scan.summary and "\n" not in scan.summary)


_GOOD_XML = _xml(("ARTICLE V", ["Section 5.1 Notices", "Section 5.2 Severability"]))
_DB_XML: dict[str, str | None] = {
    "clean-1": _GOOD_XML,
    "clean-2": _GOOD_XML,
    "flagged": _GOOD_XML,
    "no-xml": None,
    "bad-xml": "<document><body>",
}
_DB_PAGES: dict[str, list[dict[str, Any]]] = {
    "flagged": [
        {"agreement_uuid": "flagged", "page_uuid": "f-40", "page_order": 40, "label": "body", "page_text": "end"},
        {"agreement_uuid": "flagged", "page_uuid": "f-41", "page_order": 41, "label": "sig", "page_text": "5.3 Counterparts. Text"},
    ],
    "clean-1": [{"agreement_uuid": "clean-1", "page_uuid": "c-1", "page_order": 1, "label": "body", "page_text": None}],
}


def _db_conn() -> RecordingConnection:
    def respond(sql: str, params: object) -> FakeResult | None:
        if "READ ONLY" in sql:
            return FakeResult()
        uuids = cast(tuple[str, ...], cast(dict[str, Any], params)["auuids"])
        if "x.latest = 1" in sql:
            return FakeResult([{"agreement_uuid": u, "xml": _DB_XML[u]} for u in uuids if u in _DB_XML])
        if "tagged_outputs" in sql:
            return FakeResult([row for u in uuids for row in _DB_PAGES.get(u, [])])
        return None

    return RecordingConnection(respond)


def _run(uuids: list[str], **kwargs: Any) -> tuple[dict[str, Any], RecordingConnection, list[str]]:
    conn = _db_conn()
    lines: list[str] = []
    result = run_scans(fake_runtime(conn), uuids, emit=lines.append, **kwargs)
    return result, conn, lines


class RunScansTests(unittest.TestCase):
    _ALL: list[str] = ["clean-1", "clean-2", "flagged", "no-xml", "bad-xml", "ghost"]

    def test_every_uuid_lands_in_one_place(self) -> None:
        result, _, _ = _run(self._ALL + ["flagged"], chunk_size=2)
        self.assertEqual(result["scans"], ["article_gaps", "last_section", "sig_swallow"])
        self.assertEqual(result["clean"], ["clean-1", "clean-2"])
        self.assertEqual([(f["agreement_uuid"], f["scan"], f["section"]) for f in result["findings"]], [("flagged", "sig_swallow", "5.3")])
        skipped = result["skipped"]
        self.assertEqual(skipped["ghost"], SKIP_UNKNOWN)
        self.assertEqual(skipped["no-xml"], SKIP_NO_XML)
        self.assertTrue(skipped["bad-xml"].startswith(SKIP_BAD_XML))
        counts = result["counts"]
        self.assertEqual(counts["agreements"], 6)
        self.assertEqual((counts["scanned"], counts["clean"], counts["skipped"], counts["with_findings"]), (3, 2, 3, 1))
        self.assertEqual(counts["findings"], 1)
        self.assertEqual(counts["by_scan"], {"article_gaps": 0, "last_section": 0, "sig_swallow": 1})

    def test_chunks_and_progress(self) -> None:
        _, conn, lines = _run(self._ALL, chunk_size=2)
        self.assertEqual([line.split()[2] for line in lines], ["0/6", "2/6", "4/6", "6/6"])
        self.assertTrue(all(line.startswith("PROGRESS scan ") for line in lines))
        xml_batches = [params["auuids"] for sql, params in conn.executed if "x.latest = 1" in sql]
        self.assertEqual(xml_batches, [("bad-xml", "clean-1"), ("clean-2", "flagged"), ("ghost", "no-xml")])
        # The last chunk has no XML to scan, so its pages are never read.
        page_batches = [params["auuids"] for sql, params in conn.executed if "tagged_outputs" in sql]
        self.assertEqual(page_batches, [("bad-xml", "clean-1"), ("clean-2", "flagged")])

    def test_the_session_is_read_only_and_only_reads(self) -> None:
        _, conn, _ = _run(self._ALL)
        self.assertEqual(conn.executed_sql[0], "SET SESSION TRANSACTION READ ONLY")
        for sql in conn.executed_sql[1:]:
            self.assertTrue(sql.lstrip().upper().startswith("SELECT"), sql)

    def test_a_subset_of_scans(self) -> None:
        result, _, _ = _run(["flagged"], scans=["last_section"])
        self.assertEqual(result["scans"], ["last_section"])
        self.assertEqual(result["counts"]["by_scan"], {"last_section": 0})
        self.assertEqual(result["clean"], ["flagged"])

    def test_bad_arguments_fail_before_any_query(self) -> None:
        conn = _db_conn()
        with self.assertRaises(ValueError):
            _ = run_scans(fake_runtime(conn), ["a"], scans=["nope"], emit=lambda _line: None)
        with self.assertRaises(ValueError):
            _ = run_scans(fake_runtime(conn), ["a"], chunk_size=0, emit=lambda _line: None)
        with self.assertRaises(ValueError):
            _ = run_scans(fake_runtime(conn), ["a"], scans=[], emit=lambda _line: None)
        self.assertEqual(conn.executed, [])

    def test_uuids_are_lowercased_like_the_rest_of_the_agent(self) -> None:
        upper_xml = {u.upper(): xml for u, xml in _DB_XML.items()}
        upper_pages = {
            u.upper(): [{**row, "agreement_uuid": u.upper()} for row in rows] for u, rows in _DB_PAGES.items()
        }

        def respond(sql: str, params: object) -> FakeResult | None:
            if "READ ONLY" in sql:
                return FakeResult()
            # MariaDB compares uuids without case; the rows come back as stored.
            uuids = [u.upper() for u in cast(tuple[str, ...], cast(dict[str, Any], params)["auuids"])]
            if "x.latest = 1" in sql:
                return FakeResult([{"agreement_uuid": u, "xml": upper_xml[u]} for u in uuids if u in upper_xml])
            if "tagged_outputs" in sql:
                return FakeResult([row for u in uuids for row in upper_pages.get(u, [])])
            return None

        result = run_scans(
            fake_runtime(RecordingConnection(respond)), ["Clean-1", "flagged", "GHOST"], emit=lambda _line: None
        )
        self.assertEqual(result["clean"], ["clean-1"])
        self.assertEqual([f["agreement_uuid"] for f in result["findings"]], ["flagged"])
        self.assertEqual(result["skipped"], {"ghost": SKIP_UNKNOWN})

    def test_an_empty_scope(self) -> None:
        result, conn, lines = _run([])
        self.assertEqual(lines, ["PROGRESS scan 0/0"])
        self.assertEqual(result["counts"]["agreements"], 0)
        self.assertEqual(conn.executed_sql, ["SET SESSION TRANSACTION READ ONLY"])


if __name__ == "__main__":
    _ = unittest.main()
