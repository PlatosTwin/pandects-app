# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false
"""The served TOC keeps the printed text around its entry tables.

The TOC page formatter kept only the tables that hold section entries, so the exhibit and
schedule lists and index headings printed after the last entry were dropped (6ce7df4b,
67dd911e, 96d7f4ea, 01439258), and so were article headings printed between entry tables
(95318392). Page numbers, TOC labels, doc IDs, running titles and filing legends stay out.
"""
import unittest

from etl.domain.f_xml_toc import edge_footer_toc_keys, format_toc_html_like_screen, repeated_toc_extra_keys


def _entry_table(*rows: tuple[str, str, str]) -> str:
    cells = "".join(
        f"<tr><td><p>{number}</p></td><td><p>{title}</p></td><td><p align='right'>{page}</p></td></tr>"
        for number, title, page in rows
    )
    return f"<table>{cells}</table>"


ENTRIES_11 = _entry_table(
    ("Section 11.12", "Jurisdiction; Consent to Jurisdiction", "94"),
    ("Section 11.13", "Specific Performance", "95"),
    ("Section 11.14", "Certain Lender Agreements", "95"),
)


def _lines(html: str) -> list[str]:
    return [line.strip() for line in format_toc_html_like_screen(html).splitlines() if line.strip()]


def _lines_with(html: str, drop_keys: frozenset[str]) -> list[str]:
    text = format_toc_html_like_screen(html, drop_keys=drop_keys)
    return [line.strip() for line in text.splitlines() if line.strip()]


class TocPrintedTailTests(unittest.TestCase):
    def test_exhibit_list_after_the_last_entry_is_kept(self) -> None:
        # 6ce7df4b page 5: the exhibit and annex list after the entry table, then the page number.
        html = (
            "<p align='center'><b>TABLE OF CONTENTS</b></p><p align='center'>(continued)</p>"
            "<div>" + ENTRIES_11 + "<p><font> </font></p><p><b><font>EXHIBITS</font></b></p>"
            "<p><font>Exhibit A — Separation Agreement</font></p>"
            "<p><font>Annex A — Certificate of Incorporation of the Surviving Corporation</font></p>"
            "<p><font>Annex B — Bylaws of the Surviving Corporation</font></p>"
            "<p align='center'><font>v</font></p></div>"
        )
        lines = _lines(html)
        self.assertEqual(
            lines[-4:],
            [
                "EXHIBITS",
                "Exhibit A — Separation Agreement",
                "Annex A — Certificate of Incorporation of the Surviving Corporation",
                "Annex B — Bylaws of the Surviving Corporation",
            ],
        )
        self.assertTrue(lines[-5].startswith("Section 11.14"))
        self.assertNotIn("v", lines)

    def test_exhibit_table_after_the_entry_table_is_kept(self) -> None:
        # 96d7f4ea page 3: "LIST OF EXHIBITS" and a two-column exhibit table.
        html = (
            ENTRIES_11
            + "<p align='center'><b>LIST OF EXHIBITS</b></p>"
            + "<table><tr><td>Exhibit A</td><td>Definitions</td></tr>"
            + "<tr><td>Exhibit B</td><td>Required Governmental Authorizations</td></tr></table>"
            + "<p align='center'>iii</p>"
        )
        lines = _lines(html)
        self.assertEqual(lines[-3:], ["LIST OF EXHIBITS", "Exhibit A Definitions", "Exhibit B Required Governmental Authorizations"])

    def test_article_headings_between_entry_tables_are_kept(self) -> None:
        # 95318392 page 1: the article headings sit in divs between per-article tables.
        html = (
            "<div>Table of Contents</div><div>Page</div>"
            "<div><div>ARTICLE I<br/></div><div> Definitions</div></div>"
            + _entry_table(("Section 1.1", "Certain Defined Terms.", "1"), ("Section 1.2", "Other Interpretive Provisions.", "17"),
                           ("Section 1.3", "Rules of Construction.", "17"))
            + "<div> </div><div><div>ARTICLE II<br/></div><div> Purchase, Sale, Assignment and Assumption</div></div>"
            + _entry_table(("Section 2.1", "Purchase and Sale of Sold Interests.", "17"),
                           ("Section 2.2", "Purchase and Sale of the Purchased Assets.", "17"),
                           ("Section 2.3", "Excluded Assets of the Business.", "19"))
            + "<p align='center'>i</p>"
        )
        lines = _lines(html)
        start = lines.index("ARTICLE I")
        self.assertEqual(lines[start + 1], "Definitions")
        self.assertTrue(lines[start + 2].startswith("Section 1.1"))
        middle = lines.index("ARTICLE II")
        self.assertTrue(lines[middle - 1].startswith("Section 1.3"))
        self.assertEqual(lines[middle + 1], "Purchase, Sale, Assignment and Assumption")
        self.assertTrue(lines[middle + 2].startswith("Section 2.1"))
        self.assertNotIn("i", lines)

    def test_furniture_around_the_entries_stays_out(self) -> None:
        html = (
            "<p>AGREEMENT AND PLAN OF MERGER</p><p>by and among</p>"  # cover text before the entries
            + ENTRIES_11
            + "<p>- iv -</p><p>#25932618 v26</p><p>328972.00001/116443569.20</p>"
            + "<p>MinterEllison | Ref: SLRB:SDYC 1136588 Page 3</p><p>Share sale agreement</p>"
            + "<p>TABLE OF CONTENTS (continued)</p><p>Page</p><p>Section Description</p><p>ii.</p>"
            + "<p>#4854-0942-8064v43</p><p>A-ii</p><p>()</p><p>________</p><p>2 84</p>"
            + '<p>IF " DOCVARIABLE "SWDocIDLocation" 1" = "1" " DOCPROPERTY "SWDocID" SL1 3716757v12 101000.00058" ""</p>'
            + "<p>1 The Table of Contents is not a part of this Agreement.</p>"
            + "<p>Page | ii</p><p>PAGE || iii</p><p>Page ii of iv</p><p>(CONTINUED ON NEXT PAGE)</p>"
            + "<p>[Remainder of page intentionally left blank]</p>"
            + "<p>EXHIBITS</p><p>Exhibit A Form of Voting Agreement</p><p>B Mid-Tier Merger Agreement</p>"
            + "<p>Confidential and Proprietary</p><p>Annex A Closing Steps</p>"
        )
        lines = _lines(html)
        # A legend line stays out; the list resumes at the next listed item.
        self.assertEqual(
            lines[-4:],
            ["EXHIBITS", "Exhibit A Form of Voting Agreement", "B Mid-Tier Merger Agreement", "Annex A Closing Steps"],
        )
        for furniture in (
            "AGREEMENT AND PLAN OF MERGER", "by and among", "- iv -", "#25932618 v26", "328972.00001/116443569.20",
            "Share sale agreement", "Section Description", "ii.", "Confidential and Proprietary",
            "#4854-0942-8064v43", "A-ii", "()", "________", "2 84", "1 The Table of Contents is not a part of this Agreement.",
            "Page | ii", "PAGE || iii", "Page ii of iv", "(CONTINUED ON NEXT PAGE)",
            "[Remainder of page intentionally left blank]",
        ):
            with self.subTest(furniture=furniture):
                self.assertNotIn(furniture, lines)
        self.assertFalse(any("MinterEllison" in line for line in lines))

    def test_a_filing_legend_ends_the_tail(self) -> None:
        # b0c7daba, dabe9dc3: a confidential-treatment note and its continuation lines.
        html = (
            ENTRIES_11
            + "<p>Exhibit A Form of Escrow Agreement</p>"
            + "<p>*The Schedules listed above have been omitted from this filing. The Company hereby agrees to provide the Commission,</p>"
            + "<p>upon request, copies of any omitted exhibits or schedules to this exhibit required by Item 601 (b)(2) of Regulation</p>"
            + "<p>S-K.</p>"
        )
        lines = _lines(html)
        self.assertEqual(lines[-1], "Exhibit A Form of Escrow Agreement")
        self.assertNotIn("S-K.", lines)

    def test_prose_after_the_entries_ends_the_tail(self) -> None:
        prose = "This AGREEMENT AND PLAN OF MERGER, dated as of May 1, 2024, is entered into by and among " * 4
        html = ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p>" + f"<p>{prose}</p><p>Exhibit B Not here</p>"
        lines = _lines(html)
        self.assertEqual(lines[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])

    def test_running_footers_repeated_on_toc_pages_stay_out(self) -> None:
        # 8fffafb6, 522db544, 209d338f: a footer printed on every TOC page, some with the page number.
        footer = "<p>Purchase and Sale Agreement \u2013 WCG</p><p>Hamilton Locke \u258c Share Purchase Agreement {}</p>"
        pages = [
            ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p>" + footer.format("i"),
            ENTRIES_11 + "<p>Exhibit B Form of Guaranty</p><p>Annex A Closing Steps</p>" + footer.format("ii"),
        ]
        keys = repeated_toc_extra_keys(pages)
        self.assertEqual(_lines_with(pages[0], keys)[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])
        self.assertEqual(_lines_with(pages[1], keys)[-2:], ["Exhibit B Form of Guaranty", "Annex A Closing Steps"])
        # On a single page nothing repeats, so nothing is dropped for repetition.
        self.assertEqual(repeated_toc_extra_keys(pages[:1]), frozenset())

    def test_execution_banner_and_copyright_lines_stay_out(self) -> None:
        html = (
            ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p>"
            + "<p>AGREEMENT AND PLAN OF MERGER BETWEEN A, INC. AND B, INC. EXECUTION VERSION</p><p>i .</p>"
            + "<p>Herbert Smith Freehills owns the copyright in this document</p><p>Restricted circulation</p>"
            + "<p>Exhibit B Form of Guaranty</p>"
        )
        lines = _lines(html)
        self.assertEqual(lines[-3:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement", "Exhibit B Form of Guaranty"])
        self.assertNotIn("Restricted circulation", lines)

    def test_doc_id_footers_with_a_page_number_stay_out(self) -> None:
        # 74b1ab4f, c0b21bbb, e3f224a9: a doc ID with a roman page number; a5ec15f8: a slashed doc ID.
        for footer in (
            "<table><tr><td>ASIA 34949044</td><td>iii</td></tr></table>",
            "<p>EAST\\134549672.25 vii</p>",
            "<p>Active 37496756.2 iii</p>",
            "<p>HBM/HBM/411669/3/UKM/108442647.1</p>",
        ):
            with self.subTest(footer=footer):
                html = ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p>" + footer
                self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])

    def test_page_labels_and_running_titles_with_labels_stay_out(self) -> None:
        # 4b870189 "ToC-i"; 522db544 "... Agreement -ii-"; 8f517491 "Index - iv"; f7894812 "A- ii";
        # 1e789eee "P AGE 3"; d206a323 "i v"; 4c5903f5 a piped running footer.
        for footer in (
            "ToC-iii", "2 of 42", "Membership Interest Purchase Agreement -ii-", "SHARE PURCHASE AGREEMENT iii",
            "Index - iv", "A- ii", "P AGE 3", "i v", "Share sale agreement | Slinger Bag, Inc.",
            "Project Grease - share purchase agreement 1",
        ):
            with self.subTest(footer=footer):
                html = ENTRIES_11 + f"<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p><p>{footer}</p>"
                self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])
        # A listed exhibit with its page label stays.
        html = ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Bank Merger Agreement A-1</p>"
        self.assertEqual(_lines(html)[-1], "Exhibit A Bank Merger Agreement A-1")

    def test_index_rows_and_headings_with_page_numbers_stay(self) -> None:
        # 28a080ad, 2cc4adcc: defined-terms index rows; a4a44e4d: an article heading.
        rows = [
            "Credit Agreement 75", "Merger Agreement A-3", "ARTICLE VIII REMEDIES FOR BREACH OF THIS AGREEMENT 39",
            "ARTICLE IX TERMINATION OF AGREEMENT",
        ]
        html = ENTRIES_11 + "<p>INDEX OF DEFINED TERMS</p>" + "".join(f"<p>{row}</p>" for row in rows)
        self.assertEqual(_lines(html)[-4:], rows)

    def test_a_leading_page_label_repeats_as_one_header(self) -> None:
        # c6d40edf: "(i) SHARE PURCHASE AGREEMENT" ... "(iv) SHARE PURCHASE AGREEMENT".
        header = "<p>({}) SHARE PURCHASE AGREEMENT</p>"
        pages = [
            header.format("i") + ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p>",
            header.format("ii") + ENTRIES_11 + "<p>Exhibit B Form of Guaranty</p>",
        ]
        keys = repeated_toc_extra_keys(pages)
        self.assertNotIn("(ii) SHARE PURCHASE AGREEMENT", _lines_with(pages[1], keys))
        self.assertEqual(_lines_with(pages[1], keys)[-1], "Exhibit B Form of Guaranty")

    def test_by_and_among_in_an_exhibit_item_does_not_end_the_tail(self) -> None:
        items = [
            "Exhibit A Form of Support Agreement, by and among Parent and the Holders",
            "Exhibit B Form of Escrow Agreement",
        ]
        html = ENTRIES_11 + "<p>EXHIBITS</p>" + "".join(f"<p>{item}</p>" for item in items)
        self.assertEqual(_lines(html)[-2:], items)

    def test_legend_words_inside_list_items_do_not_end_the_list(self) -> None:
        # 362a4af3 "Copyright Assignment"; 3e061898 "A-7 [Intentionally Omitted]"; 7519a2de.
        items = [
            "Exhibit H \u2013 Form of Trademark Assignment",
            "Exhibit I \u2013 Form of Copyright Assignment",
            "Exhibit K - [intentionally Omitted]",
            "A-7 [Intentionally Omitted]",
            "Exhibit L \u2013 Form of Escrow Agreement",
        ]
        html = ENTRIES_11 + "<p>EXHIBITS</p>" + "".join(f"<p>{item}</p>" for item in items)
        self.assertEqual(_lines(html)[-5:], items)

    def test_filing_legends_still_end_the_list(self) -> None:
        # 52450ccb, ce92e4e8: "furnish supplementally" notes; a schedules-omitted legend.
        for legend in (
            "The Company will furnish supplementally to the Commission a copy of any exhibit to this Agreement",
            "Schedules omitted pursuant to Item 601(a)(5) of Regulation S-K.",
            "* Certain confidential information has been omitted.",
        ):
            with self.subTest(legend=legend):
                html = (
                    ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p>"
                    + f"<p>{legend}</p><p>the SEC upon request.</p>"
                )
                self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])

    def test_an_exhibit_list_printed_as_one_paragraph_is_kept(self) -> None:
        # 36fbf519: the whole list in one paragraph, over 300 characters.
        paragraph = " ".join(f"Exhibit {c} Form of Ancillary Agreement Number {i} Among the Parties" for i, c in enumerate("ABCDEF"))
        html = ENTRIES_11 + "<p>EXHIBITS</p><p>" + paragraph + "</p>"
        text = " ".join(_lines(html))
        self.assertIn("Exhibit A Form of Ancillary", text)
        self.assertIn("Exhibit F Form of Ancillary Agreement Number 5 Among the Parties", text)

    def test_list_items_that_read_as_titles_are_kept(self) -> None:
        # ce014d52 "A. Voting Agreement"; 301bb52d "Escrow Agreement Exhibit A"; e745caee
        # "Management Agreement B"; 57a26f02 "Asset Purchase Agreement Exhibits"; a mid-list
        # "Tab 3 - Stock Purchase Agreement".
        items = [
            "Asset Purchase Agreement Exhibits",
            "A. Voting Agreement",
            "B. Non-competition Agreement",
            "Escrow Agreement Exhibit C",
            "Management Agreement D",
            "Tab 3 - Stock Purchase Agreement",
            "EXHIBITG Employee Agreement or Restrictive Covenant Agreement",
            "Exhibit H Form of Guaranty",
        ]
        html = ENTRIES_11 + "".join(f"<p>{item}</p>" for item in items)
        self.assertEqual(_lines(html)[-len(items):], items)

    def test_a_bare_title_is_dropped_only_at_the_end_of_the_page(self) -> None:
        # A running footer is the page's last extra; inside an index the same shape is a row.
        html = (
            ENTRIES_11 + "<p>INDEX OF DEFINED TERMS</p><p>Agreement Preamble</p><p>Business Day 1.1</p>"
            "<p>Stock Purchase Agreement</p>"
        )
        self.assertEqual(_lines(html)[-3:], ["INDEX OF DEFINED TERMS", "Agreement Preamble", "Business Day 1.1"])

    def test_title_page_labels_are_real_roman_numerals(self) -> None:
        from etl.domain.f_xml_toc import _TOC_TITLE_PAGE_RE

        self.assertEqual(_TOC_TITLE_PAGE_RE.sub("", "Stock Purchase Agreement iii"), "Stock Purchase Agreement")
        for line in ("Settlement Agreement civil", "Settlement Agreement ill"):
            self.assertEqual(_TOC_TITLE_PAGE_RE.sub("", line), line)

    def test_bracketed_items_headings_and_entries_do_not_stop_the_list(self) -> None:
        # cdf43fb9 "[Exhibit D \u2013 Intentionally Omitted]"; 7943689e "CONFIDENTIAL SCHEDULES" in the
        # items' block; 77a4901b an item with a filing note; 9d6468e2 "Schedule I [**]".
        items = [
            "[Exhibit D \u2013 Intentionally Omitted]",
            "Exhibit E \u2013 Term Sheet for Long-Term Supply Agreement",
            "CONFIDENTIAL SCHEDULES",
            "FORM OF BANK MERGER AGREEMENT EXHIBIT A",
            "Exhibit A - Accounting Procedures Omitted pursuant to Item 601(b)(2) of Regulation SK.",
            "Exhibit B - Form of Non-competition, Non-solicitation Agreement *",
            "Schedule I [**]",
            "Schedule II Net Cash",
        ]
        html = ENTRIES_11 + "<p>EXHIBITS</p>" + "".join(f"<p>{item}</p>" for item in items)
        self.assertEqual(_lines(html)[-len(items):], items)

    def test_an_omitted_toc_entry_does_not_stop_the_toc(self) -> None:
        # 039890a0: "Section 8.3 Omitted" then "ARTICLE IX. MISCELLANEOUS 45".
        html = ENTRIES_11 + "<p>Section 8.3 Omitted</p><p>ARTICLE IX. MISCELLANEOUS 45</p>"
        self.assertEqual(_lines(html)[-2:], ["Section 8.3 Omitted", "ARTICLE IX. MISCELLANEOUS 45"])

    def test_the_list_under_an_omitted_exhibits_note_is_kept(self) -> None:
        # 275cf259, 1951fa70, f1450781, 1fadca28: the note stays out, the list under it is served.
        html = (
            ENTRIES_11 + "<p>SCHEDULES *</p><p>* Omitted pursuant to Instruction 4 of Item 1.01 of Form 8-K.</p>"
            "<p>[ The following Exhibits have been omitted :</p><p>EXHIBITS *</p>"
            "<p>\u2022 Exhibit A: Form of Certificate of Merger</p><p>Exhibit K Form of Paying Agent Agreement]</p>"
        )
        self.assertEqual(
            _lines(html)[-4:],
            ["SCHEDULES *", "EXHIBITS *", "\u2022 Exhibit A: Form of Certificate of Merger", "Exhibit K Form of Paying Agent Agreement]"],
        )

    def test_a_filing_note_that_names_exhibits_stays_out(self) -> None:
        # 7e51235f: a note that opens with "* Exhibits A-C" is a legend, not an item.
        note = (
            "* Exhibits A\u2013C to this Exhibit 2.1 have been omitted in reliance on Item 601(a)(5) of Regulation S-K. "
            "The Registrant agrees to furnish supplementally a copy of the omitted Exhibits to the Securities and "
            "Exchange Commission or its staff upon request.*"
        )
        html = ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p><p>" + note + "</p>"
        self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])

    def test_a_one_paragraph_list_after_its_heading_is_kept(self) -> None:
        # 36fbf519: "EXHIBITS Exhibit 1.02(m) ... Exhibit H ..." in one paragraph.
        paragraph = "EXHIBITS " + " ".join(
            f"Exhibit {c} \u2014 Form of Ancillary Agreement Number {i} Among the Parties" for i, c in enumerate("ABCDEFGH")
        )
        text = " ".join(_lines(ENTRIES_11 + "<p>" + paragraph + "</p>"))
        self.assertIn("Exhibit H \u2014 Form of Ancillary Agreement Number 7", text)

    def test_an_item_i_marked_omitted_is_kept(self) -> None:
        # e6e1b955: "I Separation Agreement \u2013 [OMITTED]".
        items = ["H Acknowledgment and Release \u2013 [OMITTED]", "I Separation Agreement \u2013 [OMITTED]", "J Letter of Credit"]
        html = ENTRIES_11 + "<p>EXHIBITS</p>" + "".join(f"<p>{item}</p>" for item in items)
        self.assertEqual(_lines(html)[-3:], items)

    def test_all_caps_legends_still_stay_out(self) -> None:
        for legend in ("EXHIBITS AND SCHEDULES OMITTED", "A CONFIDENTIAL TREATMENT REQUEST HAS BEEN FILED"):
            with self.subTest(legend=legend):
                html = (
                    ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p>"
                    + f"<p>{legend}</p><p>PURSUANT TO THE RULES OF THE COMMISSION</p>"
                )
                self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])

    def test_headings_and_notes_that_mention_the_agreement_are_kept(self) -> None:
        # 2eb9f0a3, 3625b546, de8d6c39, c6d806eb.
        for line in (
            "Purchaser Schedules to Asset Purchase Agreement",
            "AGREED FORM DOCUMENTS REFERRED TO IN THIS AGREEMENT",
            "LIST OF SCHEDULES TO THE ASSET PURCHASE AGREEMENT",
            "Delivered contemporaneously with this Agreement",
        ):
            with self.subTest(line=line):
                html = ENTRIES_11 + f"<p>DISCLOSURE SCHEDULES:</p><p>{line}</p>"
                self.assertEqual(_lines(html)[-1], line)

    def test_a_page_label_stays_ahead_of_a_leading_article_heading(self) -> None:
        # 3e85b6ad: "ARTICLE I THE MERGER" printed before the entry table whose first row is "Page".
        table = "<table><tr><td></td><td></td><td><p>Page</p></td></tr>" + ENTRIES_11[len("<table>"):]
        lines = _lines("<p>ARTICLE I THE MERGER</p>" + table)
        heading = lines.index("ARTICLE I THE MERGER")
        self.assertEqual(set(lines[:heading]), {"Page"})
        self.assertNotIn("Page", lines[heading:])

    def test_only_one_bare_title_is_peeled_at_a_page_end(self) -> None:
        html = ENTRIES_11 + "<p>ANCILLARY DOCUMENTS</p><p>Voting Agreement</p><p>Escrow Agreement</p><p>Stock Purchase Agreement</p>"
        self.assertEqual(_lines(html)[-3:], ["ANCILLARY DOCUMENTS", "Voting Agreement", "Escrow Agreement"])

    def test_the_item_under_a_list_heading_is_not_peeled(self) -> None:
        # 8c04391b: "ANCILLARY DOCUMENTS" and its one item at the end of the page.
        html = ENTRIES_11 + "<p>ANCILLARY DOCUMENTS</p><p>Confidentiality Agreement Proposal Letter</p>"
        self.assertEqual(_lines(html)[-2:], ["ANCILLARY DOCUMENTS", "Confidentiality Agreement Proposal Letter"])

    def test_a_title_with_an_uppercase_roman_page_label_is_a_footer(self) -> None:
        for footer in ("Merger Agreement I", "Agreement and Plan of Merger - V", "Merger Agreement - X"):
            with self.subTest(footer=footer):
                html = ENTRIES_11 + f"<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p><p>{footer}</p>"
                self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])
        # Inside a list labeled at the end, a trailing roman letter is the item's label.
        html = ENTRIES_11 + "<p>Lock-up and Voting Agreement J</p><p>Purchase and Sale Agreement L</p>"
        self.assertEqual(_lines(html)[-2:], ["Lock-up and Voting Agreement J", "Purchase and Sale Agreement L"])

    def test_article_headings_repeated_on_overlapping_pages_are_kept(self) -> None:
        # e865462b, 8f32f1f5: the same ARTICLE heading and its wrapped title printed on two pages.
        block = "<p>ARTICLE III</p><p>REPRESENTATIONS AND WARRANTIES</p><p>OF THE SELLER</p>"
        pages = [ENTRIES_11 + block + "<p>Stock Purchase Agreement</p>", ENTRIES_11 + block]
        keys = repeated_toc_extra_keys(pages)
        for page in pages:
            self.assertEqual(
                _lines_with(page, keys)[-3:], ["ARTICLE III", "REPRESENTATIONS AND WARRANTIES", "OF THE SELLER"]
            )

    def test_a_list_printed_before_the_first_entry_table_is_kept(self) -> None:
        # 0b97d544, b0fcfaaa, 8f517491: the exhibit list sits above the page's entry table.
        lead = ["EXHIBITS", "Exhibit A - Form of Acknowledgement Agreement", "Exhibit B Director Voting Agreement", "SCHEDULES"]
        html = "".join(f"<p>{line}</p>" for line in lead) + ENTRIES_11
        self.assertEqual(_lines(html)[:4], lead)

    def test_numbered_entry_rows_before_the_first_entry_table_are_kept(self) -> None:
        # 863717a6: "3.27" and "3.28" printed above the table that opens with ARTICLE IV.
        rows = ["3.27 Certain Business Relationships with the Company", "3.28 No Other Representations or Warranties"]
        html = "".join(f"<p>{row}</p>" for row in rows) + ENTRIES_11
        self.assertEqual(_lines(html)[:2], rows)

    def test_cover_text_before_the_first_entry_table_stays_out(self) -> None:
        html = (
            "<p>Exhibit 2.1</p><p>EXECUTION VERSION</p><p>AGREEMENT AND PLAN OF MERGER</p><p>by and among</p>"
            "<p>A MERGER SUB, INC.</p><p>Dated as of March 15</p><p>T ABLE OF C ONTENTS</p>" + ENTRIES_11
        )
        self.assertTrue(_lines(html)[0].startswith("Section 11.12"))

    def test_glued_and_parenthesized_roman_page_labels_stay_out(self) -> None:
        # bfd9b770 "iiiiiiviii"; ed250112 "ii (iii)"; e4f0a0cb "[ End of Table of Contents ]".
        for footer in ("iiiiviii", "iiiiiiviii", "viiviiviii", "ii (iii)", "[ End of Table of Contents ]"):
            with self.subTest(footer=footer):
                html = ENTRIES_11 + f"<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p><p>{footer}</p>"
                self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit A Form of Escrow Agreement"])

    def test_a_footer_printed_at_the_edge_of_other_pages_is_dropped(self) -> None:
        # 8e512eef "Gilbert + Tobin"; 82eab2ce "CLIFFE DEKKER HOFMEYR".
        toc = ENTRIES_11 + "<p>ANNEXURES</p><p>Annexure F Calculation Certificate</p><p>CLIFFE DEKKER HOFMEYR</p>"
        body = ["<p>1. Definitions</p><p>text</p><p>CLIFFE DEKKER HOFMEYR</p>", "<p>2. Sale</p><p>CLIFFE DEKKER HOFMEYR</p>"]
        keys = edge_footer_toc_keys([toc], body)
        self.assertEqual(_lines_with(toc, keys)[-1], "Annexure F Calculation Certificate")
        # Printed on one other page only, or naming a document: kept.
        self.assertEqual(edge_footer_toc_keys([toc], body[:1]), frozenset())
        listed = ENTRIES_11 + "<p>ANCILLARY DOCUMENTS</p><p>Voting Agreement</p><p>Form of Escrow Agreement</p>"
        self.assertEqual(edge_footer_toc_keys([listed], ["<p>Form of Escrow Agreement</p>"] * 3), frozenset())
        # 4605c40e "Termination", 0fdf83f4 "INDEX OF DEFINED TERMS": a title that starts a few of
        # many body pages, or sits inside an edge line, is not a footer.
        tail = ENTRIES_11 + "<p>ARTICLE VIII</p><p>Termination</p>"
        pages = ["<p>ARTICLE VIII</p><p>Termination</p><p>text</p>"] * 3 + ["<p>Termination of the plan</p>"] * 5
        pages += ["<p>text</p>"] * 10
        self.assertEqual(edge_footer_toc_keys([tail], pages), frozenset())

    def test_an_omitted_article_heading_before_the_entries_is_kept(self) -> None:
        # 3c5e2684: "ARTICLE 8 [INTENTIONALLY OMITTED]" printed above the page's entry table.
        html = (
            "<p>ARTICLE 8 [INTENTIONALLY OMITTED] 46</p><p>ARTICLE 9 [INTENTIONALLY OMITTED] 46</p>"
            "<p>ARTICLE 10 INDEMNIFICATION 46</p>" + ENTRIES_11
        )
        lines = _lines(html)
        self.assertIn("ARTICLE 8 [INTENTIONALLY OMITTED] 46", lines)
        self.assertIn("ARTICLE 9 [INTENTIONALLY OMITTED] 46", lines)

    def test_a_list_heading_repeated_over_a_continued_list_is_kept(self) -> None:
        # 9cd0ec1b: "Exhibits" heads the list on two TOC pages.
        first = ENTRIES_11 + "<p>Exhibits</p><p>Exhibit A-1 Holdings III Merger Agreement</p>"
        second = "<p>Exhibits</p><p>Exhibit N Holdco 2009 Equity Incentive Plan</p>"
        keys = repeated_toc_extra_keys([first, second])
        self.assertEqual(_lines_with(first, keys)[-2], "Exhibits")
        self.assertEqual(_lines_with(second, keys)[0], "Exhibits")

    def test_an_initials_footer_stays_out(self) -> None:
        # 93ec85a3: the initials-and-date footer of a summary-of-terms page.
        html = (
            ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit H Non-Foreign Affidavit</p><p>Initial Here:</p>"
            "<p>May 11, 2005 Summary of Basic Terms</p><p>Seller Purchaser</p>"
        )
        self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit H Non-Foreign Affidavit"])

    def test_a_one_paragraph_list_of_schedule_names_is_kept(self) -> None:
        # 6229ac19: 18 "... Schedule" names in one 380-character paragraph.
        names = " ".join(f"{name} Schedule" for name in (
            "Financial Statements", "Facilities and Equipment", "Contracts", "Assets", "Real Property",
            "Intellectual Property", "Employee Benefits", "Environmental Matters", "Insurance Policies",
            "Litigation", "Permits", "Taxes", "Customers and Suppliers", "Inventory",
        ))
        lines = _lines(ENTRIES_11 + "<p>DISCLOSURE SCHEDULES</p><p>" + names + "</p>")
        self.assertIn("Inventory Schedule", " ".join(lines))

    def test_index_rows_with_legend_words_do_not_stop_the_index(self) -> None:
        rows = [
            "Acquisition Proposal 6.3(a)", "Confidential Information 1.1", "Contract 1.1",
            "Material Adverse Effect 1.1", "Omitted Assets 2.2", "Purchased Assets 2.1",
        ]
        html = ENTRIES_11 + "<p>INDEX OF DEFINED TERMS</p>" + "".join(f"<p>{row}</p>" for row in rows)
        self.assertEqual(_lines(html)[-len(rows):], rows)

    def test_dashed_page_labels_repeat_as_one_footer(self) -> None:
        footer = "<p>Purchase Agreement for Acme Holdings {}</p>"
        pages = [
            ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit A Form of Escrow Agreement</p>" + footer.format("-i-"),
            ENTRIES_11 + "<p>Exhibit B Form of Guaranty</p>" + footer.format("-ii-"),
        ]
        keys = repeated_toc_extra_keys(pages)
        self.assertEqual(_lines_with(pages[1], keys)[-1], "Exhibit B Form of Guaranty")

    def test_a_preamble_on_a_toc_page_ends_the_tail(self) -> None:
        # f29a2c63: the agreement's preamble starts on the TOC-labeled page.
        html = (
            ENTRIES_11 + "<p>EXHIBITS</p><p>Exhibit 1 - Shareholders</p>"
            + "<p>THIS UNIT PURCHASE AGREEMENT (this \u201c Agreement \u201d) is effective as of August 30, 2023, "
            + "by and among the parties.</p><p>RECITALS</p>"
        )
        self.assertEqual(_lines(html)[-2:], ["EXHIBITS", "Exhibit 1 - Shareholders"])

    def test_a_page_without_extras_is_unchanged(self) -> None:
        html = "<p>TABLE OF CONTENTS</p><p>Page</p>" + ENTRIES_11 + "<p align='center'>ii</p>"
        self.assertEqual(
            _lines(html)[:2] + [line.split()[0] for line in _lines(html)[2:]],
            ["TABLE OF CONTENTS", "Page", "Section", "Section", "Section"],
        )

    def test_positioned_rows_keep_the_tail(self) -> None:
        row = "<div style='position:relative; overflow:hidden'>{}</div>"
        html = (
            row.format("Section 1.1 Definitions 1")
            + row.format("Section 1.2 Interpretation 9")
            + "<div><p>SCHEDULES</p><p>Schedule 1.1 Knowledge Persons</p><p>12</p></div>"
        )
        lines = _lines(html)
        self.assertEqual(lines[-2:], ["SCHEDULES", "Schedule 1.1 Knowledge Persons"])

    def test_a_list_in_an_unclosed_paragraph_after_the_table_is_kept(self) -> None:
        # 0a87f0b4: html.parser nests the unclosed <p> chain, so the list is container text.
        html = ENTRIES_11 + (
            "<p>EXHIBITS <p>Exhibit A \u2014 Form of Certificate of Incorporation of Merger Subsidiary"
            " <p>Exhibit B \u2014 Form of Affiliate\u2019s Rule 145 Letter <p> </p></p></p></p>"
        )
        self.assertEqual(
            _lines(html)[-3:],
            [
                "EXHIBITS",
                "Exhibit A \u2014 Form of Certificate of Incorporation of Merger Subsidiary",
                "Exhibit B \u2014 Form of Affiliate\u2019s Rule 145 Letter",
            ],
        )

    def test_container_text_split_at_line_breaks_is_kept(self) -> None:
        # ccb8cf8e / ba6cf056: items separated by <br> in a <p> that holds the page-label <p>.
        html = ENTRIES_11 + (
            "<p>EXHIBIT A \u2013 Form of Articles of Merger<br/>EXHIBIT B - Form of Agreement of Merger"
            "<br/>EXHIBIT C - Restated Articles of Incorporation <p>- iv -</p></p>"
        )
        self.assertEqual(
            _lines(html)[-3:],
            [
                "EXHIBIT A \u2013 Form of Articles of Merger",
                "EXHIBIT B - Form of Agreement of Merger",
                "EXHIBIT C - Restated Articles of Incorporation",
            ],
        )

    def test_bare_text_beside_blocks_keeps_its_place(self) -> None:
        # 18d0b5a5: "Annex A ..." is bare text after the table, before the <p> items.
        html = (
            "<div>" + ENTRIES_11 + "<u>Annex A</u> Lovego Holdings Shareholders"
            "<p>Annex B Definitions</p><p>Annex C Accredited Investor Representations</p></div>"
        )
        self.assertEqual(
            _lines(html)[-3:],
            ["Annex A Lovego Holdings Shareholders", "Annex B Definitions", "Annex C Accredited Investor Representations"],
        )

    def test_article_headings_in_a_div_that_holds_the_entries_are_kept(self) -> None:
        # 0be9807b: "ARTICLE II <br/>PURCHASE AND SALE OF SHARES" is the own text of the entries' div.
        html = "<div>ARTICLE II <br/>PURCHASE AND SALE OF SHARES<div>" + ENTRIES_11 + "</div></div>"
        lines = _lines(html)
        self.assertEqual(lines[:2], ["ARTICLE II", "PURCHASE AND SALE OF SHARES"])
        self.assertIn("Section 11.12", lines[2])

    def test_cover_text_in_a_container_stays_out(self) -> None:
        html = "<div>Exhibit 2.1<br/>EXECUTION VERSION<br/>TABLE OF CONTENTS<div>" + ENTRIES_11 + "</div></div>"
        self.assertIn("Section 11.12", _lines(html)[0])

    def test_a_small_caps_heading_opens_the_leading_extras(self) -> None:
        # 0d5bdf36 / c762cbbc: "E<small>XHIBITS</small>" reads as "E XHIBITS".
        html = "<p>E<small>XHIBITS</small></p><p>Exhibit A Form of Voting Agreement</p>" + ENTRIES_11
        self.assertEqual(_lines(html)[:2], ["E XHIBITS", "Exhibit A Form of Voting Agreement"])

if __name__ == "__main__":
    unittest.main()
