import unittest
import xml.etree.ElementTree as ET
from datetime import date
from typing import cast

from etl.domain.f_xml import convert_to_xml
from etl.domain.g_sections import (
    build_section_search_text,
    extract_sections_from_xml,
    normalize_section_search_text,
    parse_section_standard_ids,
    section_plain_text_from_xml,
)


def _definitions_xml(lead_in: str, definitions: int = 10) -> str:
    rows = "".join(f'<definition term="t{i}">“Term {i}” means thing {i}.</definition>' for i in range(definitions))
    return f"""
    <document uuid="agreement-1">
      <body>
        <text>THIS AGREEMENT is made by and among the parties.</text>
        <text>WHEREAS, the parties have defined terms below.</text>
        {lead_in}{rows}<pageUUID>page-2</pageUUID>
        <article title="ARTICLE I" uuid="article-1" order="1">
          <section title="Section 1.1 First" uuid="section-1" order="1"><text>Alpha</text></section>
        </article>
      </body>
    </document>
    """


class PreArticleDefinitionsRowTests(unittest.TestCase):
    def test_block_gets_an_article_level_row_with_its_printed_heading(self) -> None:
        sections = extract_sections_from_xml(
            _definitions_xml("<text>DEFINITIONS</text><text>The following terms have these meanings:</text>")
        )

        self.assertEqual(len(sections), 2)
        row = sections[0]
        self.assertEqual(row["article_title"], "DEFINITIONS")
        self.assertEqual(row["article_title_normed"], "definitions")
        self.assertEqual(row["section_title"], "")
        self.assertIsNone(row["article_order"])
        self.assertIsNone(row["section_order"])
        plain_text = section_plain_text_from_xml(row["xml_content"])
        self.assertTrue(plain_text.startswith("DEFINITIONS The following terms have these meanings:"))
        self.assertTrue(plain_text.endswith("“Term 9” means thing 9."))
        self.assertNotIn("WHEREAS", plain_text)
        self.assertEqual(sections[1]["section_uuid"], "section-1")

    def _xml_with_definitions_first(self, closing: str) -> str:
        rows = "".join(f"<definition>“Term {i}” means thing {i}.</definition>" for i in range(9))
        return f"""
        <document uuid="agreement-1"><body>
          <text>DEFINITIONS</text>{rows}
          <definition><text>“Last” means the last term.</text><page>3</page><pageUUID>page-3</pageUUID>{closing}</definition>
          <article title="ARTICLE I" uuid="article-1" order="1">
            <section title="Section 1.1 First" uuid="section-1" order="1"><text>Alpha</text></section>
          </article>
        </body></document>
        """

    def test_opening_printed_after_the_definitions_stays_out(self) -> None:
        for closing in (
            "<text>ASSET PURCHASE AGREEMENT</text><text>This Asset Purchase Agreement, dated May 1, is between A and B."
            "</text><text>WHEREAS, Seller owns assets.</text><text>NOW, THEREFORE, the Parties agree as follows:</text>",
            "<text>AGREEMENT OF SALE</text><text>This Agreement is executed on May 1 by and between A and B.</text>"
            "<text>RECITALS</text><text>A. Seller owns the Assets.</text>",
            "<text>NOW THEREFORE, the Parties agree as follows:</text>",
            "<text>THE MERGER</text>",
        ):
            plain_text = section_plain_text_from_xml(extract_sections_from_xml(self._xml_with_definitions_first(closing))[0]["xml_content"])
            self.assertTrue(plain_text.endswith("“Last” means the last term."), plain_text)

    def test_opening_after_the_definitions_at_top_level_stays_out(self) -> None:
        xml = _definitions_xml("").replace(
            "<pageUUID>page-2</pageUUID>", "<text>(b) More terms.</text><text>WHEREAS, Seller owns assets.</text><text>Loose.</text>"
        )
        plain_text = section_plain_text_from_xml(extract_sections_from_xml(xml)[0]["xml_content"])
        self.assertTrue(plain_text.endswith("(b) More terms."), plain_text)

    def test_text_after_the_last_definition_stays_in(self) -> None:
        plain_text = section_plain_text_from_xml(
            extract_sections_from_xml(self._xml_with_definitions_first("<text>(b) This Agreement governs the term.</text>"))[0]["xml_content"]
        )
        self.assertTrue(plain_text.endswith("(b) This Agreement governs the term."), plain_text)

    def test_a_section_before_article_one_means_no_row(self) -> None:
        xml = _definitions_xml("").replace(
            "<text>WHEREAS, the parties have defined terms below.</text>",
            '<section title="Section 0.1 Intro" uuid="section-0" order="1"><text>Intro</text></section>',
        )
        self.assertNotIn("", [section["section_title"] for section in extract_sections_from_xml(xml)])

    def test_lead_in_stops_at_recitals_and_after_two_lines(self) -> None:
        for lead_in in ("<text>WHEREAS, the following terms are defined.</text>", "<text>THIS AGREEMENT uses the following terms.</text>"):
            plain_text = section_plain_text_from_xml(extract_sections_from_xml(_definitions_xml(lead_in))[0]["xml_content"])
            self.assertTrue(plain_text.startswith("“Term 0”"), plain_text)
        lead_ins = "".join(f"<text>Line {i} of the following terms apply here.</text>" for i in range(3))
        plain_text = section_plain_text_from_xml(extract_sections_from_xml(_definitions_xml(lead_ins))[0]["xml_content"])
        self.assertTrue(plain_text.startswith("Line 1 of"), plain_text)

    def test_lead_in_is_found_across_a_page_break(self) -> None:
        sections = extract_sections_from_xml(_definitions_xml("<text>DEFINITIONS</text><page>2</page><pageUUID>page-1</pageUUID>"))
        self.assertEqual(sections[0]["article_title"], "DEFINITIONS")

    def test_run_in_heading_is_the_printed_label(self) -> None:
        sections = extract_sections_from_xml(
            _definitions_xml("<text>Definitions: For all purposes of this Agreement, the following terms apply.</text>")
        )

        self.assertEqual(sections[0]["article_title"], "Definitions")

    def test_no_heading_is_made_up(self) -> None:
        sections = extract_sections_from_xml(_definitions_xml(""))

        self.assertEqual(sections[0]["article_title"], "")
        self.assertEqual(sections[0]["section_title"], "")

    def test_row_id_is_stable(self) -> None:
        first = extract_sections_from_xml(_definitions_xml(""))[0]["section_uuid"]
        self.assertEqual(first, extract_sections_from_xml(_definitions_xml("<text>DEFINITIONS</text>"))[0]["section_uuid"])

    def test_definition_paragraphs_served_as_text_count(self) -> None:
        xml = _definitions_xml("", definitions=4).replace(
            "<pageUUID>page-2</pageUUID>",
            "".join(f"<text>“Other {i}” has the meaning set forth in Section 1.{i}.</text>" for i in range(6)),
        )

        self.assertEqual(len(extract_sections_from_xml(xml)), 2)

    def test_a_few_inline_terms_get_no_row(self) -> None:
        sections = extract_sections_from_xml(_definitions_xml("<text>DEFINITIONS</text>", definitions=9))

        self.assertEqual([section["section_uuid"] for section in sections], ["section-1"])


class ExtractSectionsFromXmlTests(unittest.TestCase):
    def test_page_break_after_article_heading_keeps_only_the_printed_sections(self) -> None:
        xml = convert_to_xml(
            """<article>ARTICLE I MERGER</article>
            <page>1</page><pageUUID>page-1</pageUUID>
            <section>Section 1.1 Parties</section>Buyer shall pay Seller.
            <section>Section 1.2 Reserved</section><pageUUID>page-2</pageUUID>""",
            "agreement-1",
            date(2025, 1, 1),
            "https://example.invalid/filing.htm",
            "html",
        )
        rows = extract_sections_from_xml(xml)
        printed = ET.fromstring(xml).findall("./body/article/section")
        self.assertEqual([row["section_uuid"] for row in rows], [section.attrib["uuid"] for section in printed])
        self.assertEqual([row["section_order"] for row in rows], [1, 2])
        self.assertEqual(
            [section_plain_text_from_xml(cast(str, row["xml_content"])) for row in rows],
            ["Buyer shall pay Seller.", ""],
        )

    def test_article_and_section_mixed_text_is_escaped_and_counted_once(self) -> None:
        xml = """
        <document><body><article uuid="article-1">
          Buyer &amp; Seller <page>2</page> agree that <text>payment</text> is due
          <section uuid="section-1">Cash &amp; stock</section> if fees &lt; $2.
        </article></body></document>
        """
        rows = extract_sections_from_xml(xml)
        self.assertEqual([row["section_uuid"] for row in rows], ["article-1", "section-1"])
        self.assertEqual(
            [section_plain_text_from_xml(cast(str, row["xml_content"])) for row in rows],
            ["Buyer & Seller agree that payment is due if fees < $2.", "Cash & stock"],
        )

    def test_section_plain_text_decodes_entities_and_omits_page_metadata(self) -> None:
        fragment = (
            "<text>Buyer &amp; Seller shall use</text>"
            "<page>42</page><pageUUID>internal-page-id</pageUUID>"
            "<text>reasonable best efforts.</text>"
        )

        self.assertEqual(
            section_plain_text_from_xml(fragment),
            "Buyer & Seller shall use reasonable best efforts.",
        )

    def test_section_plain_text_collapses_nested_markup_and_unicode_whitespace(self) -> None:
        fragment = "<text>  Cafe\u0301\u00a0<em>Agreement</em>\n shall apply. </text>"

        plain_text, normalized_text = build_section_search_text(fragment)

        self.assertEqual(plain_text, "Café Agreement shall apply.")
        self.assertEqual(normalized_text, "café agreement shall apply.")

    def test_normalized_section_text_uses_nfkc_and_casefold(self) -> None:
        self.assertEqual(
            normalize_section_search_text("Kelvin  Straße\tTerms"),
            "kelvin strasse terms",
        )

    def test_section_plain_text_rejects_malformed_xml(self) -> None:
        with self.assertRaisesRegex(ValueError, "not well-formed"):
            _ = section_plain_text_from_xml("<text>unclosed")

    def test_extract_sections_from_xml_returns_nested_sections(self) -> None:
        xml = """
        <document uuid="agreement-1">
          <body>
            <article title="ARTICLE I" uuid="article-1" order="1">
              <section title="Section 1.1 First" uuid="section-1" order="1">Alpha</section>
              <section title="Section 1.2 Second" uuid="section-2" order="2">Beta</section>
            </article>
          </body>
        </document>
        """

        sections = extract_sections_from_xml(xml)

        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0]["section_uuid"], "section-1")
        self.assertEqual(sections[0]["article_title"], "ARTICLE I")
        self.assertEqual(sections[0]["section_title"], "Section 1.1 First")
        self.assertEqual(sections[0]["section_order"], 1)
        self.assertEqual(sections[1]["section_uuid"], "section-2")
        self.assertEqual(sections[1]["section_title"], "Section 1.2 Second")
        self.assertEqual(sections[1]["section_order"], 2)

    def test_extract_sections_from_xml_returns_blank_section_for_sectionless_article(self) -> None:
        xml = """
        <document uuid="agreement-1">
          <body>
            <article title="ARTICLE V CERTAIN AGREEMENTS" uuid="article-5" order="5">
              <text>Standalone article text.</text>
            </article>
          </body>
        </document>
        """

        sections = extract_sections_from_xml(xml)

        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0]["section_uuid"], "article-5")
        self.assertEqual(sections[0]["article_title"], "ARTICLE V CERTAIN AGREEMENTS")
        self.assertEqual(sections[0]["article_title_normed"], "certain agreements")
        self.assertEqual(sections[0]["article_order"], 5)
        self.assertEqual(sections[0]["section_title"], "")
        self.assertEqual(sections[0]["section_title_normed"], "")
        self.assertIsNone(cast(object, sections[0]["section_order"]))
        self.assertIn("Standalone article text.", cast(str, sections[0]["xml_content"]))

    def test_extract_sections_from_xml_preserves_article_level_text_alongside_sections(self) -> None:
        xml = """
        <document uuid="agreement-1">
          <body>
            <article title="ARTICLE II COVENANTS" uuid="article-2" order="2">
              Intro article text.
              <section title="Section 2.1 First" uuid="section-21" order="1">Alpha</section>
              Bridge article text.
              <section title="Section 2.2 Second" uuid="section-22" order="2">Beta</section>
              Closing article text.
            </article>
          </body>
        </document>
        """

        sections = extract_sections_from_xml(xml)

        self.assertEqual(len(sections), 3)
        self.assertEqual(sections[0]["section_uuid"], "article-2")
        self.assertEqual(sections[0]["section_title"], "")
        self.assertIn("Intro article text.", cast(str, sections[0]["xml_content"]))
        self.assertIn("Bridge article text.", cast(str, sections[0]["xml_content"]))
        self.assertIn("Closing article text.", cast(str, sections[0]["xml_content"]))
        self.assertNotIn("Section 2.1 First", cast(str, sections[0]["xml_content"]))
        self.assertNotIn("Section 2.2 Second", cast(str, sections[0]["xml_content"]))
        self.assertEqual(sections[1]["section_uuid"], "section-21")
        self.assertEqual(sections[2]["section_uuid"], "section-22")


class ParseSectionStandardIdsTests(unittest.TestCase):
    def test_empty_values_parse_to_no_ids(self) -> None:
        for raw in (None, "", "   ", "[]", []):
            self.assertEqual(parse_section_standard_ids(raw), [], raw)

    def test_bare_scalar_id_is_one_id(self) -> None:
        self.assertEqual(parse_section_standard_ids(" tax "), ["tax"])
        self.assertEqual(parse_section_standard_ids("12"), ["12"])

    def test_json_string_is_one_id(self) -> None:
        self.assertEqual(parse_section_standard_ids('"tax"'), ["tax"])

    def test_json_list_is_stripped_and_deduped_in_order(self) -> None:
        self.assertEqual(
            parse_section_standard_ids('["ip", " tax ", "", "ip", "tax"]'),
            ["ip", "tax"],
        )

    def test_python_list_is_accepted(self) -> None:
        self.assertEqual(parse_section_standard_ids(["tax", "tax", " ip "]), ["tax", "ip"])

    def test_numeric_list_items_become_ids(self) -> None:
        self.assertEqual(parse_section_standard_ids('["a", 1]'), ["a", "1"])

    def test_non_id_list_items_raise(self) -> None:
        for raw in ("[null]", '[["a"]]', '[{"a": 1}]', "[true]", [None], [["a"]]):
            with self.assertRaises(ValueError, msg=repr(raw)):
                _ = parse_section_standard_ids(raw)

    def test_malformed_json_raises(self) -> None:
        for raw in ('["a",', '{"a": 1'):
            with self.assertRaises(ValueError, msg=raw):
                _ = parse_section_standard_ids(raw)

    def test_other_json_values_and_types_raise(self) -> None:
        for raw in ("null", "true", '{"a": 1}'):
            with self.assertRaises(ValueError, msg=raw):
                _ = parse_section_standard_ids(raw)
        with self.assertRaises(TypeError):
            _ = parse_section_standard_ids(5)


if __name__ == "__main__":
    _ = unittest.main()
