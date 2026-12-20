# pyright: reportPrivateUsage=false
"""The module-level helpers that strip_formatting_tags uses to unwrap a formatting tag."""
import unittest

from bs4 import BeautifulSoup
from bs4.element import Tag

from etl.domain import b_html_format as fmt


def _first(html: str, name: str) -> Tag:
    tag = BeautifulSoup(html, "html.parser").find(name)
    assert isinstance(tag, Tag)
    return tag


class FormattingTagTextTests(unittest.TestCase):
    def test_plain_text_is_kept(self) -> None:
        self.assertEqual(fmt._formatting_tag_text(_first("<b>Merger Sub</b>", "b")), "Merger Sub")

    def test_source_newlines_collapse_to_one_space(self) -> None:
        self.assertEqual(fmt._formatting_tag_text(_first("<b>The\n   Merger</b>", "b")), "The Merger")

    def test_br_inside_a_heading_reads_as_a_space(self) -> None:
        self.assertEqual(fmt._formatting_tag_text(_first("<b>ARTICLE I<br>DEFINITIONS</b>", "b")), "ARTICLE I DEFINITIONS")

    def test_br_inside_body_text_is_kept(self) -> None:
        self.assertEqual(fmt._formatting_tag_text(_first("<b>the Company, and<br>Parent</b>", "b")), "the Company, andParent")

    def test_br_only_tag_becomes_blank_lines(self) -> None:
        self.assertEqual(fmt._formatting_tag_text(_first("<b><br><br></b>", "b")), "\n\n\n\n")


class SpaceDecisionTests(unittest.TestCase):
    def test_space_before_a_word_after_text(self) -> None:
        self.assertTrue(fmt._needs_space_before(None, "Section 1.1", "Defined", False))

    def test_no_space_inside_a_styled_word(self) -> None:
        self.assertFalse(fmt._needs_space_before(None, "D", "EFINITIONS", False))

    def test_heading_number_takes_a_space(self) -> None:
        self.assertTrue(fmt._needs_space_before(None, "ARTICLE I", "Definitions", False))

    def test_no_space_before_closing_punctuation_or_after_an_opening_quote(self) -> None:
        self.assertFalse(fmt._needs_space_before(None, "Section 1.1", ",", False))
        self.assertFalse(fmt._needs_space_before(None, "the “", "Company", False))

    def test_no_space_inside_an_ordinal(self) -> None:
        self.assertFalse(fmt._needs_space_before(None, "the 15", "th", False))

    def test_space_after_a_word_before_text(self) -> None:
        self.assertTrue(fmt._needs_space_after("", "Section", "1.1", False))
        # Two letters meet: one word styled across tags.
        self.assertFalse(fmt._needs_space_after("", "Merger", "Sub", False))
        self.assertFalse(fmt._needs_space_after("", "Merger", " Sub", False))
        self.assertFalse(fmt._needs_space_after("", "Merger", ".", False))
        self.assertFalse(fmt._needs_space_after("", "(", "a", False))

    def test_quote_run_blocks_the_space(self) -> None:
        self.assertFalse(fmt._needs_space_before(None, "Section 1.1", "Defined", True))
        self.assertFalse(fmt._needs_space_after("", "Defined", "Terms", True))


class BlankTagReplacementTests(unittest.TestCase):
    def test_blank_tag_between_two_words_keeps_one_space(self) -> None:
        soup = BeautifulSoup("<p>Section 1.1<font> </font>Defined Terms</p>", "html.parser")
        tag = soup.find("font")
        assert isinstance(tag, Tag)
        prev, nxt = tag.previous_sibling, tag.next_sibling
        self.assertEqual(
            fmt._blank_tag_replacement(" ", prev, nxt, str(prev), str(nxt), False),
            " ",
        )

    def test_empty_tag_inside_a_word_adds_nothing(self) -> None:
        soup = BeautifulSoup("<p>Merg<font></font>er</p>", "html.parser")
        tag = soup.find("font")
        assert isinstance(tag, Tag)
        prev, nxt = tag.previous_sibling, tag.next_sibling
        self.assertEqual(fmt._blank_tag_replacement("", prev, nxt, str(prev), str(nxt), False), "")

    def test_blank_tag_in_a_quote_run_adds_nothing(self) -> None:
        soup = BeautifulSoup("<p>Section 1.1<font> </font>Defined Terms</p>", "html.parser")
        tag = soup.find("font")
        assert isinstance(tag, Tag)
        prev, nxt = tag.previous_sibling, tag.next_sibling
        self.assertEqual(fmt._blank_tag_replacement(" ", prev, nxt, str(prev), str(nxt), True), "")


class QuotedRunTests(unittest.TestCase):
    def test_run_uses_the_given_formatting_tags(self) -> None:
        soup = BeautifulSoup("<p>“<b>Company</b><i>Sub</i>”</p>", "html.parser")
        tag = soup.find("b")
        assert isinstance(tag, Tag)
        self.assertTrue(fmt._tag_is_within_quoted_format_run(tag, {"b", "i"}))
        # Without <i> as a formatting tag the run ends at "Company", and the next
        # substantive sibling is the <i>, which is no closing quote.
        self.assertFalse(fmt._tag_is_within_quoted_format_run(tag, {"b"}))

    def test_strip_formatting_tags_end_to_end(self) -> None:
        soup = BeautifulSoup(
            "<p>the <b>“</b><b>Company</b><b>”</b> and Section 1.1<font> </font>Defined"
            "<span>Terms</span> and <i>Section</i>2.1</p>",
            "html.parser",
        )
        self.assertEqual(
            str(fmt.strip_formatting_tags(soup)),
            "<p>the “Company” and Section 1.1 DefinedTerms and Section 2.1</p>",
        )


if __name__ == "__main__":
    unittest.main()
