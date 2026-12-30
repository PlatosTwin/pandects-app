"""The comparison of a citation's quote with the saved text of its source."""

import unittest

from etl.domain.citation_quotes import missing_pieces, reads_like_a_comment

SOURCE = (
    "Each share shall be converted into the right to receive\n\n\u201c$25.00\u201d in cash \u2014 without interest.\n12\n"
    + "The Buyer\u2019s total price is US$1,250,000,000 (the Price). Sellers & Co. own <5% of the Units"
)


class MissingPiecesTests(unittest.TestCase):
    def test_the_allowed_differences_are_equal(self) -> None:
        for excerpt in (
            "converted into the right to receive \u201c$25.00\u201d in cash",
            'right  to\nreceive "$25.00" in cash - without interest',
            "The Buyer's total price is US $ 1,250,000,000",
            "<b>The Buyer&#8217;s</b> total&nbsp;price",
            "Sellers &amp; Co. own <5% of the Units.",
            "in\u00ad cash",
        ):
            with self.subTest(excerpt=excerpt):
                self.assertEqual(missing_pieces(excerpt, SOURCE), [])
        self.assertEqual(missing_pieces("Price: $5 million", "<td>Price:</td><td>$</td><td>5</td> million"), [])

    def test_two_forms_of_one_character_are_equal(self) -> None:
        source = "cash\u037e the o\ufb03ce of the A\ufb03liate"
        self.assertEqual(missing_pieces("cash; the office of the Affiliate", source), [])
        self.assertEqual(missing_pieces(source, "cash; the office of the Affiliate"), [])

    def test_a_piece_cannot_cut_a_number(self) -> None:
        source = "a price of $1,250,000,000, or $25.00\n12\nper share, on May 5,2026 (Section 2.10)for 10%of it"
        for cut in ("$1,250,000", "$1,250,000,", "$1", "250,000,000", ",000", "$2", "$25", "$25.", "5.00", "Section 2.1", "0%"):
            with self.subTest(cut=cut):
                self.assertEqual(missing_pieces(f"per share ... {cut}", source), [cut])
        whole = ("$1,250,000,000", "$25.00", "$25.00.", "12 per share", "on May 5", "2026", "2.10", "10", "for 10% of it")
        for piece in whole:
            with self.subTest(piece=piece):
                self.assertEqual(missing_pieces(piece, source), [])
        # One whole number is enough, also after a longer one. Letters have no such rule.
        self.assertEqual(missing_pieces("$25", "$25.00 or $25 a share"), [])
        self.assertEqual(missing_pieces("a share", "$25a shareholder"), [])

    def test_only_a_real_tag_is_dropped(self) -> None:
        self.assertEqual(missing_pieces('<TD align="left">in<br/> cash</TD>', SOURCE), [])
        self.assertEqual(missing_pieces("Name Shares Smith 100", "<TABLE>\n<CAPTION>\nName Shares\n<S> <C>\nSmith 100"), [])
        for words in ("in cash <Fund>", "in cash <a fund owns it>", "in cash <!-- a fund -->"):
            with self.subTest(words=words):
                self.assertEqual(missing_pieces(words, SOURCE), [words])
        # A broken tag of any length is only text, and the search stays fast.
        self.assertEqual(missing_pieces("in cash", "<a " + "x=" * 200_000 + "in cash"), [])

    def test_an_ellipsis_joins_pieces(self) -> None:
        for joiner in (" ... ", "...", " \u2026 ", " . . . ", " [...] ", ".... "):
            with self.subTest(joiner=joiner):
                self.assertEqual(missing_pieces(f"Each share{joiner}without interest", SOURCE), [])
        self.assertEqual(missing_pieces("Each share ... a fund ... in cash. ... it owns", SOURCE), ["a fund", "it owns"])

    def test_every_other_difference_is_missing(self) -> None:
        for excerpt in (
            "each share shall be converted",
            "$25.01",
            "US$1,250,000,00O",
            "US$1250000000",
            "The Buyers total price",
            "without interest, The Buyer",
            "The total price",
            "in cash [no fund owns the target]",
            "in cash <no fund owns the target>",
        ):
            with self.subTest(excerpt=excerpt):
                self.assertEqual(missing_pieces(excerpt, SOURCE), [excerpt])

    def test_an_excerpt_without_words_is_missing(self) -> None:
        for excerpt in ("...", " \u2026 ", '"."', "<b></b>"):
            with self.subTest(excerpt=excerpt):
                self.assertEqual(missing_pieces(excerpt, SOURCE), [excerpt])


class CommentTests(unittest.TestCase):
    def test_the_words_of_a_comment(self) -> None:
        for excerpt in (
            "No indication that the target is owned by a fund",
            "the holders are natural persons, indicating that no fund owns it",
            "consistent with a strategic purpose",
            "a leading maker of valves (NAICS 332).",
            "sold by its founders [not a private equity sponsor]",
            "the Company is a bank [indicates industry 522]",
        ):
            with self.subTest(excerpt=excerpt):
                self.assertTrue(reads_like_a_comment(excerpt))

    def test_an_ordinary_quote(self) -> None:
        for excerpt in (
            "a private equity firm with $5 billion under management",
            "Fund X (a private equity fund) owns 80% of the shares",
            "as indicated in the table below",
            "in cash (the \u201cPrice\u201d)",
        ):
            with self.subTest(excerpt=excerpt):
                self.assertFalse(reads_like_a_comment(excerpt))
