"""Tax clauses cut from the quotes of the tax labels (`etl.domain.tax_clauses`)."""

import unittest

from etl.domain.tax_clauses import (
    SOURCE_PARAGRAPH,
    SOURCE_QUOTE,
    TaxClause,
    TaxQuote,
    build_tax_clauses,
    context_type_for,
)

_XML = (
    "<text>(a) Seller shall pay all Transfer Taxes &amp; fees.</text>\n<page>4</page>"
    "<text>(b) Buyer\u2019s Tax Returns \u2014 all of them.</text><text>(b) Buyer files the Tax Return.</text>"
)


def _build(quotes: list[tuple[str, str]], *, article: str | None = "TAX MATTERS", xml: str = _XML) -> list[TaxClause]:
    return build_tax_clauses(
        agreement_uuid="a",
        section_uuid="s",
        article_title=article,
        xml_content=xml,
        quotes=[TaxQuote(c, q) for c, q in quotes],
    )


class BuildTests(unittest.TestCase):
    def test_all_ids_quoted_in_a_paragraph_go_to_its_one_clause(self) -> None:
        clauses = _build([
            ("tax.returns", "Buyer's  tax returns - all"),
            ("tax.transfer", "all Transfer Taxes & fees"),
            ("tax.cost", "Seller shall pay"),
            ("tax.cost", "shall pay all"),
        ])
        self.assertEqual([c.standard_ids for c in clauses], [("tax.cost", "tax.transfer"), ("tax.returns",)])
        first = clauses[0]
        self.assertEqual(first.clause_text, "(a) Seller shall pay all Transfer Taxes & fees.")
        self.assertEqual((first.clause_order, first.anchor_label, first.source_method), (1, "(a)", SOURCE_PARAGRAPH))
        self.assertTrue(_XML[first.start_char : first.end_char].startswith("<text>(a) Seller"))
        self.assertTrue(_XML[first.start_char : first.end_char].endswith("</text>"))

    def test_a_quote_in_no_single_paragraph_is_a_clause_of_its_own(self) -> None:
        (clause,) = _build([("tax.x", "fees. (b) Buyer"), ("tax.y", "fees.  (b) buyer")])
        self.assertEqual((clause.clause_text, clause.source_method), ("fees. (b) Buyer", SOURCE_QUOTE))
        self.assertEqual(clause.standard_ids, ("tax.x", "tax.y"))
        self.assertEqual((clause.start_char, clause.end_char), (0, len(_XML)))

    def test_the_uuid_stays_when_another_label_is_added(self) -> None:
        one = _build([("tax.returns", "all of them")])
        two = _build([("tax.returns", "all of them"), ("tax.transfer", "Transfer Taxes")])
        self.assertEqual(one[0].clause_uuid, two[1].clause_uuid)
        self.assertEqual(len({c.clause_uuid for c in two}), 2)

    def test_the_same_text_twice_gives_two_clauses(self) -> None:
        clauses = _build([("tax.x", "Taxes"), ("tax.y", "later")], xml="<text>Taxes</text><text>Taxes later</text>")
        self.assertEqual(len({c.clause_uuid for c in clauses}), 2)

    def test_an_empty_quote_gives_no_clause(self) -> None:
        self.assertEqual(_build([("tax.x", "  ")]), [])


class ContextTests(unittest.TestCase):
    def test_a_representation_is_known_by_its_article_or_by_all_its_ids(self) -> None:
        for article, ids, expected in (
            ("REPRESENTATIONS AND WARRANTIES OF SELLER", ["tax.def.tax"], "rep_warranty"),
            ("TAX MATTERS", ["tax.rep.audits", "tax.nav.reps", "tax.nav.reps.status"], "rep_warranty"),
            ("TAX MATTERS", ["tax.rep.audits", "tax.def.tax"], "operative"),
            (None, ["tax.nav.repsx"], "operative"),
            ("Survival of Representations and Warranties; Indemnification", ["tax.indemnity.pre_closing_taxes"], "operative"),
            ("Survival of Representations and Warranties; Indemnification", ["tax.rep.audits"], "rep_warranty"),
            (None, [], "operative"),
        ):
            self.assertEqual(context_type_for(article, ids), expected, (article, ids))


if __name__ == "__main__":
    _ = unittest.main()
