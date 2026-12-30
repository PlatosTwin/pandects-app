from __future__ import annotations

import unittest
from typing import Any, cast
from unittest.mock import patch

from backend.services import company_names

NAMES = (
    "Applebee's International, Inc.",
    "AT&T Inc.",
    "Attachmate Corp.",
    "Boeing Emirates Ltd",
    "Corporate Express, Inc.",
    "Disney Channel LLC",
    "E*TRADE Financial Corp.",
    "Exxon Mobil Corp.",
    "Johnson & Johnson",
    "JPMorgan Chase & Co.",
    "Koch Minerals & Trading, LLC; Cerberus Global Investments, LLC",
    "Kohl’s Corp.",
    "Microsoft Corp.",
    "Oracle Corp.",
    "Procter & Gamble Co.",
    "Société des Produits Nestlé S.A.",
    "Suncor Energy Inc.",
    "The Boeing Co.",
    "The Home Depot, Inc.",
    "The Kroger Co.",
    "The Walt Disney Co.",
    "T-Mobile US, Inc.",
)


class CompanyNameMatchTests(unittest.TestCase):
    def find(self, query: str) -> list[str]:
        names = {"targets": tuple(map(company_names._company_name, NAMES)), "acquirers": ()}
        with patch.object(company_names, "_company_names", return_value=names):
            return company_names.matching_company_names(cast(Any, None), "targets", query)

    def test_a_query_finds_the_usual_forms_of_a_name(self) -> None:
        for name, queries in {
            "The Kroger Co.": ("Kroger", "KROG", "Kroger Company", "The Kroger Company", "Kroger, Inc.", "Kroger Compa"),
            "The Walt Disney Co.": ("Walt Disney", "The Walt Disney Company"),
            "The Home Depot, Inc.": ("Home Depot", "HomeDepot", "Home Depot Incorporated"),
            "Microsoft Corp.": ("Microsoft Corporation", "Microsoft Corporatio", "micro soft"),
            "Koch Minerals & Trading, LLC; Cerberus Global Investments, LLC": ("Cerberus", "Cerberus Global Investments L.L.C."),
            "T-Mobile US, Inc.": ("T Mobile", "T-Mobile", "TMobile"),
            "AT&T Inc.": ("AT&T", "AT & T", "AT and T", "AT&T Incorporated"),
            "Johnson & Johnson": ("Johnson and Johnson", "Johnson & Johnson Inc."),
            "Exxon Mobil Corp.": ("ExxonMobil", "Exxon Mobil Corporation", "exxonmob"),
            "JPMorgan Chase & Co.": ("J.P. Morgan", "JP Morgan Chase", "JPMorgan Chase and Company"),
            "Kohl’s Corp.": ("Kohl's", "Kohl’s", "Kohls"),
            "Société des Produits Nestlé S.A.": ("Nestle", "societe des produits"),
            "Procter & Gamble Co.": ("Procter and Gamble", "The Procter & Gamble Company", "Gamble"),
            "E*TRADE Financial Corp.": ("E*TRADE", "etrade", "E Trade"),
        }.items():
            for query in queries:
                with self.subTest(query=query):
                    self.assertEqual(self.find(query), [name])

    def test_a_query_does_not_match_too_much(self) -> None:
        for query in ("rade", "Apple Inc.", "Sun Co", "Disney Depot", "LLC", "%", "_", "&", "s.a."):
            with self.subTest(query=query):
                self.assertEqual(self.find(query), [])
        # A legal form alone matches only the start of a name.
        self.assertEqual(self.find("Corp"), ["Corporate Express, Inc."])

    def test_names_that_start_with_the_query_come_first(self) -> None:
        self.assertEqual(self.find("Disney"), ["Disney Channel LLC", "The Walt Disney Co."])
        self.assertEqual(self.find("Boeing"), ["Boeing Emirates Ltd", "The Boeing Co."])
        self.assertEqual(self.find("The B"), ["The Boeing Co.", "Boeing Emirates Ltd"])

    def test_no_query_lists_every_name_in_order(self) -> None:
        self.assertEqual(self.find(""), list(NAMES))


if __name__ == "__main__":
    unittest.main()
