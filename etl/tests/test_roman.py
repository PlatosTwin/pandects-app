import itertools
import unittest

from etl.domain.heading_titles import article_title_number
from etl.domain.page_furniture.nonbody import _roman_value  # pyright: ignore[reportPrivateUsage]
from etl.domain.roman import int_to_roman, roman_to_int
from etl.domain.xml_hard_rules import extract_article_number


class RomanToIntTests(unittest.TestCase):
    def test_reads_standard_numerals(self) -> None:
        cases = {"I": 1, "IV": 4, "IX": 9, "XIV": 14, "XL": 40, "XC": 90, "CD": 400, "MCMXCIX": 1999}
        for numeral, value in cases.items():
            with self.subTest(numeral=numeral):
                self.assertEqual(roman_to_int(numeral), value)

    def test_ignores_case_and_outer_whitespace(self) -> None:
        self.assertEqual(roman_to_int(" xiv\n"), 14)

    def test_rejects_empty_values_and_other_letters(self) -> None:
        for value in ("", "   ", "IVA", "X1", "I V"):
            with self.subTest(value=value):
                self.assertIsNone(roman_to_int(value))

    def test_reads_malformed_numerals_without_checking_them(self) -> None:
        # Callers check the form first; the parser itself is permissive.
        self.assertEqual(roman_to_int("IIII"), 4)
        self.assertEqual(roman_to_int("IC"), 99)

    def test_round_trips_with_int_to_roman(self) -> None:
        for value in range(1, 4000):
            self.assertEqual(roman_to_int(int_to_roman(value)), value)

    def test_int_to_roman_of_zero_is_empty(self) -> None:
        self.assertEqual(int_to_roman(0), "")
        self.assertEqual(int_to_roman(89), "LXXXIX")


class RomanCallerTests(unittest.TestCase):
    def test_page_number_reads_only_well_formed_numerals_within_the_limit(self) -> None:
        canonical = {int_to_roman(value).lower(): value for value in range(1, 90)}
        for length in range(1, 8):
            for letters in itertools.product("ivxl", repeat=length):
                text = "".join(letters)
                for limit in (40, 89):
                    expected = canonical.get(text)
                    if expected is not None and expected > limit:
                        expected = None
                    self.assertEqual(_roman_value(text, limit), expected, (text, limit))

    def test_article_parsers_read_roman_numbers(self) -> None:
        self.assertEqual(article_title_number("ARTICLE XIV Miscellaneous"), 14)
        self.assertIsNone(article_title_number("ARTICLE XL Miscellaneous"))  # strict: I to XXXIX
        self.assertEqual(extract_article_number("ARTICLE XL Miscellaneous"), 40)
        self.assertEqual(extract_article_number("Article iv. Covenants"), 4)


if __name__ == "__main__":
    unittest.main()
