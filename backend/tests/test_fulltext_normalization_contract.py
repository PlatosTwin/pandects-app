"""The search query normalization matches the shared fixture that the ETL index side also checks."""

import json
import unittest
from pathlib import Path
from typing import cast

from backend.core.text_search import _normalized_query

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fulltext_normalization.json"


class FulltextNormalizationContractTests(unittest.TestCase):
    def test_query_normalization_matches_fixture(self) -> None:
        cases = cast(dict[str, list[dict[str, str]]], json.loads(_FIXTURE.read_text(encoding="utf-8")))["cases"]
        self.assertGreater(len(cases), 0)
        for case in cases:
            with self.subTest(case["name"]):
                self.assertEqual(_normalized_query(case["input"]), case["expected"])


if __name__ == "__main__":
    _ = unittest.main()
