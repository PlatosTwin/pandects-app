"""The indexed section text normalization matches the shared fixture that the backend query side also checks."""

import json
import unittest
from pathlib import Path
from typing import cast

from etl.domain.g_sections import normalize_section_search_text

_FIXTURE = Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "fulltext_normalization.json"


class FulltextNormalizationContractTests(unittest.TestCase):
    def test_index_normalization_matches_fixture(self) -> None:
        cases = cast(dict[str, list[dict[str, str]]], json.loads(_FIXTURE.read_text(encoding="utf-8")))["cases"]
        self.assertGreater(len(cases), 0)
        for case in cases:
            with self.subTest(case["name"]):
                self.assertEqual(normalize_section_search_text(case["input"]), case["expected"])


if __name__ == "__main__":
    _ = unittest.main()
