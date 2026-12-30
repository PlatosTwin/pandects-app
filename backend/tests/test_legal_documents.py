"""The stored hash of each legal document must match the file that the site shows."""

import hashlib
import unittest
from pathlib import Path

from backend.auth.legal_runtime import _LEGAL_DOCS

_FOLDER = Path(__file__).resolve().parents[2] / "frontend" / "public" / "legal"
_FILES = {
    "tos": "terms-of-service.md",
    "privacy": "privacy-policy.md",
    "license": "license.md",
}


class LegalDocumentTests(unittest.TestCase):
    def test_every_hash_matches_its_file(self) -> None:
        self.assertEqual(set(_LEGAL_DOCS), set(_FILES))
        for document, name in _FILES.items():
            with self.subTest(document=document):
                digest = hashlib.sha256((_FOLDER / name).read_bytes()).hexdigest()
                self.assertEqual(_LEGAL_DOCS[document]["sha256"], digest)


if __name__ == "__main__":
    unittest.main()
