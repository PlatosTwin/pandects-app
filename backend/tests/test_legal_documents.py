"""The stored hash of each legal document must match the file that the site shows."""

import hashlib
import json
import unittest
from pathlib import Path

from backend.auth.legal_runtime import _LEGAL_DOCS

_FOLDER = Path(__file__).resolve().parents[2] / "frontend" / "public" / "legal"
_HISTORY = _FOLDER.parents[1] / "shared" / "legal-history.json"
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

    def test_every_version_says_what_changed(self) -> None:
        """The page that asks people to accept a new version reads this file."""
        history = json.loads(_HISTORY.read_text())
        self.assertEqual(set(history), set(_LEGAL_DOCS))
        for document, entry in history.items():
            versions = entry["versions"]
            with self.subTest(document=document):
                dates = [version["version"] for version in versions]
                self.assertEqual(dates, sorted(set(dates)))
                self.assertEqual(dates[-1], _LEGAL_DOCS[document]["version"])
                self.assertEqual(versions[-1]["file"], _FILES[document])
                for version in versions:
                    self.assertTrue((_FOLDER / version["file"]).is_file(), version["file"])
                for version in versions[1:]:
                    self.assertTrue(version["summary"], "Say what changed in this version.")


if __name__ == "__main__":
    unittest.main()
