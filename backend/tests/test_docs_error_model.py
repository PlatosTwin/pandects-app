"""Checks the access rows of docs/docs/guides/error-model.md against the API."""

import re
import unittest
from pathlib import Path

from backend.tests.support.main_dataset import MainRoutesTestCase

_GUIDE = Path(__file__).resolve().parents[2] / "docs" / "docs" / "guides" / "error-model.md"


def _meaning(status: int, code: str) -> str:
    """The text of the guide's table row for one status and error code."""
    match = re.search(rf"^\| `{status}` \| `{code}` \| (.+) \|$", _GUIDE.read_text(), re.MULTILINE)
    if match is None:
        raise AssertionError(f"The guide has no row for {status} {code}.")
    return match.group(1)


class ErrorModelGuideTests(MainRoutesTestCase):
    def test_full_text_list_without_a_key_is_in_the_documented_row(self) -> None:
        client = self.app.test_client()
        for headers in ({}, {"X-API-Key": "not-a-key"}):
            with self.subTest(headers=headers):
                res = client.get("/v1/agreements?include_xml=true", headers=headers)
                self.assertEqual((res.status_code, res.get_json()["error"]), (403, "forbidden"))
        self.assertIn("include_xml=true", _meaning(403, "forbidden"))

    def test_only_account_endpoints_are_described_as_401(self) -> None:
        res = self.app.test_client().get("/v1/auth/api-keys")
        self.assertEqual((res.status_code, res.get_json()["error"]), (401, "unauthorized"))
        self.assertIn("account endpoint", _meaning(401, "unauthorized"))


if __name__ == "__main__":
    unittest.main()
