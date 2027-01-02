"""Pinned MCP and REST outputs for the queries the MCP handlers share with services.

Only update ``fixtures/mcp_output_pins.json`` for intentional changes to the
public responses. Refactoring a shared query must preserve the other fields.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import cast

from sqlalchemy import text

import backend.tests.test_mcp as mcp_fixture

PINS_PATH = Path(__file__).parent / "fixtures" / "mcp_output_pins.json"
_SCOPES = "sections:search agreements:search agreements:read"

# (pin name, tool name, arguments)
MCP_CASES: tuple[tuple[str, str, dict[str, object]], ...] = (
    ("filter_options_default", "list_filter_options", {}),
    ("filter_options_industries", "list_filter_options", {"fields": ["target_industries", "acquirer_industries"]}),
    ("filter_options_counsel", "list_filter_options", {"fields": ["target_counsels", "acquirer_counsels", "purposes"]}),
    ("list_default", "list_agreements", {}),
    ("list_section_uuid", "list_agreements", {"section_uuid": "00000000-0000-0000-0000-000000000004"}),
    ("list_standard_id", "list_agreements", {"standard_id": ["2.1", "bogus-id"]}),
    ("list_fields", "list_agreements", {"fields": ["agreement_uuid", "target_counsel"]}),
    ("list_fields_no_counsel", "list_agreements", {"fields": ["agreement_uuid", "target_industry"]}),
    ("list_counsel_filter", "list_agreements", {"target_counsel": ["Skadden, Arps, Slate, Meagher & Flom LLP"]}),
    ("list_sorted_page", "list_agreements", {"sort_by": "filing_date", "sort_dir": "desc", "page_size": 2}),
    ("search_default", "search_agreements", {}),
    ("search_query", "search_agreements", {"query": "Target"}),
    ("search_year_query", "search_agreements", {"query": "2021"}),
    ("search_section_uuid", "search_agreements", {"section_uuid": "00000000-0000-0000-0000-000000000001"}),
    ("search_standard_id", "search_agreements", {"standard_id": ["2.1", "bogus-id"]}),
    ("search_fields", "search_agreements", {"fields": ["agreement_uuid", "year"], "sort_by": "target"}),
    ("get_agreement_a1", "get_agreement", {"agreement_uuid": "a1"}),
    ("get_agreement_a5", "get_agreement", {"agreement_uuid": " a5 "}),
    ("batch", "get_agreements_batch", {"agreement_uuids": ["a5", "a1", "missing"]}),
    ("search_sections_metadata", "search_sections", {"standard_id": ["2.1"], "metadata": ["target_industry", "acquirer_industry"]}),
    ("trends", "get_agreement_trends", {}),
    ("trends_industries", "get_agreement_trends", {"sections": ["target_industries"]}),
)

# (pin name, REST path)
REST_CASES: tuple[tuple[str, str], ...] = (
    ("rest_list_default", "/v1/agreements"),
    ("rest_list_section_uuid", "/v1/agreements?section_uuid=00000000-0000-0000-0000-000000000004"),
    ("rest_list_counsel", "/v1/agreements?target_counsel=Wachtell,%20Lipton,%20Rosen%20%26%20Katz"),
    ("rest_list_page", "/v1/agreements?page_size=1"),
)


class McpOutputPinTests(mcp_fixture.McpFixtureCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # a5 carries real NAICS codes (one a 4-digit code that rolls up to its sector)
        # and a served section without a search-index row. Its section count is one.
        app_module = cls.app_module
        with cls.app.app_context():
            with app_module.db.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO agreements ("
                        "agreement_uuid, filing_date, target, acquirer, verified, url, "
                        "transaction_consideration, target_type, acquirer_type, target_industry, acquirer_industry, "
                        "deal_status, attitude, deal_type, purpose, target_pe, acquirer_pe"
                        ") VALUES ("
                        "'a5', '2022-09-09', 'Farm Target', 'Grain Buyer', 0, 'http://example.com/a5', "
                        "'stock', 'private', 'public', '111', '1112', 'pending', 'hostile', 'tender', 'financial', 1, 0"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_filter_option_summary (field_name, option_value, agreement_count) "
                        "VALUES ('targets', 'Farm Target', 1), ('acquirers', 'Grain Buyer', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('a5', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000005\">"
                        "<text>Farm</text></section></article></document>', 1, 'verified', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        "('a5', '00000000-0000-0000-0000-000000000005', 'ARTICLE I', 'Farm', "
                        "'<section><text>Farm</text></section>', '[\"1.1\"]', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_counsel (agreement_uuid, side, position, raw_name, counsel_id) VALUES "
                        "('a5', 'acquirer', 1, 'Skadden', 2)"
                    )
                )

    def _mcp(self, name: str, arguments: dict[str, object]) -> object:
        res = self.app.test_client().post(
            "/mcp",
            headers={"Authorization": self._bearer(scope=_SCOPES), "Accept": "application/json"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
        )
        body = cast(dict[str, object], res.get_json())
        if "error" in body:
            return {"error": body["error"]}
        return cast(dict[str, object], body["result"])["structuredContent"]

    def _rest(self, path: str) -> object:
        res = self.app.test_client().get(path)
        return {"status": res.status_code, "body": res.get_json()}

    def capture(self) -> dict[str, object]:
        pins: dict[str, object] = {}
        for pin, tool, arguments in MCP_CASES:
            self.setUp()
            pins[pin] = self._mcp(tool, arguments)
        for pin, path in REST_CASES:
            self.setUp()
            pins[pin] = self._rest(path)
        return json.loads(json.dumps(pins))

    def test_outputs_match_pins(self):
        expected = cast(dict[str, object], json.loads(PINS_PATH.read_text()))
        actual = self.capture()
        self.assertEqual(sorted(actual), sorted(expected))
        for pin in expected:
            with self.subTest(pin=pin):
                self.assertEqual(actual[pin], expected[pin])

    def test_pins_exercise_labels_and_data(self):
        """Guards against pins that pass because the fixture returned nothing."""
        expected = cast(dict[str, dict[str, object]], json.loads(PINS_PATH.read_text()))
        industries = expected["filter_options_industries"]
        self.assertEqual(industries["industry_labels"], {
            "11": "Agriculture, Forestry, Fishing and Hunting",
            "111": "Crop Production",
            "1112": "Agriculture, Forestry, Fishing and Hunting",
        })
        a5 = expected["get_agreement_a5"]
        self.assertEqual(a5["acquirer_industry_label"], "Agriculture, Forestry, Fishing and Hunting")
        self.assertEqual(len(cast(list[object], expected["list_default"]["results"])), 3)
        self.assertEqual(len(cast(list[object], expected["list_section_uuid"]["results"])), 1)
        self.assertEqual(len(cast(list[object], cast(dict[str, object], expected["rest_list_section_uuid"]["body"])["results"])), 1)


if __name__ == "__main__":
    unittest.main()
