import os
import json
import threading
import unittest
from collections.abc import Generator
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar, cast
from datetime import date, datetime, timezone
from decimal import Decimal
from urllib.request import Request, urlopen
from unittest.mock import Mock, patch

import jwt
from flask import Flask
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import text
from werkzeug.exceptions import BadRequest
from werkzeug.serving import BaseWSGIServer, make_server

from backend.core.pagination import MAX_PAGING_VALUE
from backend.tests.support.app_case import MainDbTestCase
from backend.tests.support.assertions import assert_error

if TYPE_CHECKING:
    from backend.auth.mcp_runtime import ExternalIdentity


class McpClientHarness:
    def __init__(self, test_case: "McpTests", *, scope: str = "sections:search agreements:search agreements:read") -> None:
        self._test_case = test_case
        self._scope = scope
        self._client = test_case.app.test_client()
        self._tools: dict[str, dict[str, object]] = {}

    def _post(self, payload: dict[str, object]) -> dict[str, object]:
        response = self._client.post(
            "/mcp",
            headers={"Authorization": self._test_case._bearer(scope=self._scope)},
            json=payload,
        )
        self._test_case.assertEqual(response.status_code, 200)
        body = response.get_json()
        self._test_case.assertIsInstance(body, dict)
        self._test_case.assertEqual(body["jsonrpc"], "2.0")
        return cast(dict[str, object], body)

    def initialize(self) -> dict[str, object]:
        return self._post({"jsonrpc": "2.0", "id": 1, "method": "initialize"})

    def list_tools(self) -> list[dict[str, object]]:
        body = self._post({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = cast(list[dict[str, object]], cast(dict[str, object], body["result"])["tools"])
        self._tools = {cast(str, tool["name"]): tool for tool in tools}
        return tools

    def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        body = self._post(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        self._test_case.assertIn("result", body)
        tool = self._tools[name]
        import backend.mcp.tools as tools_module

        structured_content = cast(dict[str, object], cast(dict[str, object], body["result"])["structuredContent"])
        output_errors = tools_module._validate_output_against_schema(
            cast(dict[str, object], tool["outputSchema"]),
            structured_content,
        )
        self._test_case.assertEqual(output_errors, {})
        return structured_content


class LiveMcpHttpClientHarness:
    def __init__(self, test_case: "McpTests", *, scope: str = "sections:search agreements:search agreements:read") -> None:
        self._test_case = test_case
        self._scope = scope
        self._server: BaseWSGIServer | None = None
        self._thread: threading.Thread | None = None
        self._base_url = ""
        self._tools: dict[str, dict[str, object]] = {}

    def __enter__(self) -> "LiveMcpHttpClientHarness":
        transport_required = os.environ.get("MCP_ENABLE_LIVE_TRANSPORT_TESTS") == "1"
        try:
            self._server = make_server("127.0.0.1", 0, self._test_case.app, threaded=True)
        except (OSError, PermissionError, SystemExit):
            if transport_required:
                raise
            self._test_case.skipTest("Local loopback socket binding is not permitted in this environment.")
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._base_url = f"http://127.0.0.1:{self._server.server_port}"
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _post(self, payload: dict[str, object]) -> dict[str, object]:
        request = Request(
            f"{self._base_url}/mcp",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": self._test_case._bearer(scope=self._scope),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            self._test_case.assertEqual(response.status, 200)
            body = json.loads(response.read().decode("utf-8"))
        self._test_case.assertIsInstance(body, dict)
        self._test_case.assertEqual(body["jsonrpc"], "2.0")
        return cast(dict[str, object], body)

    def initialize(self) -> dict[str, object]:
        return self._post({"jsonrpc": "2.0", "id": 1, "method": "initialize"})

    def list_tools(self) -> list[dict[str, object]]:
        body = self._post({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = cast(list[dict[str, object]], cast(dict[str, object], body["result"])["tools"])
        self._tools = {cast(str, tool["name"]): tool for tool in tools}
        return tools

    def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        body = self._post(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        tool = self._tools[name]
        import backend.mcp.tools as tools_module

        structured_content = cast(dict[str, object], cast(dict[str, object], body["result"])["structuredContent"])
        output_errors = tools_module._validate_output_against_schema(
            cast(dict[str, object], tool["outputSchema"]),
            structured_content,
        )
        self._test_case.assertEqual(output_errors, {})
        return structured_content


def _normalized_tools_snapshot(tools: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {
            "name": tool["name"],
            "title": tool["title"],
            "description": tool["description"],
            "annotations": tool["annotations"],
            "_meta": tool["_meta"],
            "inputSchema": tool["inputSchema"],
            "outputSchema": tool["outputSchema"],
        }
        for tool in tools
    ]


def _normalized_capabilities_snapshot(payload: dict[str, object]) -> dict[str, object]:
    tools = cast(list[dict[str, object]], payload["tools"])
    return {
        "server": payload["server"],
        "auth_help": payload["auth_help"],
        "field_inventory": payload["field_inventory"],
        "concept_notes": payload["concept_notes"],
        "tool_index": payload["tool_index"],
        "tool_limitations": payload["tool_limitations"],
        "tools": [
            {
                "name": tool["name"],
                "required_scopes": tool["required_scopes"],
                "pagination": tool["pagination"],
                "selection_hint": tool["selection_hint"],
                "negative_guidance": tool["negative_guidance"],
                "response_examples": tool["response_examples"],
                "access": tool["access"],
                "limits": tool["limits"],
                "input_schema": tool["input_schema"],
                "output_schema": tool["output_schema"],
            }
            for tool in tools
        ],
        "workflows": payload["workflows"],
    }


def _ordered_like(value: object, reference: object) -> object:
    # The app's JSON output sorts keys; keep the fixture's key order so a
    # rewritten fixture diffs only where the content changed.
    if isinstance(value, dict) and isinstance(reference, dict):
        ref = cast(dict[str, object], reference)
        items = cast(dict[str, object], value)
        keys = [key for key in ref if key in items] + [key for key in items if key not in ref]
        return {key: _ordered_like(items[key], ref.get(key)) for key in keys}
    if isinstance(value, list) and isinstance(reference, list):
        ref_items = cast(list[object], reference)
        return [
            _ordered_like(item, ref_items[index] if index < len(ref_items) else None)
            for index, item in enumerate(cast(list[object], value))
        ]
    return value


def _assert_matches_snapshot(case: unittest.TestCase, name: str, actual: object) -> None:
    """Compare with tests/fixtures/<name>.

    With UPDATE_MCP_SNAPSHOTS=1 the test writes ``actual`` to the fixture and
    skips instead; review the fixture diff before committing it.
    """
    path = os.path.join(os.path.dirname(__file__), "fixtures", name)
    with open(path, "r", encoding="utf-8") as snapshot_file:
        expected = cast(object, json.load(snapshot_file))
    if os.environ.get("UPDATE_MCP_SNAPSHOTS") == "1":
        with open(path, "w", encoding="utf-8") as snapshot_file:
            json.dump(_ordered_like(actual, expected), snapshot_file, indent=2, ensure_ascii=False)
            _ = snapshot_file.write("\n")
        case.skipTest(f"Wrote fixtures/{name}.")
    case.assertEqual(actual, expected)


# On top of the shared test env.
_MCP_TEST_ENV = {
    # Keep the capabilities changelog section deterministic and offline-safe.
    "MCP_CHANGELOG_FETCH": "0",
    "MCP_OIDC_ISSUER": "https://issuer.example.com",
    "MCP_OIDC_AUDIENCE": "pandects-mcp",
    "MCP_OIDC_JWKS_URL": "https://issuer.example.com/jwks",
    "MCP_OIDC_SIGNING_ALGORITHMS": "HS256",
}


class McpFixtureCase(MainDbTestCase):
    """The MCP app with fixture agreements, one linked user and HS256 tokens.

    Other MCP test modules subclass it to reuse the fixture.
    """

    mcp_runtime: ClassVar[ModuleType]

    @classmethod
    @contextmanager
    def _test_env(cls) -> Generator[None]:
        with super()._test_env():
            os.environ.update(_MCP_TEST_ENV)
            yield

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        import backend.auth.mcp_runtime as mcp_runtime

        cls.mcp_runtime = mcp_runtime
        with cls.app.app_context():
            engine = cls.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO agreements ("
                        "agreement_uuid, filing_date, target, acquirer, verified, url, "
                        "transaction_consideration, target_type, acquirer_type, target_industry, acquirer_industry, "
                        "deal_status, attitude, deal_type, purpose, target_pe, acquirer_pe"
                        ") VALUES ("
                        "'a1', '2020-01-01', 'Target A', 'Acquirer A', 1, 'http://example.com/a1', "
                        "'cash', 'public', 'public', 'tech', 'tech', 'complete', 'friendly', 'merger', 'strategic', 0, 0"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreements ("
                        "agreement_uuid, filing_date, target, acquirer, verified, url, "
                        "transaction_consideration, target_type, acquirer_type, target_industry, acquirer_industry, "
                        "deal_status, attitude, deal_type, purpose, target_pe, acquirer_pe"
                        ") VALUES ("
                        "'a2', '2021-06-15', 'Company B', 'Buyer B', 1, 'http://example.com/a2', "
                        "'cash', 'public', 'public', 'tech', 'tech', 'complete', 'friendly', 'merger', 'strategic', 0, 0"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('a1', '<document><article>"
                        "<section uuid=\"00000000-0000-0000-0000-000000000001\"><text>KEEP</text></section>"
                        "<section uuid=\"00000000-0000-0000-0000-000000000002\"><text>HIDE</text></section>"
                        "<section uuid=\"00000000-0000-0000-0000-000000000003\"><text>Material Adverse Effect means any effect except disproportionate effects on the Company relative to other participants in the industry.</text></section>"
                        "</article></document>', 1, 'verified', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('a2', '<document><article>"
                        "<section uuid=\"00000000-0000-0000-0000-000000000004\"><text>Material Adverse Effect excludes changes affecting the industry generally, except to the extent they have a disproportionate effect on the Company.</text></section>"
                        "</article></document>', 1, 'verified', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        "('a1', '00000000-0000-0000-0000-000000000001', "
                        "'ARTICLE I', 'Section 1', '<section>TEXT</section>', '[\"s1\"]', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        "('a1', '00000000-0000-0000-0000-000000000002', "
                        "'ARTICLE II', 'Section 2', '<section>MORE</section>', '[\"s2\"]', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        "('a1', '00000000-0000-0000-0000-000000000003', "
                        "'ARTICLE III', 'Material Adverse Effect', "
                        "'<section><text>Material Adverse Effect means any effect except disproportionate effects on the Company relative to other participants in the industry.</text></section>', "
                        "'[\"2.1\", \"2.1.1\"]', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        "('a2', '00000000-0000-0000-0000-000000000004', "
                        "'ARTICLE I', 'Material Adverse Effect', "
                        "'<section><text>Material Adverse Effect excludes changes affecting the industry generally, except to the extent they have a disproportionate effect on the Company.</text></section>', "
                        "'[\"2.1\", \"2.1.1\"]', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search ("
                        "section_uuid, agreement_uuid, filing_date, prob_filing, filing_company_name, "
                        "filing_company_cik, form_type, exhibit_type, target, acquirer, "
                        "transaction_price_total, transaction_price_stock, transaction_price_cash, "
                        "transaction_price_assets, transaction_consideration, target_type, acquirer_type, "
                        "target_industry, acquirer_industry, announce_date, close_date, deal_status, "
                        "attitude, deal_type, purpose, target_pe, acquirer_pe, verified, url, "
                        "section_standard_ids, article_title, section_title"
                        ") VALUES ("
                        "'00000000-0000-0000-0000-000000000001', 'a1', '2020-01-01', NULL, NULL, NULL, "
                        "NULL, NULL, 'Target A', 'Acquirer A', NULL, NULL, NULL, NULL, 'cash', 'public', "
                        "'public', 'tech', 'tech', NULL, NULL, 'complete', 'friendly', 'merger', "
                        "'strategic', 0, 0, 1, 'http://example.com/a1', '[\"s1\"]', 'ARTICLE I', 'Section 1'"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search ("
                        "section_uuid, agreement_uuid, filing_date, prob_filing, filing_company_name, "
                        "filing_company_cik, form_type, exhibit_type, target, acquirer, "
                        "transaction_price_total, transaction_price_stock, transaction_price_cash, "
                        "transaction_price_assets, transaction_consideration, target_type, acquirer_type, "
                        "target_industry, acquirer_industry, announce_date, close_date, deal_status, "
                        "attitude, deal_type, purpose, target_pe, acquirer_pe, verified, url, "
                        "section_standard_ids, article_title, section_title"
                        ") VALUES ("
                        "'00000000-0000-0000-0000-000000000002', 'a1', '2020-01-01', NULL, NULL, NULL, "
                        "NULL, NULL, 'Target A', 'Acquirer A', NULL, NULL, NULL, NULL, 'cash', 'public', "
                        "'public', 'tech', 'tech', NULL, NULL, 'complete', 'friendly', 'merger', "
                        "'strategic', 0, 0, 1, 'http://example.com/a1', '[\"s2\"]', 'ARTICLE II', 'Section 2'"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search ("
                        "section_uuid, agreement_uuid, filing_date, prob_filing, filing_company_name, "
                        "filing_company_cik, form_type, exhibit_type, target, acquirer, "
                        "transaction_price_total, transaction_price_stock, transaction_price_cash, "
                        "transaction_price_assets, transaction_consideration, target_type, acquirer_type, "
                        "target_industry, acquirer_industry, announce_date, close_date, deal_status, "
                        "attitude, deal_type, purpose, target_pe, acquirer_pe, verified, url, "
                        "section_standard_ids, article_title, section_title"
                        ") VALUES ("
                        "'00000000-0000-0000-0000-000000000003', 'a1', '2020-01-01', NULL, NULL, NULL, "
                        "NULL, NULL, 'Target A', 'Acquirer A', NULL, NULL, NULL, NULL, 'cash', 'public', "
                        "'public', 'tech', 'tech', NULL, NULL, 'complete', 'friendly', 'merger', "
                        "'strategic', 0, 0, 1, 'http://example.com/a1', '[\"2.1\", \"2.1.1\"]', 'ARTICLE III', 'Material Adverse Effect'"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search ("
                        "section_uuid, agreement_uuid, filing_date, prob_filing, filing_company_name, "
                        "filing_company_cik, form_type, exhibit_type, target, acquirer, "
                        "transaction_price_total, transaction_price_stock, transaction_price_cash, "
                        "transaction_price_assets, transaction_consideration, target_type, acquirer_type, "
                        "target_industry, acquirer_industry, announce_date, close_date, deal_status, "
                        "attitude, deal_type, purpose, target_pe, acquirer_pe, verified, url, "
                        "section_standard_ids, article_title, section_title"
                        ") VALUES ("
                        "'00000000-0000-0000-0000-000000000004', 'a2', '2021-06-15', NULL, NULL, NULL, "
                        "NULL, NULL, 'Company B', 'Buyer B', NULL, NULL, NULL, NULL, 'cash', 'public', "
                        "'public', 'tech', 'tech', NULL, NULL, 'complete', 'friendly', 'merger', "
                        "'strategic', 0, 0, 1, 'http://example.com/a2', '[\"2.1\", \"2.1.1\"]', 'ARTICLE I', 'Material Adverse Effect'"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                        "VALUES ('s1', '00000000-0000-0000-0000-000000000001', 'a1')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                        "VALUES ('s2', '00000000-0000-0000-0000-000000000002', 'a1')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                        "VALUES ('2.1', '00000000-0000-0000-0000-000000000003', 'a1'), "
                        "('2.1.1', '00000000-0000-0000-0000-000000000003', 'a1'), "
                        "('2.1', '00000000-0000-0000-0000-000000000004', 'a2'), "
                        "('2.1.1', '00000000-0000-0000-0000-000000000004', 'a2')"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS section_taxonomy_labels ("
                        "section_uuid TEXT NOT NULL, concept_id TEXT NOT NULL, quote TEXT NULL, superseded_by TEXT NULL)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO section_taxonomy_labels (section_uuid, concept_id, quote, superseded_by) VALUES "
                        "('00000000-0000-0000-0000-000000000003', '2.1', 'any  effect, except', NULL), "
                        "('00000000-0000-0000-0000-000000000003', '2.1.1', 'participants in the Industry', NULL), "
                        "('00000000-0000-0000-0000-000000000003', '2.1.1', 'Material Adverse Effect means', 'wave2'), "
                        "('00000000-0000-0000-0000-000000000004', '2.1.1', 'words of another text', NULL)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO clauses (clause_uuid, agreement_uuid, section_uuid, xml_version, module, clause_order, "
                        "anchor_label, start_char, end_char, clause_text, source_method, context_type) VALUES "
                        "('clause-a1-1', 'a1', '00000000-0000-0000-0000-000000000001', 1, 'tax', 1, "
                        "'(a)', 0, 20, 'Parent shall bear all transfer taxes.', 'enumerated_split', 'operative'), "
                        "('clause-a1-2', 'a1', '00000000-0000-0000-0000-000000000001', 1, 'tax', 2, "
                        "'(b)', 21, 60, 'The merger is intended to qualify as tax-free.', 'enumerated_split', 'rep_warranty')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label, model_name, assigned_at) VALUES "
                        "('clause-a1-1', 'tax_transfer', 1, 'gpt-5-mini', '2026-04-02T00:00:00Z'), "
                        "('clause-a1-2', 'tax_treatment', 1, 'gpt-5-mini', '2026-04-02T00:00:00Z')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO counsel (counsel_id, canonical_name, canonical_name_normalized) VALUES "
                        "(1, 'Wachtell, Lipton, Rosen & Katz', 'wachtell lipton rosen and katz'), "
                        "(2, 'Skadden, Arps, Slate, Meagher & Flom LLP', 'skadden arps slate meagher flom llp')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_counsel (agreement_uuid, side, position, raw_name, counsel_id) VALUES "
                        "('a1', 'target', 1, 'Wachtell', 1), "
                        "('a1', 'acquirer', 1, 'Skadden', 2), "
                        "('a2', 'target', 1, 'Skadden', 2), "
                        "('a2', 'acquirer', 1, 'Wachtell', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO taxonomy_l1 (standard_id, label) VALUES ('1', 'Deal Protection')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO taxonomy_l1 (standard_id, label) VALUES ('2', 'Definitions')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO taxonomy_l2 (standard_id, label, parent_id) VALUES ('1.1', 'Fiduciary Out', '1')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO taxonomy_l2 (standard_id, label, parent_id) VALUES ('2.1', 'MAE Carveouts', '2')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO taxonomy_l3 (standard_id, label, parent_id) VALUES ('1.1.1', 'Change Of Recommendation', '1.1')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO taxonomy_l3 (standard_id, label, parent_id) VALUES ('2.1.1', 'Disproportionate Effects', '2.1')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO tax_clause_taxonomy_l1 (standard_id, label) VALUES ('tax', 'Tax')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO tax_clause_taxonomy_l2 (standard_id, label, parent_id) VALUES ('tax.1', 'Treatment', 'tax')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO tax_clause_taxonomy_l3 (standard_id, label, parent_id) VALUES ('tax.1.1', 'Tax-Free Reorg', 'tax.1')"
                    )
                )
                # Every assigned tax id resolves to a taxonomy node in production, so the
                # id used by the assignment fixtures must exist here too.
                conn.execute(
                    text(
                        "INSERT INTO tax_clause_taxonomy_l3 (standard_id, label, parent_id) VALUES ('tax_transfer', 'Transfer Taxes', 'tax.1')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO naics_sectors (super_sector, sector_group, sector_desc, sector_code) VALUES "
                        "('Goods-Producing Industries', 'Natural Resources and Mining', "
                        "'Agriculture, Forestry, Fishing and Hunting', 11)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO naics_sub_sectors (sub_sector_desc, sub_sector_code, sector_code) VALUES "
                        "('Crop Production', 111, 11)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS summary_data ("
                        "count_agreements INTEGER NOT NULL, count_sections INTEGER NOT NULL, count_pages INTEGER NOT NULL)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO summary_data (count_agreements, count_sections, count_pages) VALUES (1, 2, 5)"
                    )
                )
                # a3 is deliberately unreachable: it is public-eligible but has no
                # latest/verified XML row, so it is exactly the shape summary_data counts
                # and every retrieval tool excludes. Without it the corpus-summary tests
                # pass even if the XML join is deleted from _agreements_summary_payload.
                conn.execute(
                    text(
                        "INSERT INTO agreements ("
                        "agreement_uuid, filing_date, target, acquirer, verified, url, "
                        "transaction_consideration, target_type, acquirer_type, target_industry, acquirer_industry, "
                        "deal_status, attitude, deal_type, purpose, target_pe, acquirer_pe"
                        ") VALUES ("
                        "'a3', '2019-03-03', 'Unreachable Co', 'Nobody Inc', 1, 'http://example.com/a3', "
                        "'cash', 'public', 'public', 'tech', 'tech', 'complete', 'friendly', 'merger', 'strategic', 0, 0"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('a3', '<document><article></article></document>', 1, 'verified', 0)"
                    )
                )
                # a4 is unreachable the other way: it has a latest verified XML row but is
                # gated and unverified, so the public-eligibility gate excludes it. a3
                # alone only guards the XML predicate -- without a4, deleting the
                # eligibility filter from either count leaves the suite green.
                conn.execute(
                    text(
                        "INSERT INTO agreements ("
                        "agreement_uuid, filing_date, target, acquirer, verified, gated, url, "
                        "transaction_consideration, target_type, acquirer_type, target_industry, acquirer_industry, "
                        "deal_status, attitude, deal_type, purpose, target_pe, acquirer_pe"
                        ") VALUES ("
                        "'a4', '2018-04-04', 'Gated Co', 'Nobody Inc', 0, 1, 'http://example.com/a4', "
                        "'cash', 'public', 'public', 'tech', 'tech', 'complete', 'friendly', 'merger', 'strategic', 0, 0"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('a4', '<document><article></article></document>', 1, 'verified', 1)"
                    )
                )
                # No `pages` table is created: it is ETL-only and absent from the serving
                # schema, so the summary payload must never query it. A prior version did,
                # and passed here only because the fixture had created one -- the gap that
                # let a prod-only failure through. pages now comes from summary_data.
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_ownership_mix_summary ("
                        "year INTEGER NOT NULL, target_bucket TEXT NOT NULL, deal_count INTEGER NOT NULL, total_transaction_value REAL NOT NULL)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_ownership_deal_size_summary ("
                        "year INTEGER NOT NULL, target_bucket TEXT NOT NULL, deal_count INTEGER NOT NULL, "
                        "p25_transaction_value REAL NULL, median_transaction_value REAL NULL, p75_transaction_value REAL NULL)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_buyer_type_matrix_summary ("
                        "target_bucket TEXT NOT NULL, buyer_bucket TEXT NOT NULL, deal_count INTEGER NOT NULL, median_transaction_value REAL NULL)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_target_industry_summary ("
                        "year INTEGER NOT NULL, industry TEXT NOT NULL, deal_count INTEGER NOT NULL, total_transaction_value REAL NOT NULL)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_filter_option_summary ("
                        "field_name TEXT NOT NULL, option_value TEXT NOT NULL, agreement_count INTEGER NOT NULL)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_filter_option_summary (field_name, option_value, agreement_count) VALUES "
                        "('targets', 'Target A', 1), ('targets', 'Target B', 1), ('acquirers', 'Acquirer A', 1), "
                        "('target_counsels', 'Skadden, Arps, Slate, Meagher & Flom LLP', 1), ('purposes', 'strategic', 2)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_industry_pairing_summary ("
                        "target_industry TEXT NOT NULL, acquirer_industry TEXT NOT NULL, deal_count INTEGER NOT NULL, total_transaction_value REAL NOT NULL)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_ownership_mix_summary (year, target_bucket, deal_count, total_transaction_value) VALUES "
                        "(2020, 'public', 1, 50000000)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_ownership_deal_size_summary "
                        "(year, target_bucket, deal_count, p25_transaction_value, median_transaction_value, p75_transaction_value) VALUES "
                        "(2020, 'public', 1, 50000000, 50000000, 50000000)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_buyer_type_matrix_summary "
                        "(target_bucket, buyer_bucket, deal_count, median_transaction_value) VALUES "
                        "('public', 'public_buyer', 1, 50000000)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_target_industry_summary "
                        "(year, industry, deal_count, total_transaction_value) VALUES "
                        "(2020, '111', 1, 50000000)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_industry_pairing_summary "
                        "(target_industry, acquirer_industry, deal_count, total_transaction_value) VALUES "
                        "('111', '111', 1, 50000000)"
                    )
                )

        class DummyJwkClient:
            def get_signing_key_from_jwt(self, _token: str):
                return type("SigningKey", (), {"key": "test-signing-secret"})()

        for name, value in (("_mcp_jwk_client", DummyJwkClient()), ("_mcp_identity_provider", None)):
            runtime_patch = patch.object(cls.mcp_runtime, name, value)
            runtime_patch.start()
            cls.addClassCleanup(runtime_patch.stop)

    def setUp(self) -> None:
        super().setUp()
        with self.app.app_context():
            user = self.app_module.AuthUser()
            user.id = "00000000-0000-0000-0000-0000000000f1"
            user.email = "mcp@example.com"
            user.password_hash = None
            user.email_verified_at = datetime.now(timezone.utc).replace(tzinfo=None)
            self.app_module.db.session.add(user)
            self.app_module.db.session.flush()

            subject = self.app_module.AuthExternalSubject()
            subject.user_id = user.id
            subject.issuer = "https://issuer.example.com"
            subject.subject = "sub-123"
            self.app_module.db.session.add(subject)
            self.app_module.db.session.commit()

    def _bearer(self, scope: str = "sections:search agreements:search agreements:read") -> str:
        return self._bearer_for_subject(subject="sub-123", scope=scope)

    def _bearer_for_subject(
        self,
        *,
        subject: str,
        scope: str = "sections:search agreements:search agreements:read",
    ) -> str:
        token = jwt.encode(
            {
                "iss": "https://issuer.example.com",
                "sub": subject,
                "aud": "pandects-mcp",
                "scope": scope,
            },
            "test-signing-secret",
            algorithm="HS256",
        )
        return f"Bearer {token}"


class McpTests(McpFixtureCase):
    def _call_tool(self, name: str, arguments: dict[str, object], *, scope: str | None = None):
        client = self.app.test_client()
        return client.post(
            "/mcp",
            headers={"Authorization": self._bearer(scope=scope or "sections:search agreements:search agreements:read")},
            json={
                "jsonrpc": "2.0",
                "id": 999,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
        )

    def test_protected_resource_metadata(self):
        client = self.app.test_client()
        res = client.get("/.well-known/oauth-protected-resource")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["resource"], self.mcp_runtime.mcp_resource_url())
        self.assertIn("http://localhost:5000/v1/auth/oauth", payload["authorization_servers"])

    def test_openai_apps_challenge_is_404_until_token_is_set(self):
        client = self.app.test_client()
        with patch.dict(os.environ, {"OPENAI_APPS_CHALLENGE_TOKEN": ""}):
            res = client.get("/.well-known/openai-apps-challenge")
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.get_json()["error"], "not_found")

    def test_openai_apps_challenge_serves_token_as_plain_text(self):
        client = self.app.test_client()
        with patch.dict(os.environ, {"OPENAI_APPS_CHALLENGE_TOKEN": "  tok-123  "}):
            res = client.get("/.well-known/openai-apps-challenge")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_data(as_text=True), "tok-123")
        self.assertTrue(res.mimetype.startswith("text/plain"))
        self.assertEqual(res.headers["Cache-Control"], "no-store")

    def test_tools_list_declares_oauth_security_scheme_per_tool(self):
        from backend.mcp.tools import tool_definitions

        special = {
            # Handlers accept any authenticated scope.
            "get_server_capabilities": [],
            "get_server_metrics": [],
            "submit_feedback": [],
            # include_xml checks agreements:read_fulltext (strict in list_agreements,
            # redacting in get_agreement).
            "list_agreements": ["agreements:search", "agreements:read_fulltext"],
            "get_agreement": ["agreements:read", "agreements:read_fulltext"],
        }
        for tool in tool_definitions():
            meta = tool["_meta"]
            expected = special.get(tool["name"], meta["pandects/requiredScopes"])
            self.assertEqual(
                meta["securitySchemes"],
                [{"type": "oauth2", "scopes": expected}],
                tool["name"],
            )

    def test_pathed_authorization_server_metadata_unknown_path_uses_error_envelope(self):
        client = self.app.test_client()
        with patch("backend.mcp.routes.mcp_oauth_issuer", return_value="https://api.example.com/v1/auth/oauth"):
            res = client.get("/.well-known/oauth-authorization-server/some/other/path")
        self.assertEqual(res.status_code, 404)
        self.assertEqual(
            res.get_json(),
            {"error": "not_found", "message": "Unknown authorization server path."},
        )

    def test_protected_resource_metadata_hides_runtime_details(self):
        client = self.app.test_client()
        with patch(
            "backend.mcp.routes.mcp_protected_resource_metadata",
            side_effect=RuntimeError("OIDC discovery document missing jwks_uri."),
        ):
            with self.assertLogs("backend.mcp.routes", level="WARNING") as log_context:
                res = client.get("/.well-known/oauth-protected-resource")
        self.assertEqual(res.status_code, 503)
        payload = res.get_json()
        self.assertEqual(payload["error"], "service_unavailable")
        self.assertEqual(
            payload["message"],
            "Protected resource metadata is unavailable right now.",
        )
        self.assertNotIn("jwks_uri", payload["message"])
        self.assertTrue(
            any("mcp_protected_resource_metadata_unavailable" in line for line in log_context.output)
        )

    def test_permission_error_hides_runtime_details(self):
        client = self.app.test_client()
        with patch(
            "backend.mcp.routes.call_tool",
            side_effect=PermissionError("missing agreements:read scope for private tool"),
        ):
            with self.assertLogs("backend.mcp.routes", level="WARNING") as log_context:
                res = client.post(
                    "/mcp",
                    headers={"Authorization": self._bearer()},
                    json={
                        "jsonrpc": "2.0",
                        "id": 80,
                        "method": "tools/call",
                        "params": {"name": "search_agreements", "arguments": {"query": "Target"}},
                    },
                )
        self.assertEqual(res.status_code, 403)
        body = res.get_json()
        self.assertEqual(body["error"]["message"], "You do not have permission to call this tool.")
        self.assertEqual(body["error"]["data"]["category"], "authorization")
        self.assertTrue(any("mcp_tool_permission_denied" in line for line in log_context.output))

    def test_http_exception_hides_runtime_details(self):
        client = self.app.test_client()
        with patch(
            "backend.mcp.routes.call_tool",
            side_effect=BadRequest(description="raw backend details"),
        ):
            res = client.post(
                "/mcp",
                headers={"Authorization": self._bearer()},
                json={
                    "jsonrpc": "2.0",
                    "id": 81,
                    "method": "tools/call",
                    "params": {"name": "search_agreements", "arguments": {"query": "Target"}},
                },
            )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["error"]["message"], "Tool request was invalid.")

    def test_tool_http_exception_response_maps_status_codes(self):
        from werkzeug.exceptions import InternalServerError, NotFound

        from backend.mcp.routes.helpers import _tool_http_exception_response

        bad_request_code, _, bad_request_data = _tool_http_exception_response(BadRequest())
        self.assertEqual(bad_request_code, -32602)
        self.assertIsNone(bad_request_data)

        not_found_code, not_found_message, not_found_data = _tool_http_exception_response(NotFound())
        self.assertEqual(not_found_code, -32002)
        self.assertIn("not found", not_found_message.lower())
        self.assertEqual(not_found_data, {"category": "not_found", "status_code": 404})

        failed_code, failed_message, failed_data = _tool_http_exception_response(InternalServerError())
        self.assertEqual(failed_code, -32004)
        self.assertEqual(failed_message, "Tool request failed.")
        self.assertIsNone(failed_data)

        from backend.core.fulltext_slots import FULLTEXT_BUSY_MESSAGE, FulltextSearchBusy

        busy_code, busy_message, busy_data = _tool_http_exception_response(FulltextSearchBusy())
        self.assertEqual(busy_code, -32004)
        self.assertEqual(busy_message, FULLTEXT_BUSY_MESSAGE)
        self.assertEqual(busy_data, {"category": "unavailable", "status_code": 503, "retryable": True})

        from werkzeug.exceptions import ServiceUnavailable

        other_code, other_message, other_data = _tool_http_exception_response(
            ServiceUnavailable("Auth is not configured (missing AUTH_SECRET_KEY).")
        )
        self.assertEqual((other_code, other_message, other_data), (-32004, "Tool request failed.", None))

    def test_tool_http_exception_category_separates_not_found(self):
        from werkzeug.exceptions import InternalServerError, NotFound

        from backend.mcp.routes.helpers import _tool_http_exception_category

        # A 404 is a client mistake (bad identifier), so it gets its own metrics bucket
        # rather than being lumped under the generic http_exception category.
        self.assertEqual(_tool_http_exception_category(BadRequest()), "validation")
        self.assertEqual(_tool_http_exception_category(NotFound()), "not_found")
        self.assertEqual(_tool_http_exception_category(InternalServerError()), "http_exception")

    def test_get_agreement_returns_agreement_uuid(self):
        res = self._call_tool("get_agreement", {"agreement_uuid": "a1"}, scope="agreements:read")
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["agreement_uuid"], "a1")

    def test_single_agreement_matches_batch_metadata_including_counsel(self):
        client = McpClientHarness(self, scope="agreements:read")
        client.list_tools()
        single = client.call_tool("get_agreement", {"agreement_uuid": "a1"})
        batch = client.call_tool("get_agreements_batch", {"agreement_uuids": ["a1"]})
        self.assertEqual(single["target_counsel"], ["Wachtell, Lipton, Rosen & Katz"])
        self.assertEqual(single["acquirer_counsel"], ["Skadden, Arps, Slate, Meagher & Flom LLP"])
        self.assertEqual(single, {**batch["results"][0], "xml_included": False})

    def test_agreement_sources_are_returned_only_on_request(self):
        client = McpClientHarness(self, scope="agreements:read")
        client.list_tools()
        plain = client.call_tool("get_agreement", {"agreement_uuid": "a1"})
        stored = {"field": "target_public", "url": "https://example.com/release", "excerpt": "NASDAQ: TGT"}
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text("UPDATE agreements SET metadata_sources = :sources WHERE agreement_uuid = 'a1'"),
                    {"sources": json.dumps({"metadata_sources": {"citations": [stored]}})},
                )
        try:
            self.assertEqual(client.call_tool("get_agreement", {"agreement_uuid": "a1"}), plain)
            cited = client.call_tool("get_agreement", {"agreement_uuid": "a1", "include_sources": True})
        finally:
            with self.app.app_context():
                with self.app_module.db.engine.begin() as conn:
                    conn.execute(text("UPDATE agreements SET metadata_sources = NULL WHERE agreement_uuid = 'a1'"))
        source = {
            "field": "target_type",
            "url": "https://example.com/release",
            "published_at": None,
            "locator": None,
            "quote": "NASDAQ: TGT",
            "model": None,
        }
        uncited = cited.pop("uncited_fields")
        self.assertIn("deal_type", uncited)
        self.assertNotIn("target_type", uncited)
        self.assertEqual(cited, {**plain, "sources": [source]})

    def test_single_reads_apply_public_eligibility(self):
        """a4 is gated and unverified: REST already 404s it, and MCP now matches."""
        gated_section_uuid = "00000000-0000-0000-0000-0000000000a4"
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        f"('a4', '{gated_section_uuid}', 'ARTICLE I', 'Gated', '<section>GATED</section>', '[\"s1\"]', 1)"
                    )
                )
        try:
            agreement_res = self._call_tool("get_agreement", {"agreement_uuid": "a4"}, scope="agreements:read")
            self.assertEqual(agreement_res.get_json()["error"]["code"], -32002)

            section_res = self._call_tool("get_section", {"section_uuid": gated_section_uuid})
            self.assertEqual(section_res.get_json()["error"]["code"], -32002)

            batch_res = self._call_tool(
                "get_sections_batch",
                {"section_uuids": [gated_section_uuid, "00000000-0000-0000-0000-000000000001"]},
            )
            batch_payload = batch_res.get_json()["result"]["structuredContent"]
            returned = [item["section_uuid"] for item in batch_payload["results"]]
            self.assertEqual(returned, ["00000000-0000-0000-0000-000000000001"])
            self.assertEqual(batch_payload["unresolved_section_uuids"], [gated_section_uuid])

            snippet_res = self._call_tool("get_section_snippet", {"section_uuid": gated_section_uuid})
            self.assertIn("error", snippet_res.get_json())

            snippets_res = self._call_tool(
                "get_section_snippets_batch",
                {"section_uuids": [gated_section_uuid, "00000000-0000-0000-0000-000000000001"]},
            )
            snippets_payload = snippets_res.get_json()["result"]["structuredContent"]
            self.assertEqual(
                [item["section_uuid"] for item in snippets_payload["results"]],
                ["00000000-0000-0000-0000-000000000001"],
            )
        finally:
            with self.app.app_context():
                with self.app_module.db.engine.begin() as conn:
                    conn.execute(text(f"DELETE FROM sections WHERE section_uuid = '{gated_section_uuid}'"))

    def test_agreement_filters_agree_between_list_and_search_tools(self):
        """list_agreements and search_agreements share one metadata filter chain."""
        cases: list[dict[str, object]] = [
            {"year": [2020]},
            {"year_min": 2019, "year_max": 2021},
            {"filed_after": "2020-01-01", "filed_before": "2021-01-01"},
            {"target_type": ["public"]},
            {"deal_status": ["complete"]},
            {"target_pe": ["false"]},
            {"transaction_price_total": ["0 - 100M"]},
        ]
        matched_any = False
        for case in cases:
            with self.subTest(case=case):
                list_res = self._call_tool("list_agreements", {**case, "page_size": 50})
                search_res = self._call_tool("search_agreements", {**case, "page_size": 50})
                list_body = list_res.get_json()
                search_body = search_res.get_json()
                self.assertIn("result", list_body, list_body)
                self.assertIn("result", search_body, search_body)
                listed = sorted(
                    item["agreement_uuid"] for item in list_body["result"]["structuredContent"]["results"]
                )
                searched = sorted(
                    item["agreement_uuid"] for item in search_body["result"]["structuredContent"]["results"]
                )
                self.assertEqual(listed, searched)
                self.assertNotIn("a4", listed)
                matched_any = matched_any or bool(listed)
        self.assertTrue(matched_any)

    def test_get_section_not_found_returns_distinct_error(self):
        res = self._call_tool(
            "get_section", {"section_uuid": "00000000-0000-0000-0000-000000000099"}
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["error"]["code"], -32002)
        self.assertIn("not found", body["error"]["message"].lower())
        self.assertEqual(body["error"]["data"], {"category": "not_found", "status_code": 404})

    def test_invalid_section_uuid_stays_invalid_arguments_not_not_found(self):
        res = self._call_tool("get_section", {"section_uuid": "not-a-uuid"})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["error"]["code"], -32602)

    def test_mcp_requires_bearer_token(self):
        client = self.app.test_client()
        res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(res.status_code, 401)
        self.assertIn("WWW-Authenticate", res.headers)
        payload = res.get_json()
        self.assertEqual(payload["jsonrpc"], "2.0")
        self.assertEqual(payload["id"], 1)
        self.assertEqual(payload["error"]["data"]["category"], "authentication")
        self.assertEqual(payload["error"]["data"]["reason"], "missing_token")
        self.assertEqual(payload["error"]["data"]["action"], "login")
        self.assertIn("Sign in", payload["error"]["data"]["client_message"])

    def test_mcp_sse_probe_requires_bearer_token(self):
        client = self.app.test_client()
        res = client.get("/mcp", headers={"Accept": "text/event-stream"})
        self.assertEqual(res.status_code, 401)
        self.assertIn("WWW-Authenticate", res.headers)
        payload = res.get_json()
        self.assertEqual(payload["jsonrpc"], "2.0")
        self.assertIsNone(payload["id"])
        self.assertEqual(payload["error"]["data"]["category"], "authentication")
        self.assertEqual(payload["error"]["data"]["reason"], "missing_token")
        self.assertEqual(payload["error"]["data"]["action"], "login")

    def test_mcp_get_is_method_not_allowed_for_authenticated_clients(self):
        client = self.app.test_client()
        res = client.get(
            "/mcp",
            headers={
                "Authorization": self._bearer(),
                "Accept": "text/event-stream",
            },
        )
        self.assertEqual(res.status_code, 405)
        self.assertEqual(res.headers["Allow"], "POST, DELETE")
        self.assertIn("MCP-Protocol-Version", res.headers)
        self.assertNotIn("text/event-stream", res.headers["Content-Type"])

    def test_initialize_and_tools_list(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["result"]["serverInfo"]["name"], "pandects-mcp")

        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        self.assertEqual(res.status_code, 200)
        tools = res.get_json()["result"]["tools"]
        self.assertEqual(
            [tool["name"] for tool in tools],
            [
                "search_agreements",
                "search_sections",
                "search_tax_clauses",
                "list_agreements",
                "list_agreement_sections",
                "list_agreement_sections_batch",
                "get_agreement",
                "get_agreements_batch",
                "get_section",
                "get_agreement_tax_clauses",
                "get_section_tax_clauses",
                "list_filter_options",
                "suggest_clause_families",
                "get_section_snippet",
                "get_section_snippets_batch",
                "get_sections_batch",
                "get_server_metrics",
                "get_server_capabilities",
                "get_clause_taxonomy",
                "get_tax_clause_taxonomy",
                "get_counsel_catalog",
                "get_naics_catalog",
                "get_agreements_summary",
                "get_agreement_trends",
                "submit_feedback",
            ],
        )
        self.assertEqual(payload["jsonrpc"], "2.0")
        self.assertEqual(res.get_json()["jsonrpc"], "2.0")

    def test_authorization_server_metadata_served_at_host_root(self):
        client = self.app.test_client()
        res = client.get("/.well-known/oauth-authorization-server")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertIn("issuer", payload)
        self.assertIn("registration_endpoint", payload)
        self.assertIn("authorization_endpoint", payload)
        self.assertIn("token_endpoint", payload)
        self.assertIn("S256", payload["code_challenge_methods_supported"])

    def test_authorization_server_metadata_served_at_rfc8414_path(self):
        client = self.app.test_client()
        res = client.get("/.well-known/oauth-authorization-server/v1/auth/oauth")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertIn("registration_endpoint", payload)

    def test_authorization_server_metadata_rejects_unknown_issuer_path(self):
        client = self.app.test_client()
        res = client.get("/.well-known/oauth-authorization-server/bogus/path")
        assert_error(self, res, 404, "not_found")

    def test_openid_configuration_served_at_host_root(self):
        client = self.app.test_client()
        res = client.get("/.well-known/openid-configuration")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertIn("issuer", payload)

    def test_initialize_issues_session_id_and_protocol_version_header(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("Mcp-Session-Id", res.headers)
        self.assertTrue(res.headers["Mcp-Session-Id"].strip())
        self.assertIn("MCP-Protocol-Version", res.headers)

    def test_initialize_version_matches_header_for_json_and_sse(self):
        client = self.app.test_client()
        for accept in ("application/json", "text/event-stream"):
            with self.subTest(accept=accept):
                res = client.post(
                    "/mcp", headers={"Authorization": self._bearer(), "Accept": accept},
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                          "params": {"protocolVersion": "2025-03-26"}},
                )
                self.assertEqual(res.headers["MCP-Protocol-Version"], "2025-03-26")
                self.assertIn("2025-03-26", res.get_data(as_text=True))
                for method in ("ping", "tools/list"):
                    followup = client.post(
                        "/mcp",
                        headers={
                            "Authorization": self._bearer(), "Accept": accept,
                            "Mcp-Session-Id": res.headers["Mcp-Session-Id"],
                            "MCP-Protocol-Version": res.headers["MCP-Protocol-Version"],
                        },
                        json={"jsonrpc": "2.0", "id": 2, "method": method},
                    )
                    self.assertEqual(followup.status_code, 200)
                    self.assertEqual(followup.headers["MCP-Protocol-Version"], "2025-03-26")

    def test_unknown_or_malformed_protocol_versions_use_the_server_version(self):
        client = self.app.test_client()
        with patch.dict(os.environ, {"MCP_PROTOCOL_VERSION": "2025-06-18"}):
            for version in ("2099-01-01", "unknown", ["2025-03-26"]):
                with self.subTest(version=version):
                    res = client.post(
                        "/mcp", headers={"Authorization": self._bearer()},
                        json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                              "params": {"protocolVersion": version}},
                    )
                    self.assertEqual(res.get_json()["result"]["protocolVersion"], "2025-06-18")
                    self.assertEqual(res.headers["MCP-Protocol-Version"], "2025-06-18")

    def test_accept_quality_and_preference_order(self):
        client = self.app.test_client()
        for accept, expected in (
            ("text/event-stream;q=0, application/json", "application/json"),
            ("text/event-stream;q=0.3, */*", "application/json"),
            ("*/*, text/event-stream", "application/json"),
            ("*/*, application/json;q=0, text/event-stream", "text/event-stream"),
            ("application/json;q=0, text/event-stream", "text/event-stream"),
            ("text/event-stream;q=0.3, application/json;q=0.8", "application/json"),
            ("application/json;q=0.1, text/event-stream", "text/event-stream"),
            ("text/event-stream, application/json", "text/event-stream"),
            ("application/json, text/event-stream", "application/json"),
            ("*/*", "application/json"),
        ):
            with self.subTest(accept=accept):
                res = client.post(
                    "/mcp", headers={"Authorization": self._bearer(), "Accept": accept},
                    json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                )
                self.assertEqual(res.mimetype, expected)

    def test_initialize_without_client_version_uses_default_protocol_version(self):
        client = self.app.test_client()
        with patch.dict(os.environ, {"MCP_PROTOCOL_VERSION": ""}):
            res = client.post(
                "/mcp",
                headers={"Authorization": self._bearer()},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(res.headers["MCP-Protocol-Version"], "2025-06-18")

    def test_mcp_protocol_version_env_overrides_the_default(self):
        client = self.app.test_client()
        with patch.dict(os.environ, {"MCP_PROTOCOL_VERSION": "2025-03-26"}):
            res = client.post(
                "/mcp",
                headers={"Authorization": self._bearer()},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(res.headers["MCP-Protocol-Version"], "2025-03-26")

    def test_post_returns_sse_when_client_prefers_event_stream(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={
                "Authorization": self._bearer(),
                "Accept": "text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/event-stream", res.headers["Content-Type"])
        body = res.get_data(as_text=True)
        self.assertIn("event: message", body)
        self.assertIn('"jsonrpc":"2.0"', body)
        self.assertIn('"result"', body)

    def test_post_returns_json_when_client_prefers_application_json(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={
                "Authorization": self._bearer(),
                "Accept": "application/json, text/event-stream;q=0.9",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("application/json", res.headers["Content-Type"])

    def test_progress_token_streams_progress_notifications_then_result(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={
                "Authorization": self._bearer(),
                "Accept": "text/event-stream",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "get_agreements_summary",
                    "arguments": {},
                    "_meta": {"progressToken": "progress-token-abc"},
                },
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/event-stream", res.headers["Content-Type"])
        body = res.get_data(as_text=True)
        events = [block for block in body.split("\n\n") if block.strip()]
        # Expect: start progress, complete progress, final result.
        self.assertEqual(len(events), 3, body)
        self.assertIn("notifications/progress", events[0])
        self.assertIn("progress-token-abc", events[0])
        self.assertIn("notifications/progress", events[1])
        self.assertIn("progress-token-abc", events[1])
        self.assertIn('"result"', events[2])
        self.assertIn('"structuredContent"', events[2])
        final = json.loads(events[2].split("data: ", 1)[1])["result"]
        self.assertEqual(json.loads(final["content"][1]["text"]), final["structuredContent"])

    def test_progress_token_without_sse_preference_uses_regular_json(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={
                "Authorization": self._bearer(),
                "Accept": "application/json",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "get_agreements_summary",
                    "arguments": {},
                    "_meta": {"progressToken": "progress-token-xyz"},
                },
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("application/json", res.headers["Content-Type"])
        self.assertIn("result", res.get_json())

    def test_sse_tool_response_serializes_decimal_dates_and_datetimes(self):
        from backend.mcp.tools import McpToolResult

        client = self.app.test_client()
        structured_content = {
            "amount": Decimal("12.50"),
            "day": date(2020, 1, 1),
            "at": datetime(2020, 1, 1, 12, 30, 0),
        }
        with patch(
            "backend.mcp.routes.helpers.call_tool",
            return_value=McpToolResult(
                text="Returned decimal payload.",
                structured_content=structured_content,
            ),
        ):
            res = client.post(
                "/mcp",
                headers={
                    "Authorization": self._bearer(),
                    "Accept": "text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "list_filter_options",
                        "arguments": {},
                        "_meta": {"progressToken": "progress-token-decimal"},
                    },
                },
            )
            body = res.get_data(as_text=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/event-stream", res.headers["Content-Type"])
        self.assertIn('"amount":12.5', body)
        self.assertIn('"day":"2020-01-01"', body)
        self.assertIn('"at":"2020-01-01T12:30:00"', body)

    def test_json_tool_response_serializes_decimal_dates_and_datetimes(self):
        from backend.mcp.tools import McpToolResult

        client = self.app.test_client()
        structured_content = {
            "amount": Decimal("12.50"),
            "day": date(2020, 1, 1),
            "at": datetime(2020, 1, 1, 12, 30, 0),
        }
        with patch(
            "backend.mcp.routes.call_tool",
            return_value=McpToolResult(
                text="Returned decimal payload.",
                structured_content=structured_content,
            ),
        ):
            res = client.post(
                "/mcp",
                headers={
                    "Authorization": self._bearer(),
                    "Accept": "application/json",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "list_filter_options", "arguments": {}},
                },
            )
        self.assertEqual(res.status_code, 200)
        self.assertIn("application/json", res.headers["Content-Type"])
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["amount"], 12.5)
        self.assertEqual(payload["day"], "2020-01-01")
        self.assertEqual(payload["at"], "2020-01-01T12:30:00")

    def test_pandects_token_auth_db_failure_rolls_back_and_returns_503(self):
        class BrokenSigningKeyQuery:
            def filter_by(self, **_kwargs: object) -> "BrokenSigningKeyQuery":
                raise SQLAlchemyError("auth db unavailable")

        class BrokenSigningKey:
            query = BrokenSigningKeyQuery()

        client = self.app.test_client()
        with (
            patch.object(self.mcp_runtime, "AuthOAuthSigningKey", BrokenSigningKey),
            patch.object(self.app_module.db.session, "rollback") as rollback,
        ):
            res = client.post(
                "/mcp",
                headers={"Authorization": self._bearer()},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
        self.assertEqual(res.status_code, 503)
        rollback.assert_called_once()
        body = res.get_json()
        self.assertEqual(body["jsonrpc"], "2.0")
        self.assertEqual(body["id"], 1)
        # The token was not judged: retry later, and do not sign in again.
        self.assertEqual(body["error"]["code"], -32004)
        self.assertEqual(body["error"]["data"]["status_code"], 503)
        self.assertIs(body["error"]["data"]["retryable"], True)
        self.assertEqual(body["error"]["data"]["reason"], "auth_unavailable")
        self.assertNotIn("WWW-Authenticate", res.headers)

    def test_mcp_sqlalchemy_error_handler_rolls_back_and_returns_jsonrpc_503(self):
        client = self.app.test_client()
        with (
            patch("backend.mcp.routes.authenticate_mcp_request", side_effect=SQLAlchemyError("db down")),
            patch.object(self.app_module.db.session, "rollback") as rollback,
        ):
            res = client.post(
                "/mcp",
                headers={"Authorization": self._bearer()},
                json={"jsonrpc": "2.0", "id": 7, "method": "ping"},
            )
        self.assertEqual(res.status_code, 503)
        rollback.assert_called_once()
        body = res.get_json()
        self.assertEqual(body["jsonrpc"], "2.0")
        self.assertEqual(body["id"], 7)
        self.assertEqual(body["error"]["code"], -32004)
        self.assertEqual(body["error"]["data"], {"category": "database", "status_code": 503, "retryable": True})

    def test_database_engine_options_use_pre_ping_and_recycle(self):
        from backend.core.config import configure_auth_bind, configure_main_db

        app = Flask("engine-options-test")
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        app.config["MAIN_DB_SCHEMA"] = ""
        configure_auth_bind(app, auth_database_uri="sqlite:///:memory:")
        configure_main_db(app)

        engine_options = app.config["SQLALCHEMY_ENGINE_OPTIONS"]
        self.assertEqual(engine_options["pool_pre_ping"], True)
        self.assertEqual(engine_options["pool_recycle"], 240)
        auth_bind = app.config["SQLALCHEMY_BINDS"]["auth"]
        self.assertEqual(auth_bind["pool_pre_ping"], True)
        self.assertEqual(auth_bind["pool_recycle"], 240)
        self.assertEqual(auth_bind["url"], "sqlite:///:memory:")

    def test_delete_mcp_requires_auth_and_returns_204(self):
        client = self.app.test_client()
        res = client.delete("/mcp")
        self.assertEqual(res.status_code, 401)
        res = client.delete("/mcp", headers={"Authorization": self._bearer()})
        self.assertEqual(res.status_code, 204)

    def test_a_notification_gets_202_without_a_body(self):
        for message in (
            {"method": "notifications/initialized"},
            {"method": "notifications/initialized", "id": None},
            {"method": "notifications/cancelled", "params": {"requestId": 3, "reason": "timeout"}},
            {"method": "notifications/roots/list_changed"},
            {"method": "notifications/not_known"},
        ):
            with self.subTest(message=message):
                res = self.client.post(
                    "/mcp", headers={"Authorization": self._bearer()}, json={"jsonrpc": "2.0", **message}
                )
                self.assertEqual((res.status_code, res.data), (202, b""))
        # With an id it is a request, so an unknown method still gets an error.
        res = self.client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 1, "method": "notifications/cancelled"},
        )
        self.assertEqual(res.get_json()["error"]["code"], -32601)

    def test_prompts_get_names_missing_required_arguments(self):
        for name, arguments, missing in (
            ("compare_agreements", {}, "agreement_a, agreement_b"),
            ("compare_agreements", {"agreement_a": "a1", "agreement_b": " "}, "agreement_b"),
            ("clause_family_survey", {"filters": "2020"}, "concept"),
            ("deal_trend_brief", {"slice": None}, "slice"),
        ):
            with self.subTest(name=name, arguments=arguments):
                res = self.client.post(
                    "/mcp",
                    headers={"Authorization": self._bearer()},
                    json={
                        "jsonrpc": "2.0", "id": 1, "method": "prompts/get",
                        "params": {"name": name, "arguments": arguments},
                    },
                )
                error = res.get_json()["error"]
                self.assertEqual(error["code"], -32602)
                self.assertEqual(error["message"], f"Missing required prompt arguments: {missing}")

    def test_prompts_list_and_get(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 1, "method": "prompts/list"},
        )
        self.assertEqual(res.status_code, 200)
        prompts = res.get_json()["result"]["prompts"]
        comparison = next(prompt for prompt in prompts if prompt["name"] == "compare_agreements")
        for argument in comparison["arguments"]:
            self.assertNotIn("SEC URL", argument["description"])

        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "prompts/get",
                "params": {
                    "name": "compare_agreements",
                    "arguments": {
                        "agreement_a": "deal-a",
                        "agreement_b": "deal-b",
                        "focus": "MAE",
                    },
                },
            },
        )
        self.assertEqual(res.status_code, 200)
        messages = res.get_json()["result"]["messages"]
        text = messages[0]["content"]["text"]
        self.assertIn("deal-a", text)
        self.assertIn("deal-b", text)
        self.assertIn("MAE", text)

    def test_research_prompts_follow_tool_contracts(self):
        def prompt(name: str, **arguments: str) -> str:
            response = self.client.post(
                "/mcp",
                headers={"Authorization": self._bearer()},
                json={
                    "jsonrpc": "2.0", "id": 1, "method": "prompts/get",
                    "params": {"name": name, "arguments": arguments},
                },
            )
            self.assertEqual(response.status_code, 200)
            return response.get_json()["result"]["messages"][0]["content"]["text"]

        with self.subTest(name="compare_agreements"):
            comparison = prompt("compare_agreements", agreement_a="a1", agreement_b="Company B")
            self.assertIn("pass the party name as `query`", comparison)
            self.assertIn("verify the returned `url`", comparison)
            self.assertIn("`get_agreement` with the confirmed `agreement_uuid`", comparison)
            self.assertIn("`extraction_status`", comparison)
            self.assertIn("`pandects_url`", comparison)

        with self.subTest(name="clause_family_survey"):
            survey = prompt("clause_family_survey", concept="disproportionate effects")
            self.assertIn("`labeled_agreement_count` is the denominator", survey)
            self.assertNotIn("get_clause_taxonomy", survey)
            self.assertIn("examples only", survey)
            self.assertIn("Exclude these hits from prevalence", survey)
            self.assertIn("`count_metadata.mode`", survey)
            self.assertIn("`total_count_is_approximate`", survey)
            self.assertIn("`total_agreement_count`", survey)
            self.assertIn("each `agreement_uuid` once per variant", survey)
            self.assertIn("all pages", survey)
            self.assertIn("withhold percentages", survey)
            self.assertIn("`pandects_url`", survey)

        with self.subTest(name="deal_trend_brief"):
            brief = prompt("deal_trend_brief", slice="2020 mergers")
            self.assertIn("`search_agreements`", brief)
            self.assertIn("`total_count`", brief)
            self.assertIn("`next_cursor`", brief)
            self.assertIn("sample size", brief)
            self.assertIn("multiple agreements", brief)
            self.assertIn("`pandects_url`", brief)

    def test_resources_list_and_read(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 1, "method": "resources/list"},
        )
        self.assertEqual(res.status_code, 200)
        uris = {resource["uri"] for resource in res.get_json()["result"]["resources"]}
        self.assertIn("pandects://capabilities", uris)

        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "resources/read",
                "params": {"uri": "pandects://capabilities"},
            },
        )
        self.assertEqual(res.status_code, 200)
        contents = res.get_json()["result"]["contents"]
        self.assertEqual(contents[0]["uri"], "pandects://capabilities")
        self.assertIn("application/json", contents[0]["mimeType"])

    def test_json_compatible_structure_normalizes_nested_temporal_and_decimal(self):
        from backend.mcp.tools.shared import _json_compatible_structure

        raw = {
            "results": [
                {
                    "filing_date": date(2020, 1, 1),
                    "price": Decimal("12.5"),
                    "at": datetime(2020, 1, 1, 12, 0, 0),
                }
            ],
            "nested": {"days": (date(2021, 6, 15),)},
        }
        normalized = cast(dict[str, object], _json_compatible_structure(raw))
        results = cast(list[dict[str, object]], normalized["results"])
        self.assertEqual(results[0]["filing_date"], "2020-01-01")
        self.assertEqual(results[0]["price"], 12.5)
        self.assertEqual(results[0]["at"], "2020-01-01T12:00:00")
        nested = cast(dict[str, object], normalized["nested"])
        self.assertEqual(cast(list[object], nested["days"])[0], "2021-06-15")

    def test_section_result_with_raw_date_only_validates_after_normalization(self):
        # Regression lock for the production search_sections crash: output-schema
        # validation runs on the in-memory result, so a raw `date` (as MariaDB
        # returns for filing_date) must be normalized before validation or every
        # non-empty response violates the advertised contract.
        from backend.mcp.tools.dispatch import _validate_output_against_schema
        from backend.mcp.tools.output_schemas import _section_result_schema
        from backend.mcp.tools.shared import _json_compatible_structure

        schema = _section_result_schema()
        raw_item: dict[str, object] = {
            "id": "00000000-0000-0000-0000-000000000003",
            "section_uuid": "00000000-0000-0000-0000-000000000003",
            "standard_id": ["2.1.1"],
            "verified": False,
            "filing_date": date(2020, 1, 1),
            "transaction_price_total": Decimal("28399583416"),
        }
        self.assertTrue(_validate_output_against_schema(schema, raw_item))
        normalized = _json_compatible_structure(raw_item)
        self.assertEqual(_validate_output_against_schema(schema, normalized), {})

    def test_search_sections_with_results_satisfies_output_contract(self):
        res = self._call_tool("search_sections", {"standard_id": ["2.1.1"]})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertNotIn("error", body)
        structured = body["result"]["structuredContent"]
        self.assertGreater(len(structured["results"]), 0)
        taxonomy_filters = structured["interpretation"]["taxonomy_filters"]
        self.assertIn("2.1.1", [entry["standard_id"] for entry in taxonomy_filters])
        self.assertNotIn("unrecognized_standard_ids", structured["interpretation"])

    def test_search_tools_stamp_the_serving_dump_by_default_and_honor_include_dump(self):
        client = McpClientHarness(self)
        client.list_tools()
        dump = {"hash": "a" * 64, "dump_ts": "2026-12-26_21-31-56"}
        for tool in ("search_sections", "search_agreements", "list_agreements"):
            with self.subTest(tool=tool):
                with patch("backend.services.dumps.fetch_latest_dump_version", return_value=dump):
                    self.assertEqual(client.call_tool(tool, {}).get("dump_version"), dump)
                    requested = client.call_tool(tool, {"include_dump": True})
                    self.assertEqual(requested.get("dump_version"), dump)
                    self.assertNotIn("dump_version", client.call_tool(tool, {"include_dump": False}))
                with patch("backend.services.dumps.fetch_latest_dump_version", return_value=None):
                    self.assertNotIn("dump_version", client.call_tool(tool, {"include_dump": True}))

    def test_taxonomy_searches_and_counts_follow_the_serving_release(self):
        self.enterContext(patch.dict(self.app.config, TTL_CACHE_IN_TESTS=True))
        marker = self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version"))

        def move_children(moved: bool) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(
                    "UPDATE taxonomy_l2 SET parent_id = :parent WHERE standard_id = '2.1'"
                ), {"parent": "1" if moved else "2"})
                if moved:
                    conn.execute(text(
                        "INSERT INTO tax_clause_taxonomy_l2 (standard_id, label, parent_id) "
                        "VALUES ('tax.moved', 'New group', 'tax')"
                    ))
                conn.execute(text(
                    "UPDATE tax_clause_taxonomy_l3 SET parent_id = :parent WHERE standard_id = 'tax_transfer'"
                ), {"parent": "tax.moved" if moved else "tax.1"})
                if not moved:
                    conn.execute(text("DELETE FROM tax_clause_taxonomy_l2 WHERE standard_id = 'tax.moved'"))

        def check(moved: bool) -> None:
            expected = 2 if moved else 0
            for tool in ("search_sections", "search_agreements", "list_agreements"):
                payload = self._call_tool(tool, {"standard_id": ["1"]}).get_json()["result"]["structuredContent"]
                self.assertEqual(len(payload["results"]), expected, tool)
            tax = self._call_tool("search_tax_clauses", {"tax_standard_id": ["tax.1"]})
            self.assertEqual(len(tax.get_json()["result"]["structuredContent"]["results"]), 0 if moved else 1)
            counts = self.client.get("/v1/taxonomy/counts").get_json()["counts"]
            self.assertEqual(counts.get("1", 0), expected)
            tree = self.client.get("/v1/taxonomy").get_json()
            self.assertEqual("MAE Carveouts" in tree["Deal Protection"]["children"], moved)

        marker.return_value = {"hash": "a" * 64, "dump_ts": "first"}
        check(False)
        move_children(True)
        self.addCleanup(move_children, False)
        marker.return_value = {"hash": "b" * 64, "dump_ts": "second"}
        check(True)
        # Two unstamped requests during a restore can see different data too.
        marker.return_value = None
        check(True)
        move_children(False)
        check(False)

    def test_unknown_standard_ids_do_not_disable_taxonomy_filters(self):
        for tool in ("search_sections", "search_agreements", "list_agreements"):
            for ids, expected in ((["invalid"], []), (["invalid", "2.1.1"], ["a1", "a2"])):
                with self.subTest(tool=tool, ids=ids):
                    body = self._call_tool(tool, {"standard_id": ids}).get_json()
                    payload = body["result"]["structuredContent"]
                    self.assertEqual(sorted(row["agreement_uuid"] for row in payload["results"]), expected)
                    interpretation = payload["interpretation"]
                    self.assertEqual(interpretation["unrecognized_standard_ids"], ["invalid"])
                    notes = " ".join(interpretation["notes"])
                    self.assertIn("unrecognized standard_id", notes)
                    self.assertNotIn("Ignored", notes)

    def test_agreement_and_taxonomy_filters_must_match_the_requested_section(self):
        for tool in ("search_sections", "search_agreements", "list_agreements"):
            for agreement, section, expected in (
                ("a1", "1", []),  # Only section 3 in a1 has this label.
                ("a1", "3", ["a1"]),
                ("a2", "3", []),  # Both agreements have this label.
            ):
                with self.subTest(tool=tool, agreement=agreement, section=section):
                    arguments = {
                        "agreement_uuid": agreement,
                        "section_uuid": f"00000000-0000-0000-0000-00000000000{section}",
                        "standard_id": ["2.1.1"],
                    }
                    body = self._call_tool(tool, arguments).get_json()["result"]["structuredContent"]
                    self.assertEqual([row["agreement_uuid"] for row in body["results"]], expected)
                    if tool != "list_agreements":
                        self.assertEqual(body["total_count"], len(expected))

    def test_blank_identifier_cannot_disable_a_filter(self):
        for tool in ("search_sections", "search_agreements", "list_agreements", "search_tax_clauses"):
            taxonomy = "tax_standard_id" if tool == "search_tax_clauses" else "standard_id"
            for field, value in (("agreement_uuid", ""), ("section_uuid", " "), (taxonomy, [""])):
                with self.subTest(tool=tool, field=field):
                    error = self._call_tool(tool, {field: value}).get_json()["error"]
                    self.assertEqual(error["code"], -32602)
                    self.assertIn(field, error["message"])

    def test_counsel_filters_reject_blank_names_but_allow_empty_lists(self):
        for tool in ("search_sections", "search_agreements", "list_agreements", "search_tax_clauses"):
            fields = ["target_counsel", "acquirer_counsel"]
            if tool in ("search_agreements", "list_agreements"):
                fields.append("any_counsel")
            with self.subTest(tool=tool, values=[]):
                response = self._call_tool(tool, {key: [] for key in fields})
                self.assertIn("result", response.get_json())
            for field in fields:
                for values in ([""], ["  "], ["Example LLP", ""]):
                    with self.subTest(tool=tool, field=field, values=values):
                        error = self._call_tool(tool, {field: values}).get_json()["error"]
                        self.assertEqual(error["code"], -32602)
                        self.assertIn(field, error["message"])

    def test_detail_tools_reject_blank_taxonomy_ids_including_mixed_lists(self):
        for tool, args, field in (
            ("list_agreement_sections", {"agreement_uuid": "a1"}, "standard_id"),
            ("list_agreement_sections_batch", {"agreement_uuids": ["a1"]}, "standard_id"),
            ("get_agreement_tax_clauses", {"agreement_uuid": "a1"}, "tax_standard_id"),
            ("get_section_tax_clauses", {"section_uuid": "00000000-0000-0000-0000-000000000001"}, "tax_standard_id"),
        ):
            for values in ([""], ["   "], ["tax_transfer" if field == "tax_standard_id" else "2.1", ""]):
                with self.subTest(tool=tool, values=values):
                    error = self._call_tool(tool, {**args, field: values}).get_json()["error"]
                    self.assertEqual(error["code"], -32602)
                    self.assertIn(field, error["message"])

    def test_blank_required_values_return_actionable_errors(self):
        for tool, field in (("suggest_clause_families", "concept"), ("get_agreement", "agreement_uuid")):
            with self.subTest(tool=tool):
                error = self._call_tool(tool, {field: " \n "}).get_json()["error"]
                self.assertEqual(error["code"], -32602)
                self.assertIn(field, error["message"])

    def test_search_agreements_rejects_listing_only_options(self):
        for field, value in (("cursor", "some-cursor"), ("include_xml", True)):
            with self.subTest(field=field):
                error = self._call_tool("search_agreements", {field: value}).get_json()["error"]
                self.assertEqual(error["code"], -32602)
                self.assertIn(field, error["message"])

    def test_filing_date_filters_require_real_dates(self):
        for tool in ("search_agreements", "list_agreements", "search_sections"):
            for field in ("filed_after", "filed_before"):
                with self.subTest(tool=tool, field=field):
                    error = self._call_tool(tool, {field: "2023-02-29"}).get_json()["error"]
                    self.assertEqual(error["code"], -32602)
                    self.assertIn(field, error["message"])
                    self.assertIn("result", self._call_tool(tool, {field: "2024-02-29"}).get_json())

    def test_search_agreements_echoes_taxonomy_filter_and_flags_unrecognized(self):
        valid = self._call_tool("search_agreements", {"standard_id": ["2.1.1"]})
        self.assertEqual(valid.status_code, 200)
        valid_interp = valid.get_json()["result"]["structuredContent"]["interpretation"]
        self.assertEqual(
            [entry["standard_id"] for entry in valid_interp["taxonomy_filters"]],
            ["2.1.1"],
        )
        self.assertNotIn("unrecognized_standard_ids", valid_interp)

        bogus = self._call_tool("search_agreements", {"standard_id": ["bogus-id"]})
        self.assertEqual(bogus.status_code, 200)
        bogus_interp = bogus.get_json()["result"]["structuredContent"]["interpretation"]
        self.assertEqual(bogus_interp["unrecognized_standard_ids"], ["bogus-id"])

    def test_tool_call_returns_jsonrpc_result_contract(self):
        client = self.app.test_client()
        with self.assertLogs("backend.mcp.routes", level="INFO") as log_context:
            res = client.post(
                "/mcp",
                headers={"Authorization": self._bearer()},
                json={
                    "jsonrpc": "2.0",
                    "id": 77,
                    "method": "tools/call",
                    "params": {"name": "search_agreements", "arguments": {"query": "Target"}},
                },
            )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["jsonrpc"], "2.0")
        self.assertEqual(body["id"], 77)
        self.assertIn("result", body)
        self.assertEqual(body["result"]["content"][0]["type"], "text")
        self.assertIsInstance(body["result"]["content"][0]["text"], str)
        structured = body["result"]["structuredContent"]
        self.assertEqual(structured["results"][0]["agreement_uuid"], "a1")
        # Content-only clients (e.g. the Anthropic API MCP connector) never show
        # structuredContent to the model, so the data is mirrored as JSON text.
        self.assertEqual(len(body["result"]["content"]), 2)
        self.assertEqual(json.loads(body["result"]["content"][1]["text"]), structured)
        self.assertTrue(any("mcp_tool_call" in line for line in log_context.output))

    def test_oversized_result_is_not_mirrored_into_content(self):
        # Full-text XML pages reach tens of MB; a second copy in content would raise
        # peak memory on the 1 GB serving VM, so the mirror is replaced by a note.
        from backend.mcp.routes import helpers
        from backend.mcp.tools.dispatch import McpToolResult

        big = McpToolResult(text="Returned 1 agreement(s).", structured_content={"xml": "x" * 300_000})
        payload = helpers._tool_call_result(big, tool_name="list_agreements")
        content = cast(list[dict[str, str]], payload["content"])
        self.assertIn("too large to repeat", content[1]["text"])
        self.assertLess(len(content[1]["text"]), 1000)
        self.assertIs(payload["structuredContent"], big.structured_content)
        for tool, advice, unfit in (
            ("list_agreements", "a smaller page_size or fewer fields or no include_xml", "get_section_snippet"),
            ("get_agreement", "no include_xml", "page_size"),
            ("get_sections_batch", "fewer section_uuids or a smaller max_xml_chars", "include_xml"),
            ("get_section", "Use get_section_snippet", "page_size"),
            ("list_filter_options", "search_agreements(query=...)", "include_xml"),
            ("get_naics_catalog", "structuredContent.", "Narrow"),
        ):
            with self.subTest(tool=tool):
                note = cast(list[dict[str, str]], helpers._tool_call_result(big, tool_name=tool)["content"])[1]["text"]
                self.assertIn(advice, note)
                self.assertNotIn(unfit, note)

        small = McpToolResult(text="ok", structured_content={"a": "é"})
        small_content = cast(list[dict[str, str]], helpers._tool_call_result(small, tool_name="list_agreements")["content"])
        self.assertEqual(small_content[1]["text"], '{"a":"é"}')

    def test_output_contract_violation_returns_jsonrpc_server_error(self):
        import backend.mcp.tools as tools_module

        client = self.app.test_client()
        with patch(
            "backend.mcp.routes.call_tool",
            side_effect=tools_module.McpOutputValidationError({"structuredContent.page": "Missing required field."}),
        ):
            res = client.post(
                "/mcp",
                headers={"Authorization": self._bearer()},
                json={
                    "jsonrpc": "2.0",
                    "id": 79,
                    "method": "tools/call",
                    "params": {"name": "search_agreements", "arguments": {"query": "Target"}},
                },
            )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["jsonrpc"], "2.0")
        self.assertEqual(body["id"], 79)
        self.assertEqual(body["error"]["code"], -32603)
        self.assertEqual(body["error"]["message"], "Tool result violated the advertised output contract.")
        self.assertIn("structuredContent.page", body["error"]["data"])

    def test_invalid_tool_arguments_return_jsonrpc_error_contract(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={
                "jsonrpc": "2.0",
                "id": 78,
                "method": "tools/call",
                "params": {"name": "search_sections", "arguments": {"target_counsels": ["Wachtell"]}},
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["jsonrpc"], "2.0")
        self.assertEqual(body["id"], 78)
        self.assertEqual(body["error"]["code"], -32602)
        # The field-scoped detail must ride in the top-level message (not just data),
        # because many MCP clients surface only message. Lets an agent self-correct.
        self.assertTrue(body["error"]["message"].startswith("Invalid tool arguments:"))
        self.assertIn("target_counsels", body["error"]["message"])
        self.assertIn("target_counsels", body["error"]["data"])

    def test_invalid_pe_filters_are_rejected_on_every_filter_tool(self):
        for tool in ("search_sections", "search_agreements", "list_agreements", "search_tax_clauses"):
            for field in ("target_pe", "acquirer_pe"):
                with self.subTest(tool=tool, field=field):
                    body = self._call_tool(tool, {field: ["yes"]}).get_json()
                    self.assertIn("error", body)
                    self.assertEqual(body["error"]["code"], -32602)
                    self.assertIn(field, body["error"]["message"])
                    self.assertIn("true, false", body["error"]["message"])

    def test_pe_filters_exclude_unknown_values_in_rest_and_mcp(self):
        def set_flags(value: int | None) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                for table in ("agreements", "latest_sections_search"):
                    conn.execute(text(
                        f"UPDATE {table} SET target_pe = :flag, acquirer_pe = :flag WHERE agreement_uuid = 'a1'"
                    ), {"flag": value})

        self.addCleanup(set_flags, 0)
        set_flags(None)
        for tool, path in (
            ("search_agreements", "/v1/search/agreements"),
            ("list_agreements", "/v1/agreements"),
            ("search_sections", "/v1/sections"),
            ("search_tax_clauses", "/v1/tax-clauses"),
        ):
            base = {"agreement_uuid": "a1"}
            self.assertTrue(self.client.get(path, query_string=base).get_json()["results"])
            self.assertTrue(self._call_tool(tool, base).get_json()["result"]["structuredContent"]["results"])
            for field in ("target_pe", "acquirer_pe"):
                for value in ("true", "false"):
                    with self.subTest(tool=tool, field=field, value=value):
                        rest = self.client.get(path, query_string={**base, field: value})
                        mcp = self._call_tool(tool, {**base, field: [value]})
                        self.assertEqual(rest.get_json()["results"], [])
                        self.assertEqual(mcp.get_json()["result"]["structuredContent"]["results"], [])

    def test_unknown_price_bucket_is_an_invalid_argument_on_every_filter_tool(self):
        for tool_name in ("search_sections", "search_agreements", "list_agreements", "search_tax_clauses"):
            with self.subTest(tool=tool_name):
                res = self._call_tool(tool_name, {"transaction_price_total": ["1B - 5B"]})
                self.assertEqual(res.status_code, 200)
                error = res.get_json()["error"]
                self.assertEqual(error["code"], -32602)
                self.assertIn("transaction_price_total", error["message"])
                self.assertIn("'1B - 5B'", error["message"])
                self.assertIn("Valid values: 0 - 100M, 100M - 250M", error["message"])
                self.assertIn("transaction_price_total", error["data"])

    def test_search_sections_rejects_legacy_query_parameter(self):
        # Agreement-name discovery uses `query`; literal section search deliberately
        # uses the unambiguous `text_query` name.
        res = self._call_tool("search_sections", {"query": "termination fee"})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["error"]["code"], -32602)
        self.assertIn("query", body["error"]["data"])

    def test_search_sections_rejects_invalid_prefix_syntax_as_invalid_arguments(self):
        res = self._call_tool(
            "search_sections",
            {"text_query": "sand*bag", "text_match_mode": "all_terms"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["error"]["code"], -32602)
        self.assertIn("trailing", body["error"]["message"])

    def test_tools_list_advertises_structured_counsel_filters(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        self.assertEqual(res.status_code, 200)
        tools = {
            tool["name"]: tool["inputSchema"]
            for tool in res.get_json()["result"]["tools"]
        }
        for schema in tools.values():
            self.assertEqual(schema["type"], "object")
            self.assertFalse(schema["additionalProperties"])

        search_agreements_schema = tools["search_agreements"]
        self.assertIn("target_counsel", search_agreements_schema["properties"])
        self.assertIn("acquirer_counsel", search_agreements_schema["properties"])
        self.assertEqual(
            search_agreements_schema["properties"]["sort_by"]["enum"],
            ["year", "target", "acquirer", "value"],
        )
        self.assertIn(
            "100M - 250M",
            search_agreements_schema["properties"]["transaction_price_total"]["items"]["enum"],
        )
        # _search_agreements pages by `page` and never returns XML.
        self.assertNotIn("cursor", search_agreements_schema["properties"])
        self.assertNotIn("include_xml", search_agreements_schema["properties"])
        search_agreements_tool = next(tool for tool in res.get_json()["result"]["tools"] if tool["name"] == "search_agreements")
        self.assertIn("outputSchema", search_agreements_tool)
        self.assertIn("returned_count", search_agreements_tool["outputSchema"]["properties"])
        self.assertIn("count_metadata", search_agreements_tool["outputSchema"]["properties"])
        self.assertIn("interpretation", search_agreements_tool["outputSchema"]["properties"])
        self.assertEqual(search_agreements_tool["_meta"]["pandects/pagination"], "page")
        self.assertIn("agreements:search", search_agreements_tool["_meta"]["pandects/requiredScopes"])

        search_sections_schema = tools["search_sections"]
        self.assertIn("target_counsel", search_sections_schema["properties"])
        self.assertIn("acquirer_counsel", search_sections_schema["properties"])
        self.assertIn("text_query", search_sections_schema["properties"])
        self.assertEqual(search_sections_schema["properties"]["text_query"]["maxLength"], 256)
        self.assertEqual(
            search_sections_schema["properties"]["text_match_mode"]["enum"],
            ["phrase", "all_terms", "any_terms"],
        )
        self.assertEqual(search_sections_schema["properties"]["count_mode"]["enum"], ["auto", "exact"])
        self.assertNotIn("target_counsels", search_sections_schema["properties"])
        self.assertNotIn("acquirer_counsels", search_sections_schema["properties"])
        self.assertIn("deal_type", search_sections_schema["properties"]["metadata"]["items"]["enum"])
        self.assertEqual(search_sections_schema["properties"]["sort_direction"]["enum"], ["asc", "desc"])
        search_sections_output = next(
            tool for tool in res.get_json()["result"]["tools"] if tool["name"] == "search_sections"
        )["outputSchema"]["properties"]
        self.assertIn("count_metadata", search_sections_output)
        self.assertIn("total_agreement_count", search_sections_output)

        list_agreements_schema = tools["list_agreements"]
        self.assertIn("target_counsel", list_agreements_schema["properties"])
        self.assertIn("acquirer_counsel", list_agreements_schema["properties"])

        list_filter_options_schema = tools["list_filter_options"]
        self.assertIn("deal_types", list_filter_options_schema["properties"]["fields"]["items"]["enum"])
        self.assertIn("transaction_price_totals", list_filter_options_schema["properties"]["fields"]["items"]["enum"])

        concept_schema = tools["suggest_clause_families"]
        self.assertEqual(concept_schema["properties"]["taxonomy"]["enum"], ["clauses", "tax_clauses"])

        snippet_schema = tools["get_section_snippet"]
        self.assertIn("focus_terms", snippet_schema["properties"])

        capabilities_schema = tools["get_server_capabilities"]
        self.assertIn("sections", capabilities_schema["properties"])

        metrics_schema = tools["get_server_metrics"]
        self.assertEqual(metrics_schema["properties"], {})

        agreement_tax_schema = tools["get_agreement_tax_clauses"]
        self.assertEqual(agreement_tax_schema["required"], ["agreement_uuid"])
        self.assertNotIn("focus_section_uuid", agreement_tax_schema["properties"])

    def test_end_to_end_jsonrpc_workflow_from_initialize_to_retrieval(self):
        client = self.app.test_client()
        init_res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 90, "method": "initialize"},
        )
        self.assertEqual(init_res.status_code, 200)
        self.assertEqual(init_res.get_json()["result"]["serverInfo"]["name"], "pandects-mcp")

        tools_res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 91, "method": "tools/list"},
        )
        self.assertEqual(tools_res.status_code, 200)
        tool_names = [tool["name"] for tool in tools_res.get_json()["result"]["tools"]]
        self.assertIn("list_filter_options", tool_names)
        self.assertIn("search_agreements", tool_names)
        self.assertIn("get_server_metrics", tool_names)
        self.assertIn("get_server_capabilities", tool_names)

        filter_res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={
                "jsonrpc": "2.0",
                "id": 92,
                "method": "tools/call",
                "params": {"name": "list_filter_options", "arguments": {"fields": ["target_counsels"]}},
            },
        )
        self.assertEqual(filter_res.status_code, 200)
        filter_body = filter_res.get_json()["result"]["structuredContent"]
        retrieval_param = filter_body["retrieval_parameter_map"]["target_counsels"]
        canonical_name = "Wachtell, Lipton, Rosen & Katz"
        self.assertIn(canonical_name, filter_body["target_counsels"])

        search_res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={
                "jsonrpc": "2.0",
                "id": 93,
                "method": "tools/call",
                "params": {
                    "name": "search_agreements",
                    "arguments": {retrieval_param: [canonical_name]},
                },
            },
        )
        self.assertEqual(search_res.status_code, 200)
        search_body = search_res.get_json()["result"]["structuredContent"]
        agreement_uuid = search_body["results"][0]["agreement_uuid"]
        self.assertEqual(agreement_uuid, "a1")

        agreement_res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer(scope="agreements:read")},
            json={
                "jsonrpc": "2.0",
                "id": 94,
                "method": "tools/call",
                "params": {"name": "get_agreement", "arguments": {"agreement_uuid": agreement_uuid}},
            },
        )
        self.assertEqual(agreement_res.status_code, 200)
        agreement_body = agreement_res.get_json()["result"]["structuredContent"]
        self.assertEqual(agreement_body["target"], "Target A")

    def test_search_agreements_matches_rest_within_year_and_on_tied_filing_dates(self):
        def set_filing_date(value: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text("UPDATE agreements SET filing_date = :value WHERE agreement_uuid = 'a1'"),
                    {"value": value},
                )

        self.addCleanup(set_filing_date, "2020-01-01")
        client = self.app.test_client()
        for day in ("2021-02-01", "2021-06-15", "2021-12-31"):
            set_filing_date(day)
            for direction in ("asc", "desc"):
                with self.subTest(day=day, direction=direction):
                    params = {"year": 2021, "sort_direction": direction}
                    rows = client.get("/v1/search/agreements", query_string=params).get_json()["results"]
                    self.assertEqual(len(rows), 2)
                    for page, row in enumerate(rows, 1):
                        args = {"year": [2021], "sort_dir": direction, "page": page, "page_size": 1}
                        body = self._call_tool("search_agreements", args).get_json()
                        result = body["result"]["structuredContent"]
                        self.assertEqual(result["results"][0]["agreement_uuid"], row["agreement_uuid"])

    def test_a_long_query_is_cut_in_the_note(self):
        for filler in ("Zzyzx ", "Target A "):
            payload = self._call_tool("search_agreements", {"query": filler * 100}).get_json()["result"]["structuredContent"]
            for note in payload["interpretation"]["notes"]:
                self.assertLess(len(note), 500)
        self.assertIn("Zzyzx Zzyzx", self._call_tool(
            "search_agreements", {"query": "Zzyzx Zzyzx"}
        ).get_json()["result"]["structuredContent"]["interpretation"]["notes"][0])

    def _restore_company_names(self) -> None:
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text("UPDATE agreements SET target = 'Target A', acquirer = 'Acquirer A' WHERE agreement_uuid = 'a1'"))
            conn.execute(
                text(
                    "DELETE FROM agreement_filter_option_summary WHERE field_name IN ('targets', 'acquirers') "
                    "AND option_value NOT IN ('Target A', 'Target B', 'Acquirer A')"
                )
            )

    def test_search_agreements_matches_literal_company_prefixes(self):
        def set_target(target: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text("UPDATE agreements SET target = :target WHERE agreement_uuid = 'a1'"),
                    {"target": target},
                )
                conn.execute(
                    text("INSERT INTO agreement_filter_option_summary VALUES ('targets', :target, 1)"),
                    {"target": target},
                )

        self.addCleanup(self._restore_company_names)
        set_target("3% Corporation")
        for query, expected in (
            ("3", ["a1"]), ("3%", ["a1"]), ("%", []), ("_", []), ("2021", ["a2"]),
        ):
            with self.subTest(query=query):
                body = self._call_tool("search_agreements", {"query": query}).get_json()
                result = body["result"]["structuredContent"]
                self.assertEqual(result["total_count"], len(expected))
                self.assertEqual([row["agreement_uuid"] for row in result["results"]], expected)
                heuristics = result["interpretation"]["heuristics_used"]
                self.assertEqual(heuristics, [] if query == "2021" else ["prefix_name_match"])

    def test_search_agreements_query_matches_the_start_of_any_word_in_a_name(self):
        def set_names(target: str, acquirer: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text("UPDATE agreements SET target = :target, acquirer = :acquirer WHERE agreement_uuid = 'a1'"),
                    {"target": target, "acquirer": acquirer},
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_filter_option_summary VALUES "
                        "('targets', :target, 1), ('acquirers', :acquirer, 1)"
                    ),
                    {"target": target, "acquirer": acquirer},
                )

        def search(arguments: dict[str, object]) -> dict[str, Any]:
            return self._call_tool("search_agreements", arguments).get_json()["result"]["structuredContent"]

        self.addCleanup(self._restore_company_names)
        for acquirer, queries in {
            "The Kroger Co.": ("Kroger", "The Kroger Company"),
            "Silver Lake Partners L.P.; TPG Capital, L.P.": ("TPG", "tpg capital"),
        }.items():
            set_names("Target A", acquirer)
            for query in queries:
                with self.subTest(acquirer=acquirer, query=query):
                    payload = search({"query": query})
                    self.assertEqual([row["agreement_uuid"] for row in payload["results"]], ["a1"])
                    self.assertIn("a word starts with", payload["interpretation"]["notes"][0])
        # The middle of a word is no match, and a legal form alone matches only the start of a name.
        for query in ("rade", "Corp", "Corporation"):
            with self.subTest(query=query):
                self.assertEqual(search({"query": query})["total_count"], 0)
        set_names("Corporate Express, Inc.", "E*TRADE Financial Corp.")
        self.assertEqual(search({"query": "Corp"})["total_count"], 1)

        missing = search({"query": "Zzyzx"})["interpretation"]["notes"]
        self.assertEqual(len(missing), 1)
        self.assertIn("does not prove", missing[0])
        filtered = search({"query": "Express", "year": [1999]})["interpretation"]["notes"]
        self.assertIn("finds 1 company name(s)", filtered[0])
        self.assertIn("with query alone", filtered[0])
        unknown = search({"target": ["Express"]})["interpretation"]["notes"]
        self.assertIn("the start of any word", unknown[0])

    def test_a_query_that_matches_many_names_says_so(self):
        from backend.mcp.tools.payloads import company_query_note

        self.assertNotIn("longer query", company_query_note("Kroger", name_count=100, total_count=120))
        self.assertIn("longer query", company_query_note("S", name_count=101, total_count=120))

    def test_counsel_catalog_omits_a_firm_on_no_served_agreement(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO counsel (counsel_id, canonical_name, canonical_name_normalized) "
                    "VALUES (99, 'Wachtell Folded Spelling', 'wachtell folded spelling')"
                )
            )
        body = self._call_tool("get_counsel_catalog", {"query": "Wachtell"}).get_json()
        names = [row["canonical_name"] for row in body["result"]["structuredContent"]["counsel"]]
        self.assertEqual(names, ["Wachtell, Lipton, Rosen & Katz"])

    def test_counsel_query_finds_the_usual_forms_of_a_firm_name(self):
        firms = {
            "Paul, Weiss, Rifkind, Wharton & Garrison": ("Paul Weiss", "paul, weiss", "PAUL WEISS LLP", "Rifkind Wharton"),
            "Latham & Watkins": ("Latham and Watkins", "Latham & Watkins LLP", "Latham Watkins", "Lath", "Latham & Watkins L.L.P."),
            "O’Melveny & Myers": ("O'Melveny", "O’Melveny", "OMelveny and Myers"),
            "Gómez-Acebo & Pombo": ("Gomez Acebo", "Gómez-Acebo"),
            "Stearns Weaver, P.A.": ("Stearns Weaver PA", "Stearns Weaver"),
            "Davis Cooper": ("Davis C",),
            "S&C Counsel": ("S&C", "s and c"),
        }

        def insert_or_delete(delete: bool) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                for index, name in enumerate(firms):
                    conn.execute(
                        text("DELETE FROM counsel WHERE counsel_id = :id" if delete else
                             "INSERT INTO counsel (counsel_id, canonical_name, canonical_name_normalized) VALUES (:id, :name, :name)"),
                        {"id": 900 + index} if delete else {"id": 900 + index, "name": name},
                    )
                    # The catalog lists only firms on a served agreement.
                    conn.execute(
                        text("DELETE FROM agreement_counsel WHERE counsel_id = :id" if delete else
                             "INSERT INTO agreement_counsel (agreement_uuid, side, position, raw_name, counsel_id) "
                             "VALUES ('a1', 'target', :id, :name, :id)"),
                        {"id": 900 + index} if delete else {"id": 900 + index, "name": name},
                    )

        insert_or_delete(False)
        self.addCleanup(insert_or_delete, True)
        for name, queries in firms.items():
            for query in queries:
                with self.subTest(query=query):
                    payload = self._call_tool("get_counsel_catalog", {"query": query}).get_json()["result"]["structuredContent"]
                    self.assertEqual([row["canonical_name"] for row in payload["counsel"]], [name])
                    self.assertNotIn("interpretation", payload)
        limited = self._call_tool("get_counsel_catalog", {"query": "&", "limit": 2}).get_json()["result"]
        self.assertEqual(len(limited["structuredContent"]["counsel"]), 2)
        empty = self._call_tool("get_counsel_catalog", {"query": "Weiss Paul"}).get_json()["result"]["structuredContent"]
        self.assertEqual(empty["counsel"], [])
        self.assertIn("one distinctive word", empty["interpretation"]["notes"][0])

    def test_a_legal_form_alone_is_no_firm_name(self):
        for query in ("LLP", "L.L.P.", "llc"):
            with self.subTest(query=query):
                body = self._call_tool("get_counsel_catalog", {"query": query}).get_json()["result"]["structuredContent"]
                self.assertEqual(body["counsel"], [])
                self.assertIn("is a legal form, not the name of a law firm", body["interpretation"]["notes"][0])
        # "PC" is also in the name of a firm, which stays in the answer.
        def set_name(name: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text("UPDATE counsel SET canonical_name = :name WHERE counsel_id = 2"), {"name": name})

        self.addCleanup(set_name, "Skadden, Arps, Slate, Meagher & Flom LLP")
        set_name("Upcott Partners")
        body = self._call_tool("get_counsel_catalog", {"query": "PC"}).get_json()["result"]["structuredContent"]
        self.assertEqual([row["canonical_name"] for row in body["counsel"]], ["Upcott Partners"])
        self.assertIn("only have these letters", body["interpretation"]["notes"][0])

    def test_a_search_names_a_firm_that_no_served_agreement_has(self):
        def run(statement: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(statement))

        self.addCleanup(run, "DELETE FROM counsel WHERE counsel_id = 950")
        run("INSERT INTO counsel (counsel_id, canonical_name, canonical_name_normalized) VALUES (950, 'Old Firm', 'old firm')")
        scope = "agreements:search sections:search agreements:read"
        for tool in ("search_agreements", "list_agreements", "search_sections", "search_tax_clauses"):
            with self.subTest(tool=tool):
                payload = self._call_tool(tool, {"target_counsel": ["Old Firm"]}, scope=scope).get_json()["result"]["structuredContent"]
                self.assertIn('Unknown target_counsel value, so it matches nothing: "Old Firm"', " ".join(payload["interpretation"]["notes"]))

    def test_counsel_query_is_a_literal_substring(self):
        for query in ("%", "_"):
            with self.subTest(query=query):
                body = self._call_tool("get_counsel_catalog", {"query": query}).get_json()
                self.assertEqual(body["result"]["structuredContent"]["counsel"], [])

    def test_search_agreements_tool(self):
        res = self._call_tool("search_agreements", {"query": "Target"})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["page"], 1)
        self.assertEqual(payload["returned_count"], 1)
        self.assertEqual(payload["results"][0]["agreement_uuid"], "a1")
        self.assertEqual(payload["count_metadata"]["mode"], "exact")
        self.assertEqual(payload["count_metadata"]["method"], "query_count")
        self.assertEqual(payload["interpretation"]["heuristics_used"], ["prefix_name_match"])

    def test_search_agreements_interpretation_marks_exact_filters(self):
        res = self._call_tool(
            "search_agreements",
            {"target_counsel": ["Wachtell, Lipton, Rosen & Katz"]},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        applied_filters = payload["interpretation"]["applied_filters"]
        self.assertIn(
            {
                "field": "target_counsel",
                "representation": "first_class_agreement_field",
                "match_kind": "exact_metadata_filter",
            },
            applied_filters,
        )

    def test_search_agreements_supports_counsel_filters(self):
        res = self._call_tool(
            "search_agreements",
            {"target_counsel": ["Wachtell, Lipton, Rosen & Katz"]},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["returned_count"], 1)
        self.assertEqual(payload["results"][0]["agreement_uuid"], "a1")

    def test_get_section_tool(self):
        res = self._call_tool(
            "get_section",
            {"section_uuid": "00000000-0000-0000-0000-000000000001"},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["agreement_uuid"], "a1")
        self.assertEqual(payload["standard_id"], ["s1"])

    def test_list_agreement_sections_tool(self):
        res = self._call_tool("list_agreement_sections", {"agreement_uuid": "a1"})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["agreement_uuid"], "a1")
        self.assertEqual(payload["returned_count"], 3)
        self.assertEqual(payload["results"][0]["section_uuid"], "00000000-0000-0000-0000-000000000001")
        # `id` duplicated section_uuid verbatim, as it did in search_sections and
        # search_tax_clauses before those were stripped.
        self.assertNotIn("id", payload["results"][0])

    def test_batch_sections_match_document_order_when_positions_tie(self):
        # All three fixture sections have the same article and section positions.
        for direction in ("asc", "desc"):
            with self.subTest(direction=direction):
                single = self._call_tool("list_agreement_sections", {
                    "agreement_uuid": "a1", "page_size": 2, "sort_direction": direction,
                }).get_json()["result"]["structuredContent"]
                batch = self._call_tool("list_agreement_sections_batch", {
                    "agreement_uuids": ["a1", "a2"], "max_sections_per_agreement": 2,
                    "sort_direction": direction,
                }).get_json()["result"]["structuredContent"]
                self.assertEqual(batch["results"][0]["sections"], single["results"])

    def test_outline_filter_follows_current_labels_when_search_index_lags(self):
        def relabel(label: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(
                    "UPDATE sections SET section_standard_id = :labels "
                    "WHERE section_uuid = '00000000-0000-0000-0000-000000000001'"
                ), {"labels": json.dumps([label])})

        self.addCleanup(relabel, "s1")
        relabel("s2")
        for standard_ids, expected in ((["s1"], 0), (["s2"], 2), ([], 3)):
            args = {"standard_id": standard_ids, "include_standard_ids": False}
            with self.subTest(standard_id=standard_ids, tool="single"):
                single = self._call_tool("list_agreement_sections", {
                    **args, "agreement_uuid": "a1", "page": 2, "page_size": 1,
                }).get_json()["result"]["structuredContent"]
                self.assertEqual(single["total_count"], expected)
                self.assertEqual(single["total_agreement_sections"], 3)
                self.assertEqual(single["returned_count"], int(expected > 1))
                if expected:
                    self.assertTrue(single["results"][0]["section_uuid"].endswith("002"))
                    self.assertNotIn("standard_id", single["results"][0])
            with self.subTest(standard_id=standard_ids, tool="batch"):
                batch = self._call_tool("list_agreement_sections_batch", {
                    **args, "agreement_uuids": ["a1"], "max_sections_per_agreement": 1,
                }).get_json()["result"]["structuredContent"]["results"][0]
                self.assertEqual(batch["matched_section_count"], expected)
                self.assertEqual(batch["total_agreement_sections"], 3)
                self.assertEqual(batch["sections_truncated"], expected > 1)
                if expected:
                    self.assertTrue(batch["sections"][0]["section_uuid"].endswith("001"))
                    self.assertNotIn("standard_id", batch["sections"][0])

    def test_section_lists_and_counts_skip_stale_versions(self):
        def update_version(version: int) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(
                    "UPDATE sections SET xml_version = :version "
                    "WHERE section_uuid = '00000000-0000-0000-0000-000000000003'"
                ), {"version": version})

        self.addCleanup(update_version, 1)
        update_version(2)
        for tool in ("list_agreements", "search_agreements"):
            with self.subTest(tool=tool):
                payload = self._call_tool(tool, {"agreement_uuid": "a1"}).get_json()["result"]["structuredContent"]
                self.assertEqual(payload["results"][0]["section_count"], 2)

        for sort_by in ("section_title", "document_order"):
            options = {"standard_id": ["2.1"], "sort_by": sort_by}
            with self.subTest(tool="single", sort_by=sort_by):
                single = self._call_tool("list_agreement_sections", {
                    **options, "agreement_uuid": "a1",
                }).get_json()["result"]["structuredContent"]
                self.assertEqual(single["total_agreement_sections"], 2)
                self.assertEqual(single["total_count"], 0)
                self.assertEqual(single["results"], [])
            with self.subTest(tool="batch", sort_by=sort_by):
                batch = self._call_tool("list_agreement_sections_batch", {
                    **options, "agreement_uuids": ["a1", "a2"],
                }).get_json()["result"]["structuredContent"]
                self.assertEqual(batch["results"][0]["total_agreement_sections"], 2)
                self.assertEqual(batch["results"][0]["sections"], [])
                self.assertEqual(batch["results"][1]["matched_section_count"], 1)

    def test_agreement_taxonomy_search_rejects_only_pages_with_unserved_matches(self):
        # Keep two current sections in a1. Only its superseded section matches 2.1.
        def set_latest(version: int) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(
                    "UPDATE xml SET latest = :latest WHERE agreement_uuid = 'a1' AND version = 1"
                ), {"latest": int(version == 1)})
                if version == 2:
                    conn.execute(text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                        "VALUES ('a1', '<document/>', 2, 'verified', 1)"
                    ))
                else:
                    conn.execute(text("DELETE FROM xml WHERE agreement_uuid = 'a1' AND version = 2"))
                conn.execute(text(
                    "UPDATE sections SET xml_version = :version WHERE agreement_uuid = 'a1' "
                    "AND section_uuid != '00000000-0000-0000-0000-000000000003'"
                ), {"version": version})

        self.addCleanup(set_latest, 1)
        set_latest(2)
        for tool in ("list_agreements", "search_agreements"):
            with self.subTest(tool=tool):
                args = {"standard_id": ["2.1"], "page_size": 1, "sort_by": "year", "sort_dir": "desc"}
                first = self._call_tool(tool, args).get_json()["result"]["structuredContent"]
                self.assertEqual([row["agreement_uuid"] for row in first["results"]], ["a2"])
                self.assertTrue(first["has_next"])
                next_args = {"cursor": first["next_cursor"]} if tool == "list_agreements" else {"page": first["next_num"]}
                second = self._call_tool(tool, {**args, **next_args}).get_json()
                self.assertNotIn("result", second)
                self.assertEqual(second["error"]["code"], -32004)
                self.assertEqual(second["error"]["data"]["status_code"], 503)
                self.assertTrue(second["error"]["data"]["retryable"])

                # A current match is enough when the request accepts either label.
                mixed = {"agreement_uuid": "a1", "standard_id": ["2.1", "s1"]}
                current = self._call_tool(tool, mixed).get_json()["result"]["structuredContent"]
                self.assertEqual(current["results"][0]["section_count"], 2)
                scoped = {**mixed, "section_uuid": "00000000-0000-0000-0000-000000000003"}
                self.assertEqual(self._call_tool(tool, scoped).get_json()["error"]["code"], -32004)

    def test_agreement_label_must_match_the_indexed_parent(self):
        def set_index_parent(parent: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(
                    "UPDATE latest_sections_search SET agreement_uuid = :parent "
                    "WHERE section_uuid = '00000000-0000-0000-0000-000000000001'"
                ), {"parent": parent})

        self.addCleanup(set_index_parent, "a1")
        set_index_parent("a2")
        for tool in ("search_agreements", "list_agreements"):
            with self.subTest(tool=tool):
                body = self._call_tool(tool, {"standard_id": ["s1"], "agreement_uuid": "a1"}).get_json()
                self.assertNotIn("result", body)
                self.assertEqual(body["error"]["code"], -32004)
                self.assertTrue(body["error"]["data"]["retryable"])

    def test_section_lists_skip_unavailable_agreements(self):
        def update(sql: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(sql))

        self.addCleanup(update, "UPDATE xml SET status = 'verified' WHERE agreement_uuid = 'a1'")
        self.addCleanup(update, "UPDATE agreements SET gated = 0, verified = 1 WHERE agreement_uuid = 'a1'")
        for state in ("pending", "gated"):
            if state == "pending":
                update("UPDATE xml SET status = NULL WHERE agreement_uuid = 'a1'")
            else:
                update("UPDATE xml SET status = 'verified' WHERE agreement_uuid = 'a1'")
                update("UPDATE agreements SET gated = 1, verified = 0 WHERE agreement_uuid = 'a1'")
            with self.subTest(tool="single", state=state):
                body = self._call_tool("list_agreement_sections", {"agreement_uuid": "a1"}).get_json()
                self.assertIn("error", body)
                self.assertEqual(body["error"]["code"], -32002)
            with self.subTest(tool="batch", state=state):
                batch = self._call_tool("list_agreement_sections_batch", {
                    "agreement_uuids": ["a1", "a2"],
                }).get_json()["result"]["structuredContent"]
                self.assertEqual([row["agreement_uuid"] for row in batch["results"]], ["a2"])
                self.assertEqual(batch["unresolved_agreement_uuids"], ["a1"])

    def test_section_lists_resolve_served_agreements_with_no_sections(self):
        def set_latest(latest: int) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text("UPDATE xml SET latest = :latest WHERE agreement_uuid = 'a3'"), {"latest": latest})

        self.addCleanup(set_latest, 0)
        set_latest(1)
        client = McpClientHarness(self, scope="sections:search")
        client.list_tools()
        single = client.call_tool("list_agreement_sections", {"agreement_uuid": "a3", "page_size": 1})
        self.assertEqual(single["results"], [])
        self.assertEqual(single["total_agreement_sections"], 0)
        self.assertEqual(single["returned_count"], 0)
        self.assertEqual(single["total_count"], 0)
        self.assertEqual(single["total_pages"], 0)
        self.assertFalse(single["has_next"])
        self.assertFalse(single["has_prev"])

        batch = client.call_tool("list_agreement_sections_batch", {
            "agreement_uuids": ["a3", "a4", "a1", "missing"], "standard_id": ["s1"],
        })
        self.assertEqual(batch["unresolved_agreement_uuids"], ["a4", "missing"])
        self.assertEqual(batch["returned_agreement_count"], 2)
        self.assertEqual(batch["total_section_count"], 1)
        empty, populated = cast(list[dict[str, object]], batch["results"])
        self.assertEqual(empty, {
            "agreement_uuid": "a3", "pandects_url": "http://localhost:8080/agreements/a3",
            "sections": [], "total_agreement_sections": 0,
            "section_count": 0, "matched_section_count": 0, "sections_truncated": False,
        })
        self.assertEqual(populated["agreement_uuid"], "a1")
        self.assertEqual(populated["total_agreement_sections"], 3)

    def test_list_agreement_sections_unknown_agreement_is_not_found(self):
        res = self._call_tool("list_agreement_sections", {"agreement_uuid": "nope"})
        self.assertEqual(res.status_code, 200)
        error = res.get_json()["error"]
        self.assertEqual(error["code"], -32002)

    def test_list_agreement_sections_batch_reports_unresolved_agreements(self):
        res = self._call_tool(
            "list_agreement_sections_batch",
            {"agreement_uuids": ["a1", "nope"]},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        returned = [item["agreement_uuid"] for item in payload["results"]]
        # The unknown uuid used to come back as {"section_count": 0, "sections": []},
        # which reads as a verified absence rather than a failed lookup.
        self.assertEqual(returned, ["a1"])
        self.assertEqual(payload["returned_agreement_count"], 1)
        self.assertEqual(payload["unresolved_agreement_uuids"], ["nope"])
        self.assertEqual(
            payload["interpretation"]["unresolved_agreement_uuids"], ["nope"]
        )
        self.assertNotIn("id", payload["results"][0]["sections"][0])

    def test_list_agreement_sections_batch_caps_sections_per_agreement(self):
        """20 agreements x up to 530 sections is ~6 400 uncapped rows in one response."""
        res = self._call_tool(
            "list_agreement_sections_batch",
            {"agreement_uuids": ["a1"], "max_sections_per_agreement": 2},
        )
        self.assertEqual(res.status_code, 200)
        entry = res.get_json()["result"]["structuredContent"]["results"][0]
        self.assertEqual(entry["section_count"], 2)
        self.assertEqual(len(entry["sections"]), 2)
        self.assertEqual(entry["matched_section_count"], 3)
        self.assertTrue(entry["sections_truncated"])

        uncapped = self._call_tool(
            "list_agreement_sections_batch", {"agreement_uuids": ["a1"]}
        ).get_json()["result"]["structuredContent"]["results"][0]
        self.assertEqual(uncapped["section_count"], 3)
        self.assertFalse(uncapped["sections_truncated"])

    def test_get_sections_batch_reports_unresolved_section_uuids(self):
        res = self._call_tool(
            "get_sections_batch",
            {
                "section_uuids": [
                    "00000000-0000-0000-0000-000000000001",
                    "00000000-0000-0000-0000-0000000000ff",
                ]
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        # The miss was previously dropped with no signal, so returned_count silently
        # disagreed with the request and a caller reading the short list saw an absence.
        self.assertEqual(payload["returned_count"], 1)
        self.assertEqual(
            payload["unresolved_section_uuids"],
            ["00000000-0000-0000-0000-0000000000ff"],
        )

    def test_tax_clause_tools(self):
        agreement_res = self._call_tool(
            "get_agreement_tax_clauses",
            {"agreement_uuid": "a1"},
            scope="agreements:read",
        )
        self.assertEqual(agreement_res.status_code, 200)
        agreement_payload = agreement_res.get_json()["result"]["structuredContent"]
        self.assertEqual(agreement_payload["returned_count"], 2)
        self.assertEqual(agreement_payload["clauses"][0]["standard_ids"], ["tax_transfer"])

        section_res = self._call_tool(
            "get_section_tax_clauses",
            {"section_uuid": "00000000-0000-0000-0000-000000000001"},
            scope="agreements:read",
        )
        self.assertEqual(section_res.status_code, 200)
        section_payload = section_res.get_json()["result"]["structuredContent"]
        self.assertEqual(section_payload["returned_count"], 2)

    def test_search_tax_clauses_tool(self):
        # Corpus-wide tax-clause search. Defaults exclude rep & warranty clauses,
        # so only the operative clause (clause-a1-1) surfaces.
        res = self._call_tool("search_tax_clauses", {}, scope="agreements:read")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["total_count"], 1)
        self.assertEqual(payload["results"][0]["clause_uuid"], "clause-a1-1")
        self.assertEqual(payload["results"][0]["tax_standard_ids"], ["tax_transfer"])
        self.assertIn("transfer taxes", payload["results"][0]["clause_text"])

        # include_rep_warranty=true surfaces the rep-embedded tax clause too.
        both = self._call_tool(
            "search_tax_clauses",
            {"include_rep_warranty": True},
            scope="agreements:read",
        )
        self.assertEqual(both.get_json()["result"]["structuredContent"]["total_count"], 2)

        # Filtering by a tax node returns only clauses tagged with it.
        filtered = self._call_tool(
            "search_tax_clauses",
            {"tax_standard_id": ["tax_transfer"]},
            scope="agreements:read",
        )
        filtered_payload = filtered.get_json()["result"]["structuredContent"]
        self.assertEqual(filtered_payload["total_count"], 1)
        self.assertEqual(filtered_payload["results"][0]["clause_uuid"], "clause-a1-1")

    def test_tax_clauses_report_extraction_status(self):
        # a1 has extracted tax clauses -> found.
        found = self._call_tool(
            "get_agreement_tax_clauses", {"agreement_uuid": "a1"}, scope="agreements:read"
        )
        found_payload = found.get_json()["result"]["structuredContent"]
        self.assertEqual(found_payload["extraction_status"], "found")
        self.assertTrue(found_payload["extraction_note"])

        # a2 has no extracted clauses of any module -> the empty result is uninformative.
        absent = self._call_tool(
            "get_agreement_tax_clauses", {"agreement_uuid": "a2"}, scope="agreements:read"
        )
        absent_payload = absent.get_json()["result"]["structuredContent"]
        self.assertEqual(absent_payload["returned_count"], 0)
        self.assertEqual(absent_payload["extraction_status"], "not_extracted")

    def test_a_page_or_limit_beyond_the_database_range_is_an_argument_error(self):
        for tool, args, field, scope in (
            ("search_sections", {}, "page", "sections:search"),
            ("search_agreements", {}, "page", "agreements:search"),
            ("search_tax_clauses", {}, "page", "agreements:read"),
            ("list_agreement_sections", {"agreement_uuid": "a1"}, "page", "sections:search"),
            ("get_agreement_tax_clauses", {"agreement_uuid": "a1"}, "page", "agreements:read"),
            (
                "get_section_tax_clauses",
                {"section_uuid": "00000000-0000-0000-0000-000000000001"},
                "page",
                "agreements:read",
            ),
            ("get_counsel_catalog", {}, "limit", "sections:search"),
        ):
            for value in (MAX_PAGING_VALUE + 1, 2**63, 10**30):
                with self.subTest(tool=tool, value=value):
                    body = self._call_tool(tool, {**args, field: value}, scope=scope).get_json()
                    self.assertEqual(body["error"]["code"], -32602)
                    self.assertIn(field, body["error"]["message"])

    def test_tax_tools_report_an_unknown_record_as_not_found(self):
        section = {"section_uuid": "00000000-0000-0000-0000-0000000000ff"}
        errors = []
        for tool, args in (
            ("get_agreement", {"agreement_uuid": "missing"}),
            ("get_agreement_tax_clauses", {"agreement_uuid": "missing"}),
            ("get_agreement_tax_clauses", {"agreement_uuid": "missing", "tax_standard_id": ["tax_transfer"]}),
            ("get_section", section),
            ("get_section_tax_clauses", section),
        ):
            with self.subTest(tool=tool, args=args):
                scope = "sections:search" if tool == "get_section" else "agreements:read"
                errors.append(self._call_tool(tool, args, scope=scope).get_json()["error"])
        self.assertEqual(errors, [errors[0]] * 5)
        self.assertEqual(errors[0]["data"], {"category": "not_found", "status_code": 404})

    def test_tax_tools_count_only_clauses_from_the_served_version(self):
        def run(*statements: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                for sql in statements:
                    conn.execute(text(sql))

        # Version 1 has two tax clauses. Neither they nor its section labels
        # can establish coverage when that version is no longer served.
        run(
            "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
            "VALUES ('ma.old', '00000000-0000-0000-0000-000000000001', 'a1')",
            "UPDATE xml SET latest = 0 WHERE agreement_uuid = 'a1' AND version = 1",
            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
            "VALUES ('a1', '<document/>', 2, 'verified', 1)",
        )
        self.addCleanup(
            run,
            "UPDATE clauses SET xml_version = 1 WHERE agreement_uuid = 'a1' AND module = 'tax'",
            "DELETE FROM latest_sections_search_standard_ids WHERE standard_id = 'ma.old'",
            "DELETE FROM xml WHERE agreement_uuid = 'a1' AND version = 2",
            "UPDATE xml SET latest = 1, status = 'verified' WHERE agreement_uuid = 'a1' AND version = 1",
        )
        for state in ("superseded", "stale parent section", "unverified"):
            if state == "stale parent section":
                run("UPDATE clauses SET xml_version = 2 WHERE agreement_uuid = 'a1' AND module = 'tax'")
            if state == "unverified":
                run(
                    "UPDATE clauses SET xml_version = 1 WHERE agreement_uuid = 'a1' AND module = 'tax'",
                    "UPDATE xml SET latest = 0 WHERE agreement_uuid = 'a1' AND version = 2",
                    "UPDATE xml SET latest = 1, status = NULL WHERE agreement_uuid = 'a1' AND version = 1",
                )
            for tool, args in (
                ("search_tax_clauses", {"agreement_uuid": "a1", "count_mode": "exact"}),
                ("get_agreement_tax_clauses", {"agreement_uuid": "a1"}),
                ("get_section_tax_clauses", {"section_uuid": "00000000-0000-0000-0000-000000000001"}),
            ):
                with self.subTest(state=state, tool=tool):
                    res = self._call_tool(tool, {**args, "page_size": 1}, scope="agreements:read")
                    if tool == "get_section_tax_clauses" or (
                        tool == "get_agreement_tax_clauses" and state == "unverified"
                    ):
                        # get_section and get_agreement do not serve these records either.
                        self.assertEqual(res.get_json()["error"]["data"]["category"], "not_found")
                        continue
                    payload = res.get_json()["result"]["structuredContent"]
                    self.assertEqual(payload["total_count"], 0)
                    self.assertFalse(payload["has_next"])
                    if tool == "search_tax_clauses":
                        self.assertEqual(payload["results"], [])
                    else:
                        self.assertEqual(payload["clauses"], [])
                        self.assertEqual(payload["extraction_status"], "not_extracted")

    def test_a_clause_family_label_proves_that_labeling_ran(self):
        # One labeling pass assigns the ma.* and the tax.* labels, so an agreement with
        # ma.* labels and no tax clause has none. A label of another form proves nothing.
        def run(sql: str) -> None:
            with self.app.app_context():
                with self.app_module.db.engine.begin() as conn:
                    conn.execute(text(sql))

        run(
            "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
            "VALUES ('ma.notices', '00000000-0000-0000-0000-000000000004', 'a2')"
        )
        self.addCleanup(
            run, "DELETE FROM latest_sections_search_standard_ids WHERE standard_id = 'ma.notices'"
        )
        for tool, args in (
            ("get_agreement_tax_clauses", {"agreement_uuid": "a2"}),
            ("get_section_tax_clauses", {"section_uuid": "00000000-0000-0000-0000-000000000004"}),
        ):
            with self.subTest(tool=tool):
                res = self._call_tool(tool, args, scope="agreements:read")
                payload = res.get_json()["result"]["structuredContent"]
                self.assertEqual(payload["extraction_status"], "no_tax_clauses")

    def test_taxonomy_filters_state_what_the_labels_cover(self):
        summary = self._call_tool("get_agreements_summary", {}).get_json()["result"]["structuredContent"]
        # Both agreements have clause-family labels, and only a1 has tax clauses.
        self.assertEqual(summary["agreements_with_clause_labels"], 2)
        self.assertEqual(summary["agreements_with_tax_clause_labels"], 1)
        rest = self.client.get("/v1/sections", query_string={"standard_id": "2.1"}).get_json()
        clause_total = "2 searchable agreements have clause-family labels. total_count counts sections, not agreements"
        self.assertIn(clause_total, rest["interpretation"]["notes"][-2])
        for tool, args, expected in (
            ("search_sections", {"standard_id": ["2.1"]}, clause_total),
            ("search_agreements", {"standard_id": ["2.1"]}, "divide total_count by labeled_agreement_count"),
            ("list_agreements", {"standard_id": ["2.1"]}, "so a missing result does not mean that the clause is absent."),
            (
                "search_tax_clauses", {"tax_standard_id": ["tax_transfer"]},
                "1 searchable agreements have tax clause labels. total_count counts tax clauses, not agreements",
            ),
        ):
            with self.subTest(tool=tool):
                res = self._call_tool(
                    tool, args, scope="sections:search agreements:search agreements:read"
                )
                notes = res.get_json()["result"]["structuredContent"]["interpretation"]["notes"]
                (note,) = [note for note in notes if note.startswith("Taxonomy labels cover part")]
                self.assertIn(expected, note)

    def test_an_agreement_search_counts_the_labeled_agreements_that_match_its_filters(self):
        # a1 (2020) and a2 (2021) both have labels, and only a1 has s1.
        for args, total, labeled in (
            ({}, 1, 2),
            ({"year": [2020]}, 1, 1),
            ({"year": [2021]}, 0, 1),
            ({"year": [2019]}, 0, 0),
            ({"query": "Target"}, 1, 1),
            ({"query": "2021"}, 0, 1),
            ({"section_uuid": "00000000-0000-0000-0000-000000000001"}, 1, 1),
        ):
            with self.subTest(args=args):
                res = self._call_tool("search_agreements", {"standard_id": ["s1"], **args}).get_json()
                payload = res["result"]["structuredContent"]
                self.assertEqual((payload["total_count"], payload["labeled_agreement_count"]), (total, labeled))
        plain = self._call_tool("search_agreements", {}).get_json()["result"]["structuredContent"]
        self.assertNotIn("labeled_agreement_count", plain)
        # The count is the total of a search for every top-level label, so one call gives both.
        tree = self._call_tool("get_clause_taxonomy", {}).get_json()["result"]["structuredContent"]
        top_level = [node["id"] for node in tree.values()]
        for year in (2019, 2020, 2021):
            with self.subTest(year=year):
                one, every = (
                    self._call_tool("search_agreements", {"standard_id": ids, "year": [year]})
                    .get_json()["result"]["structuredContent"]
                    for ids in (["2.1.1"], top_level)
                )
                self.assertEqual(one["labeled_agreement_count"], every["total_count"])

    def test_a_price_or_counsel_filter_says_that_unrecorded_values_do_not_match(self):
        def notes(tool: str, arguments: dict[str, object]) -> list[str]:
            response = self._call_tool(tool, arguments).get_json()["result"]["structuredContent"]
            return [
                note
                for note in response.get("interpretation", {}).get("notes", [])
                if note.startswith("Agreements with no recorded value")
            ]

        price = {"transaction_price_total": ["20B+"], "transaction_price_stock": ["1B - 2B"]}
        counsel = {"target_counsel": ["Wachtell, Lipton, Rosen & Katz"]}
        for tool in ("search_agreements", "list_agreements", "search_sections", "search_tax_clauses"):
            for arguments, count in ((price, 1), (counsel, 1), ({**price, **counsel}, 1), ({"year": [2020]}, 0)):
                with self.subTest(tool=tool, arguments=arguments):
                    self.assertEqual(len(notes(tool, arguments)), count)
        self.assertEqual(len(notes("search_agreements", {"any_counsel": counsel["target_counsel"]})), 1)

    def test_an_exact_tax_clause_search_counts_agreements(self):
        # a1 (2020) has an operative and a representation clause. Add one more operative
        # clause to it, and one to a2 (2021).
        def write(*statements: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                for statement in statements:
                    conn.execute(text(statement))

        self.addCleanup(
            write,
            "DELETE FROM clauses WHERE clause_uuid IN ('clause-a1-3', 'clause-a2-1')",
            "DELETE FROM tax_clause_assignments WHERE model_name = 'counted'",
        )
        write(
            "INSERT INTO clauses (clause_uuid, agreement_uuid, section_uuid, xml_version, module, clause_order, "
            "start_char, end_char, clause_text, source_method, context_type) SELECT "
            "CASE agreement_uuid WHEN 'a1' THEN 'clause-a1-3' ELSE 'clause-a2-1' END, agreement_uuid, section_uuid, "
            "xml_version, 'tax', 3, 0, 1, 'x', 'm', 'operative' FROM sections WHERE section_uuid IN "
            "('00000000-0000-0000-0000-000000000001', '00000000-0000-0000-0000-000000000004')",
            "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label, model_name, assigned_at) "
            "VALUES ('clause-a1-3', 'tax_transfer', 1, 'counted', '2026-04-02'), "
            "('clause-a2-1', 'tax_transfer', 1, 'counted', '2026-04-02'), "
            "('clause-a1-2', 'tax.1.1', 1, 'counted', '2026-04-02')",
        )

        def search(**arguments: object) -> dict[str, Any]:
            arguments = {"tax_standard_id": ["tax.1"], "count_mode": "exact", **arguments}
            return self._call_tool("search_tax_clauses", arguments).get_json()["result"]["structuredContent"]

        def counts(payload: dict[str, Any]) -> tuple[int | None, ...]:
            return tuple(
                payload.get(key) for key in ("total_count", "total_agreement_count", "labeled_agreement_count")
            )

        for arguments, expected in (
            ({}, (3, 2, 2)),
            ({"page_size": 1}, (3, 2, 2)),
            ({"page_size": 1, "page": 2}, (3, 2, 2)),
            ({"page_size": 1, "page": 3}, (3, 2, 2)),
            ({"page_size": 1, "page": 9}, (3, 2, 2)),
            ({"year": [2020]}, (2, 1, 1)),
            ({"year": [2019]}, (0, 0, 0)),
            ({"tax_standard_id": ["tax.1.1"]}, (0, 0, 2)),
            ({"include_rep_warranty": True}, (4, 2, 2)),
            ({"tax_standard_id": ["tax.1.1"], "include_rep_warranty": True}, (1, 1, 2)),
            ({"clause_uuid": "clause-a2-1"}, (1, 1, None)),
            ({"tax_standard_id": [], "page_size": 1}, (3, 2, None)),
            ({"count_mode": "auto", "page_size": 1}, (3, None, None)),
        ):
            with self.subTest(arguments=arguments):
                self.assertEqual(counts(search(**arguments)), expected)

        # The counts of an older release can miss clauses that the page shows.
        with patch("backend.services.tax_clauses_service.known_release_counts", return_value={"a1": (1, 0)}):
            self.assertEqual(counts(search(tax_standard_id=[], page_size=2)), (3, 2, None))

        with patch("backend.services.tax_clauses_service.budgeted_exact_count", return_value=None):
            slow = search(page_size=1)
        self.assertEqual(counts(slow), (3, None, 2))
        self.assertIn("total_agreement_count is missing", " ".join(slow["interpretation"]["notes"]))

    def test_an_id_of_the_replaced_taxonomy_is_explained(self):
        for tool, args in (
            ("search_agreements", {"standard_id": ["4207f2e8f6698935"]}),
            ("list_agreements", {"standard_id": ["4207f2e8f6698935"]}),
            ("search_tax_clauses", {"tax_standard_id": ["tax.3.1"]}),
        ):
            with self.subTest(tool=tool):
                res = self._call_tool(tool, args, scope="agreements:search agreements:read")
                notes = res.get_json()["result"]["structuredContent"]["interpretation"]["notes"]
                self.assertTrue(any("earlier taxonomy" in note for note in notes), notes)

    def test_a_tax_representation_filter_returns_representation_clauses(self):
        from backend.models.main_db import expand_tax_clause_taxonomy_standard_ids_cached
        from backend.services.taxonomy_service import clear_reference_caches

        def _run(*statements: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                for statement in statements:
                    conn.execute(text(statement))
            clear_reference_caches()
            expand_tax_clause_taxonomy_standard_ids_cached.cache_clear()

        self.addCleanup(
            _run,
            "DELETE FROM tax_clause_assignments WHERE standard_id = 'tax.nav.reps'",
            "DELETE FROM tax_clause_taxonomy_l1 WHERE standard_id = 'tax.nav.reps'",
        )
        _run(
            "INSERT INTO tax_clause_taxonomy_l1 (standard_id, label) "
            "VALUES ('tax.nav.reps', 'Tax Representations')",
            "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label) "
            "VALUES ('clause-a1-2', 'tax.nav.reps', 1)",
        )
        for sid in ("tax.nav.reps", "TAX.NAV.REPS"):
            for flag, expected in (({}, 1), ({"include_rep_warranty": False}, 0)):
                with self.subTest(sid=sid, flag=flag):
                    res = self._call_tool(
                        "search_tax_clauses",
                        {"tax_standard_id": [sid], **flag},
                        scope="agreements:read",
                    )
                    payload = res.get_json()["result"]["structuredContent"]
                    self.assertEqual(payload["total_count"], expected)
                    self.assertNotIn("unrecognized_tax_standard_ids", payload["interpretation"])
                    self.assertNotIn("are left out", str(payload["interpretation"]["notes"]))
                    rest = self.app.test_client().get(
                        "/v1/tax-clauses", query_string={"tax_standard_id": sid, **flag}
                    )
                    self.assertEqual(rest.get_json()["total_count"], expected)

    def test_suggest_clause_families_names_the_other_taxonomy(self):
        res = self._call_tool("suggest_clause_families", {"concept": "transfer taxes"})
        payload = res.get_json()["result"]["structuredContent"]
        self.assertIn("taxonomy='tax_clauses'", payload["coverage_note"])
        self.assertIn("tax_transfer", payload["coverage_note"])

    def test_multiple_matching_labels_do_not_split_a_clause_across_pages(self):
        def run(sql: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(sql))

        run(
            "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label) "
            "VALUES ('clause-a1-1', 'tax_treatment', 1)"
        )
        self.addCleanup(
            run,
            "DELETE FROM tax_clause_assignments WHERE clause_uuid = 'clause-a1-1' "
            "AND standard_id = 'tax_treatment'",
        )
        for page in (1, 2):
            response = self._call_tool(
                "get_agreement_tax_clauses",
                {"agreement_uuid": "a1", "page_size": 1, "page": page,
                 "tax_standard_id": ["tax_transfer", "tax_treatment"]},
                scope="agreements:read",
            )
            result = response.get_json()["result"]["structuredContent"]
            self.assertEqual(result["total_count"], 2)
            self.assertEqual(result["returned_count"], 1)
            self.assertEqual(result["clauses"][0]["clause_uuid"], f"clause-a1-{page}")
            if page == 1:
                self.assertEqual(result["clauses"][0]["standard_ids"], ["tax_transfer", "tax_treatment"])

    def test_agreement_tax_clauses_paginate_and_filter(self):
        first = self._call_tool(
            "get_agreement_tax_clauses",
            {"agreement_uuid": "a1", "page_size": 1},
            scope="agreements:read",
        )
        first_payload = first.get_json()["result"]["structuredContent"]
        self.assertEqual(first_payload["returned_count"], 1)
        self.assertEqual(first_payload["total_count"], 2)
        self.assertTrue(first_payload["has_next"])
        self.assertEqual(first_payload["clauses"][0]["clause_uuid"], "clause-a1-1")

        second = self._call_tool(
            "get_agreement_tax_clauses",
            {"agreement_uuid": "a1", "page_size": 1, "page": 2},
            scope="agreements:read",
        )
        second_payload = second.get_json()["result"]["structuredContent"]
        self.assertEqual(second_payload["clauses"][0]["clause_uuid"], "clause-a1-2")
        self.assertFalse(second_payload["has_next"])

        # tax_standard_id narrows to assigned clauses only.
        filtered = self._call_tool(
            "get_agreement_tax_clauses",
            {"agreement_uuid": "a1", "tax_standard_id": ["tax_transfer"]},
            scope="agreements:read",
        )
        filtered_payload = filtered.get_json()["result"]["structuredContent"]
        self.assertEqual(filtered_payload["total_count"], 1)
        self.assertEqual(filtered_payload["clauses"][0]["clause_uuid"], "clause-a1-1")
        # A filter that matches nothing must not be reported as missing extraction.
        empty = self._call_tool(
            "get_agreement_tax_clauses",
            {"agreement_uuid": "a1", "tax_standard_id": ["tax.9.9.9"]},
            scope="agreements:read",
        )
        empty_payload = empty.get_json()["result"]["structuredContent"]
        self.assertEqual(empty_payload["returned_count"], 0)
        self.assertEqual(empty_payload["extraction_status"], "found")

        section_filtered = self._call_tool(
            "get_section_tax_clauses",
            {
                "section_uuid": "00000000-0000-0000-0000-000000000001",
                "tax_standard_id": ["tax_treatment"],
            },
            scope="agreements:read",
        )
        section_payload = section_filtered.get_json()["result"]["structuredContent"]
        self.assertEqual(section_payload["total_count"], 1)
        self.assertEqual(section_payload["clauses"][0]["clause_uuid"], "clause-a1-2")

    def test_a_sub_sector_without_a_sector_fails_the_naics_catalog_as_in_rest(self):
        def _run(statement: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(statement))

        self.addCleanup(_run, "DELETE FROM naics_sub_sectors WHERE sub_sector_code = 991")
        _run(
            "INSERT INTO naics_sub_sectors (sub_sector_desc, sub_sector_code, sector_code) "
            "VALUES ('Orphan', 991, 99)"
        )

        res = self._call_tool("get_naics_catalog", {})

        self.assertEqual(res.get_json()["error"]["code"], -32603)

    def test_rest_and_mcp_combine_industry_codes_with_the_same_name(self):
        from backend.services.taxonomy_service import clear_reference_caches

        def remove_industry_rows() -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text("DELETE FROM agreement_target_industry_summary WHERE industry IN ('22', '221', '229')"))
                conn.execute(text("DELETE FROM agreement_industry_pairing_summary WHERE target_industry IN ('22', '221', '229')"))
                conn.execute(text("DELETE FROM naics_sub_sectors WHERE sub_sector_code = 221"))
                conn.execute(text("DELETE FROM naics_sectors WHERE sector_code = 22"))

        clear_reference_caches()
        self.addCleanup(clear_reference_caches)
        self.addCleanup(remove_industry_rows)
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO naics_sectors (super_sector, sector_group, sector_desc, sector_code) "
                "VALUES ('Services', 'Utilities', 'Utilities', 22)"
            ))
            conn.execute(text(
                "INSERT INTO naics_sub_sectors (sub_sector_desc, sub_sector_code, sector_code) "
                "VALUES ('Utilities', 221, 22)"
            ))
            conn.execute(text(
                "INSERT INTO agreement_target_industry_summary (year, industry, deal_count, total_transaction_value) "
                "VALUES (2024, '22', 3, 600), (2025, '22', 7, 700.10), (2025, '221', 3, 300.20), "
                "(2025, '229', 1, 50)"
            ))
            conn.execute(text(
                "INSERT INTO agreement_industry_pairing_summary "
                "(target_industry, acquirer_industry, deal_count, total_transaction_value) "
                "VALUES ('22', '22', 4, 400.10), ('221', '221', 3, 300.20), ('22', '111', 6, 900), "
                "('229', '229', 1, 50)"
            ))

        rest = self.client.get("/v1/agreement-trends").get_json()["industries"]
        mcp = self._call_tool("get_agreement_trends", {
            "sections": ["target_industries", "pairings"], "year_min": 2025,
        }).get_json()["result"]["structuredContent"]["industries"]
        annual = [
            {"year": 2024, "industry": "Utilities", "deal_count": 3, "total_transaction_value": 600},
            # 229 has no catalog entry in this fixture. Like agreement rows, it uses sector 22.
            {"year": 2025, "industry": "Utilities", "deal_count": 11, "total_transaction_value": 1050.30},
        ]
        self.assertEqual([r for r in rest["target_industries_by_year"] if r["industry"] == "Utilities"], annual)
        self.assertEqual(mcp["target_industries_by_year"], annual[1:])
        self.assertEqual(rest["pairings"], mcp["pairings"])
        self.assertEqual([r for r in rest["pairings"] if r["target_industry"] == "Utilities"], [
            {"target_industry": "Utilities", "acquirer_industry": "Utilities",
             "deal_count": 8, "total_transaction_value": 750.30},
            {"target_industry": "Utilities", "acquirer_industry": "Crop Production",
             "deal_count": 6, "total_transaction_value": 900},
        ])

    def test_get_agreement_trends_year_filter(self):
        # Default: no window, 2020 fixture row present, no year_filter echoed.
        default = self._call_tool("get_agreement_trends", {"sections": ["ownership"]})
        default_payload = default.get_json()["result"]["structuredContent"]
        self.assertNotIn("year_filter", default_payload)
        self.assertEqual(len(default_payload["ownership"]["mix_by_year"]), 1)

        # A window that excludes 2020 empties the per-year arrays and echoes the filter.
        windowed = self._call_tool(
            "get_agreement_trends", {"sections": ["ownership"], "year_min": 2021}
        )
        windowed_payload = windowed.get_json()["result"]["structuredContent"]
        year_filter = windowed_payload["year_filter"]
        self.assertEqual(year_filter["year_min"], 2021)
        self.assertIsNone(year_filter["year_max"])
        self.assertEqual(windowed_payload["ownership"]["mix_by_year"], [])

        # buyer_type_matrix comes from a summary table with no year dimension, so the
        # window cannot apply to it. It must say so rather than pass corpus-wide counts
        # off as windowed data.
        self.assertEqual(
            year_filter["applied_to"],
            ["ownership.mix_by_year", "ownership.deal_size_by_year"],
        )
        self.assertEqual(year_filter["not_applied_to"], ["ownership.buyer_type_matrix"])
        self.assertTrue(year_filter["note"])
        self.assertEqual(
            windowed_payload["ownership"]["buyer_type_matrix"],
            default_payload["ownership"]["buyer_type_matrix"],
        )

        # pairings is likewise un-windowable and must be declared when requested.
        paired = self._call_tool(
            "get_agreement_trends",
            {"sections": ["target_industries", "pairings"], "year_min": 2021},
        )
        paired_filter = paired.get_json()["result"]["structuredContent"]["year_filter"]
        self.assertEqual(paired_filter["applied_to"], ["industries.target_industries_by_year"])
        self.assertEqual(paired_filter["not_applied_to"], ["industries.pairings"])

    def test_industry_label_and_year_range_helpers(self):
        from backend.mcp.tools.payloads import _decorate_industry_labels, _year_in_range

        payload: dict[str, object] = {"target_industry": "334", "acquirer_industry": "999"}
        _decorate_industry_labels(payload, label_by_code={"334": "Computer Manufacturing"})
        self.assertEqual(payload["target_industry_label"], "Computer Manufacturing")
        # A code with no catalog entry still gets the key, null rather than omitted --
        # a real export previously dropped the key on 9/326 rows, breaking strict
        # downstream schema validation that expected it always present.
        self.assertIn("acquirer_industry_label", payload)
        self.assertIsNone(payload["acquirer_industry_label"])

        null_payload: dict[str, object] = {"target_industry": None, "acquirer_industry": None}
        _decorate_industry_labels(null_payload, label_by_code={"334": "Computer Manufacturing"})
        self.assertIsNone(null_payload["target_industry_label"])
        self.assertIsNone(null_payload["acquirer_industry_label"])

        # An unlisted code rolls up to its 2-digit sector, exactly as REST labels it.
        from backend.services.reference_labels import industry_labels_from, resolve_naics_label

        catalog = {"44": "Retail Trade", "45": "Retail Trade", "111": "Crop Production", "11": "Agriculture"}
        rollup: dict[str, object] = {"target_industry": "459", "acquirer_industry": "1119"}
        _decorate_industry_labels(rollup, label_by_code=catalog)
        self.assertEqual(rollup["target_industry_label"], "Retail Trade")
        self.assertEqual(rollup["acquirer_industry_label"], "Agriculture")
        for code in ("459", "1119", "111", " 111 ", "tech", "9", "", "99"):
            decorated: dict[str, object] = {"target_industry": code}
            _decorate_industry_labels(decorated, label_by_code=catalog, fields=("target_industry",))
            self.assertEqual(decorated["target_industry_label"], resolve_naics_label(code, catalog), code)
        self.assertEqual(
            industry_labels_from(["459", "111", "tech"], catalog),
            {"459": "Retail Trade", "111": "Crop Production"},
        )

        self.assertTrue(_year_in_range(2023, year_min=2022, year_max=2024))
        self.assertFalse(_year_in_range(2021, year_min=2022, year_max=None))
        self.assertFalse(_year_in_range(2025, year_min=None, year_max=2024))

    def test_suggest_clause_families_flags_weak_coverage(self):
        # A concept with no dedicated node must not masquerade as covered: the
        # roll-up coverage verdict warns the caller rather than implying a fit.
        res = self._call_tool(
            "suggest_clause_families",
            {"concept": "zzzq nonexistent unrelated concept"},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertIn(payload["coverage"], ["weak", "none"])
        self.assertTrue(payload["coverage_note"])

    def test_filter_and_catalog_tools(self):
        filter_res = self._call_tool(
            "list_filter_options",
            {"fields": ["targets", "target_counsels", "transaction_price_totals", "deal_types", "target_pes"]},
        )
        self.assertEqual(filter_res.status_code, 200)
        filter_payload = filter_res.get_json()["result"]["structuredContent"]
        self.assertEqual(filter_payload["targets"], ["Company B", "Target A"])
        self.assertEqual(
            filter_payload["target_counsels"],
            [
                "Skadden, Arps, Slate, Meagher & Flom LLP",
                "Wachtell, Lipton, Rosen & Katz",
            ],
        )
        self.assertIn("0 - 100M", filter_payload["transaction_price_totals"])
        self.assertEqual(filter_payload["deal_types"], ["merger"])
        self.assertEqual(filter_payload["target_pes"], ["true", "false"])
        self.assertEqual(filter_payload["retrieval_parameter_map"]["targets"], "target")
        self.assertEqual(filter_payload["retrieval_parameter_map"]["target_counsels"], "target_counsel")
        self.assertEqual(
            filter_payload["retrieval_parameter_map"]["transaction_price_totals"],
            "transaction_price_total",
        )
        self.assertEqual(filter_payload["retrieval_parameter_map"]["deal_types"], "deal_type")
        self.assertEqual(
            filter_payload["field_metadata"]["transaction_price_totals"]["value_kind"],
            "bucket",
        )
        self.assertEqual(
            filter_payload["field_metadata"]["target_pes"]["allowed_values"],
            ["true", "false"],
        )

        taxonomy_res = self._call_tool("get_clause_taxonomy", {})
        self.assertEqual(taxonomy_res.status_code, 200)
        taxonomy_payload = taxonomy_res.get_json()["result"]["structuredContent"]
        self.assertIn("Deal Protection", taxonomy_payload)

        tax_taxonomy_res = self._call_tool("get_tax_clause_taxonomy", {})
        self.assertEqual(tax_taxonomy_res.status_code, 200)
        tax_taxonomy_payload = tax_taxonomy_res.get_json()["result"]["structuredContent"]
        self.assertIn("Tax", tax_taxonomy_payload)

        counsel_res = self._call_tool("get_counsel_catalog", {})
        self.assertEqual(counsel_res.status_code, 200)
        counsel_payload = counsel_res.get_json()["result"]["structuredContent"]
        self.assertEqual(counsel_payload["counsel"][0]["canonical_name"], "Skadden, Arps, Slate, Meagher & Flom LLP")

        naics_res = self._call_tool("get_naics_catalog", {})
        self.assertEqual(naics_res.status_code, 200)
        naics_payload = naics_res.get_json()["result"]["structuredContent"]
        self.assertEqual(naics_payload["sectors"][0]["sector_code"], "11")

    def test_concept_mapping_and_snippet_tools(self):
        suggest_res = self._call_tool("suggest_clause_families", {"concept": "MAE carveouts", "top_k": 3})
        self.assertEqual(suggest_res.status_code, 200)
        suggest_payload = suggest_res.get_json()["result"]["structuredContent"]
        self.assertEqual(suggest_payload["matches"][0]["standard_id"], "2.1")
        self.assertIn("MAE Carveouts", suggest_payload["matches"][0]["path"])
        self.assertIn(suggest_payload["matches"][0]["fit"], ["canonical", "proxy", "broad_match"])
        self.assertIn(suggest_payload["matches"][0]["confidence"], ["high", "medium", "low"])
        self.assertIsInstance(suggest_payload["matches"][0]["scope_note"], str)
        # A represented concept rolls up to a canonical/proxy coverage verdict.
        self.assertIn(suggest_payload["coverage"], ["canonical", "proxy"])
        self.assertTrue(suggest_payload["coverage_note"])

        snippet_res = self._call_tool(
            "get_section_snippet",
            {
                "section_uuid": "00000000-0000-0000-0000-000000000003",
                "focus_terms": ["disproportionate effects"],
                "max_chars": 220,
            },
        )
        self.assertEqual(snippet_res.status_code, 200)
        snippet_payload = snippet_res.get_json()["result"]["structuredContent"]
        self.assertIn("disproportionate effects", snippet_payload["snippet"].lower())
        self.assertEqual(snippet_payload["matched_terms"], ["disproportionate effects"])

    def test_monetary_extraction_does_not_absorb_surrounding_prose(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation

        def _extract_monetary_values(text: str) -> list[str]:
            values, _ = _extract_monetary_values_with_truncation(text)
            return values

        # Both defects were live: the digit run swallowed a trailing comma, and the
        # single-letter unit suffixes matched the first letter of the following word,
        # so ~11% of extracted values across the corpus were malformed.
        self.assertEqual(
            _extract_monetary_values("a fee of $1,000,000, but only if terminated"),
            ["$1,000,000"],
        )
        self.assertEqual(
            _extract_monetary_values("shall pay $3,000,000 to the Company"),
            ["$3,000,000"],
        )
        self.assertEqual(
            _extract_monetary_values("$10,000,000 by wire transfer"),
            ["$10,000,000"],
        )
        self.assertEqual(
            _extract_monetary_values("the sum of $250,000 minus expenses"),
            ["$250,000"],
        )
        # A bare "$," carries no amount; the old pattern accepted it because its digit
        # run allowed a lone comma.
        self.assertEqual(_extract_monetary_values("denominated in $, not euros"), [])
        # Genuine units still parse.
        self.assertEqual(_extract_monetary_values("approximately $1.5 billion"), ["$1.5 billion"])
        self.assertEqual(_extract_monetary_values("$2.5 M in escrow"), ["$2.5 M"])
        self.assertEqual(_extract_monetary_values("$50mm of debt"), ["$50mm"])
        self.assertEqual(_extract_monetary_values("5 million dollars"), ["5 million dollars"])

    def test_monetary_extraction_keeps_currencies_and_scales_before_deduplication(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation

        values, truncated = _extract_monetary_values_with_truncation(
            "C$5 million or US$5 million, plus C$5 million and a $1.25mn fee. "
            "HK$5m, A$5M, U.S. $300,000, CAD $10.50 and NZ$1.5bn."
        )
        self.assertEqual(values, [
            "C$5 million", "US$5 million", "$1.25mn", "HK$5m", "A$5M",
            "U.S. $300,000", "CAD $10.50", "NZ$1.5bn",
        ])
        self.assertFalse(truncated)
        # Never report the bare number or just its integer part for an unknown suffix.
        self.assertEqual(
            _extract_monetary_values_with_truncation("Pay us $4,000 or $1,234.56xyz."),
            (["$4,000"], False),
        )

    def test_monetary_extraction_preserves_decimals_without_a_leading_zero(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation

        values, truncated = _extract_monetary_values_with_truncation(
            "Par value $.01 per share. US $.50 million dollars plus .25 million dollars. "
            "A fee of $.5mn and a separate $5mn fee."
        )
        self.assertEqual(values, ["$.01", "US $.50 million", ".25 million dollars", "$.5mn", "$5mn"])
        self.assertFalse(truncated)

    def test_monetary_extraction_keeps_grouped_amounts_across_line_breaks(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation
        from backend.services.snippets import extract_text_from_xml

        source = extract_text_from_xml(
            "<section>Pay $15,\n000,000 and $2\u00a0500\u00a0000.50, plus Cdn.$1.25 million. "
            "A $500 payment, CDN. $500 and C $500 are separate. "
            "The cap is 1 000 million dollars.</section>"
        )
        values, truncated = _extract_monetary_values_with_truncation(source)
        self.assertEqual(values, [
            "$15, 000,000", "$2 500 000.50", "Cdn.$1.25 million",
            "$500", "CDN. $500", "C $500", "1 000 million dollars",
        ])
        self.assertFalse(truncated)
        self.assertEqual(
            _extract_monetary_values_with_truncation("$10, 000xyz or $1 500.25xyz."),
            ([], False),
        )
        self.assertEqual(
            _extract_monetary_values_with_truncation(
                "$1,000, 500 shares and $5.50, 250 days after closing. In 2020, 5 million dollars."
            ),
            (["$1,000", "$5.50", "5 million dollars"], False),
        )

    def test_monetary_extraction_separates_grouped_quantities_and_dates(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation as amounts

        for quantity in (
            "100,000 shares", "250,000,000 warrants", "125,000.50 units", "120 days",
            "100 common shares", "150,000 Class A common shares", "200 restricted stock units",
            "100 Series B preferred shares", "100, 000 common shares", "100 basis points", "120 business days",
        ):
            with self.subTest(quantity=quantity):
                self.assertEqual(amounts(f"A fee of $2,000,000, {quantity} and 200 options."), (["$2,000,000"], False))
        for date_text in ("In 2020", "As of March 30", "On SEPT. 15", "On May 1", "As of March 30, 2020"):
            with self.subTest(date=date_text):
                self.assertEqual(amounts(f"{date_text}, 150 million dollars were due."), (["150 million dollars"], False))
        self.assertEqual(amounts("On March 30, 1, 500 million dollars."), (["1, 500 million dollars"], False))
        self.assertEqual(amounts("$1,000, 100 common shares, and $25,000."), (["$1,000", "$25,000"], False))
        self.assertEqual(amounts("A $1, 000 stock purchase price."), (["$1, 000"], False))
        self.assertEqual(amounts("Pay $15, 000,000, 100 shares, and $5."), (["$15, 000,000", "$5"], False))
        self.assertEqual(amounts("Pay $1250 and $2, 345,678.90."), (["$1250", "$2, 345,678.90"], False))

    def test_money_groups_end_before_a_percentage_or_an_independent_quantity(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation as amounts

        for other in (
            "100%", "100.00 %", "100 percent", "100 per cent", "100 percentage points",
            "150 million shares", "150,000 Parent Shares", "100 XYZ Class A common shares",
            "150 million Acme Corp. common shares", "120 Company RSUs", "250 shares of Parent",
            "200 shares", "250 million units", "200 employees", "100 hours",
        ):
            with self.subTest(other=other):
                self.assertEqual(amounts(f"Above $250,000, {other} remain."), (["$250,000"], False))
        for cash in ("$250,000,100", "$1, 500,000", "$2 500 000", "$1, 250 million"):
            with self.subTest(cash=cash):
                self.assertEqual(amounts(f"{cash} in cash and shares."), ([cash], False))

    def test_money_groups_before_adverbs_and_separate_dollar_amounts(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation as amounts

        for text_value, expected in (
            ("In excess of $1, 500,000 individually or in the aggregate", ["$1, 500,000"]),
            ("Up to $1, 500,000 individually and $5,000,000 in total", ["$1, 500,000", "$5,000,000"]),
            ("A limit of $1, 500,000 individually or US$3 million overall", ["$1, 500,000", "US$3 million"]),
            ("A limit of $2,\n125,000 individually.", ["$2,\n125,000"]),
            ("Pay $2,000, 125 individually numbered shares", ["$2,000"]),
            ("A fee of $1, 500,000 representing 5% of the price", ["$1, 500,000"]),
            ("$3, 125,000 constituting approximately 2.5 percent of the value", ["$3, 125,000"]),
            ("$1,000, 500 shares representing 5% of the company", ["$1,000"]),
            ("Pay $10, 500,000 immediately", ["$10, 500,000"]),
            ("Pay $3, 125,000 promptly after closing.", ["$3, 125,000"]),
            ("$3, 125,000 immediately payable", ["$3, 125,000"]),
            ("$3,000, 125 immediately exercisable options", ["$3,000"]),
            ("$250,000, 100 immediately or subsequently exercisable options", ["$250,000"]),
            ("$250,000, 100 immediately in-the-money options", ["$250,000"]),
            ("Pay $3, 125,000 immediately following Closing.", ["$3, 125,000"]),
            ("Pay $1, 500,000 annually in arrears", ["$1, 500,000"]),
            ("$2, 250,000 quarterly in advance", ["$2, 250,000"]),
            ("$3, 125,000 monthly in installments", ["$3, 125,000"]),
            ("$3, 125,000 annually and $50,000 thereafter", ["$3, 125,000", "$50,000"]),
            ("$250,000, 100 immediately in the money options", ["$250,000"]),
            ("$1,000, 100 Lilly and 200 Pfizer shares", ["$1,000"]),
            ("$500,000, 100 million dollars in stock", ["$500,000", "100 million dollars"]),
            ("A deposit of $500,000, 200 thousand US dollars.", ["$500,000", "200 thousand US dollars"]),
            ("$3,000, 150 million U.S. dollars in escrow", ["$3,000", "150 million U.S. dollars"]),
            ("$2,000,000, 150 million dollars in escrow", ["$2,000,000", "150 million dollars"]),
            ("CAD $4,500, 125.5 thousand dollars", ["CAD $4,500", "125.5 thousand dollars"]),
            ("$2, 000, 150 million dollars", ["$2, 000", "150 million dollars"]),
            ("Pay $1, 250 million dollars.", ["$1, 250 million"]),
            ("Pay $500,000, 100,000 $0.01 par value shares and warrants.", ["$500,000", "$0.01"]),
            ("Pay $500,000, 100,000 8.5% Series A preferred shares.", ["$500,000"]),
            ("Pay $1,000, 125,000 5 percent convertible notes.", ["$1,000"]),
            ("The $1, 250,000,000 6.875% Senior Notes due 2028", ["$1, 250,000,000"]),
            ("Pay $1,\n500,000 together with accrued interest.", ["$1,\n500,000"]),
            ("Pay $2, 125,000 solely in cash.", ["$2, 125,000"]),
            ("Pay $2, 125,000 exclusively by wire.", ["$2, 125,000"]),
            ("$2,000, 125,000 fully vested shares.", ["$2,000"]),
        ):
            with self.subTest(source=text_value):
                self.assertEqual(amounts(text_value), (expected, False))

    def test_a_range_with_one_scale_is_one_amount(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation as amounts

        for text_value, expected in (
            ("A cap of $20–30 million in total", ["$20–30 million"]),
            ("an aggregate value of $12—15 million (the “Plan”)", ["$12—15 million"]),
            ("estimated $150-200 million in funds", ["$150-200 million"]),
            ("Pay US$1.5–\n2.5 billion or $20-30M.", ["US$1.5–\n2.5 billion", "$20-30M"]),
            ("Pay 20–30 million dollars.", ["20–30 million dollars"]),
            # Without a scale, the first number is complete.
            ("Par value $0.83-1/3 or $1-2/3 per share", ["$0.83", "$1"]),
            # A second dollar sign can mark a subtraction.
            ("($8 million-$5 million) x 2", ["$8 million", "$5 million"]),
        ):
            with self.subTest(source=text_value):
                self.assertEqual(amounts(text_value), (expected, False))

    def test_cash_and_equity_lists_do_not_depend_on_exact_modifier_phrasing(self):
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation as amounts

        for cash in ("$50", "$1,000", "CAD $250,000", "$2, 000,000"):
            for quantity in ("100", "125,000", "150 million"):
                for unit in (
                    "newly issued shares of Parent Common Stock", "fully paid and nonassessable shares",
                    "additional shares", "unvested employee stock options", "shares",
                    "freely tradable Class B shares", "restricted share units", "performance-based awards",
                    "Parent Common Stock", "unsecured convertible notes",
                    "of Parent’s common shares", "Series 1 preferred shares", "Class 2 shares",
                    "limited partnership interests", "contingent value rights", "other assets",
                    "preferred interests of an acquired entity", "acres of land",
                    "each of Class A and Class B shares", "each of the following securities",
                    "in-the-money options", "at‑the‑money options", "cash-settled awards",
                    "cash awards", "cash incentive units", "paid-up shares", "cash settled restricted stock units", "“Class A” shares",
                    "directly held shares", "within-the-money options", "within the money options",
                    "at the money options", "after-tax shares", "immediately at-the-money options",
                    '"Series A" shares', "‘Parent’ shares", "in the money options",
                    "(vested) shares", "(non-voting) Class B shares", "shares as payment",
                ):
                    with self.subTest(cash=cash, quantity=quantity, unit=unit):
                        actual = amounts(f"For each {cash}, {quantity} {unit} are issuable.")
                        self.assertEqual(actual, ([cash], False))

        self.assertEqual(amounts("Pay $250,000, 180-day notes, and warrants."), (["$250,000"], False))
        for cash in ("$2, 125,000", "$1,234, 567.89", "$500 100", "$250,000,100"):
            for continuation in (
                "as payment for shares", "in cash plus shares", "per 100 units", "for the shares",
                "to be paid at closing", "payable to Buyer", "shall be deposited", "and warrants",
                "in the aggregate", "paid in cash", "cash payment", "cash", "cash at closing", "cash (the “Fee”)",
                "cash and shares", "paid hereunder", "in the escrow account",
                "termination fee", "reverse break-up fee", "purchase price", "escrow deposit",
                "aggregate principal amount", "principal amount of outstanding notes",
                "within ten business days", "directly to Parent", "into an escrow account",
                "no later than April 1", "pursuant to Section 9.1", "during any fiscal year",
                "prior to Closing", "after Closing", "before the Effective Time", "promptly upon receipt",
                "subject to adjustment", "without interest", "net of expenses", "of the consideration",
                "multiplied by two", "divided by the exchange ratio", "adjusted for working capital",
                "of cash", "worth of Parent Shares", "of indebtedness", "reduced by the escrow",
                "each", "either individually or in the aggregate", "both individually and in the aggregate",
                "outstanding as of Closing", "held by the escrow agent", "adjusted pursuant to Article 2",
                "except as provided in Article IV", "set forth in Section 7", "otherwise payable to Company",
                "regardless of the timing", "aggregate amount",
            ):
                with self.subTest(cash=cash, continuation=continuation):
                    self.assertEqual(amounts(f"Pay {cash} {continuation}."), ([cash], False))

    def test_monetary_values_match_across_search_snippets_and_batch_sections(self):
        section = "00000000-0000-0000-0000-000000000001"

        def update(xml: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text("UPDATE sections SET xml_content=:xml WHERE section_uuid=:id"), {"xml": xml, "id": section})

        self.addCleanup(update, "<section>TEXT</section>")
        update(
            "<section>For each $1,000, 100 newly issued shares are issuable. "
            "Buyer shall deliver $250,000, 100,000 fully paid and nonassessable shares, and $15, 000,000. "
            "A $2,\n500,000 termination fee, a US$10-million cap, and US$10 per share. "
            "Pay $500,000, 100,000 (one hundred thousand) shares. "
            "Pay $10,\n500,000 immediately. Deposit $2,000,000, 150 million dollars in escrow. "
            "Pay $3,\n500,000 within ten days, then $1,\n250,000 directly to Parent. "
            "A deposit of $500,000, 200 thousand US dollars. "
            "Pay $3,000,000, 100,000 each of Class A and Class B shares. "
            "Do not exceed $1,<page>7</page>500,000 either individually or in the aggregate.</section>"
        )
        calls: dict[str, dict[str, object]] = {
            "get_section_snippet": {"section_uuid": section},
            "get_section_snippets_batch": {"section_uuids": [section]},
            "get_sections_batch": {"section_uuids": [section]},
            "search_sections": {"section_uuid": section, "include_snippet": True},
        }
        for tool, args in calls.items():
            with self.subTest(tool=tool):
                data = self._call_tool(tool, args).get_json()["result"]["structuredContent"]
                row = data if tool == "get_section_snippet" else data["results"][0]
                self.assertEqual(row["monetary_values"], [
                    "$1,000", "$250,000", "$15, 000,000", "$2, 500,000", "US$10-million", "US$10", "$500,000",
                    "$10, 500,000", "$2,000,000", "150 million dollars",
                    "$3, 500,000", "$1, 250,000", "200 thousand US dollars",
                    "$3,000,000", "$1, 500,000",
                ])
                self.assertFalse(row["monetary_values_truncated"])

    def test_search_sections_inline_snippet_avoids_second_round_trip(self):
        res = self._call_tool(
            "search_sections",
            {
                "include_snippet": True,
                "snippet_focus_terms": ["disproportionate effects"],
                "snippet_max_chars": 220,
                "page_size": 5,
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        results = payload["results"]
        self.assertTrue(results)
        focused = [r for r in results if r["matched_terms"]]
        self.assertTrue(focused, "expected the focus term to centre at least one snippet")
        for result in results:
            self.assertIn("snippet", result)
            self.assertLessEqual(len(result["snippet"]), 220 + 6)
            self.assertIsInstance(result["source_length"], int)
            self.assertIsInstance(result["monetary_values"], list)
            # The excerpt must not drag the full XML along with it.
            self.assertNotIn("xml", result)

    @staticmethod
    def _text_search_service_response() -> dict[str, object]:
        return {
            "results": [
                {
                    "id": "00000000-0000-0000-0000-000000000005",
                    "agreement_uuid": "a1",
                    "section_uuid": "00000000-0000-0000-0000-000000000005",
                    "standard_id": [],
                    "verified": True,
                    "xml": (
                        "<section><text>The parties shall use reasonable best efforts "
                        "to complete the transaction promptly.</text></section>"
                    ),
                }
            ],
            "access": {"tier": "mcp", "message": None},
            "unique_agreement_count": 1,
            "total_agreement_count": 1,
            "page": 1,
            "page_size": 5,
            "total_count": 1,
            "total_count_is_approximate": False,
            "total_pages": 1,
            "has_next": False,
            "has_prev": False,
            "next_num": None,
            "prev_num": None,
            "count_metadata": {
                "mode": "exact",
                "method": "query_count",
                "planning_reliability": "high",
                "exact_count_requested": True,
            },
            "interpretation": {
                "applied_filters": [],
                "taxonomy_filters": [],
                "heuristics_used": [],
                "notes": [],
            },
        }

    def test_a_label_search_centers_each_snippet_on_the_words_behind_the_label(self):
        def search(arguments: dict[str, object]) -> tuple[dict[str, dict[str, Any]], list[str]]:
            payload = self._call_tool(
                "search_sections", {"include_snippet": True, "snippet_max_chars": 120, **arguments}
            ).get_json()["result"]["structuredContent"]
            return {row["agreement_uuid"]: row for row in payload["results"]}, payload["interpretation"]["notes"]

        rows, notes = search({"standard_id": ["2.1.1"]})
        # The words are spelled as in the section. A replaced label has no say.
        self.assertEqual(rows["a1"]["matched_terms"], ["participants in the industry"])
        self.assertIn("participants in the industry", rows["a1"]["snippet"])
        self.assertTrue(rows["a1"]["snippet"].startswith("..."))
        # Words that the section does not have leave its start, and a note says so.
        self.assertEqual(rows["a2"]["matched_terms"], [])
        self.assertTrue(rows["a2"]["snippet"].startswith("Material Adverse Effect excludes"))
        self.assertTrue(any("the start of its section" in note and "snippet_focus_terms" in note for note in notes))

        # A parent label finds its descendants, and matched_terms names only what the snippet shows.
        rows, notes = search({"standard_id": ["2.1"], "agreement_uuid": "a1"})
        self.assertEqual(rows["a1"]["matched_terms"], ["any effect except"])
        self.assertIn("any effect except", rows["a1"]["snippet"])
        self.assertFalse(any("the start of its section" in note for note in notes))

        # An explicit focus or a text query decides alone.
        for arguments, expected in (
            ({"snippet_focus_terms": ["reasonable"]}, ["reasonable"]),
            ({"text_query": "best efforts"}, ["best efforts"]),
        ):
            with (
                self.subTest(arguments=arguments),
                patch("backend.mcp.tools.handlers.sections.run_sections", return_value=self._text_search_service_response()),
                patch("backend.mcp.tools.handlers.sections.label_quotes") as quotes,
            ):
                rows, _ = search({"standard_id": ["2.1.1"], "text_match_mode": "phrase", **arguments})
                self.assertEqual([row["matched_terms"] for row in rows.values()], [expected])
                quotes.assert_not_called()

    def test_a_label_search_answers_when_the_label_words_cannot_be_read(self):
        def drop_or_restore(drop: bool) -> None:
            names = ("section_taxonomy_labels", "section_taxonomy_labels_away")
            old, new = names if drop else reversed(names)
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {old} RENAME TO {new}"))

        drop_or_restore(True)
        self.addCleanup(drop_or_restore, False)
        with self.assertLogs("backend.services.taxonomy_service", level="WARNING"):
            res = self._call_tool("search_sections", {"standard_id": ["2.1"], "include_snippet": True})
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(len(payload["results"]), 2)
        self.assertTrue(all(row["snippet"] and not row["matched_terms"] for row in payload["results"]))

    def test_search_sections_text_query_focuses_snippet_and_preserves_exact_agreement_count(self):
        service_response = self._text_search_service_response()
        with patch("backend.mcp.tools.handlers.sections.run_sections", return_value=service_response) as run_search:
            res = self._call_tool(
                "search_sections",
                {
                    "text_query": "reasonable best efforts",
                    "text_match_mode": "phrase",
                    "count_mode": "exact",
                    "include_snippet": True,
                    "page_size": 5,
                },
            )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["total_agreement_count"], 1)
        self.assertEqual(payload["page_unique_agreement_count"], 1)
        self.assertEqual(payload["results"][0]["matched_terms"], ["reasonable best efforts"])
        self.assertIn("reasonable best efforts", payload["results"][0]["snippet"])
        parsed_args = run_search.call_args.kwargs["parsed_args"]
        self.assertEqual(parsed_args["text_query"], "reasonable best efforts")
        self.assertEqual(parsed_args["text_match_mode"], "phrase")

    def test_search_sections_snippet_respects_phrase_boundaries_prefixes_and_explicit_focus(self):
        for overrides, expected in (
            ({}, "Reverse-Termination Fee"),
            ({"snippet_focus_terms": ["Recitals"]}, "Recitals"),
        ):
            with self.subTest(overrides=overrides):
                response = self._text_search_service_response()
                results = cast(list[dict[str, object]], response["results"])
                results[0]["xml"] = (
                    "<section><text>Recitals. " + "Background. " * 50
                    + "Parent pays a Reverse-Termination Fee.</text></section>"
                )
                with patch("backend.mcp.tools.handlers.sections.run_sections", return_value=response):
                    res = self._call_tool("search_sections", {
                        "text_query": "rev* termination fee",
                        "include_snippet": True,
                        "snippet_max_chars": 120,
                        **overrides,
                    })
                row = res.get_json()["result"]["structuredContent"]["results"][0]
                self.assertIn(expected, row["snippet"])
                self.assertEqual(row["matched_terms"], [expected])
                self.assertNotIn("xml", row)

    def test_search_sections_surfaces_text_search_service_errors_as_invalid_params(self):
        from marshmallow import ValidationError

        from backend.services.text_search_plans import (
            SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE,
            text_query_too_expensive_message,
        )

        for message in (SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE, text_query_too_expensive_message("phrase")):
            with self.subTest(message=message), patch(
                "backend.mcp.tools.handlers.sections.run_sections",
                side_effect=ValidationError({"text_query": [message]}),
            ):
                res = self._call_tool(
                    "search_sections",
                    {"text_query": "material adverse effect", "page_size": 5},
                )

            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body["error"]["code"], -32602)
            self.assertIn(message, body["error"]["message"])
            self.assertEqual(body["error"]["data"], {"text_query": [message]})

    def test_advice_for_a_search_that_is_too_broad_fits_the_match_mode(self):
        from sqlalchemy.exc import OperationalError

        too_slow = OperationalError("SELECT 1", {}, Exception(1969, "max_statement_time exceeded"))
        for mode in ("phrase", "all_terms", "any_terms"):
            with self.subTest(mode=mode), patch(
                "backend.services.sections_service._select_section_page", side_effect=too_slow
            ):
                res = self._call_tool(
                    "search_sections", {"text_query": "agreement party", "text_match_mode": mode}
                )
                message = res.get_json()["error"]["message"]
                self.assertEqual("filed_after" in message, mode == "phrase", message)
                self.assertEqual("text_match_mode=phrase" in message, mode != "phrase", message)

    def test_search_sections_text_query_rate_limit_is_enforced_and_resets(self):
        from backend.mcp.tools.handlers.common import _TEXT_QUERY_RATE_LIMIT_PER_MINUTE

        clock = {"now": 1000.0}
        text_search_args = {"text_query": "reasonable best efforts", "page_size": 5}
        with patch(
            "backend.mcp.tools.handlers.sections.run_sections",
            side_effect=lambda *_args, **_kwargs: self._text_search_service_response(),
        ), patch("backend.mcp.tools.handlers.common._search_rate_limit_now", side_effect=lambda: clock["now"]):
            for _ in range(_TEXT_QUERY_RATE_LIMIT_PER_MINUTE):
                res = self._call_tool("search_sections", text_search_args)
                self.assertEqual(res.status_code, 200)
                self.assertNotIn("error", res.get_json())

            clock["now"] += 30.0
            res = self._call_tool("search_sections", text_search_args)
            self.assertEqual(res.status_code, 200)
            error = res.get_json()["error"]
            self.assertEqual(error["code"], -32602)
            self.assertIn(
                f"Search rate limit reached ({_TEXT_QUERY_RATE_LIMIT_PER_MINUTE} search_sections calls with text_query",
                error["message"],
            )
            self.assertIn("Retry in 30 seconds", error["message"])
            self.assertEqual(
                error["data"],
                {
                    "category": "rate_limited",
                    "limit": "text_query",
                    "limit_per_minute": _TEXT_QUERY_RATE_LIMIT_PER_MINUTE,
                    "window_seconds": 60,
                    "retry_after_seconds": 30,
                    "retryable": True,
                },
            )

            # A client that waits exactly as long as the answer says gets its search.
            clock["now"] += 0.4
            error = self._call_tool("search_sections", text_search_args).get_json()["error"]
            self.assertIn("Retry in 30 seconds", error["message"])
            clock["now"] += error["data"]["retry_after_seconds"]
            res = self._call_tool("search_sections", text_search_args)
            self.assertEqual(res.status_code, 200)
            self.assertNotIn("error", res.get_json())

    def test_search_sections_without_text_query_does_not_consume_the_text_query_budget(self):
        from backend.mcp.tools.handlers.common import _TEXT_QUERY_RATE_LIMIT_PER_MINUTE

        with patch(
            "backend.mcp.tools.handlers.sections.run_sections",
            side_effect=lambda *_args, **_kwargs: self._text_search_service_response(),
        ):
            for _ in range(_TEXT_QUERY_RATE_LIMIT_PER_MINUTE):
                res = self._call_tool("search_sections", {"page_size": 5})
                self.assertEqual(res.status_code, 200)
                self.assertNotIn("error", res.get_json())

            res = self._call_tool("search_sections", {"text_query": "reasonable best efforts", "page_size": 5})
            self.assertEqual(res.status_code, 200)
            self.assertNotIn("error", res.get_json())

    def test_search_tools_share_a_per_account_rate_limit(self):
        from backend.mcp.tools.handlers.common import _SEARCH_RATE_LIMIT_PER_MINUTE

        with patch(
            "backend.mcp.tools.handlers.sections.run_sections",
            side_effect=lambda *_args, **_kwargs: self._text_search_service_response(),
        ), patch("backend.mcp.tools.handlers.common._search_rate_limit_now", return_value=1000.0):
            for index in range(_SEARCH_RATE_LIMIT_PER_MINUTE):
                if index % 3 == 0:
                    res = self._call_tool("search_sections", {"page_size": 5})
                elif index % 3 == 1:
                    res = self._call_tool("search_agreements", {"query": "Target"})
                else:
                    res = self._call_tool("search_tax_clauses", {})
                self.assertEqual(res.status_code, 200)
                self.assertNotIn("error", res.get_json())

            res = self._call_tool("search_agreements", {"query": "Target"})
            self.assertEqual(res.status_code, 200)
            error = res.get_json()["error"]
            self.assertEqual(error["code"], -32602)
            self.assertIn(
                f"Search rate limit reached ({_SEARCH_RATE_LIMIT_PER_MINUTE} search_* calls per minute",
                error["message"],
            )
            self.assertIn("Retry in 60 seconds", error["message"])
            self.assertEqual(
                error["data"],
                {
                    "category": "rate_limited",
                    "limit": "search",
                    "limit_per_minute": _SEARCH_RATE_LIMIT_PER_MINUTE,
                    "window_seconds": 60,
                    "retry_after_seconds": 60,
                    "retryable": True,
                },
            )

    def test_search_sections_omits_snippet_fields_by_default(self):
        res = self._call_tool("search_sections", {"page_size": 5})
        self.assertEqual(res.status_code, 200)
        for result in res.get_json()["result"]["structuredContent"]["results"]:
            self.assertNotIn("snippet", result)
            self.assertNotIn("monetary_values", result)

    def test_search_sections_drops_duplicate_id_and_scopes_agreement_count(self):
        res = self._call_tool("search_sections", {"page_size": 5})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        # `id` duplicated `section_uuid` verbatim; only the named field is returned now.
        for result in payload["results"]:
            self.assertNotIn("id", result)
            self.assertTrue(result["section_uuid"])
        # The count covers the current page only, so the name has to say so; an
        # unqualified name next to total_count reads as a corpus-wide figure.
        self.assertNotIn("unique_agreement_count", payload)
        self.assertIn("page_unique_agreement_count", payload)

    def test_invalid_uuid_error_names_the_offending_argument(self):
        res = self._call_tool("get_section_snippet", {"section_uuid": "not-a-real-uuid"})
        self.assertEqual(res.status_code, 200)
        error = res.get_json()["error"]
        self.assertEqual(error["code"], -32602)
        # Without the specific reason an agent cannot tell which argument to fix.
        self.assertIn("section_uuid", error["message"])

    def test_server_capabilities_tool(self):
        res = self._call_tool("get_server_capabilities", {"sections": ["server", "auth_help", "field_inventory", "concept_notes", "tool_limitations", "workflows", "tools"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["server"]["introspection_tool"], "get_server_capabilities")
        self.assertEqual(payload["server"]["metrics_tool"], "get_server_metrics")
        self.assertEqual(payload["server"]["transport"], "http_jsonrpc")
        # resources/list serves capabilities, auth-help, and the tools manifest.
        self.assertTrue(payload["server"]["resources_supported"])
        self.assertFalse(payload["server"]["resource_templates_supported"])
        self.assertTrue(payload["auth_help"]["login_required"])
        self.assertEqual(payload["auth_help"]["fulltext_scope"], "agreements:read_fulltext")
        self.assertTrue(payload["field_inventory"]["agreement_fields"])
        self.assertTrue(payload["concept_notes"])
        self.assertTrue(payload["tool_limitations"])
        search_agreements_tool = next(tool for tool in payload["tools"] if tool["name"] == "search_agreements")
        self.assertEqual(search_agreements_tool["pagination"], "page")
        self.assertEqual(search_agreements_tool["limits"]["default_page_size"], 25)
        self.assertEqual(search_agreements_tool["limits"]["max_page_size"], 100)
        self.assertEqual(search_agreements_tool["access"]["scope_behavior"], "strict_scope_required")
        self.assertTrue(search_agreements_tool["response_examples"])
        for tool in payload["tools"]:
            for example in tool["response_examples"]:
                self.assertTrue(example["description"].startswith("Response excerpt."), tool["name"])
        self.assertIn("agreements:search", search_agreements_tool["required_scopes"])
        self.assertTrue(search_agreements_tool["examples"])
        self.assertTrue(search_agreements_tool["negative_guidance"])
        get_agreement_tool = next(tool for tool in payload["tools"] if tool["name"] == "get_agreement")
        self.assertEqual(get_agreement_tool["access"]["redaction"], "redacted_without_fulltext_scope")
        self.assertEqual(get_agreement_tool["access"]["fulltext_scope"], "agreements:read_fulltext")
        workflow_names = [workflow["name"] for workflow in payload["workflows"]]
        self.assertIn("discover agreements by counsel", workflow_names)
        self.assertIn("map a plain-English concept to clause samples", workflow_names)

    def test_field_inventory_distinguishes_arguments_from_results(self):
        payload = self._call_tool(
            "get_server_capabilities", {"sections": ["field_inventory", "tools"]}
        ).get_json()["result"]["structuredContent"]
        fields = {
            field["name"]: field
            for group in payload["field_inventory"].values()
            for field in group
        }
        tools = {tool["name"]: tool for tool in payload["tools"]}
        for name, field in fields.items():
            with self.subTest(field=name):
                accepted = {tool for tool, spec in tools.items() if name in spec["input_schema"]["properties"]}
                returned = set(field["returned_by_tools"])
                self.assertCountEqual(field["accepted_by_tools"], accepted)
                self.assertCountEqual(field["applies_to_tools"], accepted | returned)
                self.assertTrue(returned.issubset(tools))

        for name in ("year", "target_pe", "transaction_price_total"):
            self.assertIn("search_tax_clauses", fields[name]["accepted_by_tools"])
            self.assertIn("get_agreements_batch", fields[name]["returned_by_tools"])
        self.assertIn("search_tax_clauses", fields["year"]["returned_by_tools"])
        self.assertNotIn("search_tax_clauses", fields["target_pe"]["returned_by_tools"])
        self.assertIn("search_sections", fields["target_pe"]["returned_by_tools"])
        self.assertIn("list_agreement_sections_batch", fields["year"]["returned_by_tools"])
        self.assertEqual(fields["filing_date"]["accepted_by_tools"], [])
        self.assertEqual(fields["any_counsel"]["returned_by_tools"], [])
        self.assertCountEqual(fields["xml"]["returned_by_tools"], ["search_sections", "get_section", "get_sections_batch"])
        self.assertIn("get_section_tax_clauses", fields["tax_standard_id"]["returned_by_tools"])
        self.assertIn("get_tax_clause_taxonomy", fields["tax_standard_id"]["returned_by_tools"])
        self.assertNotIn("get_section_tax_clauses", fields["standard_id"]["returned_by_tools"])

    def test_server_metrics_tool(self):
        self._call_tool("search_agreements", {"query": "Target"})
        self._call_tool("list_filter_options", {"fields": ["targets"]})

        res = self._call_tool("get_server_metrics", {})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["latency_bucket_bounds_ms"], [50, 100, 250, 500, 1000, 2500, 5000])
        self.assertIn("search_agreements", payload["tool_calls"])
        self.assertGreaterEqual(payload["tool_calls"]["search_agreements"]["calls"], 1)
        self.assertIn("get_server_metrics", payload["tool_calls"])

    def test_json_compatible_value_normalizes_dates_and_decimals(self):
        from backend.mcp.tools.shared import _json_compatible_value

        self.assertEqual(_json_compatible_value(date(2020, 1, 1)), "2020-01-01")
        self.assertEqual(_json_compatible_value(Decimal("12.50")), 12.5)

    def test_client_harness_compatibility_flow(self):
        client = McpClientHarness(self)
        init_payload = cast(dict[str, object], client.initialize()["result"])
        self.assertEqual(cast(dict[str, object], init_payload["serverInfo"])["name"], "pandects-mcp")

        tools = client.list_tools()
        self.assertIn("search_agreements", [tool["name"] for tool in tools])

        agreements_payload = client.call_tool("search_agreements", {"query": "Target"})
        agreement_results = cast(list[dict[str, object]], agreements_payload["results"])
        self.assertEqual(agreement_results[0]["agreement_uuid"], "a1")

        metrics_payload = client.call_tool("get_server_metrics", {})
        self.assertIn("search_agreements", cast(dict[str, object], metrics_payload["tool_calls"]))

    def test_live_http_transport_client_compatibility_flow(self):
        with LiveMcpHttpClientHarness(self) as client:
            init_payload = cast(dict[str, object], client.initialize()["result"])
            self.assertEqual(cast(dict[str, object], init_payload["serverInfo"])["name"], "pandects-mcp")

            tools = client.list_tools()
            self.assertIn("get_server_capabilities", [tool["name"] for tool in tools])

            capabilities_payload = client.call_tool("get_server_capabilities", {})
            self.assertEqual(cast(dict[str, object], capabilities_payload["server"])["transport"], "http_jsonrpc")

            agreements_payload = client.call_tool("search_agreements", {"query": "Target"})
            agreement_results = cast(list[dict[str, object]], agreements_payload["results"])
            self.assertEqual(agreement_results[0]["agreement_uuid"], "a1")

    def test_live_http_transport_filter_to_retrieval_workflow(self):
        with LiveMcpHttpClientHarness(self) as client:
            client.initialize()
            client.list_tools()

            filter_payload = client.call_tool("list_filter_options", {"fields": ["target_counsels"]})
            catalog_names = cast(list[str], filter_payload["target_counsels"])
            catalog_name = "Wachtell, Lipton, Rosen & Katz"
            self.assertIn(catalog_name, catalog_names)
            retrieval_param = cast(dict[str, str], filter_payload["retrieval_parameter_map"])["target_counsels"]

            agreements_payload = client.call_tool("search_agreements", {retrieval_param: [catalog_name]})
            agreement_results = cast(list[dict[str, object]], agreements_payload["results"])
            self.assertEqual(agreement_results[0]["agreement_uuid"], "a1")

    def test_live_http_transport_concept_to_snippet_workflow(self):
        with LiveMcpHttpClientHarness(self) as client:
            client.initialize()
            client.list_tools()

            suggestions = client.call_tool("suggest_clause_families", {"concept": "MAE carveouts", "top_k": 2})
            self.assertEqual(cast(list[dict[str, object]], suggestions["matches"])[0]["standard_id"], "2.1")
            snippet = client.call_tool(
                "get_section_snippet",
                {
                    "section_uuid": "00000000-0000-0000-0000-000000000003",
                    "focus_terms": ["disproportionate effects"],
                    "max_chars": 220,
                },
            )
            self.assertEqual(cast(str, snippet["section_uuid"]), "00000000-0000-0000-0000-000000000003")

    def test_live_http_transport_redaction_and_fulltext_workflow(self):
        with LiveMcpHttpClientHarness(self) as client:
            client.initialize()
            client.list_tools()

            redacted_payload = client.call_tool("get_agreement", {"agreement_uuid": "a1", "include_xml": True})
            self.assertTrue(cast(bool, redacted_payload["is_redacted"]))

        with LiveMcpHttpClientHarness(
            self,
            scope="sections:search agreements:search agreements:read agreements:read_fulltext",
        ) as fulltext_client:
            fulltext_client.initialize()
            fulltext_client.list_tools()
            fulltext_payload = fulltext_client.call_tool("get_agreement", {"agreement_uuid": "a1", "include_xml": True})
            self.assertFalse(cast(bool, fulltext_payload["is_redacted"]))

    def test_duplicate_taxonomy_labels_are_qualified(self):
        """Repeated leaf labels must be separable without reading `path`.

        The reps taxonomy carries the same leaf label under Buyer/Parent and under
        Company/Seller, and both copies score identically, so `label` alone gives a
        caller no way to pick the intended side.
        """
        from backend.mcp.tools.taxonomy_match import _TaxonomyEntry, _qualified_labels_by_standard_id

        buyer = _TaxonomyEntry(
            standard_id="7d38121617c8fc25",
            label="Absence of Certain Changes; No MAE (rep)",
            path=(
                "Representations and Warranties (Buyer/Parent)",
                "Financial",
                "Absence of Certain Changes; No MAE (rep)",
            ),
        )
        seller = _TaxonomyEntry(
            standard_id="5183a719286b2453",
            label="Absence of Certain Changes; No MAE (rep)",
            path=(
                "Representations and Warranties (Company/Seller)",
                "Financial",
                "Absence of Certain Changes; No MAE (rep)",
            ),
        )
        unique = _TaxonomyEntry(
            standard_id="1314b4b7cda311c9",
            label="Material Adverse Effect (MAE) Condition",
            path=("Conditions to Closing", "Mutual Conditions", "Material Adverse Effect (MAE) Condition"),
        )
        qualified = _qualified_labels_by_standard_id([buyer, seller, unique])

        self.assertEqual(
            qualified[buyer.standard_id],
            "Absence of Certain Changes; No MAE (rep) [Representations and Warranties (Buyer/Parent)]",
        )
        self.assertEqual(
            qualified[seller.standard_id],
            "Absence of Certain Changes; No MAE (rep) [Representations and Warranties (Company/Seller)]",
        )
        self.assertNotEqual(qualified[buyer.standard_id], qualified[seller.standard_id])
        # A label nobody else uses is left exactly as-is.
        self.assertEqual(qualified[unique.standard_id], unique.label)

    def test_qualified_label_is_unique_when_whole_path_repeats(self):
        """One branch carries the same label at L1, L2 and L3.

        Qualifying by the distinguishing path segment yields "X [X]" for every node in
        that chain, which is both useless and still ambiguous, so the id has to take
        over. qualified_label is advertised as unique; that has to hold here too.
        """
        from backend.mcp.tools.taxonomy_match import _TaxonomyEntry, _qualified_labels_by_standard_id

        label = "Other / Unclassified"
        chain = [
            _TaxonomyEntry(standard_id="0ad1b84683b8ee41", label=label, path=(label,)),
            _TaxonomyEntry(standard_id="633a81b264d881bd", label=label, path=(label, label)),
            _TaxonomyEntry(standard_id="fa5e1a0374f222f5", label=label, path=(label, label, label)),
        ]
        qualified = _qualified_labels_by_standard_id(chain)

        self.assertEqual(len(set(qualified.values())), len(chain))
        for entry in chain:
            self.assertEqual(qualified[entry.standard_id], f"{label} [{entry.standard_id}]")

    def test_qualified_labels_are_unique_across_a_mixed_taxonomy(self):
        """The uniqueness guarantee must hold over the whole entry set, not per group."""
        from backend.mcp.tools.taxonomy_match import _TaxonomyEntry, _qualified_labels_by_standard_id

        entries = [
            _TaxonomyEntry("a1", "Notices", ("Buyer", "General", "Notices")),
            _TaxonomyEntry("a2", "Notices", ("Buyer", "General", "Notices")),
            _TaxonomyEntry("a3", "Notices", ("Seller", "General", "Notices")),
            _TaxonomyEntry("b1", "Tax", ("Buyer", "Tax")),
            _TaxonomyEntry("b2", "Tax", ("Seller", "Tax")),
            _TaxonomyEntry("c1", "Solo", ("Buyer", "Misc", "Solo")),
        ]
        qualified = _qualified_labels_by_standard_id(entries)

        self.assertEqual(len(set(qualified.values())), len(entries))
        # Two nodes share an identical path, so only the id can separate them.
        self.assertEqual(qualified["a1"], "Notices [a1]")
        self.assertEqual(qualified["a2"], "Notices [a2]")
        # A group that a path segment does separate keeps the readable qualifier.
        self.assertEqual(qualified["b1"], "Tax [Buyer]")
        self.assertEqual(qualified["c1"], "Solo")

    def test_suggest_clause_families_exposes_qualified_label(self):
        res = self._call_tool("suggest_clause_families", {"concept": "termination"})
        self.assertEqual(res.status_code, 200)
        matches = res.get_json()["result"]["structuredContent"]["matches"]
        self.assertTrue(matches)
        for match in matches:
            self.assertIn("qualified_label", match)
            self.assertIn("label_is_ambiguous", match)
            if not match["label_is_ambiguous"]:
                self.assertEqual(match["qualified_label"], match["label"])

    def test_wrong_namespace_taxonomy_id_is_reported_not_silently_dropped(self):
        """A clause-family id passed to a tax tool must not read as a real absence.

        The two taxonomies use different id prefixes, and an id from the wrong namespace
        matches nothing. Without a warning the empty result is indistinguishable from
        "this agreement has no such tax clauses", which is a confident false negative.
        """
        clause_family_id = "ma.termination.fee.target"
        cases: tuple[tuple[str, dict[str, object]], ...] = (
            ("search_tax_clauses", {"tax_standard_id": [clause_family_id]}),
            (
                "get_agreement_tax_clauses",
                {"agreement_uuid": "a1", "tax_standard_id": [clause_family_id]},
            ),
            (
                "get_section_tax_clauses",
                {
                    "section_uuid": "00000000-0000-0000-0000-000000000001",
                    "tax_standard_id": [clause_family_id],
                },
            ),
        )
        for tool, args in cases:
            with self.subTest(tool=tool):
                res = self._call_tool(tool, args, scope="agreements:read")
                self.assertEqual(res.status_code, 200)
                payload = res.get_json()["result"]["structuredContent"]
                interpretation = payload.get("interpretation")
                self.assertIsNotNone(
                    interpretation, f"{tool} dropped an unknown tax_standard_id silently"
                )
                self.assertEqual(
                    interpretation["unrecognized_tax_standard_ids"], [clause_family_id]
                )
                self.assertEqual(payload["total_count"], 0)
                self.assertIn("match no clauses", interpretation["notes"][0])
                mixed = self._call_tool(
                    tool, {**args, "tax_standard_id": [clause_family_id, "tax_transfer"]},
                    scope="agreements:read",
                ).get_json()["result"]["structuredContent"]
                self.assertEqual(mixed["total_count"], 1)
                rows = mixed["results"] if tool == "search_tax_clauses" else mixed["clauses"]
                self.assertEqual([row["clause_uuid"] for row in rows], ["clause-a1-1"])
                # The ma. prefix is called out so the agent knows which namespace it used.
                self.assertTrue(
                    any("clause-family" in note for note in interpretation["notes"])
                )

    def test_valid_tax_standard_id_reports_no_interpretation(self):
        res = self._call_tool(
            "get_agreement_tax_clauses",
            {"agreement_uuid": "a1", "tax_standard_id": ["tax_transfer"]},
            scope="agreements:read",
        )
        payload = res.get_json()["result"]["structuredContent"]
        self.assertNotIn("interpretation", payload)

    def test_list_agreements_reports_unrecognized_standard_ids(self):
        """standard_id documents this contract; list_agreements was not honouring it."""
        res = self._call_tool(
            "list_agreements", {"standard_id": ["tax.3.1", "notarealid00000"]}
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        interpretation = payload.get("interpretation")
        self.assertIsNotNone(interpretation)
        self.assertEqual(
            interpretation["unrecognized_standard_ids"], ["tax.3.1", "notarealid00000"]
        )

    def test_section_outlines_explain_a_standard_id_filter(self):
        coverage = "Taxonomy labels cover part of the agreements."
        for tool, args in (
            ("list_agreement_sections", {"agreement_uuid": "a1"}),
            ("list_agreement_sections_batch", {"agreement_uuids": ["a1", "missing"]}),
        ):
            with self.subTest(tool=tool):
                payload = self._call_tool(tool, {**args, "standard_id": ["2.1", "ma.typo"]}).get_json()
                interpretation = payload["result"]["structuredContent"]["interpretation"]
                self.assertEqual(interpretation["unrecognized_standard_ids"], ["ma.typo"])
                self.assertTrue(any(note.startswith(coverage) for note in interpretation["notes"]))
                self.assertTrue(any("ma.typo" in note for note in interpretation["notes"]))
                # A known id that matches no heading still gets the note about the labels.
                payload = self._call_tool(tool, {**args, "standard_id": ["1.1.1"]}).get_json()
                content = payload["result"]["structuredContent"]
                self.assertNotIn("unrecognized_standard_ids", content["interpretation"])
                self.assertTrue(any(note.startswith(coverage) for note in content["interpretation"]["notes"]))
                if tool == "list_agreement_sections_batch":
                    self.assertEqual(content["interpretation"]["unresolved_agreement_uuids"], ["missing"])
        unfiltered = self._call_tool("list_agreement_sections", {"agreement_uuid": "a1"}).get_json()
        self.assertNotIn("interpretation", unfiltered["result"]["structuredContent"])

    def test_a_text_search_says_that_headings_are_not_searched(self):
        def notes(**args: object) -> list[str]:
            # SQLite has no MATCH. For common words, the date-ordered plan needs none.
            with patch("backend.services.sections_service.word_frequency", return_value="many"):
                payload = self._call_tool("search_sections", args).get_json()["result"]["structuredContent"]
            return [note for note in payload["interpretation"]["notes"] if "headings" in note]

        (note,) = notes(text_query="agreement")
        self.assertIn("suggest_clause_families", note)
        self.assertIn("Only part of the agreements have labels", note)
        # With a standard_id the client already searches by subject.
        (note,) = notes(text_query="agreement", standard_id=["2.1"])
        self.assertNotIn("suggest_clause_families", note)
        self.assertEqual(notes(standard_id=["2.1"]), [])

    def test_text_query_descriptions_say_that_headings_are_not_searched(self):
        from backend.mcp.tools import _tool_spec_map
        from backend.schemas.sections import SectionsArgsSchema

        spec = _tool_spec_map()["search_sections"]
        self.assertIn("not its heading", spec.description)
        argument = cast(dict[str, dict[str, dict[str, str]]], spec.input_schema)["properties"]["text_query"]
        self.assertIn("not headings", argument["description"])
        self.assertIn("section heading", SectionsArgsSchema().fields["text_query"].metadata["description"])

    def test_a_sector_code_also_matches_its_subsectors(self):
        from backend.services.taxonomy_service import clear_reference_caches

        def run(sql: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(sql))

        def restore() -> None:
            for table in ("agreements", "latest_sections_search"):
                run(f"UPDATE {table} SET target_industry = 'tech', acquirer_industry = 'tech' "
                    "WHERE agreement_uuid IN ('a1', 'a2')")
            run("DELETE FROM naics_sectors WHERE sector_code IN (44, 45)")

        clear_reference_caches()
        self.addCleanup(clear_reference_caches)
        self.addCleanup(restore)
        run("INSERT INTO naics_sectors (super_sector, sector_group, sector_desc, sector_code) "
            "VALUES ('Services', 'Trade', 'Retail Trade', 44), ('Services', 'Trade', 'Retail Trade', 45)")
        for table in ("agreements", "latest_sections_search"):
            for agreement, code in (("a1", "445"), ("a2", "44")):
                run(f"UPDATE {table} SET target_industry = '{code}', acquirer_industry = '{code}' "
                    f"WHERE agreement_uuid = '{agreement}'")

        def found(rows: list[dict[str, object]]) -> set[object]:
            return {row["agreement_uuid"] for row in rows}

        for field in ("target_industry", "acquirer_industry"):
            for codes, expected in ((["44"], {"a1", "a2"}), (["445"], {"a1"}), (["445", "45"], {"a1"})):
                with self.subTest(field=field, codes=codes):
                    args = {field: codes, "page_size": 25}
                    for tool in ("search_agreements", "list_agreements", "search_sections", "search_tax_clauses"):
                        payload = self._call_tool(tool, args).get_json()["result"]["structuredContent"]
                        rows = found(payload["results"])
                        self.assertEqual(rows, rows & expected if tool == "search_tax_clauses" else expected, tool)
                        notes = payload.get("interpretation", {}).get("notes", [])
                        self.assertEqual(
                            [note for note in notes if "sector" in note],
                            [f"{field} 44 is one part of the NAICS sector Retail Trade, which has the codes "
                             "44, 45. Add 45 for the whole sector."] if codes == ["44"] else
                            ([f"{field} 45 is one part of the NAICS sector Retail Trade, which has the codes "
                              "44, 45. Add 44 for the whole sector."] if "45" in codes else []),
                        )
                        self.assertFalse([note for note in notes if '"44"' in note], notes)
                    for path in ("/v1/agreements", "/v1/search/agreements", "/v1/sections"):
                        body = self.client.get(path, query_string=args).get_json()
                        self.assertEqual(found(body["results"]), expected, path)

        # The option lists offer the sector of a code even if no agreement stores the sector itself.
        run("UPDATE agreements SET target_industry = '455' WHERE agreement_uuid = 'a2'")
        options = self._call_tool("list_filter_options", {"fields": ["target_industries"]}).get_json()
        content = options["result"]["structuredContent"]
        self.assertTrue({"44", "445", "45", "455"} <= set(content["target_industries"]))
        self.assertEqual(content["industry_labels"]["45"], "Retail Trade")

    def test_searches_name_unknown_filter_values(self):
        cases = (
            ({"target_counsel": ["Kirkland & Ellis LLP", "Wachtell, Lipton, Rosen & Katz"]}, "Kirkland & Ellis LLP", "get_counsel_catalog"),
            ({"deal_status": ["completed"]}, "completed", '["deal_statuses"]'),
            ({"deal_type": ["tender offer", "merger"]}, "tender offer", '["deal_types"]'),
            ({"target_industry": ["Technology"]}, "Technology", '["target_industries"]'),
            ({"target": ["Target"]}, "Target", "search_agreements(query=...)"),
        )
        scope = "agreements:search sections:search agreements:read"
        for tool in ("search_agreements", "list_agreements", "search_sections", "search_tax_clauses"):
            for args, value, source in cases:
                with self.subTest(tool=tool, args=args):
                    payload = self._call_tool(tool, args, scope=scope).get_json()["result"]["structuredContent"]
                    (note,) = [note for note in payload["interpretation"]["notes"] if note.startswith("Unknown ")]
                    self.assertIn(f"Unknown {next(iter(args))} value, so it matches nothing: \"{value}\".", note)
                    self.assertIn(source, note)
            with self.subTest(tool=tool, args="known values"):
                payload = self._call_tool(
                    tool, {"target": ["Target A"], "deal_status": ["complete"], "acquirer_counsel": ["Skadden, Arps, Slate, Meagher & Flom LLP"]}, scope=scope
                ).get_json()["result"]["structuredContent"]
                notes = payload.get("interpretation", {}).get("notes", [])
                self.assertFalse([note for note in notes if note.startswith("Unknown ")])

    def test_category_values_compare_as_the_database_does(self):
        from sqlalchemy import Enum
        from backend.services.agreements.filter_options import unknown_filter_values

        deps = Mock()
        deps.Agreements.deal_status.type = Enum("pending", "complete", "cancelled")
        known = ["Complete", "complété", "complete  ", "complete\u00a0"]
        unknown = ["completed", " complete", "complete\t", "", " "]
        self.assertEqual(
            unknown_filter_values(deps, {"deal_status": [*known, *unknown]}), {"deal_status": unknown}
        )
        # MariaDB has no index on most category columns.
        deps.db.session.execute.assert_not_called()
        deps.db.session.query.assert_not_called()

    def test_agreements_sort_by_value_as_in_rest(self):
        def set_prices(first: str | None, second: str | None) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text("UPDATE agreements SET transaction_price_total = :price WHERE agreement_uuid = :id"),
                    [{"id": "a1", "price": first}, {"id": "a2", "price": second}],
                )

        self.addCleanup(set_prices, None, None)
        for prices, direction, expected in (
            # Text order would put 9000000 above 100000000.
            (("9000000", "100000000"), "desc", ["a2", "a1"]),
            (("9000000", "100000000"), "asc", ["a1", "a2"]),
            ((None, "5"), "asc", ["a2", "a1"]),
            ((None, "5"), "desc", ["a2", "a1"]),
        ):
            with self.subTest(prices=prices, direction=direction):
                set_prices(*prices)
                payload = self._call_tool(
                    "search_agreements", {"sort_by": "value", "sort_dir": direction}
                ).get_json()["result"]["structuredContent"]
                self.assertEqual([row["agreement_uuid"] for row in payload["results"]], expected)
                values = {row["agreement_uuid"]: row["transaction_price_total"] for row in payload["results"]}
                self.assertEqual(values, {"a1": prices[0] and float(prices[0]), "a2": float(str(prices[1]))})
                rest = self.client.get(
                    "/v1/search/agreements", query_string={"sort_by": "value", "sort_direction": direction}
                ).get_json()
                self.assertEqual([row["agreement_uuid"] for row in rest["results"]], expected)
        plain = self._call_tool("search_agreements", {}).get_json()["result"]["structuredContent"]["results"]
        self.assertNotIn("transaction_price_total", plain[0])
        only = self._call_tool("search_agreements", {"fields": ["transaction_price_total"]}).get_json()
        self.assertEqual(
            set(only["result"]["structuredContent"]["results"][0]), {"agreement_uuid", "transaction_price_total"}
        )

    def test_search_agreements_tells_the_status_of_the_largest_deals(self):
        def search(arguments: dict[str, object]) -> dict[str, Any]:
            return self._call_tool("search_agreements", arguments).get_json()["result"]["structuredContent"]

        def is_noted(payload: dict[str, Any]) -> bool:
            return any("cancelled deals are included" in note for note in payload["interpretation"]["notes"])

        with self.app.app_context():
            status = self.app_module.db.session.execute(
                text("SELECT deal_status FROM agreements WHERE agreement_uuid = 'a1'")
            ).scalar_one()
        by_value = search({"sort_by": "value"})
        self.assertEqual({r["agreement_uuid"]: r["deal_status"] for r in by_value["results"]}["a1"], status)
        self.assertTrue(is_noted(by_value))
        self.assertFalse(is_noted(search({"sort_by": "value", "deal_status": ["complete"]})))
        # The note sends the reader to the rows only if they have the status.
        for fields, where in ((None, "in each row"), (["deal_status"], "in each row"), (["target"], "add it to fields")):
            with self.subTest(fields=fields):
                payload = search({"sort_by": "value", **({"fields": fields} if fields else {})})
                self.assertEqual("deal_status" in payload["results"][0], where == "in each row")
                self.assertTrue(any(where in note for note in payload["interpretation"]["notes"]))

        plain = search({})
        self.assertNotIn("deal_status", plain["results"][0])
        self.assertFalse(is_noted(plain))
        for row in search({"fields": ["deal_status"]})["results"]:
            self.assertEqual(set(row), {"agreement_uuid", "deal_status"})

    def test_tools_without_arguments_refuse_a_filter(self):
        from backend.mcp.tools import tool_definitions

        names = [tool["name"] for tool in tool_definitions() if not tool["inputSchema"]["properties"]]
        self.assertIn("get_agreements_summary", names)
        self.assertGreaterEqual(len(names), 5)
        for name in names:
            with self.subTest(tool=name):
                error = self._call_tool(name, {"year": [2024]}).get_json()["error"]
                self.assertEqual(error["code"], -32602)
                self.assertIn("year", json.dumps(error["data"]))
                self.assertIn("result", self._call_tool(name, {}).get_json())

    def test_texts_say_that_text_query_matches_whole_words_and_how_to_count_a_tax_clause(self):
        from backend.mcp.tools import tool_definitions

        tool = next(tool for tool in tool_definitions() if tool["name"] == "search_sections")
        argument = tool["inputSchema"]["properties"]["text_query"]["description"]
        for description in (tool["description"], argument):
            self.assertIn("hole words", description)
            self.assertIn("pandemic*", description)

        def notes(tool: str, arguments: dict[str, object]) -> str:
            payload = self._call_tool(tool, arguments).get_json()["result"]["structuredContent"]
            return " ".join(payload["interpretation"]["notes"])

        self.assertIn("divide total_agreement_count by", notes("search_tax_clauses", {"tax_standard_id": ["1.1"]}))
        self.assertNotIn("divide total_agreement_count by", notes("search_sections", {"standard_id": ["2.1"]}))

    def test_agreement_tax_clauses_follow_the_document(self):
        early, late = "00000000-0000-0000-0000-000000000003", "00000000-0000-0000-0000-000000000001"

        def write(*statements: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                for statement in statements:
                    conn.execute(text(statement))

        self.addCleanup(
            write,
            "DELETE FROM clauses WHERE clause_uuid = 'clause-early'",
            "UPDATE sections SET article_order = NULL, section_order = NULL WHERE agreement_uuid = 'a1'",
        )
        write(
            "INSERT INTO clauses (clause_uuid, agreement_uuid, section_uuid, xml_version, module, clause_order, "
            "anchor_label, start_char, end_char, clause_text, source_method, context_type) VALUES "
            f"('clause-early', 'a1', '{early}', 1, 'tax', 1, '(a)', 0, 5, 'Taxes', 'enumerated_split', 'operative')",
            f"UPDATE sections SET article_order = 2, section_order = 1 WHERE section_uuid = '{early}'",
            f"UPDATE sections SET article_order = 2, section_order = 2 WHERE section_uuid = '{late}'",
        )
        expected = ["clause-early", "clause-a1-1", "clause-a1-2"]
        rest = self.client.get("/v1/agreements/a1/tax-clauses").get_json()
        self.assertEqual([row["clause_uuid"] for row in rest["clauses"]], expected)
        pages = [
            self._call_tool("get_agreement_tax_clauses", {"agreement_uuid": "a1", "page_size": 1, "page": page})
            .get_json()["result"]["structuredContent"]["clauses"][0]["clause_uuid"]
            for page in (1, 2, 3)
        ]
        self.assertEqual(pages, expected)

    def test_a_range_that_ends_before_it_starts_is_named(self):
        years: dict[str, object] = {"year_min": 2022, "year_max": 2020}
        dates: dict[str, object] = {"filed_after": "2021-01-01", "filed_before": "2021-01-01"}
        for tool in ("search_agreements", "list_agreements", "search_sections"):
            for arguments, wanted in ((years, "year_min 2022 is later"), (dates, "filed_after 2021-01-01 is not earlier")):
                with self.subTest(tool=tool, wanted=wanted):
                    payload = self._call_tool(tool, arguments).get_json()["result"]["structuredContent"]
                    self.assertEqual(payload["results"], [])
                    self.assertIn(wanted, " ".join(payload["interpretation"]["notes"]))
        trends = self._call_tool("get_agreement_trends", years).get_json()["result"]["structuredContent"]
        self.assertIn("year_min 2022 is later", trends["year_filter"]["note"])
        good = self._call_tool("search_agreements", {"year_min": 2020, "year_max": 2020}).get_json()
        self.assertNotIn("No year matches", json.dumps(good))

    def test_list_agreements_cursor_refuses_other_filters(self):
        def page(arguments: dict[str, object]) -> dict[str, Any]:
            return self._call_tool("list_agreements", {"page_size": 1, **arguments}).get_json()

        filters: dict[str, object] = {"year": [2020, 2021], "year_min": 2019}
        cursor = page(filters)["result"]["structuredContent"]["next_cursor"]
        self.assertIsNotNone(cursor)
        for changed in ({}, {"year": [2020, 2021]}, {**filters, "deal_type": ["merger"]}, {**filters, "year_min": 2020}):
            with self.subTest(changed=changed):
                error = page({**changed, "cursor": cursor})["error"]
                self.assertEqual(error["code"], -32602)
                self.assertIn("other filters", error["message"])
        # The order of a list, the page size, and the shown fields can change.
        again: dict[str, object] = {"year": [2021, 2020], "year_min": 2019, "page_size": 5, "fields": ["target"], "cursor": cursor}
        self.assertEqual(
            [row["agreement_uuid"] for row in page(again)["result"]["structuredContent"]["results"]], ["a2"]
        )

    def test_unknown_ids_are_named(self):
        section = "00000000-0000-0000-0000-000000000001"
        for tool in ("search_agreements", "list_agreements", "search_sections", "search_tax_clauses"):
            # a3 has no current XML, so no search returns it.
            for args, named in (
                ({"agreement_uuid": "a3"}, ["agreement_uuid"]),
                ({"agreement_uuid": "zz", "section_uuid": "zz"}, ["agreement_uuid", "section_uuid"]),
                ({"agreement_uuid": "a1", "section_uuid": section}, []),
            ):
                with self.subTest(tool=tool, args=args):
                    payload = self._call_tool(tool, args).get_json()["result"]["structuredContent"]
                    notes = payload.get("interpretation", {}).get("notes", [])
                    unknown = [note for note in notes if note.startswith("Unknown ")]
                    self.assertEqual([note.split()[1].rstrip(",") for note in unknown], named, notes)

    def test_tax_searches_say_that_representations_are_left_out(self):
        for args, expected in (
            ({}, True),
            ({"tax_standard_id": ["tax_transfer"]}, True),
            ({"include_rep_warranty": True}, False),
            ({"include_rep_warranty": False}, False),
        ):
            with self.subTest(args=args):
                payload = self._call_tool("search_tax_clauses", args).get_json()["result"]["structuredContent"]
                notes = payload.get("interpretation", {}).get("notes", [])
                self.assertEqual(any("representations and warranties are left out" in note for note in notes), expected)

    def test_blank_filter_values_are_named(self):
        for field, value in (("target", ""), ("acquirer_industry", " "), ("deal_status", "\t")):
            with self.subTest(field=field):
                payload = self._call_tool("list_agreements", {field: [value]}).get_json()["result"]["structuredContent"]
                self.assertEqual(payload["results"], [])
                self.assertIn(f"Unknown {field} value, so it matches nothing: {json.dumps(value)}.", payload["interpretation"]["notes"][0])

    def test_unknown_filter_values_share_one_bounded_statement(self):
        from sqlalchemy import event

        checks: list[tuple[str, float]] = []

        def record(_conn, _cursor, statement, _parameters, context, _many):
            seconds = context.execution_options.get("max_statement_time")
            if seconds is not None:
                checks.append((statement, seconds))

        # The summary does not have Company B yet, as after an ingest.
        values = ["Target A", "Company B", *(f"zz {index}" for index in range(400))]
        with self.app.app_context():
            engine = self.app_module.db.engine
        event.listen(engine, "before_cursor_execute", record)
        self.addCleanup(event.remove, engine, "before_cursor_execute", record)
        payload = self._call_tool("list_agreements", {"target": values}).get_json()["result"]["structuredContent"]
        self.assertCountEqual([row["target"] for row in payload["results"]], ["Target A", "Company B"])
        unknown_note, limit_note = payload["interpretation"]["notes"]
        self.assertEqual(unknown_note.count('"zz '), 98)
        self.assertNotIn("Company B", unknown_note)
        self.assertEqual(limit_note, "Only the first 100 target values were checked.")
        # One read of the summary, then one of the agreements for the values that it lacks.
        self.assertEqual(
            ["agreement_filter_option_summary" in statement for statement, _ in checks], [True, False]
        )
        for _, seconds in checks:
            self.assertGreater(seconds, 0)
            self.assertLessEqual(seconds, 2)

    def test_a_failed_filter_value_check_keeps_the_results(self):
        from sqlalchemy.exc import OperationalError
        from backend.services.agreements import filter_options

        failure = OperationalError("SELECT 1", {}, Exception("max_statement_time exceeded"))
        args = {"target": ["Target A", "Nobody"]}
        scope = "agreements:search sections:search agreements:read"
        for tool in ("search_agreements", "list_agreements", "search_sections", "search_tax_clauses"):
            with self.subTest(tool=tool):
                with (
                    patch.object(filter_options, "_values_without_an_agreement", side_effect=failure) as check,
                    patch.object(self.app_module.db.session, "rollback", wraps=self.app_module.db.session.rollback) as rollback,
                    self.assertLogs(filter_options.logger, "WARNING"),
                ):
                    payload = self._call_tool(tool, args, scope=scope).get_json()["result"]["structuredContent"]
                check.assert_called_once()
                rollback.assert_called()
                self.assertTrue(payload["results"])
                notes = payload.get("interpretation", {}).get("notes", [])
                self.assertFalse([note for note in notes if note.startswith("Unknown ")])

    def test_search_tax_clauses_omits_duplicate_id_field(self):
        res = self._call_tool(
            "search_tax_clauses", {"tax_standard_id": ["tax_transfer"]}, scope="agreements:read"
        )
        results = res.get_json()["result"]["structuredContent"]["results"]
        self.assertTrue(results)
        for result in results:
            self.assertNotIn("id", result)
            self.assertIn("clause_uuid", result)

    def test_search_sections_metadata_omits_duplicated_top_level_price(self):
        res = self._call_tool(
            "search_sections",
            {"metadata": ["transaction_price_total", "deal_type"]},
            scope="sections:search",
        )
        results = res.get_json()["result"]["structuredContent"]["results"]
        self.assertTrue(results)
        for result in results:
            self.assertIn("transaction_price_total", result)
            self.assertNotIn("transaction_price_total", result.get("metadata", {}))
            self.assertIn("deal_type", result["metadata"])

        # Requesting only the duplicated field leaves nothing to put in the block, which
        # must drop it rather than emit an empty object or fail output validation.
        only_price = self._call_tool(
            "search_sections",
            {"metadata": ["transaction_price_total"]},
            scope="sections:search",
        )
        self.assertEqual(only_price.status_code, 200)
        only_price_results = only_price.get_json()["result"]["structuredContent"]["results"]
        self.assertTrue(only_price_results)
        for result in only_price_results:
            self.assertNotIn("metadata", result)
            self.assertIn("transaction_price_total", result)

    def test_search_sections_metadata_industry_label_does_not_leak_unrequested_side(self):
        """_decorate_industry_labels must respect the `metadata` projection: requesting
        only target_industry must not also inject an acquirer_industry_label the caller
        never asked for. a1's target_industry='tech' has no NAICS catalog entry, so the
        label is null -- still present, but only for the requested side.
        """
        res = self._call_tool(
            "search_sections",
            {"metadata": ["target_industry"], "agreement_uuid": "a1"},
            scope="sections:search",
        )
        self.assertEqual(res.status_code, 200)
        results = res.get_json()["result"]["structuredContent"]["results"]
        self.assertTrue(results)
        for result in results:
            metadata = result["metadata"]
            self.assertIn("target_industry_label", metadata)
            self.assertIsNone(metadata["target_industry_label"])
            self.assertNotIn("acquirer_industry", metadata)
            self.assertNotIn("acquirer_industry_label", metadata)

    def test_capabilities_resources_supported_matches_resources_list(self):
        """The declared capability must track what resources/list actually serves.

        These drifted apart: three resources were served while capabilities advertised
        resources_supported=false, so a caller trusting the declaration never read them.
        """
        client = self.app.test_client()
        listed = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 402, "method": "resources/list"},
        )
        self.assertEqual(listed.status_code, 200)
        resources = listed.get_json()["result"]["resources"]
        res = self._call_tool("get_server_capabilities", {"sections": ["server"]})
        self.assertEqual(res.status_code, 200)
        declared = res.get_json()["result"]["structuredContent"]["server"]["resources_supported"]
        self.assertEqual(declared, bool(resources))

    def test_tools_list_is_self_describing_for_tool_search(self):
        # Tool-search hosts load one tool definition at a time and show the model only
        # name, description and inputSchema, so each description must carry its own
        # selection guidance, fit the 4,096-character cut, and annotations must be the
        # standard MCP behavior hints rather than custom keys hosts never surface.
        import backend.mcp.tools as tools_module

        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 403, "method": "tools/list"},
        )
        self.assertEqual(res.status_code, 200)
        tools = res.get_json()["result"]["tools"]
        specs = tools_module._tool_spec_map()
        self.assertEqual([tool["name"] for tool in tools], [spec.name for spec in tools_module._tool_specs()])
        for tool in tools:
            spec = specs[tool["name"]]
            with self.subTest(tool=tool["name"]):
                self.assertTrue(tool["title"])
                self.assertLessEqual(len(tool["description"]), 4096)
                self.assertTrue(tool["description"].startswith(spec.description))
                self.assertIn(spec.selection_hint, tool["description"])
                for note in spec.negative_guidance:
                    self.assertIn(note, tool["description"])
                self.assertEqual(
                    set(tool["annotations"]),
                    {"title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"},
                )
                self.assertEqual(tool["annotations"]["readOnlyHint"], tool["name"] != "submit_feedback")
                self.assertFalse(tool["annotations"]["destructiveHint"])
                self.assertEqual(tool["_meta"]["pandects/requiredScopes"], list(spec.scopes))
                self.assertNotIn("examples", tool)

    def test_the_counsel_catalog_description_holds_no_count_that_can_go_stale(self):
        from backend.mcp.tools import _tool_spec_map

        self.assertNotRegex(_tool_spec_map()["get_counsel_catalog"].description, r"\d")

    def test_search_tools_document_every_consideration_type(self):
        from backend.mcp.tools import _tool_spec_map

        for name in ("search_agreements", "list_agreements", "search_sections", "search_tax_clauses"):
            with self.subTest(tool=name):
                properties = _tool_spec_map()[name].input_schema["properties"]
                fields = cast(dict[str, dict[str, str]], properties)
                for value in ("cash", "stock", "mixed", "assets", "unknown"):
                    self.assertIn(value, fields["transaction_consideration"]["description"])

    def test_search_tools_distinguish_sponsor_control_from_sponsor_buyers(self):
        from backend.mcp.tools import _base_tool_specs, _tool_spec_map

        compact = _tool_spec_map()
        for spec in _base_tool_specs():
            if spec.name not in ("search_agreements", "list_agreements", "search_sections", "search_tax_clauses"):
                continue
            for tool in (spec, compact[spec.name]):
                with self.subTest(tool=spec.name, compact=tool is not spec):
                    fields = cast(dict[str, dict[str, str]], tool.input_schema["properties"])
                    self.assertIn("majority", fields["target_pe"]["description"])
                    self.assertIn("acquisition vehicle", fields["acquirer_pe"]["description"])
                    self.assertIn("portfolio", fields["acquirer_pe"]["description"])

    def test_tool_input_schemas_fit_codex_compaction_budget(self):
        # Codex re-serializes each MCP input schema into its own JsonSchema type
        # (codex-rs/tools/src/json_schema/types.rs keeps only the keys below) and, when
        # the result exceeds 5,000 bytes, strips every argument description from it
        # (codex-rs/tools/src/json_schema/compaction.rs). Over budget, a Codex model
        # sees search_sections with no guidance on text_query, standard_id or filters.
        import backend.mcp.tools as tools_module

        codex_kept_keys = {
            "$ref", "type", "description", "encrypted", "enum", "items", "minItems",
            "properties", "required", "additionalProperties", "anyOf", "oneOf", "allOf",
            "$defs", "definitions",
        }

        def codex_normalized(schema: object) -> object:
            if not isinstance(schema, dict):
                return schema
            normalized: dict[str, object] = {}
            for key, value in cast(dict[str, object], schema).items():
                if key not in codex_kept_keys:
                    continue
                if key == "properties":
                    normalized[key] = {
                        name: codex_normalized(child)
                        for name, child in cast(dict[str, object], value).items()
                    }
                elif key in {"items", "additionalProperties"}:
                    normalized[key] = codex_normalized(value)
                else:
                    normalized[key] = value
            return normalized

        for spec in tools_module._tool_specs():
            with self.subTest(tool=spec.name):
                size = len(
                    json.dumps(
                        codex_normalized(spec.input_schema), separators=(",", ":"), ensure_ascii=False
                    ).encode()
                )
                self.assertLessEqual(size, 5000)

    def test_initialize_instructions_map_every_tool(self):
        from backend.mcp.tools.instructions import SERVER_INSTRUCTIONS
        import backend.mcp.tools as tools_module

        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 404, "method": "initialize"},
        )
        instructions = res.get_json()["result"]["instructions"]
        self.assertEqual(instructions, SERVER_INSTRUCTIONS)
        # Claude Code cuts server instructions past 4,096 characters.
        self.assertLessEqual(len(instructions), 4096)
        # With tool search, instructions and bare tool names are all the model sees up
        # front; a tool missing from the task map is one it will rarely think to load.
        for spec in tools_module._tool_specs():
            self.assertRegex(instructions, rf"\b{spec.name}\b")

    def test_server_capabilities_default_is_compact_index(self):
        import backend.mcp.tools as tools_module

        res = self._call_tool("get_server_capabilities", {})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(
            payload["sections_returned"],
            ["server", "auth_help", "changelog", "tool_index", "workflows"],
        )
        for heavy_section in ("field_inventory", "concept_notes", "tool_limitations", "tools"):
            self.assertNotIn(heavy_section, payload)
            self.assertIn(heavy_section, payload["sections_available"])
        self.assertEqual(
            [entry["name"] for entry in payload["tool_index"]],
            [spec.name for spec in tools_module._tool_specs()],
        )
        self.assertNotIn("unrecognized_tool_names", payload)
        self.assertLess(len(json.dumps(payload)), 15000)

    def test_server_capabilities_tool_names_narrows_tool_sections(self):
        res = self._call_tool(
            "get_server_capabilities",
            {
                "sections": ["tool_index", "tool_limitations", "tools"],
                "tool_names": ["search_sections", "no_such_tool"],
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual([tool["name"] for tool in payload["tools"]], ["search_sections"])
        self.assertEqual([entry["name"] for entry in payload["tool_index"]], ["search_sections"])
        self.assertEqual({entry["tool"] for entry in payload["tool_limitations"]}, {"search_sections"})
        self.assertEqual(payload["unrecognized_tool_names"], ["no_such_tool"])
        # The opt-in full record keeps the long argument text tools/list trims for Codex.
        self.assertIn(
            "Boolean punctuation",
            payload["tools"][0]["input_schema"]["properties"]["text_query"]["description"],
        )

        typo = self._call_tool("get_server_capabilities", {"sections": ["server", "tool_idx"]})
        typo_payload = typo.get_json()["result"]["structuredContent"]
        self.assertEqual(typo_payload["sections_returned"], ["server"])
        self.assertEqual(typo_payload["unrecognized_sections"], ["tool_idx"])

        nothing = self._call_tool("get_server_capabilities", {"sections": ["x"]}).get_json()["error"]
        self.assertEqual(nothing["code"], -32602)
        self.assertIn("tool_index", nothing["message"])

        bad = self._call_tool("get_server_capabilities", {"tool_names": "search_sections"})
        self.assertEqual(bad.get_json()["error"]["code"], -32602)

    def test_read_only_examples_work_with_advertised_scopes(self):
        from backend.mcp.tools import _validate_output_against_schema

        client = McpClientHarness(self)
        tools = {tool["name"]: tool for tool in client.list_tools()}
        capabilities = client.call_tool("get_server_capabilities", {"sections": ["tools"]})
        for spec in cast(list[dict[str, object]], capabilities["tools"]):
            name = cast(str, spec["name"])
            tool = tools[name]
            scopes = cast(list[str], spec["required_scopes"])
            self.assertEqual(scopes, tool["_meta"]["pandects/requiredScopes"])
            for example in cast(list[dict[str, object]], spec["examples"]):
                args = cast(dict[str, object], example["arguments"])
                with self.subTest(tool=name, args=args):
                    self.assertEqual(_validate_output_against_schema(tool["inputSchema"], args), {})
                    # SQLite cannot run MariaDB full-text searches. Never execute a write example.
                    if "text_query" in args or not tool["annotations"]["readOnlyHint"]:
                        continue
                    result = self._call_tool(name, args, scope=" ".join(scopes)).get_json()
                    self.assertIn("result", result, result.get("error"))

    def test_capabilities_page_limits_match_tool_results(self):
        client = McpClientHarness(self)
        client.list_tools()
        capabilities = client.call_tool("get_server_capabilities", {"sections": ["tools"]})
        for spec in cast(list[dict[str, object]], capabilities["tools"]):
            if spec["pagination"] == "none":
                continue
            with self.subTest(tool=spec["name"]):
                args = spec["examples"][0]["arguments"].copy()
                args.pop("page_size", None)
                default = client.call_tool(spec["name"], args)
                self.assertEqual(default["page_size"], spec["limits"]["default_page_size"])
                maximum = spec["limits"]["max_page_size"]
                at_limit = client.call_tool(spec["name"], {**args, "page_size": maximum})
                self.assertEqual(at_limit["page_size"], maximum)
                over = self._call_tool(spec["name"], {**args, "page_size": maximum + 1}).get_json()
                if "error" in over:
                    self.assertEqual(over["error"]["code"], -32602)
                    self.assertIn("page_size", over["error"]["message"])
                else:
                    self.assertEqual(over["result"]["structuredContent"]["page_size"], maximum)

    def test_batch_limits_match_advertised_array_bounds(self):
        tools = {tool["name"]: tool for tool in McpClientHarness(self).list_tools()}
        for tool, field, maximum in (
            ("get_agreements_batch", "agreement_uuids", 25),
            ("list_agreement_sections_batch", "agreement_uuids", 20),
            ("get_sections_batch", "section_uuids", 10),
            ("get_section_snippets_batch", "section_uuids", 20),
        ):
            with self.subTest(tool=tool):
                field_schema = tools[tool]["inputSchema"]["properties"][field]
                self.assertEqual((field_schema["minItems"], field_schema["maxItems"]), (1, maximum))
                uuid = "a1" if field == "agreement_uuids" else "00000000-0000-0000-0000-000000000001"
                self.assertIn("result", self._call_tool(tool, {field: [uuid] * maximum}).get_json())
                for values in ([], [uuid] * (maximum + 1)):
                    error = self._call_tool(tool, {field: values}).get_json()["error"]
                    self.assertEqual(error["code"], -32602)
                    self.assertIn(field, error["message"])

    def test_tools_list_contract_snapshot(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={"jsonrpc": "2.0", "id": 401, "method": "tools/list"},
        )
        self.assertEqual(res.status_code, 200)
        tools = _normalized_tools_snapshot(res.get_json()["result"]["tools"])
        _assert_matches_snapshot(self, "mcp_tools_list_snapshot.json", tools)

    def test_server_capabilities_explain_price_filters_without_url_advice(self):
        res = self._call_tool("get_server_capabilities", {"sections": ["tools"]})
        prices = {
            (tool["name"], name): schema["description"]
            for tool in res.get_json()["result"]["structuredContent"]["tools"]
            for name, schema in tool["input_schema"]["properties"].items()
            if name.startswith("transaction_price_")
        }
        self.assertEqual(len(prices), 24)
        for key, description in prices.items():
            with self.subTest(parameter=key):
                self.assertIn("US dollars", description)
                self.assertNotIn("%2B", description)
                self.assertNotIn("Repeat the parameter", description)

    def test_server_capabilities_snapshot(self):
        res = self._call_tool("get_server_capabilities", {"sections": ["server", "auth_help", "tool_index", "field_inventory", "concept_notes", "tool_limitations", "workflows", "tools"]})
        self.assertEqual(res.status_code, 200)
        payload = _normalized_capabilities_snapshot(res.get_json()["result"]["structuredContent"])
        _assert_matches_snapshot(self, "mcp_server_capabilities_snapshot.json", payload)

    def test_summary_and_trends_tools(self):
        summary_res = self._call_tool("get_agreements_summary", {})
        self.assertEqual(summary_res.status_code, 200)
        summary_payload = summary_res.get_json()["result"]["structuredContent"]
        # summary_data seeds count_agreements=1 / count_sections=2, and neither matches
        # what the tools can reach: a1 and a2 are both retrievable (a3 has no latest XML,
        # a4 is gated and unverified), and they hold 4 sections between them in the search
        # index that search_sections paginates. agreements and sections report the
        # reachable universe, not the rollup; pages stays the rollup total (5) because the
        # raw pages table is ETL-only and not in the serving schema.
        self.assertEqual(summary_payload["agreements"], 2)
        self.assertEqual(summary_payload["sections"], 4)
        self.assertEqual(summary_payload["pages"], 5)

        trends_res = self._call_tool("get_agreement_trends", {})
        self.assertEqual(trends_res.status_code, 200)
        trends_payload = trends_res.get_json()["result"]["structuredContent"]
        self.assertEqual(trends_payload["ownership"]["mix_by_year"][0]["public_deal_count"], 1)
        industries_res = self._call_tool("get_agreement_trends", {"sections": ["target_industries"]})
        industries = industries_res.get_json()["result"]["structuredContent"]["industries"]
        self.assertEqual(industries["target_industries_by_year"][0]["industry"], "Crop Production")

    def test_agreements_summary_counts_only_the_retrievable_universe(self):
        """Every figure must describe the agreements the retrieval tools can return.

        summary_data applies the public-eligibility gate but not the join to the latest
        verified XML row that every retrieval tool inner-joins, so its agreement count
        includes agreements no tool here can return. Against the live corpus that is
        10,784 counted against 9,902 reachable, and any "X% of the corpus" ratio built on
        the inflated denominator came out understated.

        a3 and a4 are the two unreachable shapes in miniature: a3 is eligible with no
        latest XML row, a4 has one but is gated and unverified. Removing either predicate
        from the agreement count leaks one of them in and fails these assertions.
        """
        summary_payload = self._call_tool("get_agreements_summary", {}).get_json()[
            "result"
        ]["structuredContent"]
        search_payload = self._call_tool("search_agreements", {"page_size": 1}).get_json()[
            "result"
        ]["structuredContent"]
        self.assertEqual(summary_payload["agreements"], search_payload["total_count"])
        # a1 and a2 only; summary_data.count_agreements is seeded at 1, so this also pins
        # that the agreement count no longer echoes the rollup.
        self.assertEqual(summary_payload["agreements"], 2)
        # sections comes from the search index (4 across a1+a2), not the rollup's seeded 2.
        self.assertEqual(summary_payload["sections"], 4)
        # pages is deliberately still the rollup total (seeded 5): the raw pages table is
        # ETL-only and absent from the serving schema, so pages cannot be scoped to the
        # retrievable set at runtime. Querying it 500ed in prod; reading the rollup is the
        # only served source. This pins that it reads summary_data and nothing else.
        self.assertEqual(summary_payload["pages"], 5)

    def test_public_lookups_reuse_only_verified_release_results(self):
        from backend.mcp.tools.payloads import _visible_section_count
        from backend.services.agreements.filter_options import _category_options

        self.enterContext(patch.dict(self.app.config, TTL_CACHE_IN_TESTS=True))
        marker = self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version"))
        for cache in (_category_options, _visible_section_count):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        catalogs = self.enterContext(patch.object(_category_options, "__wrapped__", wraps=_category_options.__wrapped__))
        counts = self.enterContext(patch.object(_visible_section_count, "__wrapped__", wraps=_visible_section_count.__wrapped__))
        for version, field, expected in (
            ("a", "deal_types", 1),
            ("a", "target_industries", 1),
            ("b", "deal_types", 2),
            (None, "target_industries", 3),
            (None, "deal_types", 4),
        ):
            with self.subTest(version=version, field=field):
                marker.return_value = {"hash": version * 64, "dump_ts": version} if version else None
                options = self._call_tool("list_filter_options", {"fields": [field]}).get_json()
                payload = options["result"]["structuredContent"]
                self.assertTrue(payload[field])
                self.assertNotIn("acquirer_types", payload)
                summary = self._call_tool("get_agreements_summary", {}).get_json()
                self.assertEqual(summary["result"]["structuredContent"]["sections"], 4)
                self.assertEqual(catalogs.call_count, expected)
                self.assertEqual(counts.call_count, expected)

    def test_summary_and_search_apply_the_same_gate_to_indexed_sections(self):
        from backend.services.sections_service import _ineligible_section_agreement_uuids

        _ineligible_section_agreement_uuids.cache_clear()
        self.addCleanup(_ineligible_section_agreement_uuids.cache_clear)

        # A change to an agreement's visibility can precede the next index rebuild.
        def update_gate(gated: bool, verified: bool, status: str | None = None) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(
                    "UPDATE agreements SET gated = :gated, verified = :verified, status = :status "
                    "WHERE agreement_uuid = 'a1'"
                ), {"gated": gated, "verified": verified, "status": status})

        self.addCleanup(update_gate, False, True)
        self.enterContext(patch.dict(self.app.config, TTL_CACHE_IN_TESTS=True))
        marker = self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version"))
        for version, verified, status, expected in (
            ("a", True, None, 4), ("a", False, None, 1), ("b", True, None, 4),
            ("c", True, "Invalid", 1), ("d", True, "verified", 4),
        ):
            with self.subTest(verified=verified, status=status):
                update_gate(status is None, verified, status)
                detail = self.app.test_client().get("/v1/agreements/a1")
                self.assertEqual(detail.status_code, 200 if expected == 4 else 404)
                # Simulate expiry of the shorter visibility cache only.
                if not verified:
                    _ineligible_section_agreement_uuids.cache_clear()
                marker.return_value = {"hash": version * 64, "dump_ts": version}
                summary_response = self._call_tool("get_agreements_summary", {})
                search_response = self._call_tool("search_sections", {"count_mode": "exact", "page_size": 1})
                summary = summary_response.get_json()["result"]["structuredContent"]
                search = search_response.get_json()["result"]["structuredContent"]
                self.assertEqual(search["total_count"], expected)
                self.assertEqual(summary["sections"], search["total_count"])
                self.assertEqual(summary["agreements"], search["total_agreement_count"])
                self.assertEqual(summary["pages"], 5)

    def test_invalid_xml_is_excluded_from_summary_and_search_totals(self):
        def set_status(status: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text("UPDATE xml SET status = :status WHERE agreement_uuid = 'a1'"), {"status": status})

        self.addCleanup(set_status, "verified")
        set_status("invalid")
        summary = self._call_tool("get_agreements_summary", {}).get_json()["result"]["structuredContent"]
        self.assertEqual(summary["agreements"], 1)
        self.assertEqual(summary["sections"], 1)
        for tool in ("search_agreements", "search_sections"):
            with self.subTest(tool=tool):
                args: dict[str, object] = {"standard_id": ["2.1"], "page_size": 1}
                if tool == "search_sections":
                    args["count_mode"] = "exact"
                body = self._call_tool(tool, args).get_json()["result"]["structuredContent"]
                self.assertEqual(body["total_count"], 1)
                self.assertFalse(body["has_next"])
                self.assertEqual([row["agreement_uuid"] for row in body["results"]], ["a2"])
                if tool == "search_sections":
                    self.assertEqual(body["total_agreement_count"], summary["agreements"])

    def test_search_rejects_indexed_sections_from_a_superseded_xml_version(self):
        def run(*statements: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                for sql in statements:
                    conn.execute(text(sql))

        self.addCleanup(
            run,
            "DELETE FROM xml WHERE agreement_uuid = 'a1' AND version = 2",
            "UPDATE xml SET latest = 1, status = 'verified' WHERE agreement_uuid = 'a1' AND version = 1",
        )
        run(
            "UPDATE xml SET latest = 0 WHERE agreement_uuid = 'a1'",
            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
            "VALUES ('a1', '<document/>', 2, 'verified', 1)",
        )
        response = self._call_tool("search_sections", {"agreement_uuid": "a1"})
        body = response.get_json()
        self.assertNotIn("result", body)
        self.assertEqual(body["error"]["data"]["status_code"], 503)
        self.assertTrue(body["error"]["data"]["retryable"])

    def test_monetary_values_report_truncation(self):
        """A capped list that looks complete is the same defect as a silent drop."""
        from backend.mcp.tools.monetary import _extract_monetary_values_with_truncation

        short_values, short_truncated = _extract_monetary_values_with_truncation(
            "a fee of $1,000,000 and another of $2,000,000"
        )
        self.assertEqual(short_values, ["$1,000,000", "$2,000,000"])
        self.assertFalse(short_truncated)

        long_text = " ".join(f"${n},000,000" for n in range(1, 31))
        long_values, long_truncated = _extract_monetary_values_with_truncation(long_text)
        self.assertEqual(len(long_values), 20)
        self.assertTrue(long_truncated)

        # Exactly at the cap is not truncation: the 20th value fits and nothing follows.
        exact_text = " ".join(f"${n},000,000" for n in range(1, 21))
        exact_values, exact_truncated = _extract_monetary_values_with_truncation(exact_text)
        self.assertEqual(len(exact_values), 20)
        self.assertFalse(exact_truncated)

    def test_a_definition_far_into_a_long_section_is_read_whole_as_a_snippet(self):
        uuid = "00000000-0000-0000-0000-00000000de01"
        definition = (
            "\u201cMaterial Adverse Effect\u201d means " + "any change in the business; " * 200 + "END OF DEFINITION."
        )
        xml = f"<section><text>{'Earlier definitions. ' * 1200}{definition} {'Later definitions. ' * 1200}</text></section>"

        def remove_fixture():
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text("DELETE FROM sections WHERE section_uuid = :uuid"), {"uuid": uuid})

        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO sections (agreement_uuid, section_uuid, xml_content, xml_version) "
                "VALUES ('a1', :uuid, :xml, 1)"
            ), {"uuid": uuid, "xml": xml})
        self.addCleanup(remove_fixture)
        self.assertGreater(xml.index(definition), 20000)
        arguments = {"focus_terms": ['Material Adverse Effect" means'], "max_chars": 8000}

        single = self._call_tool("get_section_snippet", {"section_uuid": uuid, **arguments})
        batch = self._call_tool("get_section_snippets_batch", {"section_uuids": [uuid], **arguments})
        for row in (
            single.get_json()["result"]["structuredContent"],
            batch.get_json()["result"]["structuredContent"]["results"][0],
        ):
            self.assertIn(definition, row["snippet"])
            # A long excerpt starts shortly before the term, so most of it is the definition.
            self.assertLessEqual(row["snippet"].index(definition), 403)

        cut = self._call_tool("get_sections_batch", {"section_uuids": [uuid]}).get_json()["result"]
        self.assertTrue(cut["structuredContent"]["results"][0]["xml_truncated"])
        self.assertIn("1 is cut at max_xml_chars", json.dumps(cut["content"]))

    def test_snippet_max_chars_is_limited_for_one_section_and_for_a_batch(self):
        uuids = [f"00000000-0000-0000-0000-{index:012d}" for index in range(1, 9)]
        for tool, arguments in (
            ("get_section_snippet", {"section_uuid": uuids[0], "max_chars": 8001}),
            ("get_section_snippets_batch", {"section_uuids": uuids[:1], "max_chars": 8001}),
            ("get_section_snippets_batch", {"section_uuids": uuids, "max_chars": 8000}),
        ):
            with self.subTest(tool=tool, count=len(arguments.get("section_uuids", [1]))):
                error = self._call_tool(tool, arguments).get_json()["error"]
                self.assertEqual(error["code"], -32602)
                self.assertIn("max_chars", json.dumps(error))
        allowed = self._call_tool("get_section_snippets_batch", {"section_uuids": uuids, "max_chars": 7500})
        self.assertIn("result", allowed.get_json())

    def test_get_section_snippets_batch_reports_unresolved_section_uuids(self):
        """The third batch tool must honor the same contract as its two siblings."""
        res = self._call_tool(
            "get_section_snippets_batch",
            {
                "section_uuids": [
                    "00000000-0000-0000-0000-000000000001",
                    "00000000-0000-0000-0000-0000000000ff",
                ]
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["returned_count"], 1)
        self.assertEqual(
            payload["unresolved_section_uuids"],
            ["00000000-0000-0000-0000-0000000000ff"],
        )

    def test_batch_tools_deduplicate_repeated_uuids(self):
        """A repeated uuid used to emit the same record twice and double the totals."""
        sections = self._call_tool(
            "list_agreement_sections_batch", {"agreement_uuids": ["a1", "a1"]}
        ).get_json()["result"]["structuredContent"]
        self.assertEqual(sections["returned_agreement_count"], 1)
        self.assertEqual(sections["total_section_count"], 3)

        batch = self._call_tool(
            "get_sections_batch",
            {
                "section_uuids": [
                    "00000000-0000-0000-0000-000000000001",
                    "00000000-0000-0000-0000-000000000001",
                ]
            },
        ).get_json()["result"]["structuredContent"]
        self.assertEqual(batch["returned_count"], 1)

    def test_batch_tools_match_hex_ids_in_either_case_and_count_them_once(self):
        agreement = "00000000-0000-0000-0000-00000000abcd"
        short_id = "0123456789abcdef"
        long_id = "00000000-0000-0000-0000-00000000ef01"
        params = {"agreement": agreement, "short": short_id, "long": long_id}

        def remove_fixture():
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text("DELETE FROM sections WHERE agreement_uuid = :agreement"), params)
                conn.execute(text("DELETE FROM xml WHERE agreement_uuid = :agreement"), params)
                conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = :agreement"), params)

        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, url) "
                "VALUES (:agreement, '2022-01-01', 'Target', 'Buyer', 1, 'https://example.com/abc')"
            ), params)
            conn.execute(text(
                "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                "VALUES (:agreement, '<document/>', 1, 'verified', 1)"
            ), params)
            conn.execute(text(
                "INSERT INTO sections (agreement_uuid, section_uuid, xml_content, xml_version) VALUES "
                "(:agreement, :short, '<section>Short</section>', 1), "
                "(:agreement, :long, '<section>Long</section>', 1)"
            ), params)
        self.addCleanup(remove_fixture)

        for tool in ("get_sections_batch", "get_section_snippets_batch"):
            with self.subTest(tool=tool):
                result = self._call_tool(tool, {
                    "section_uuids": [short_id.upper(), long_id.upper(), short_id],
                }).get_json()["result"]["structuredContent"]
                self.assertEqual([row["section_uuid"] for row in result["results"]], [short_id, long_id])
                self.assertEqual(result["returned_count"], 2)
                self.assertNotIn("unresolved_section_uuids", result)

        for tool in ("get_agreements_batch", "list_agreement_sections_batch"):
            with self.subTest(tool=tool):
                result = self._call_tool(tool, {
                    "agreement_uuids": [agreement.upper(), "a1", agreement, "A1"],
                }).get_json()["result"]["structuredContent"]
                self.assertEqual([row["agreement_uuid"] for row in result["results"]], [agreement, "a1"])
                # Short opaque agreement keys are not UUIDs and remain case-sensitive.
                self.assertEqual(result["unresolved_agreement_uuids"], ["A1"])
                if tool == "get_agreements_batch":
                    self.assertEqual(result["returned_count"], 2)
                else:
                    self.assertEqual(result["returned_agreement_count"], 2)
                    self.assertEqual(result["total_section_count"], 5)

        for tool, field, value in (
            ("list_agreement_sections", "agreement_uuid", agreement),
            ("get_agreement_tax_clauses", "agreement_uuid", agreement),
            ("get_section_tax_clauses", "section_uuid", short_id),
            ("get_section_snippet", "section_uuid", long_id),
        ):
            with self.subTest(tool=tool):
                body = self._call_tool(
                    tool, {field: value.upper()}, scope="agreements:search sections:search agreements:read"
                ).get_json()
                self.assertEqual(body["result"]["structuredContent"][field], value)

    def test_list_filter_options_rejects_unknown_fields(self):
        res = self._call_tool("list_filter_options", {"fields": ["nope"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["error"]["code"], -32602)

    def test_chain_workflow_from_agreement_search_to_section(self):
        search_res = self._call_tool("search_agreements", {"query": "Target"})
        search_payload = search_res.get_json()["result"]["structuredContent"]
        agreement_uuid = search_payload["results"][0]["agreement_uuid"]

        list_res = self._call_tool("list_agreement_sections", {"agreement_uuid": agreement_uuid})
        list_payload = list_res.get_json()["result"]["structuredContent"]
        section_uuid = list_payload["results"][0]["section_uuid"]

        section_res = self._call_tool("get_section", {"section_uuid": section_uuid})
        self.assertEqual(section_res.status_code, 200)
        section_payload = section_res.get_json()["result"]["structuredContent"]
        self.assertEqual(section_payload["agreement_uuid"], agreement_uuid)

    def test_workflow_maps_filter_option_catalog_to_agreement_search_parameter(self):
        filter_res = self._call_tool("list_filter_options", {"fields": ["target_counsels"]})
        self.assertEqual(filter_res.status_code, 200)
        filter_payload = filter_res.get_json()["result"]["structuredContent"]

        catalog_name = "Wachtell, Lipton, Rosen & Katz"
        self.assertIn(catalog_name, filter_payload["target_counsels"])
        retrieval_param = filter_payload["retrieval_parameter_map"]["target_counsels"]
        self.assertEqual(retrieval_param, "target_counsel")

        search_res = self._call_tool("search_agreements", {retrieval_param: [catalog_name]})
        self.assertEqual(search_res.status_code, 200)
        search_payload = search_res.get_json()["result"]["structuredContent"]
        self.assertEqual(search_payload["returned_count"], 1)
        self.assertEqual(search_payload["results"][0]["agreement_uuid"], "a1")

    def test_workflow_uses_counsel_catalog_for_section_search(self):
        counsel_res = self._call_tool("get_counsel_catalog", {})
        self.assertEqual(counsel_res.status_code, 200)
        counsel_payload = counsel_res.get_json()["result"]["structuredContent"]
        canonical_names = [row["canonical_name"] for row in counsel_payload["counsel"]]
        self.assertIn("Wachtell, Lipton, Rosen & Katz", canonical_names)

        search_res = self._call_tool(
            "search_sections",
            {"target_counsel": ["Wachtell, Lipton, Rosen & Katz"], "page_size": 10},
        )
        self.assertEqual(search_res.status_code, 200)
        search_payload = search_res.get_json()["result"]["structuredContent"]
        self.assertEqual(search_payload["results"][0]["agreement_uuid"], "a1")

    def test_retrieval_tools_reject_pluralized_catalog_keys(self):
        search_res = self._call_tool("search_sections", {"target_counsels": ["Wachtell, Lipton, Rosen & Katz"]})
        self.assertEqual(search_res.status_code, 200)
        search_payload = search_res.get_json()
        self.assertEqual(search_payload["error"]["code"], -32602)

        agreement_res = self._call_tool("search_agreements", {"target_counsels": ["Wachtell, Lipton, Rosen & Katz"]})
        self.assertEqual(agreement_res.status_code, 200)
        agreement_payload = agreement_res.get_json()
        self.assertEqual(agreement_payload["error"]["code"], -32602)

    def test_chain_workflow_from_section_search_to_agreement(self):
        search_res = self._call_tool("search_sections", {"page_size": 10})
        search_payload = search_res.get_json()["result"]["structuredContent"]
        section_uuid = search_payload["results"][0]["section_uuid"]
        agreement_uuid = search_payload["results"][0]["agreement_uuid"]

        section_res = self._call_tool("get_section", {"section_uuid": section_uuid})
        self.assertEqual(section_res.status_code, 200)

        agreement_res = self._call_tool(
            "get_agreement",
            {"agreement_uuid": agreement_uuid},
            scope="agreements:read",
        )
        self.assertEqual(agreement_res.status_code, 200)

    def test_chain_workflow_from_concept_to_snippet(self):
        suggest_res = self._call_tool("suggest_clause_families", {"concept": "MAE carveouts"})
        suggest_payload = suggest_res.get_json()["result"]["structuredContent"]
        standard_id = suggest_payload["matches"][0]["standard_id"]

        search_res = self._call_tool("search_sections", {"standard_id": [standard_id], "page_size": 10})
        search_payload = search_res.get_json()["result"]["structuredContent"]
        section_uuid = search_payload["results"][0]["section_uuid"]

        snippet_res = self._call_tool(
            "get_section_snippet",
            {"section_uuid": section_uuid, "focus_terms": ["disproportionate effect"], "max_chars": 220},
        )
        self.assertEqual(snippet_res.status_code, 200)
        snippet_payload = snippet_res.get_json()["result"]["structuredContent"]
        self.assertEqual(snippet_payload["section_uuid"], section_uuid)

    def test_search_sections_tool(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer(scope="sections:search")},
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "search_sections", "arguments": {"page_size": 10}},
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        structured = body["result"]["structuredContent"]
        self.assertEqual(len(structured["results"]), 4)
        self.assertEqual(structured["access"]["tier"], "mcp")
        self.assertEqual(structured["count_metadata"]["mode"], "exact")
        self.assertEqual(structured["count_metadata"]["method"], "query_count")
        self.assertEqual(structured["count_metadata"]["planning_reliability"], "high")
        self.assertEqual(structured["interpretation"]["taxonomy_filters"], [])

    def test_search_sections_exact_count_mode_returns_exact_metadata(self):
        res = self._call_tool(
            "search_sections",
            {"standard_id": ["2.1"], "count_mode": "exact", "page_size": 10},
            scope="sections:search",
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["total_count"], 2)
        self.assertEqual(payload["total_agreement_count"], 2)
        self.assertFalse(payload["total_count_is_approximate"])
        self.assertEqual(payload["count_metadata"]["mode"], "exact")
        self.assertEqual(payload["count_metadata"]["method"], "query_count")
        self.assertEqual(payload["count_metadata"]["planning_reliability"], "high")
        self.assertTrue(payload["count_metadata"]["exact_count_requested"])
        self.assertEqual(
            payload["interpretation"]["taxonomy_filters"],
            [{"standard_id": "2.1", "match_mode": "expanded_descendants"}],
        )

    def test_search_sections_complete_first_page_knows_both_totals_without_a_count_scan(self):
        with patch("backend.services.sections_service.budgeted_exact_count", return_value=None) as count:
            for filters, sections, agreements in (
                ({}, 4, 2),
                ({"agreement_uuid": "a1"}, 3, 1),
                ({"year": [1999]}, 0, 0),
            ):
                with self.subTest(filters=filters):
                    response = self._call_tool(
                        "search_sections",
                        {**filters, "count_mode": "exact", "page_size": 4},
                        scope="sections:search",
                    )
                    payload = response.get_json()["result"]["structuredContent"]
                    self.assertEqual(payload["total_count"], sections)
                    self.assertFalse(payload["total_count_is_approximate"])
                    self.assertEqual(payload["page_unique_agreement_count"], agreements)
                    self.assertEqual(payload["total_agreement_count"], agreements)
                    self.assertFalse(payload["has_next"])
            count.assert_not_called()

    def test_search_sections_keeps_page_and_corpus_agreement_counts_separate(self):
        for page in (1, 2):
            with self.subTest(page=page):
                response = self._call_tool(
                    "search_sections",
                    {"standard_id": ["2.1"], "count_mode": "exact", "page_size": 1, "page": page},
                    scope="sections:search",
                )
                payload = response.get_json()["result"]["structuredContent"]
                self.assertEqual(payload["page_unique_agreement_count"], 1)
                self.assertEqual(payload["total_agreement_count"], 2)
                self.assertEqual(payload["total_count"], 2)

    def test_search_sections_reuses_a_known_filtered_total_and_counts_the_last_page(self):
        self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version", return_value={
            "hash": "a" * 64, "dump_ts": "release-a",
        }))
        for page in (3, 1, 2, 8):
            with self.subTest(page=page):
                response = self._call_tool(
                    "search_sections",
                    {"target": ["Target A"], "page_size": 1, "page": page},
                    scope="sections:search",
                )
                payload = response.get_json()["result"]["structuredContent"]
                self.assertEqual(payload["total_count"], 3)
                self.assertEqual(payload["total_pages"], 3)
                self.assertFalse(payload["total_count_is_approximate"])
                self.assertEqual(payload["has_next"], page < 3)

    def test_search_sections_default_count_mode_and_interpretation(self):
        res = self._call_tool(
            "search_sections",
            {"target_counsel": ["Wachtell, Lipton, Rosen & Katz"], "page_size": 10},
            scope="sections:search",
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["count_metadata"]["exact_count_requested"], False)
        self.assertNotIn("total_agreement_count", payload)
        self.assertIn(
            {
                "field": "target_counsel",
                "representation": "first_class_agreement_field",
                "match_kind": "exact_metadata_filter",
            },
            payload["interpretation"]["applied_filters"],
        )
        self.assertEqual(payload["interpretation"]["heuristics_used"], [])

    def test_search_sections_auto_count_falls_back_to_exact_without_a_planner_estimate(self):
        res = self._call_tool(
            "search_sections",
            {"target_counsel": ["Wachtell, Lipton, Rosen & Katz"], "page": 2, "page_size": 1},
            scope="sections:search",
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertFalse(payload["total_count_is_approximate"])
        self.assertEqual(payload["count_metadata"]["mode"], "exact")
        self.assertEqual(payload["count_metadata"]["method"], "query_count")
        self.assertEqual(payload["count_metadata"]["planning_reliability"], "high")

    def test_get_agreement_redacts_without_fulltext_scope(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer(scope="agreements:read")},
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "get_agreement",
                    "arguments": {
                        "agreement_uuid": "a1",
                        "include_xml": True,
                        "focus_section_uuid": "00000000-0000-0000-0000-000000000001",
                        "neighbor_sections": 0,
                    },
                },
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertTrue(payload["is_redacted"])
        self.assertIn("[REDACTED]", payload["xml"])

    def test_get_agreement_serves_the_open_example_without_fulltext_scope(self):
        with patch("backend.services.redaction.OPEN_AGREEMENT_UUIDS", frozenset({"a1"})):
            for agreement_uuid, redacted in (("a1", False), ("a2", True)):
                with self.subTest(agreement_uuid=agreement_uuid):
                    res = self._call_tool(
                        "get_agreement",
                        {"agreement_uuid": agreement_uuid, "include_xml": True},
                        scope="agreements:read",
                    )
                    payload = res.get_json()["result"]["structuredContent"]
                    self.assertEqual(payload["is_redacted"], redacted)
                    self.assertEqual("[REDACTED]" in payload["xml"], redacted)

    def test_public_article_hit_opens_the_same_text_in_rest_and_scoped_mcp(self):
        def set_xml(value: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text("UPDATE xml SET xml = :value WHERE agreement_uuid = 'a2'"), {"value": value})

        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            original = conn.execute(text("SELECT xml FROM xml WHERE agreement_uuid = 'a2'")).scalar_one()
        self.addCleanup(set_xml, original)
        focus = "00000000-0000-0000-0000-000000000004"
        set_xml(
            f'<document><body><article uuid="{focus}"><text>FOUND</text></article>'
            '<article uuid="other"><text>UNRELATED</text><section uuid="child">'
            '<text>OTHER SECTION</text></section></article></body></document>'
        )
        args = {"focus_section_uuid": focus, "neighbor_sections": 0}
        rest = self.app.test_client().get("/v1/agreements/a2", query_string=args).get_json()
        scoped = self._call_tool(
            "get_agreement", {"agreement_uuid": "a2", "include_xml": True, **args}, scope="agreements:read"
        ).get_json()["result"]["structuredContent"]
        for response in (rest, scoped):
            self.assertTrue(response["is_redacted"])
            self.assertIn("FOUND", response["xml"])
            self.assertNotIn("UNRELATED", response["xml"])
            self.assertNotIn("OTHER SECTION", response["xml"])

    def test_get_agreement_redaction_window_out_of_range_is_invalid_params(self):
        res = self._call_tool(
            "get_agreement",
            {"agreement_uuid": "a1", "include_xml": True, "neighbor_sections": 9},
            scope="agreements:read",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.get_json()["error"], {"code": -32602, "message": "Tool request was invalid."}
        )

    def test_get_agreement_fulltext_requires_scope(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer(scope="agreements:read agreements:read_fulltext")},
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "get_agreement",
                    "arguments": {"agreement_uuid": "a1", "include_xml": True},
                },
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertFalse(payload["is_redacted"])
        self.assertIn("<text>KEEP</text>", payload["xml"])

    def test_get_agreement_defaults_to_metadata_only(self):
        res = self._call_tool("get_agreement", {"agreement_uuid": "a1"}, scope="agreements:read")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["target"], "Target A")
        self.assertFalse(payload["xml_included"])
        self.assertNotIn("xml", payload)
        self.assertNotIn("is_redacted", payload)

    def test_get_agreement_trends_default_names_the_omitted_sections(self):
        res = self._call_tool("get_agreement_trends", {})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["sections_returned"], ["ownership"])
        self.assertIn("ownership", payload)
        self.assertNotIn("industries", payload)
        self.assertNotIn("catalogs", payload)
        # Each size is the number of rows that the section returns on request.
        full = self._call_tool(
            "get_agreement_trends", {"sections": ["target_industries", "pairings", "naics_catalog"]}
        ).get_json()["result"]["structuredContent"]
        self.assertNotIn("omitted_sections", full)
        sectors = full["catalogs"]["naics"]["sectors"]
        self.assertEqual(
            payload["omitted_sections"],
            {
                "target_industries": len(full["industries"]["target_industries_by_year"]),
                "pairings": len(full["industries"]["pairings"]),
                "naics_catalog": sum(1 + len(sector["sub_sectors"]) for sector in sectors),
            },
        )
        # The size follows the year window.
        res = self._call_tool("get_agreement_trends", {"year_min": 2100})
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["omitted_sections"]["target_industries"], 0)

    def test_list_filter_options_default_names_the_omitted_lists(self):
        payload = self._call_tool("list_filter_options", {}).get_json()["result"]["structuredContent"]
        self.assertEqual(
            payload["omitted_fields"],
            {"targets": 2, "acquirers": 1, "target_counsels": 1, "acquirer_counsels": 0},
        )
        for field in payload["omitted_fields"]:
            self.assertNotIn(field, payload)
            self.assertNotIn(field, payload["fields"])
        self.assertIn("deal_statuses", payload)
        payload = self._call_tool("list_filter_options", {"fields": ["targets"]}).get_json()["result"]["structuredContent"]
        self.assertIn("Target A", payload["targets"])
        self.assertNotIn("omitted_fields", payload)

    def test_get_agreement_trends_opt_in_sections(self):
        res = self._call_tool("get_agreement_trends", {"sections": ["pairings", "naics_catalog"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["sections_returned"], ["naics_catalog", "pairings"])
        self.assertIn("pairings", payload["industries"])
        self.assertNotIn("target_industries_by_year", payload["industries"])
        self.assertIn("catalogs", payload)
        self.assertNotIn("ownership", payload)

    def _clear_feedback_rows(self) -> None:
        from backend.models import McpFeedback

        with self.app.app_context():
            McpFeedback.query.delete()
            self.app_module.db.session.commit()

    def test_submit_feedback_persists_row_with_principal_identity(self):
        from backend.models import McpFeedback

        self._clear_feedback_rows()
        harness = McpClientHarness(self)
        harness.list_tools()
        payload = harness.call_tool(
            "submit_feedback",
            {
                "summary": "search_sections has no keyword fallback",
                "detail": "Wanted 'ticking fee' language; coverage was none and no free-text query exists.",
                "category": "missing_capability",
                "severity": "medium",
                "tool_name": "search_sections",
                "suggestions": "Expose an explicit coverage-gap report format.",
                "context": {"concept": "ticking fee"},
            },
        )
        self.assertEqual(payload["category"], "missing_capability")
        feedback_id = cast(str, payload["feedback_id"])
        with self.app.app_context():
            row = self.app_module.db.session.get(McpFeedback, feedback_id)
            self.assertIsNotNone(row)
            assert row is not None
            self.assertEqual(row.user_id, "00000000-0000-0000-0000-0000000000f1")
            self.assertEqual(row.client_id, "")
            self.assertEqual(row.scopes, "agreements:read agreements:search sections:search")
            self.assertEqual(row.summary, "search_sections has no keyword fallback")
            self.assertEqual(row.tool_name, "search_sections")
            self.assertEqual(row.severity, "medium")
            self.assertEqual(row.context, {"concept": "ticking fee"})
            # The column holds UTC. A client reads a time with no zone as local time.
            self.assertEqual(payload["recorded_at"], f"{row.created_at.isoformat()}Z")

    def test_submit_feedback_defaults_optional_fields(self):
        from backend.models import McpFeedback

        self._clear_feedback_rows()
        res = self._call_tool(
            "submit_feedback",
            {"summary": "Snippet batching worked well", "detail": "Compared 40 MAE carveouts in three calls."},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["category"], "other")
        with self.app.app_context():
            row = self.app_module.db.session.get(McpFeedback, payload["feedback_id"])
            assert row is not None
            self.assertIsNone(row.severity)
            self.assertIsNone(row.tool_name)
            self.assertIsNone(row.suggestions)
            self.assertIsNone(row.context)

    def test_submit_feedback_rejects_whitespace_summary_with_agent_visible_error(self):
        res = self._call_tool(
            "submit_feedback",
            {"summary": "   ", "detail": "Real detail text."},
        )
        self.assertEqual(res.status_code, 200)
        error = res.get_json()["error"]
        self.assertEqual(error["code"], -32602)
        self.assertIn("summary must contain non-whitespace text", error["message"])

    def test_submit_feedback_rejects_text_that_cannot_be_stored(self):
        for field in ("summary", "detail", "suggestions"):
            for value in ("A\x00B", "A\ud800B"):
                with self.subTest(field=field, value=ascii(value)):
                    arguments = {"summary": "s", "detail": "d", "category": "other", field: value}
                    response = self._call_tool("submit_feedback", arguments)
                    self.assertIn(f"{field} has an invalid character.", response.get_data(as_text=True))

    def test_submit_feedback_rejects_oversized_and_invalid_arguments(self):
        overlong = self._call_tool(
            "submit_feedback",
            {"summary": "x" * 201, "detail": "d"},
        )
        self.assertEqual(overlong.get_json()["error"]["code"], -32602)

        bad_category = self._call_tool(
            "submit_feedback",
            {"summary": "s", "detail": "d", "category": "rant"},
        )
        self.assertEqual(bad_category.get_json()["error"]["code"], -32602)

        unknown_tool = self._call_tool(
            "submit_feedback",
            {"summary": "s", "detail": "d", "tool_name": "search_everything"},
        )
        unknown_tool_error = unknown_tool.get_json()["error"]
        self.assertEqual(unknown_tool_error["code"], -32602)
        self.assertIn("Unknown tool_name: search_everything", unknown_tool_error["message"])

        big_context = self._call_tool(
            "submit_feedback",
            {"summary": "s", "detail": "d", "context": {"blob": "x" * 2100}},
        )
        big_context_error = big_context.get_json()["error"]
        self.assertEqual(big_context_error["code"], -32602)
        self.assertIn("context exceeds 2000 characters", big_context_error["message"])

        # JSON allows 1e999, and Python reads it as infinity.
        infinite = self._call_tool(
            "submit_feedback",
            {"summary": "s", "detail": "d", "context": {"limit": float("inf")}},
        ).get_json()["error"]
        self.assertEqual(infinite["code"], -32602)
        self.assertIn("context has a number that is too large", infinite["message"])

    def test_submit_feedback_rejects_document_xml_in_detail_or_context(self):
        detail_xml = self._call_tool(
            "submit_feedback",
            {
                "summary": "s",
                "detail": "<document><article><section>secret</section></article></document>",
            },
        )
        detail_error = detail_xml.get_json()["error"]
        self.assertEqual(detail_error["code"], -32602)
        self.assertIn("must not include agreement XML", detail_error["message"])

        context_xml = self._call_tool(
            "submit_feedback",
            {
                "summary": "s",
                "detail": "brief issue report",
                "context": {"excerpt": "<section>secret</section>"},
            },
        )
        context_error = context_xml.get_json()["error"]
        self.assertEqual(context_error["code"], -32602)
        self.assertIn("must not include agreement XML", context_error["message"])

    def test_submit_feedback_rejects_document_xml_in_summary_or_suggestions(self):
        summary_xml = self._call_tool(
            "submit_feedback",
            {
                "summary": "<article>secret</article>",
                "detail": "brief issue report",
            },
        )
        summary_error = summary_xml.get_json()["error"]
        self.assertEqual(summary_error["code"], -32602)
        self.assertIn("must not include agreement XML", summary_error["message"])

        suggestions_xml = self._call_tool(
            "submit_feedback",
            {
                "summary": "s",
                "detail": "brief issue report",
                "suggestions": "Replace with <section>secret</section>",
            },
        )
        suggestions_error = suggestions_xml.get_json()["error"]
        self.assertEqual(suggestions_error["code"], -32602)
        self.assertIn("must not include agreement XML", suggestions_error["message"])

    def test_submit_feedback_rate_limit(self):
        from backend.mcp.tools.handlers.feedback import _FEEDBACK_RATE_LIMIT_PER_HOUR
        from backend.models import McpFeedback

        self._clear_feedback_rows()
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        with self.app.app_context():
            for index in range(_FEEDBACK_RATE_LIMIT_PER_HOUR):
                row = McpFeedback()
                row.user_id = "00000000-0000-0000-0000-0000000000f1"
                row.summary = f"filler {index}"
                row.detail = "filler"
                row.created_at = now
                self.app_module.db.session.add(row)
            self.app_module.db.session.commit()
        try:
            res = self._call_tool(
                "submit_feedback",
                {"summary": "one more", "detail": "should be rejected"},
            )
            self.assertEqual(res.status_code, 200)
            error = res.get_json()["error"]
            self.assertEqual(error["code"], -32602)
            self.assertIn("rate limit reached", error["message"])
        finally:
            self._clear_feedback_rows()

    def test_submit_feedback_requires_authenticated_scope(self):
        # A single space keeps _call_tool from substituting its default scopes
        # while still yielding an empty scope set after parsing.
        res = self._call_tool(
            "submit_feedback",
            {"summary": "s", "detail": "d"},
            scope=" ",
        )
        self.assertEqual(res.status_code, 403)
        self.assertEqual(res.get_json()["error"]["data"]["category"], "authorization")

    def test_submit_feedback_registered_and_promoted(self):
        harness = McpClientHarness(self)
        instructions = cast(
            str,
            cast("dict[str, object]", harness.initialize()["result"])["instructions"],
        )
        self.assertIn("submit_feedback", instructions)
        tool_names = [tool["name"] for tool in harness.list_tools()]
        self.assertIn("submit_feedback", tool_names)

        capabilities = self._call_tool(
            "get_server_capabilities", {"sections": ["server", "workflows"]}
        ).get_json()["result"]["structuredContent"]
        server_info = cast("dict[str, object]", capabilities["server"])
        self.assertEqual(server_info["feedback_tool"], "submit_feedback")
        self.assertIn("submit_feedback", cast(str, server_info["feedback_note"]))
        workflow_names = [w["name"] for w in cast("list[dict[str, object]]", capabilities["workflows"])]
        self.assertIn("report friction or gaps you encountered", workflow_names)

    def test_missing_scope_is_403(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer(scope="sections:search")},
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "get_agreement",
                    "arguments": {"agreement_uuid": "a1"},
                },
            },
        )
        self.assertEqual(res.status_code, 403)
        payload = res.get_json()
        self.assertEqual(payload["jsonrpc"], "2.0")
        self.assertEqual(payload["id"], 6)
        self.assertEqual(
            payload["error"]["data"],
            {"category": "authorization", "status_code": 403, "required_scope": "agreements:read"},
        )
        self.assertIn("It needs the permission agreements:read", payload["error"]["message"])
        challenge = res.headers["WWW-Authenticate"]
        self.assertIn('error="insufficient_scope"', challenge)
        self.assertIn("/.well-known/oauth-protected-resource", challenge)
        # The scope the token has stays in the list, so a new sign-in does not lose it.
        self.assertIn('scope="agreements:read sections:search"', challenge)

        streamed = client.post(
            "/mcp",
            headers={"Authorization": self._bearer(scope="sections:search"), "Accept": "text/event-stream"},
            json={"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
                "name": "get_agreement", "arguments": {"agreement_uuid": "a1"}, "_meta": {"progressToken": "t"}}},
        )
        self.assertIn("agreements:read", streamed.get_data(as_text=True))

    def test_zitadel_provider_falls_back_to_introspection_for_opaque_tokens(self):
        def _fail_decode(_token: str):
            raise RuntimeError("not a jwt")

        def _fake_introspect(token: str):
            self.assertEqual(token, "opaque-zitadel-token")
            return {
                "active": True,
                "iss": "https://issuer.example.com",
                "sub": "sub-123",
                "aud": ["pandects-mcp"],
                "scope": "agreements:read",
            }

        with (
            patch.dict(os.environ, {"MCP_IDENTITY_PROVIDER": "zitadel"}),
            patch.object(self.mcp_runtime, "_mcp_identity_provider", None),
            patch.object(self.mcp_runtime, "_decode_access_token", _fail_decode),
            patch.object(self.mcp_runtime, "_introspect_access_token", _fake_introspect),
        ):
            identity = self.mcp_runtime.authenticate_external_identity(
                access_token="opaque-zitadel-token",
                provider_name="zitadel",
            )
        self.assertEqual(identity.issuer, "https://issuer.example.com")
        self.assertEqual(identity.subject, "sub-123")
        self.assertEqual(identity.scopes, frozenset({"agreements:read"}))

    def test_unlinked_subject_is_401(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": self._bearer_for_subject(subject="sub-missing")},
            json={"jsonrpc": "2.0", "id": 7, "method": "initialize"},
        )
        self.assertEqual(res.status_code, 401)
        self.assertIn("WWW-Authenticate", res.headers)
        payload = res.get_json()
        self.assertEqual(payload["jsonrpc"], "2.0")
        self.assertEqual(payload["id"], 7)
        self.assertEqual(payload["error"]["data"]["category"], "authentication")
        self.assertEqual(payload["error"]["data"]["reason"], "unlinked_subject")
        self.assertEqual(payload["error"]["data"]["action"], "contact_support")

    def test_invalid_token_error_includes_relogin_guidance(self):
        client = self.app.test_client()
        res = client.post(
            "/mcp",
            headers={"Authorization": "Bearer definitely-not-a-valid-token"},
            json={"jsonrpc": "2.0", "id": 8, "method": "initialize"},
        )
        self.assertEqual(res.status_code, 401)
        payload = res.get_json()
        self.assertEqual(payload["error"]["data"]["category"], "authentication")
        self.assertEqual(payload["error"]["data"]["reason"], "expired_token")
        self.assertEqual(payload["error"]["data"]["action"], "relogin")
        self.assertIn("Sign in again", payload["error"]["data"]["client_message"])

    def test_normalized_external_identity_supports_scope_and_scp_claims(self):
        normalized_from_scope = self.mcp_runtime._normalize_external_identity(
            {
                "iss": "https://issuer.example.com/",
                "sub": "sub-123",
                "aud": "pandects-mcp",
                "scope": "agreements:read agreements:read_fulltext",
            }
        )
        self.assertEqual(normalized_from_scope.issuer, "https://issuer.example.com")
        self.assertEqual(
            normalized_from_scope.scopes,
            frozenset({"agreements:read", "agreements:read_fulltext"}),
        )
        self.assertEqual(normalized_from_scope.audiences, frozenset({"pandects-mcp"}))

        normalized_from_scp = self.mcp_runtime._normalize_external_identity(
            {
                "iss": "https://issuer.example.com",
                "sub": "sub-123",
                "aud": ["pandects-mcp", "other-audience"],
                "scp": ["sections:search", "agreements:search"],
            }
        )
        self.assertEqual(
            normalized_from_scp.scopes,
            frozenset({"sections:search", "agreements:search"}),
        )
        self.assertEqual(
            normalized_from_scp.audiences,
            frozenset({"pandects-mcp", "other-audience"}),
        )

    def test_normalized_external_identity_maps_zitadel_role_claims_to_mcp_scopes(self):
        normalized_from_roles = self.mcp_runtime._normalize_external_identity(
            {
                "iss": "https://issuer.example.com",
                "sub": "sub-123",
                "aud": "pandects-mcp",
                "urn:zitadel:iam:org:project:365876335077286382:roles": {
                    "sections_search": {"365876094760509934": "pandects"},
                    "agreements_read": {"365876094760509934": "pandects"},
                },
            }
        )
        self.assertEqual(
            normalized_from_roles.scopes,
            frozenset({"sections:search", "agreements:read"}),
        )

    def test_identity_provider_name_defaults_to_oidc(self):
        with patch.dict(os.environ):
            os.environ.pop("MCP_IDENTITY_PROVIDER", None)
            self.assertEqual(self.mcp_runtime.mcp_identity_provider_name(), "oidc")

    def test_identity_provider_name_is_normalized(self):
        with patch.dict(os.environ, {"MCP_IDENTITY_PROVIDER": " ZITADEL "}):
            self.assertEqual(self.mcp_runtime.mcp_identity_provider_name(), "zitadel")

    def test_identity_provider_can_be_selected_by_env(self):
        runtime = self.mcp_runtime

        class StubProvider(runtime.McpIdentityProvider):
            seen_token: str | None = None

            def authenticate_access_token(self, token: str) -> "ExternalIdentity":
                self.seen_token = token
                return runtime.ExternalIdentity(
                    issuer="https://stub-issuer.example.com",
                    subject="stub-subject",
                    scopes=frozenset({"agreements:read"}),
                    audiences=frozenset({"pandects-mcp"}),
                    claims={"sub": "stub-subject"},
                )

        runtime.register_mcp_identity_provider("stub", StubProvider)
        with (
            patch.dict(os.environ, {"MCP_IDENTITY_PROVIDER": "stub"}),
            patch.object(runtime, "_mcp_identity_provider", None),
        ):
            provider = runtime._identity_provider()
        self.assertIsInstance(provider, StubProvider)

    def test_zitadel_identity_provider_can_be_selected_by_env(self):
        runtime = self.mcp_runtime
        with (
            patch.dict(os.environ, {"MCP_IDENTITY_PROVIDER": "zitadel"}),
            patch.object(runtime, "_mcp_identity_provider", None),
        ):
            provider = runtime._identity_provider()
        self.assertIsInstance(provider, runtime.ZitadelMcpIdentityProvider)

    def test_unknown_identity_provider_raises_runtime_error(self):
        runtime = self.mcp_runtime
        with (
            patch.dict(os.environ, {"MCP_IDENTITY_PROVIDER": "missing-provider"}),
            patch.object(runtime, "_mcp_identity_provider", None),
        ):
            with self.assertRaises(RuntimeError):
                runtime._identity_provider()

    # -- P0: filed_after/filed_before were advertised and validated but never applied --

    def test_list_agreements_filed_after_narrows_results(self):
        """a1 filed 2020-01-01, a2 filed 2021-06-15; filed_after must drop a1."""
        res = self._call_tool("list_agreements", {"filed_after": "2021-01-01"})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual([r["agreement_uuid"] for r in payload["results"]], ["a2"])

    def test_list_agreements_filed_before_narrows_results(self):
        res = self._call_tool("list_agreements", {"filed_before": "2021-01-01"})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual([r["agreement_uuid"] for r in payload["results"]], ["a1"])

    def test_list_agreements_filed_after_and_before_combine_to_empty_window(self):
        res = self._call_tool(
            "list_agreements", {"filed_after": "2020-06-01", "filed_before": "2021-01-01"}
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["results"], [])

    def test_search_and_list_agreements_advertised_schema_matches_validated_fields(self):
        from backend.mcp.tools import _tool_spec_map
        from backend.mcp.tools.args_schemas import list_agreements_args_schema, search_agreements_args_schema

        for name, schema in (
            ("search_agreements", search_agreements_args_schema()),
            ("list_agreements", list_agreements_args_schema()),
        ):
            with self.subTest(tool=name):
                properties = _tool_spec_map()[name].input_schema["properties"]
                self.assertEqual(set(cast(dict[str, object], properties)), set(schema.fields))

    # -- P0: industry labels are now always present (null rather than omitted) --

    def test_list_agreements_and_get_agreement_always_emit_industry_label_keys(self):
        """a1/a2 both carry target_industry/acquirer_industry='tech', which has no NAICS
        catalog entry -- exactly the undecodable-code case that used to drop the key.
        """
        list_res = self._call_tool("list_agreements", {})
        self.assertEqual(list_res.status_code, 200)
        list_payload = list_res.get_json()["result"]["structuredContent"]
        self.assertTrue(list_payload["results"])
        for row in list_payload["results"]:
            self.assertIn("target_industry_label", row)
            self.assertIn("acquirer_industry_label", row)
            self.assertIsNone(row["target_industry_label"])
            self.assertIsNone(row["acquirer_industry_label"])

        get_res = self._call_tool("get_agreement", {"agreement_uuid": "a1"})
        self.assertEqual(get_res.status_code, 200)
        get_payload = get_res.get_json()["result"]["structuredContent"]
        self.assertIn("target_industry_label", get_payload)
        self.assertIsNone(get_payload["target_industry_label"])

    # -- P1: counsel echo on search_agreements / list_agreements rows --

    def test_list_agreements_echoes_counsel_by_side(self):
        res = self._call_tool("list_agreements", {})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        by_uuid = {row["agreement_uuid"]: row for row in payload["results"]}
        self.assertEqual(by_uuid["a1"]["target_counsel"], ["Wachtell, Lipton, Rosen & Katz"])
        self.assertEqual(by_uuid["a1"]["acquirer_counsel"], ["Skadden, Arps, Slate, Meagher & Flom LLP"])
        self.assertEqual(by_uuid["a2"]["target_counsel"], ["Skadden, Arps, Slate, Meagher & Flom LLP"])
        self.assertEqual(by_uuid["a2"]["acquirer_counsel"], ["Wachtell, Lipton, Rosen & Katz"])

    def test_search_agreements_echoes_counsel_by_side(self):
        res = self._call_tool("search_agreements", {"any_counsel": ["Wachtell, Lipton, Rosen & Katz"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual([f["field"] for f in payload["interpretation"]["applied_filters"]], ["any_counsel"])
        by_uuid = {row["agreement_uuid"]: row for row in payload["results"]}
        self.assertEqual(set(by_uuid.keys()), {"a1", "a2"})
        self.assertEqual(by_uuid["a1"]["target_counsel"], ["Wachtell, Lipton, Rosen & Katz"])
        self.assertEqual(by_uuid["a2"]["acquirer_counsel"], ["Wachtell, Lipton, Rosen & Katz"])

    # -- pandects_url: links into the web reader --

    _READER = "https://pandects.example"
    _SECTION_A1 = "00000000-0000-0000-0000-000000000001"

    def _structured(self, name: str, arguments: dict[str, object]) -> dict[str, Any]:
        res = self._call_tool(name, arguments)
        self.assertEqual(res.status_code, 200, res.get_data(as_text=True))
        return res.get_json()["result"]["structuredContent"]

    def _expected_link(self, row: dict[str, Any]) -> str:
        # The format of buildAgreementHref in frontend/client/lib/agreement-links.ts.
        link = f"{self._READER}/agreements/{row['agreement_uuid']}"
        return f"{link}?focusSectionUuid={row['section_uuid']}" if "section_uuid" in row else link

    def test_records_link_to_the_reader(self):
        section: dict[str, object] = {"section_uuid": self._SECTION_A1}
        sections: dict[str, object] = {"section_uuids": [self._SECTION_A1]}
        # (tool, arguments, key of the rows, or None when the response is the record)
        cases: tuple[tuple[str, dict[str, object], str | None], ...] = (
            ("search_agreements", {"query": "Target"}, "results"),
            ("list_agreements", {}, "results"),
            ("get_agreement", {"agreement_uuid": "a1"}, None),
            ("get_agreements_batch", {"agreement_uuids": ["a1", "a2"]}, "results"),
            ("search_sections", {"agreement_uuid": "a1"}, "results"),
            ("get_section", section, None),
            ("get_sections_batch", sections, "results"),
            ("get_section_snippet", section, None),
            ("get_section_snippets_batch", sections, "results"),
            ("search_tax_clauses", {}, "results"),
            ("get_agreement_tax_clauses", {"agreement_uuid": "a1"}, "clauses"),
            ("get_section_tax_clauses", section, "clauses"),
        )
        with patch.dict(os.environ, {"PUBLIC_FRONTEND_BASE_URL": f"{self._READER}/"}):
            for tool, arguments, key in cases:
                with self.subTest(tool=tool):
                    payload = self._structured(tool, arguments)
                    rows = payload[key] if key else [payload]
                    self.assertTrue(rows)
                    for row in rows:
                        self.assertEqual(row["pandects_url"], self._expected_link(row))

    def test_pandects_url_edge_cases(self):
        from backend.mcp.tools.shared import _pandects_url

        with self.app.app_context(), patch.dict(os.environ, {"PUBLIC_FRONTEND_BASE_URL": self._READER}):
            self.assertIsNone(_pandects_url(None, self._SECTION_A1))
            self.assertEqual(_pandects_url("a1", None), f"{self._READER}/agreements/a1")
            self.assertEqual(
                _pandects_url("a1", "0123456789abcdef"),
                f"{self._READER}/agreements/a1?focusSectionUuid=0123456789abcdef",
            )
            self.assertEqual(_pandects_url("a/1?x", "s&1"), f"{self._READER}/agreements/a%2F1%3Fx?focusSectionUuid=s%261")

    def test_arguments_that_select_fields_tell_the_two_links_apart(self):
        from backend.mcp.tools import _tool_spec_map

        for tool in ("search_agreements", "list_agreements"):
            with self.subTest(tool=tool):
                properties = cast(dict[str, dict[str, str]], _tool_spec_map()[tool].input_schema["properties"])
                self.assertIn("pandects_url", properties["fields"]["description"])
                self.assertIn("url: the SEC filing", properties["fields"]["description"])

    def test_section_outlines_carry_one_link_per_agreement(self):
        link = f"{self._READER}/agreements/a1"
        with patch.dict(os.environ, {"PUBLIC_FRONTEND_BASE_URL": self._READER}):
            single = self._structured("list_agreement_sections", {"agreement_uuid": "a1"})
            batch = self._structured("list_agreement_sections_batch", {"agreement_uuids": ["a1"]})["results"][0]
        self.assertEqual(single["pandects_url"], link)
        self.assertEqual(batch["pandects_url"], link)
        for row in (*single["results"], *batch["sections"]):
            self.assertNotIn("pandects_url", row)

    def test_pandects_url_can_be_projected(self):
        for tool in ("search_agreements", "list_agreements"):
            with self.subTest(tool=tool):
                rows = self._structured(tool, {"fields": ["pandects_url"]})["results"]
                self.assertTrue(rows)
                for row in rows:
                    self.assertEqual(set(row), {"agreement_uuid", "pandects_url"})

    def test_missing_site_url_leaves_the_link_null(self):
        with patch.dict(os.environ, {"PUBLIC_FRONTEND_BASE_URL": ""}):
            self.assertIsNone(self._structured("get_agreement", {"agreement_uuid": "a1"})["pandects_url"])
            self.assertIsNone(self._structured("get_section", {"section_uuid": self._SECTION_A1})["pandects_url"])

    def test_every_tool_that_returns_a_link_documents_it(self):
        from backend.mcp.tools import _field_inventory_payload, _tool_specs
        from backend.mcp.tools.instructions import SERVER_INSTRUCTIONS

        fields = cast(list[dict[str, Any]], _field_inventory_payload()["agreement_fields"])
        returned_by = next(f for f in fields if f["name"] == "pandects_url")["returned_by_tools"]
        described = [spec.name for spec in _tool_specs() if "pandects_url" in spec.description]
        self.assertEqual(len(returned_by), 14)
        self.assertCountEqual(described, returned_by)
        self.assertIn("pandects_url", SERVER_INSTRUCTIONS)
        self.assertIn("?focusSectionUuid=<section_uuid>", SERVER_INSTRUCTIONS)

    # -- P1: `fields` projection on both tools --

    def test_list_agreements_fields_projection_limits_row_keys(self):
        res = self._call_tool("list_agreements", {"fields": ["agreement_uuid", "url"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertTrue(payload["results"])
        for row in payload["results"]:
            self.assertEqual(set(row.keys()), {"agreement_uuid", "url"})

    def test_list_agreements_fields_projection_agreement_uuid_always_included(self):
        res = self._call_tool("list_agreements", {"fields": ["url"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        for row in payload["results"]:
            self.assertIn("agreement_uuid", row)
            self.assertEqual(set(row.keys()), {"agreement_uuid", "url"})

    def test_list_agreements_fields_projection_requesting_counsel_includes_only_that(self):
        res = self._call_tool("list_agreements", {"fields": ["target_counsel"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        for row in payload["results"]:
            self.assertEqual(set(row.keys()), {"agreement_uuid", "target_counsel"})

    def test_list_agreements_projection_keeps_explicit_xml_with_fulltext_scope(self):
        args = {"agreement_uuid": "a1", "fields": ["target"], "include_xml": True}
        denied = self._call_tool("list_agreements", args, scope="agreements:search")
        self.assertEqual(denied.status_code, 403)
        self.assertEqual(denied.get_json()["error"]["code"], -32003)

        scope = "agreements:search agreements:read_fulltext"
        res = self._call_tool("list_agreements", args, scope=scope)
        row = res.get_json()["result"]["structuredContent"]["results"][0]
        self.assertEqual(set(row), {"agreement_uuid", "target", "xml"})
        self.assertIn("<text>HIDE</text>", row["xml"])

        res = self._call_tool("list_agreements", {**args, "include_xml": False}, scope=scope)
        row = res.get_json()["result"]["structuredContent"]["results"][0]
        self.assertEqual(set(row), {"agreement_uuid", "target"})

    def test_list_agreements_without_fields_keeps_full_row(self):
        res = self._call_tool("list_agreements", {})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertGreater(len(payload["results"][0].keys()), 10)
        self.assertIn("target_counsel", payload["results"][0])

    def test_search_agreements_fields_projection_limits_row_keys(self):
        res = self._call_tool("search_agreements", {"query": "Target", "fields": ["agreement_uuid", "url"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertTrue(payload["results"])
        for row in payload["results"]:
            self.assertEqual(set(row.keys()), {"agreement_uuid", "url"})

    def test_search_agreements_fields_projection_excludes_verified_when_not_requested(self):
        """verified was previously required on every row; projection can now omit it."""
        res = self._call_tool("search_agreements", {"query": "Target", "fields": ["agreement_uuid"]})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        for row in payload["results"]:
            self.assertNotIn("verified", row)

    # -- P2: get_agreements_batch --

    def test_get_agreements_batch_tool(self):
        res = self._call_tool(
            "get_agreements_batch", {"agreement_uuids": ["a1", "a2", "nope"]}, scope="agreements:read"
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["returned_count"], 2)
        by_uuid = {row["agreement_uuid"]: row for row in payload["results"]}
        self.assertEqual(set(by_uuid.keys()), {"a1", "a2"})
        self.assertEqual(by_uuid["a1"]["target"], "Target A")
        self.assertEqual(by_uuid["a1"]["target_counsel"], ["Wachtell, Lipton, Rosen & Katz"])
        self.assertIsNone(by_uuid["a1"]["target_industry_label"])
        self.assertEqual(payload["unresolved_agreement_uuids"], ["nope"])
        self.assertEqual(payload["interpretation"]["unresolved_agreement_uuids"], ["nope"])

    def test_get_agreements_batch_rejects_more_than_25_uuids(self):
        res = self._call_tool(
            "get_agreements_batch",
            {"agreement_uuids": [f"u{i}" for i in range(26)]},
            scope="agreements:read",
        )
        self.assertEqual(res.status_code, 200)
        error = res.get_json()["error"]
        self.assertEqual(error["code"], -32602)

    # -- P2: sort parity + keyset cursor on list_agreements --

    def test_list_agreements_default_sort_matches_original_uuid_order(self):
        res = self._call_tool("list_agreements", {"page_size": 1})
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()["result"]["structuredContent"]
        self.assertEqual(payload["results"][0]["agreement_uuid"], "a1")
        self.assertTrue(payload["has_next"])
        next_res = self._call_tool("list_agreements", {"page_size": 1, "cursor": payload["next_cursor"]})
        next_payload = next_res.get_json()["result"]["structuredContent"]
        self.assertEqual(next_payload["results"][0]["agreement_uuid"], "a2")

    def test_list_agreements_cursor_rejects_mismatched_sort_settings(self):
        first = self._call_tool("list_agreements", {"sort_by": "year", "sort_dir": "asc", "page_size": 1})
        payload = first.get_json()["result"]["structuredContent"]
        self.assertTrue(payload["has_next"])
        cursor = payload["next_cursor"]
        # Reusing a year-sorted cursor under a different sort_by must be rejected
        # explicitly, not silently accepted into a corrupted, non-monotonic page.
        res = self._call_tool("list_agreements", {"sort_by": "target", "sort_dir": "asc", "cursor": cursor})
        self.assertEqual(res.status_code, 200)
        error = res.get_json()["error"]
        self.assertEqual(error["code"], -32602)

    def test_list_agreements_rejects_pre_sort_parity_cursor_format(self):
        """The old cursor only encoded {"agreement_uuid": ...}; it must 400, not 500."""
        import base64
        import json as jsonlib

        old_cursor = base64.urlsafe_b64encode(
            jsonlib.dumps({"agreement_uuid": "a1"}).encode("utf-8")
        ).decode("ascii").rstrip("=")
        res = self._call_tool("list_agreements", {"cursor": old_cursor})
        self.assertEqual(res.status_code, 200)
        error = res.get_json()["error"]
        self.assertEqual(error["code"], -32602)

    def test_list_agreements_sort_by_year_iterates_full_corpus_without_gaps_or_dupes(self):
        extra_uuids = [f"sortyear-{i}" for i in range(6)]
        # index 3 has a NULL filing_date, exercising the NULLS-LAST keyset branch.
        filing_dates = ["2015-02-01", "2016-03-01", "2017-04-01", None, "2018-05-01", "2019-06-01"]
        try:
            with self.app.app_context():
                with self.app_module.db.engine.begin() as conn:
                    for uuid, filing_date in zip(extra_uuids, filing_dates):
                        conn.execute(
                            text(
                                "INSERT INTO agreements ("
                                "agreement_uuid, filing_date, target, acquirer, verified, url, "
                                "transaction_consideration, target_type, acquirer_type, target_industry, "
                                "acquirer_industry, deal_status, attitude, deal_type, purpose, target_pe, "
                                "acquirer_pe"
                                ") VALUES ("
                                ":uuid, :filing_date, :target, :acquirer, 1, :url, "
                                "'cash', 'public', 'public', 'tech', 'tech', 'complete', 'friendly', "
                                "'merger', 'strategic', 0, 0)"
                            ),
                            {
                                "uuid": uuid,
                                "filing_date": filing_date,
                                "target": f"SortYear {uuid}",
                                "acquirer": f"SortAcq {uuid}",
                                "url": f"http://example.com/{uuid}",
                            },
                        )
                        conn.execute(
                            text(
                                "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                                "(:uuid, '<document><article></article></document>', 1, 'verified', 1)"
                            ),
                            {"uuid": uuid},
                        )

            expected_uuids = set(extra_uuids) | {"a1", "a2"}
            seen: list[str] = []
            cursor: str | None = None
            for _ in range(20):
                arguments: dict[str, object] = {"sort_by": "year", "sort_dir": "asc", "page_size": 2}
                if cursor is not None:
                    arguments["cursor"] = cursor
                res = self._call_tool("list_agreements", arguments)
                self.assertEqual(res.status_code, 200)
                payload = res.get_json()["result"]["structuredContent"]
                seen.extend(item["agreement_uuid"] for item in payload["results"])
                if not payload["has_next"]:
                    break
                cursor = payload["next_cursor"]
            else:
                self.fail("Pagination did not terminate within 20 pages.")
            self.assertEqual(len(seen), len(set(seen)), "Duplicate agreement_uuid seen across pages.")
            self.assertEqual(set(seen), expected_uuids)
            # Ascending year sort with NULLS LAST: the null-filing-date row sorts last.
            self.assertEqual(seen[-1], extra_uuids[3])
        finally:
            with self.app.app_context():
                with self.app_module.db.engine.begin() as conn:
                    for uuid in extra_uuids:
                        conn.execute(text("DELETE FROM xml WHERE agreement_uuid = :uuid"), {"uuid": uuid})
                        conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = :uuid"), {"uuid": uuid})
