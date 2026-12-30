"""The request that the API reference sends when a visitor changes nothing.

The request form (`docs/src/theme/ApiExplorer/ParamOptions`) fills in the example of a
required text parameter and of a list parameter without fixed values. It leaves the
other parameters empty and shows their example as text only.
"""

import gzip
import json
import unittest
from pathlib import Path
from typing import Any, ClassVar

import yaml
from sqlalchemy import text

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
from backend.app import db
from backend.schemas.examples import (
    EXAMPLE_AGREEMENT_UUID,
    EXAMPLE_SECTION_UUID,
    EXAMPLE_TAX_SECTION_UUID,
)
from backend.schemas.sections import SectionsArgsSchema
from backend.scripts.export_openapi import render_specs
from backend.services.redaction import OPEN_AGREEMENT_UUIDS
from backend.tests.support.main_dataset import MainRoutesTestCase

_HOME_PAGE_EXAMPLE = (
    Path(__file__).resolve().parents[2] / "frontend" / "client" / "data" / "example-agreement.json"
)
# The test app has no data for these, and the form fills in nothing for them.
_NO_TEST_DATA = {"getTaxonomy", "getTaxonomyCounts", "listDumps", "getChangelog"}


def _prefilled(parameter: dict[str, Any]) -> object:
    schema = parameter["schema"]
    example = parameter.get("example", schema.get("example"))
    if schema["type"] == "array":
        return None if "enum" in schema["items"] else example
    return example if parameter.get("required") else None


def _ready_made_request(path: str, parameters: list[dict[str, Any]]) -> tuple[str, dict[str, object]]:
    query: dict[str, object] = {}
    for parameter in parameters:
        value = _prefilled(parameter)
        if parameter["in"] == "path":
            path = path.replace("{" + parameter["name"] + "}", str(value))
        elif value is not None:
            query[parameter["name"]] = value
    return path, query


class ReferenceRequestTests(MainRoutesTestCase):
    operations: ClassVar[dict[str, tuple[str, dict[str, object]]]]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        spec = yaml.safe_load(render_specs(cls.app)[0])
        cls.operations = {
            item["get"]["operationId"]: _ready_made_request(
                path, [*item.get("parameters", []), *item["get"].get("parameters", [])]
            )
            for path, item in spec["paths"].items()
        }

    def setUp(self) -> None:
        super().setUp()
        with self.app.app_context(), db.engine.begin() as conn:
            self._insert_example_agreement(conn)

    def _insert_example_agreement(self, conn: Any) -> None:
        ids = {
            "agreement": EXAMPLE_AGREEMENT_UUID,
            "fees": EXAMPLE_SECTION_UUID,
            "stock": EXAMPLE_TAX_SECTION_UUID,
            "fee_ids": json.dumps(["ma.termination.fee.target"]),
            "index": gzip.compress(b'{"outline": []}'),
        }
        statements = (
            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, url) "
            "VALUES (:agreement, '2023-09-21', 'Splunk Inc.', 'Cisco Systems, Inc.', 'http://example.com')",
            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
            "VALUES (:agreement, '<document><body/></document>', 1, 'verified', 1)",
            "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
            "xml_content, section_standard_id, xml_version) VALUES "
            "(:agreement, :fees, 'ARTICLE VII', '7.3', '<section/>', :fee_ids, 1), "
            "(:agreement, :stock, 'ARTICLE I', '1.8', '<section/>', '[]', 1)",
            "INSERT INTO latest_sections_search (section_uuid, agreement_uuid, filing_date, target, "
            "acquirer, section_standard_ids, article_title, section_title) "
            "VALUES (:fees, :agreement, '2023-09-21', 'Splunk Inc.', 'Cisco Systems, Inc.', "
            ":fee_ids, 'ARTICLE VII', '7.3')",
            "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
            "VALUES ('ma.termination.fee.target', :fees, :agreement)",
            "INSERT INTO clauses (clause_uuid, agreement_uuid, section_uuid, xml_version, module, "
            "clause_order, anchor_label, start_char, end_char, clause_text, source_method, context_type) "
            "VALUES ('example-clause', :agreement, :stock, 1, 'tax', 1, '(a)', 0, 5, 'Taxes', "
            "'enumerated_split', 'operative')",
            "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label, model_name, "
            "assigned_at) VALUES ('example-clause', 'tax.transfer.allocation', 1, 'm', '2026-01-01')",
            "INSERT INTO reader_index (agreement_uuid, xml_version, enricher_version, payload_gz) "
            "VALUES (:agreement, 1, '1', :index)",
        )
        for statement in statements:
            _ = conn.execute(text(statement), ids)

    def test_every_ready_made_request_returns_data(self) -> None:
        for operation_id, (path, query) in self.operations.items():
            with self.subTest(operation=operation_id, query=query):
                res = self.client.get(path, query_string=query)
                body = res.get_json()
                self.assertEqual(res.status_code, 200, body)
                if operation_id in _NO_TEST_DATA:
                    continue
                rows = body
                for key in ("results", "clauses", "counts", "sectors", "counsel"):
                    if key in body:
                        rows = body[key]
                self.assertTrue(rows, "The request finds nothing.")

    def test_the_examples_are_open_to_everyone_and_on_the_home_page(self) -> None:
        self.assertIn(EXAMPLE_AGREEMENT_UUID, OPEN_AGREEMENT_UUIDS)
        home_page = json.loads(_HOME_PAGE_EXAMPLE.read_text())
        self.assertEqual(home_page["agreementUuid"], EXAMPLE_AGREEMENT_UUID)
        sections = {section["uuid"] for section in home_page["sections"]}
        self.assertLessEqual({EXAMPLE_SECTION_UUID, EXAMPLE_TAX_SECTION_UUID}, sections)

    def test_the_section_search_examples_describe_one_section(self) -> None:
        # A generated client or an AI app can send every example of the schema at once.
        fields = SectionsArgsSchema().fields
        self.assertEqual(fields["section_uuid"].metadata["example"], EXAMPLE_SECTION_UUID)
        home_page = json.loads(_HOME_PAGE_EXAMPLE.read_text())
        section = next(s for s in home_page["sections"] if s["uuid"] == EXAMPLE_SECTION_UUID)
        self.assertIn(fields["text_query"].metadata["example"], json.dumps(section).lower())


if __name__ == "__main__":
    unittest.main()
