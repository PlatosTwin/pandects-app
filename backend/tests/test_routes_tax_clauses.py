"""Tax-clause routes: taxonomy, search, agreement and section clauses."""

import unittest
from decimal import Decimal
from unittest.mock import patch

from sqlalchemy import text

from backend.schemas.tax_clauses import TaxClauseItemSchema
from backend.tests.support.assertions import assert_error
from backend.tests.support.main_dataset import MainRoutesTestCase


class TaxClauseRoutesTests(MainRoutesTestCase):
    def test_tax_clause_taxonomy_hierarchy(self):
        client = self.app.test_client()
        res = client.get("/v1/taxonomy/tax-clauses")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(
            body,
            {
                "Tax": {
                    "id": "tax_root",
                    "children": {
                        "Operational Tax Matters": {
                            "id": "tax_operational",
                            "children": {
                                "Tax Treatment of the Transaction": {"id": "tax_treatment"},
                                "Transfer Taxes": {"id": "tax_transfer"},
                            },
                        }
                    },
                }
            },
        )

    def test_tax_clauses_search_default_excludes_rep_warranty(self):
        client = self.app.test_client()
        res = client.get("/v1/tax-clauses?page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        results = body.get("results", [])
        clause_uuids = [r["clause_uuid"] for r in results]
        self.assertIn("clause-a1-1", clause_uuids)
        self.assertNotIn("clause-a1-2", clause_uuids)
        first = results[0]
        self.assertEqual(body["access"]["tier"], "anonymous")
        self.assertTrue(first["clause_text"])
        self.assertNotIn("view clause text", body["access"]["message"])
        self.assertEqual(first["agreement_uuid"], "a1")
        self.assertEqual(first["target"], "Target A")
        self.assertEqual(first["acquirer"], "Acquirer A")
        self.assertEqual(first["year"], 2020)
        self.assertEqual(first["context_type"], "operative")
        self.assertEqual(first["tax_standard_ids"], ["tax_transfer"])

    def test_tax_clause_price_is_a_number(self):
        res = self.app.test_client().get("/v1/tax-clauses")
        price = res.get_json()["results"][0]["transaction_price_total"]
        self.assertIsInstance(price, float)
        self.assertEqual(price, 50000000)
        # MariaDB gives a DECIMAL, which the text columns of the test database do not.
        schema = TaxClauseItemSchema(only=("transaction_price_total",))
        for stored, served in ((Decimal("63000000.00"), 63000000.0), (None, None)):
            dumped = schema.dump({"transaction_price_total": stored})
            self.assertEqual(dumped, {"transaction_price_total": served})
            self.assertIs(type(dumped["transaction_price_total"]), type(served))

    def test_tax_clauses_search_include_rep_warranty(self):
        client = self.app.test_client()
        res = client.get("/v1/tax-clauses?include_rep_warranty=true&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        results = body.get("results", [])
        clause_uuids = {r["clause_uuid"] for r in results}
        self.assertIn("clause-a1-1", clause_uuids)
        self.assertIn("clause-a1-2", clause_uuids)

    def test_tax_clauses_search_by_tax_standard_id_expands_parent(self):
        client = self.app.test_client()
        res = client.get(
            "/v1/tax-clauses?tax_standard_id=tax_operational&include_rep_warranty=true&page=1&page_size=10"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        clause_uuids = {r["clause_uuid"] for r in body.get("results", [])}
        self.assertEqual(clause_uuids, {"clause-a1-1", "clause-a1-2"})

    def test_tax_clauses_search_filters_by_deal_metadata(self):
        client = self.app.test_client()
        res = client.get("/v1/tax-clauses?year=2020&target=Target%20A&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 1)
        res_no_match = client.get("/v1/tax-clauses?year=2099&page=1&page_size=10")
        self.assertEqual(res_no_match.status_code, 200)
        self.assertEqual(res_no_match.get_json().get("total_count"), 0)

    def test_tax_clauses_search_excludes_non_latest_xml_versions(self):
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO clauses ("
                        "clause_uuid, agreement_uuid, section_uuid, xml_version, module, clause_order, "
                        "anchor_label, start_char, end_char, clause_text, source_method, context_type"
                        ") VALUES ("
                        "'clause-a4-stale', 'a4', '00000000-0000-0000-0000-000000000041', 1, 'tax', 1, "
                        "'(a)', 0, 18, 'Stale verified clause', 'enumerated_split', 'operative'"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label, model_name, assigned_at) VALUES "
                        "('clause-a4-stale', 'tax_transfer', 1, 'gpt-5-mini', '2026-04-02T00:00:00Z')"
                    )
                )

        client = self.app.test_client()
        res = client.get("/v1/tax-clauses?agreement_uuid=a4&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        clause_uuids = {row["clause_uuid"] for row in body.get("results", [])}
        self.assertNotIn("clause-a4-stale", clause_uuids)

    def test_agreement_tax_clauses_endpoint(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements/a1/tax-clauses")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(
            body,
            {
                "clauses": [
                    {
                        "clause_uuid": "clause-a1-1",
                        "agreement_uuid": "a1",
                        "section_uuid": "00000000-0000-0000-0000-000000000001",
                        "article_title": "ARTICLE I",
                        "section_title": "Section 1",
                        "anchor_label": "(a)",
                        "start_char": 0,
                        "end_char": 55,
                        "clause_text": "Parent shall bear all transfer taxes.",
                        "context_type": "operative",
                        "standard_ids": ["tax_transfer"],
                        "standard_id_labels": {"tax_transfer": "Transfer Taxes"},
                    },
                    {
                        "clause_uuid": "clause-a1-2",
                        "agreement_uuid": "a1",
                        "section_uuid": "00000000-0000-0000-0000-000000000001",
                        "article_title": "ARTICLE I",
                        "section_title": "Section 1",
                        "anchor_label": "(b)",
                        "start_char": 56,
                        "end_char": 120,
                        "clause_text": "Company and Parent intend the merger to qualify as tax-free.",
                        "context_type": "rep_warranty",
                        "standard_ids": ["tax_treatment"],
                        "standard_id_labels": {
                            "tax_treatment": "Tax Treatment of the Transaction"
                        },
                    },
                ]
            },
        )

    def test_section_tax_clauses_endpoint(self):
        client = self.app.test_client()
        res = client.get("/v1/sections/00000000-0000-0000-0000-000000000001/tax-clauses")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(len(body.get("clauses", [])), 2)
        self.assertEqual(body["clauses"][0]["clause_uuid"], "clause-a1-1")
        self.assertEqual(body["clauses"][1]["standard_ids"], ["tax_treatment"])

    def test_a_tax_clause_read_of_an_unknown_record_matches_its_siblings(self):
        missing_section = "00000000-0000-0000-0000-0000000000ff"
        for path in (
            "/v1/agreements/missing",
            "/v1/agreements/missing/sections",
            "/v1/agreements/missing/tax-clauses",
            f"/v1/sections/{missing_section}",
            f"/v1/sections/{missing_section}/tax-clauses",
        ):
            with self.subTest(path=path):
                assert_error(self, self.client.get(path), 404, "not_found")
        # A served record without tax clauses is not missing.
        def run(statement: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(statement))

        self.addCleanup(run, "DELETE FROM sections WHERE section_uuid = '00000000-0000-0000-0000-000000000004'")
        run(
            "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, xml_content, xml_version) "
            "SELECT 'a2', '00000000-0000-0000-0000-000000000004', 'I', 'Notices', '<section/>', version "
            "FROM xml WHERE agreement_uuid = 'a2' AND latest = 1"
        )
        for path in ("/v1/agreements/a2", "/v1/sections/00000000-0000-0000-0000-000000000004"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)
                response = self.client.get(f"{path}/tax-clauses")
                self.assertEqual((response.status_code, response.get_json()), (200, {"clauses": []}))

    def test_paging_hint_preserves_representations_in_the_complete_list(self):
        for kind, item_id in (("agreements", "a1"), ("sections", "00000000-0000-0000-0000-000000000001")):
            with self.subTest(kind=kind):
                path = f"/v1/{kind}/{item_id}/tax-clauses"
                complete = self.client.get(path).get_json()["clauses"]
                response = self.client.get(path + "?page_size=1")
                self.assertEqual(response.status_code, 422)
                suggestion = response.get_json()["message"].split("use ")[-1].rstrip(".")
                search = suggestion.replace("<id>", item_id)
                pages = [self.client.get(f"{search}&page={page}&page_size=1").get_json() for page in (1, 2)]
                self.assertEqual(len(complete), 2)
                self.assertCountEqual(
                    [item["clause_uuid"] for item in complete],
                    [item["clause_uuid"] for body in pages for item in body["results"]],
                )

    def test_tax_clauses_report_dump_version(self):
        dump = {"hash": "abc123", "dump_ts": "2026-10-01T00:00:00Z"}
        with patch("backend.services.dumps.fetch_latest_dump_version", return_value=dump):
            client = self.app.test_client()
            with_dump = client.get("/v1/tax-clauses?page=1&page_size=10")
            without_dump = client.get("/v1/tax-clauses?page=1&page_size=10&include_dump=false")
        self.assertEqual(with_dump.status_code, 200, with_dump.get_json())
        self.assertEqual(with_dump.get_json().get("dump_version"), dump)
        self.assertNotIn("dump_version", without_dump.get_json())


if __name__ == "__main__":
    unittest.main()
