"""One taxonomy builder, cached labels, and the corpus-count endpoints."""

import unittest
from unittest.mock import MagicMock

from sqlalchemy import text

from backend.tests.support.app_case import MainDbTestCase


class TaxonomyServiceTests(MainDbTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        with cls.app.app_context():
            engine = cls.app_module.db.engine
            statements = [
                "INSERT INTO taxonomy_l1 (standard_id, label) VALUES ('t1', 'Termination'), ('d1', 'Deal Protection')",
                "INSERT INTO taxonomy_l2 (standard_id, label, parent_id) VALUES "
                "('t1.fees', 'Termination Fees', 't1'), ('d1.ns', 'No-Shop', 'd1')",
                "INSERT INTO taxonomy_l3 (standard_id, label, parent_id) VALUES "
                "('t1.fees.co', 'Company Termination Fee', 't1.fees'), "
                "('t1.fees.rev', 'Reverse Termination Fee', 't1.fees'), "
                "('d1.ns.fo', 'Fiduciary Out', 'd1.ns')",
                "INSERT INTO tax_clause_taxonomy_l1 (standard_id, label) VALUES "
                "('tax', 'Tax'), ('tax.nav.reps', 'Tax Representations')",
                "INSERT INTO tax_clause_taxonomy_l2 (standard_id, label, parent_id) VALUES "
                "('tax.op', 'Operational', 'tax'), ('tax.nav.reps.status', 'Status', 'tax.nav.reps')",
                "INSERT INTO tax_clause_taxonomy_l3 (standard_id, label, parent_id) VALUES "
                "('tax.op.transfer', 'Transfer Taxes', 'tax.op'), ('tax.op.allocation', 'Allocation', 'tax.op'), "
                # The branch decides what is a representation, so ids and branches disagree here.
                "('tax.rep.outside', 'Outside', 'tax.op'), ('tax.firpta', 'FIRPTA', 'tax.nav.reps.status')",
                "INSERT INTO naics_sectors (super_sector, sector_group, sector_desc, sector_code) VALUES "
                "('Goods-Producing Industries', 'Manufacturing', 'Manufacturing', 31), "
                "('Service-Providing Industries', 'Information', 'Information', 51)",
                "INSERT INTO naics_sub_sectors (sub_sector_desc, sub_sector_code, sector_code) VALUES "
                "('Food Manufacturing', 311, 31)",
                "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, gated, url) VALUES "
                "('a1', '2020-01-01', 'T1', 'A1', 1, 0, 'http://example.com/a1'), "
                "('a2', '2021-01-01', 'T2', 'A2', 0, NULL, 'http://example.com/a2'), "
                "('a3', '2022-01-01', 'T3', 'A3', 0, 1, 'http://example.com/a3'), "
                "('a4', '2023-01-01', 'T4', 'A4', 1, 0, 'http://example.com/a4'), "
                "('a5', '2024-01-01', 'T5', 'A5', 1, 0, 'http://example.com/a5')",
                "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                "('a1', '<document/>', 1, 'verified', 1), ('a2', '<document/>', 1, 'verified', 1), "
                "('a3', '<document/>', 1, 'verified', 1), "
                "('a4', '<document/>', 1, 'verified', 0), ('a4', '<document/>', 2, NULL, 1)",
                "INSERT INTO latest_sections_search (section_uuid, agreement_uuid) VALUES "
                "('s1', 'a1'), ('s2', 'a2'), ('s3', 'a2'), ('s4', 'a2'), "
                "('s5', 'a3'), ('s6', 'a4'), ('s7', 'a5'), ('other-owner', 'a2')",
                # s1 carries two leaves under one L2: the L2/L1 counts must not double it.
                "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) VALUES "
                "('t1.fees.co', 's1', 'a1'), ('t1.fees.rev', 's1', 'a1'), "
                "('t1.fees.co', 's2', 'a2'), ('t1.fees', 's3', 'a2'), "
                "('d1.ns.fo', 's4', 'a2'), "
                # Both owners are eligible. Only a label with the same indexed section and owner counts.
                "('t1.fees.co', 'other-owner', 'a1'), ('d1.ns.fo', 'missing', 'a2'), "
                # a3 is gated and unverified: search hides it, so counts must too.
                "('t1.fees.co', 's5', 'a3'), ('d1.ns.fo', 's5', 'a3'), "
                # a4 has pending XML and a5 has no XML. Both still have indexed labels.
                "('t1.fees.rev', 's6', 'a4'), ('t1.fees.rev', 's7', 'a5')",
                "INSERT INTO sections (agreement_uuid, section_uuid, xml_version, xml_content) VALUES "
                "('a1', 's1', 1, '<section/>'), ('a2', 's2', 1, '<section/>'), "
                "('a2', 's3', 1, '<section/>'), ('a2', 's4', 1, '<section/>'), "
                "('a3', 's5', 1, '<section/>'), ('a2', 'old', 0, '<section/>')",
                "INSERT INTO clauses (clause_uuid, agreement_uuid, section_uuid, xml_version, module, clause_order, "
                "start_char, end_char, clause_text, source_method, context_type) VALUES "
                "('c1', 'a1', 's1', 1, 'tax', 1, 0, 5, 'x', 'm', 'operative'), "
                "('c2', 'a2', 's2', 1, 'tax', 1, 0, 5, 'x', 'm', 'operative'), "
                "('c3', 'a2', 's2', 1, 'tax', 2, 0, 5, 'x', 'm', 'rep_warranty'), "
                "('c4', 'a3', 's5', 1, 'tax', 1, 0, 5, 'x', 'm', 'operative'), "
                "('c5', 'a1', 's1', 1, 'other', 2, 0, 5, 'x', 'm', 'operative'), "
                "('c6', 'a1', 's1', 1, 'tax', 3, 0, 5, 'x', 'm', 'rep_warranty'), "
                # Neither an old section nor one from a different agreement is a valid parent.
                "('c7', 'a2', 'old', 1, 'tax', 1, 0, 5, 'x', 'm', 'operative'), "
                "('c8', 'a1', 's2', 1, 'tax', 3, 0, 5, 'x', 'm', 'operative')",
                "CREATE TABLE IF NOT EXISTS agreement_filter_option_summary ("
                "field_name TEXT NOT NULL, option_value TEXT NOT NULL, agreement_count INTEGER NOT NULL)",
                "INSERT INTO agreement_filter_option_summary (field_name, option_value, agreement_count) VALUES "
                "('target_industries', '311', 1), ('target_industries', 'tech', 1), "
                "('acquirer_industries', '51', 1)",
                "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label) VALUES "
                "('c1', 'tax.op.transfer', 1), ('c1', 'tax.op.allocation', 1), "
                "('c2', 'tax.op.transfer', 1), ('c3', 'tax.op.transfer', 1), "
                "('c4', 'tax.op.transfer', 1), ('c5', 'tax.op.transfer', 1), "
                "('c6', 'tax.firpta', 1), ('c6', 'tax.op.allocation', 1), ('c6', 'tax.rep.outside', 1), "
                "('c7', 'tax.op.transfer', 1), ('c8', 'tax.op.transfer', 1)",
            ]
            with engine.begin() as conn:
                for statement in statements:
                    conn.execute(text(statement))

    def setUp(self) -> None:
        super().setUp()
        from backend.core.caching import clear_all_ttl_caches
        from backend.models.main_db import expand_tax_clause_taxonomy_standard_ids_cached
        from backend.services.taxonomy_service import clear_reference_caches

        clear_reference_caches()
        expand_tax_clause_taxonomy_standard_ids_cached.cache_clear()
        clear_all_ttl_caches()

    def test_an_id_expands_to_everything_below_it_in_its_own_taxonomy(self):
        from backend.models.main_db import (
            expand_tax_clause_taxonomy_standard_ids,
            expand_taxonomy_standard_ids,
        )

        with self.app.app_context():
            for expand, ids, below in (
                (expand_taxonomy_standard_ids, ["t1"], {"t1.fees", "t1.fees.co", "t1.fees.rev"}),
                (expand_taxonomy_standard_ids, ["t1.fees"], {"t1.fees.co", "t1.fees.rev"}),
                (expand_taxonomy_standard_ids, ["d1.ns.fo", "unknown", "tax", ""], set()),
                (
                    expand_tax_clause_taxonomy_standard_ids,
                    ["tax.nav.reps"],
                    {"tax.nav.reps.status", "tax.firpta"},
                ),
                (
                    expand_tax_clause_taxonomy_standard_ids,
                    ["tax.op"],
                    {"tax.op.transfer", "tax.op.allocation", "tax.rep.outside"},
                ),
                (expand_tax_clause_taxonomy_standard_ids, ["tax.firpta", "unknown", "t1"], set()),
            ):
                with self.subTest(ids=ids):
                    self.assertCountEqual(expand(ids), {value for value in ids if value} | below)

    def test_rest_mcp_and_filter_options_share_one_tree(self):
        from backend.mcp.tools.handlers import _get_clause_taxonomy

        client = self.app.test_client()
        rest_tree = client.get("/v1/taxonomy").get_json()
        self.assertEqual(
            rest_tree,
            {
                "Deal Protection": {
                    "id": "d1",
                    "children": {
                        "No-Shop": {"id": "d1.ns", "children": {"Fiduciary Out": {"id": "d1.ns.fo"}}}
                    },
                },
                "Termination": {
                    "id": "t1",
                    "children": {
                        "Termination Fees": {
                            "id": "t1.fees",
                            "children": {
                                "Company Termination Fee": {"id": "t1.fees.co"},
                                "Reverse Termination Fee": {"id": "t1.fees.rev"},
                            },
                        }
                    },
                },
            },
        )
        filter_options = client.get("/v1/filter-options?fields=clause_types").get_json()
        self.assertEqual(filter_options["clause_types"], rest_tree)
        with self.app.app_context():
            principal = MagicMock(scopes=frozenset({"sections:search"}))
            mcp_tree = _get_clause_taxonomy(principal=principal).structured_content
        self.assertEqual(mcp_tree, rest_tree)

    def test_concept_suggestions_refuse_a_row_that_the_tree_refuses(self):
        from backend.mcp.tools.handlers import _suggest_clause_families

        def _run(statement: str) -> None:
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(statement))

        self.addCleanup(_run, "DELETE FROM taxonomy_l2 WHERE standard_id = 'bad'")
        _run("INSERT INTO taxonomy_l2 (standard_id, label, parent_id) VALUES ('bad', 'Bad', NULL)")

        with self.app.app_context(), self.assertRaisesRegex(ValueError, "taxonomy_l2"):
            _ = _suggest_clause_families(
                principal=MagicMock(scopes=frozenset({"sections:search"})),
                payload={"concept": "termination fee"},
            )

    def test_section_counts_match_search_despite_stale_or_misassigned_labels(self):
        client = self.app.test_client()
        for node_id, count in client.get("/v1/taxonomy/counts").get_json()["counts"].items():
            with self.subTest(node_id=node_id):
                search = client.get(f"/v1/sections?standard_id={node_id}&count_mode=exact")
                self.assertEqual(search.status_code, 200, search.get_json())
                self.assertEqual(count, search.get_json()["total_count"])

    def test_section_counts_roll_up_distinct_sections_and_skip_unserved_agreements(self):
        res = self.app.test_client().get("/v1/taxonomy/counts")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.get_json()["counts"],
            {
                "t1.fees.co": 2,  # s1, s2 (s5 is gated)
                "t1.fees.rev": 1,  # s1 (s6 and s7 have no verified current XML)
                "t1.fees": 3,  # s1 once, s2, and s3 tagged on the L2 itself
                "t1": 3,
                "d1.ns.fo": 1,
                "d1.ns": 1,
                "d1": 1,
            },
        )

    def _tax_search(self, query: str) -> set[str]:
        res = self.app.test_client().get(f"/v1/tax-clauses?{query}")
        self.assertEqual(res.status_code, 200, res.get_json())
        body = res.get_json()
        found = {row["clause_uuid"] for row in body["results"]}
        self.assertEqual(body["total_count"], len(found))
        return found

    def test_a_tax_representation_filter_returns_representation_clauses(self):
        for query, expected in (
            ("", {"c1", "c2"}),
            ("tax_standard_id=tax.op", {"c1", "c2"}),
            ("tax_standard_id=tax.nav.reps", {"c6"}),
            ("tax_standard_id=tax.nav.reps.status", {"c6"}),
            ("tax_standard_id=tax.firpta", {"c6"}),
            ("tax_standard_id=tax.firpta&tax_standard_id=tax.op", {"c1", "c2", "c3", "c6"}),
            # The id looks like a representation, but the tree puts it elsewhere.
            ("tax_standard_id=tax.rep.outside", set()),
            ("tax_standard_id=tax.rep.unknown", set()),
            # An explicit flag wins over the default.
            ("tax_standard_id=tax.nav.reps&include_rep_warranty=false", set()),
            ("tax_standard_id=tax.op&include_rep_warranty=true", {"c1", "c2", "c3", "c6"}),
        ):
            with self.subTest(query=query):
                self.assertEqual(self._tax_search(query), expected)

    def test_a_tax_node_count_equals_its_search_with_representations(self):
        counts = self.app.test_client().get("/v1/taxonomy/tax-clauses/counts").get_json()["counts"]
        for node_id, count in counts.items():
            with self.subTest(node_id=node_id):
                found = self._tax_search(f"tax_standard_id={node_id}&include_rep_warranty=true")
                self.assertEqual(len(found), count)

    def test_tax_clause_counts_include_representations_and_skip_gated(self):
        res = self.app.test_client().get("/v1/taxonomy/tax-clauses/counts")
        self.assertEqual(res.status_code, 200)
        # c4 is gated and c5 is not in the tax module.
        self.assertEqual(
            res.get_json()["counts"],
            {
                "tax.op.transfer": 3,
                "tax.op.allocation": 2,
                "tax.rep.outside": 1,
                "tax.op": 4,
                "tax": 4,
                "tax.firpta": 1,
                "tax.nav.reps.status": 1,
                "tax.nav.reps": 1,
            },
        )

    def test_naics_industry_label_rolls_up_to_sector(self):
        from backend.services.reference_labels import naics_industry_label

        with self.app.app_context():
            self.assertEqual(naics_industry_label("311"), "Food Manufacturing")
            self.assertEqual(naics_industry_label("31"), "Manufacturing")
            self.assertEqual(naics_industry_label("3121"), "Manufacturing")
            self.assertEqual(naics_industry_label("519"), "Information")
            self.assertIsNone(naics_industry_label("99"))
            self.assertIsNone(naics_industry_label("tech"))
            self.assertIsNone(naics_industry_label(None))

    def test_response_schemas_add_labels(self):
        from backend.schemas.public_api import (
            AgreementResponseSchema,
            AgreementSearchResultSchema,
            TaxClauseSchema,
        )
        from backend.schemas.sections import SectionItemSchema
        from backend.schemas.tax_clauses import TaxClauseItemSchema

        with self.app.app_context():
            agreement = AgreementResponseSchema().dump(
                {"agreement_uuid": "a1", "target_industry": "311", "acquirer_industry": None}
            )
            self.assertEqual(agreement["target_industry_label"], "Food Manufacturing")
            self.assertIsNone(agreement["acquirer_industry_label"])

            search_row = AgreementSearchResultSchema().dump(
                {
                    "agreement_uuid": "a1",
                    "target_industry": "51",
                    "acquirer_industry": "tech",
                    "match_count": 1,
                    "matched_sections": [
                        {"section_uuid": "s1", "standard_id": ["t1.fees.co", "unknown"]}
                    ],
                }
            )
            self.assertEqual(search_row["target_industry_label"], "Information")
            self.assertIsNone(search_row["acquirer_industry_label"])
            self.assertEqual(
                search_row["matched_sections"][0]["standard_id_labels"],
                {"t1.fees.co": "Company Termination Fee"},
            )

            section = SectionItemSchema().dump(
                {
                    "section_uuid": "s1",
                    "standard_id": ["t1.fees.co", "t1.fees"],
                    "metadata": {"target_industry": "311"},
                }
            )
            self.assertEqual(
                section["standard_id_labels"],
                {"t1.fees.co": "Company Termination Fee", "t1.fees": "Termination Fees"},
            )
            # Only the requested metadata fields get a label.
            self.assertEqual(
                section["metadata"],
                {"target_industry": "311", "target_industry_label": "Food Manufacturing"},
            )

            tax_result = TaxClauseItemSchema().dump(
                {"clause_uuid": "c1", "tax_standard_ids": ["tax.op.transfer"]}
            )
            self.assertEqual(tax_result["tax_standard_id_labels"], {"tax.op.transfer": "Transfer Taxes"})
            agreement_tax_clause = TaxClauseSchema().dump(
                {"clause_uuid": "c1", "standard_ids": ["tax.op.allocation"]}
            )
            self.assertEqual(agreement_tax_clause["standard_id_labels"], {"tax.op.allocation": "Allocation"})

    def test_filter_options_label_requested_industries(self):
        res = self.app.test_client().get(
            "/v1/filter-options?fields=target_industries&fields=acquirer_industries"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["target_industries"], ["31", "311", "tech"])
        self.assertEqual(
            body["industry_labels"], {"31": "Manufacturing", "311": "Food Manufacturing", "51": "Information"}
        )


if __name__ == "__main__":
    unittest.main()
