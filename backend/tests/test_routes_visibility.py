"""Gated and unverified agreements stay out of every public route."""

import unittest

from sqlalchemy import text

from backend.core.caching import clear_all_ttl_caches

from backend.tests.support.main_dataset import MainRoutesTestCase
from backend.tests.support.assertions import assert_error


class VisibilityRoutesTests(MainRoutesTestCase):
    def test_public_agreement_endpoints_exclude_gated_unverified_agreements(self):
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, gated, url, target_counsel, acquirer_counsel) "
                        "VALUES ('a_gated_hidden', '2025-06-01', 'Target Hidden', 'Acquirer Hidden', 0, 1, 'http://example.com/a_gated_hidden', 'Target Hidden Counsel LLP', 'Acquirer Hidden Counsel LLP')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('a_gated_hidden', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000071\"><text>HIDDEN</text></section></article></document>', 1, 'verified', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        "('a_gated_hidden', '00000000-0000-0000-0000-000000000071', 'ARTICLE I', 'Hidden Section', '<section>HIDDEN</section>', '[\"s-hidden\"]', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO clauses ("
                        "clause_uuid, agreement_uuid, section_uuid, xml_version, module, clause_order, "
                        "anchor_label, start_char, end_char, clause_text, source_method, context_type"
                        ") VALUES ("
                        "'clause-hidden-1', 'a_gated_hidden', '00000000-0000-0000-0000-000000000071', 1, 'tax', 1, "
                        "'(a)', 0, 12, 'Hidden tax clause', 'enumerated_split', 'operative'"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label, model_name, assigned_at) VALUES "
                        "('clause-hidden-1', 'tax_transfer', 1, 'gpt-5-mini', '2026-04-02T00:00:00Z')"
                    )
                )

        try:
            client = self.app.test_client()

            list_res = client.get("/v1/agreements?agreement_uuid=a_gated_hidden&page_size=10")
            self.assertEqual(list_res.status_code, 200)
            self.assertEqual(list_res.get_json().get("results", []), [])

            detail_res = client.get("/v1/agreements/a_gated_hidden")
            assert_error(self, detail_res, 404, "not_found")

            agreement_tax_res = client.get("/v1/agreements/a_gated_hidden/tax-clauses")
            self.assertEqual(agreement_tax_res.status_code, 200)
            self.assertEqual(agreement_tax_res.get_json(), {"clauses": []})

            section_tax_res = client.get(
                "/v1/sections/00000000-0000-0000-0000-000000000071/tax-clauses"
            )
            self.assertEqual(section_tax_res.status_code, 200)
            self.assertEqual(section_tax_res.get_json(), {"clauses": []})

            tax_search_res = client.get("/v1/tax-clauses?agreement_uuid=a_gated_hidden&page=1&page_size=10")
            self.assertEqual(tax_search_res.status_code, 200)
            self.assertEqual(tax_search_res.get_json().get("results", []), [])

            index_res = client.get("/v1/agreements-index?query=Target Hidden&page=1&page_size=10")
            self.assertEqual(index_res.status_code, 200)
            self.assertEqual(index_res.get_json().get("results", []), [])

            filters_res = client.get("/v1/filter-options")
            self.assertEqual(filters_res.status_code, 200)
            body = filters_res.get_json()
            self.assertNotIn("Target Hidden", body.get("targets", []))
            self.assertNotIn("Acquirer Hidden", body.get("acquirers", []))
            self.assertNotIn("Target Hidden Counsel LLP", body.get("target_counsels", []))
            self.assertNotIn("Acquirer Hidden Counsel LLP", body.get("acquirer_counsels", []))
        finally:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM tax_clause_assignments WHERE clause_uuid = 'clause-hidden-1'"))
                    conn.execute(text("DELETE FROM clauses WHERE agreement_uuid = 'a_gated_hidden'"))
                    conn.execute(text("DELETE FROM sections WHERE agreement_uuid = 'a_gated_hidden'"))
                    conn.execute(text("DELETE FROM xml WHERE agreement_uuid = 'a_gated_hidden'"))
                    conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'a_gated_hidden'"))
                clear_all_ttl_caches()

    def test_unvalidated_latest_xml_is_not_served_until_verified(self):
        # A latest XML with status NULL has not been validated yet. The Agreement
        # Index shows such an agreement as awaiting validation and tells users it
        # is not served, so no agreement, section, or tax-clause route may return it.
        section_uuid = "00000000-0000-0000-0000-000000000095"
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, gated, url) "
                        "VALUES ('a_unvalidated', '2025-07-01', 'Target Unvalidated', 'Acquirer Unvalidated', 1, 0, 'http://example.com/a_unvalidated')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        f"('a_unvalidated', '<document><article><section uuid=\"{section_uuid}\"><text>UNVALIDATED</text></section></article></document>', 1, NULL, 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        f"('a_unvalidated', '{section_uuid}', 'ARTICLE I', 'Unvalidated Section', '<section>UNVALIDATED</section>', '[\"s1\"]', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO clauses ("
                        "clause_uuid, agreement_uuid, section_uuid, xml_version, module, clause_order, "
                        "anchor_label, start_char, end_char, clause_text, source_method, context_type"
                        ") VALUES ("
                        f"'clause-unvalidated-1', 'a_unvalidated', '{section_uuid}', 1, 'tax', 1, "
                        "'(a)', 0, 17, 'Unvalidated clause', 'enumerated_split', 'operative'"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO tax_clause_assignments (clause_uuid, standard_id, is_gold_label, model_name, assigned_at) VALUES "
                        "('clause-unvalidated-1', 'tax_transfer', 1, 'gpt-5-mini', '2026-04-02T00:00:00Z')"
                    )
                )
        clear_all_ttl_caches()

        try:
            client = self.app.test_client()

            list_res = client.get("/v1/agreements?agreement_uuid=a_unvalidated&page_size=10")
            self.assertEqual(list_res.status_code, 200)
            self.assertEqual(list_res.get_json().get("results", []), [])
            self.assertEqual(client.get("/v1/agreements/a_unvalidated").status_code, 404)
            self.assertEqual(client.get(f"/v1/sections/{section_uuid}").status_code, 404)

            agreement_tax_res = client.get("/v1/agreements/a_unvalidated/tax-clauses")
            self.assertEqual(agreement_tax_res.status_code, 200)
            self.assertEqual(agreement_tax_res.get_json(), {"clauses": []})
            section_tax_res = client.get(f"/v1/sections/{section_uuid}/tax-clauses")
            self.assertEqual(section_tax_res.status_code, 200)
            self.assertEqual(section_tax_res.get_json(), {"clauses": []})
            tax_search_res = client.get("/v1/tax-clauses?agreement_uuid=a_unvalidated&page=1&page_size=10")
            self.assertEqual(tax_search_res.status_code, 200)
            self.assertEqual(tax_search_res.get_json().get("results", []), [])

            # Once validation marks the same XML verified, every route serves it.
            with self.app.app_context():
                with self.app_module.db.engine.begin() as conn:
                    conn.execute(
                        text("UPDATE xml SET status = 'verified' WHERE agreement_uuid = 'a_unvalidated'")
                    )
            clear_all_ttl_caches()

            list_res = client.get("/v1/agreements?agreement_uuid=a_unvalidated&page_size=10")
            self.assertEqual(
                [row["agreement_uuid"] for row in list_res.get_json().get("results", [])],
                ["a_unvalidated"],
            )
            self.assertEqual(client.get("/v1/agreements/a_unvalidated").status_code, 200)
            section_res = client.get(f"/v1/sections/{section_uuid}")
            self.assertEqual(section_res.status_code, 200)
            self.assertEqual(section_res.get_json().get("agreement_uuid"), "a_unvalidated")

            agreement_tax_res = client.get("/v1/agreements/a_unvalidated/tax-clauses")
            self.assertEqual(
                [row["clause_uuid"] for row in agreement_tax_res.get_json().get("clauses", [])],
                ["clause-unvalidated-1"],
            )
            section_tax_res = client.get(f"/v1/sections/{section_uuid}/tax-clauses")
            self.assertEqual(
                [row["clause_uuid"] for row in section_tax_res.get_json().get("clauses", [])],
                ["clause-unvalidated-1"],
            )
            tax_search_res = client.get("/v1/tax-clauses?agreement_uuid=a_unvalidated&page=1&page_size=10")
            self.assertEqual(
                [row["clause_uuid"] for row in tax_search_res.get_json().get("results", [])],
                ["clause-unvalidated-1"],
            )
        finally:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM tax_clause_assignments WHERE clause_uuid = 'clause-unvalidated-1'"))
                    conn.execute(text("DELETE FROM clauses WHERE agreement_uuid = 'a_unvalidated'"))
                    conn.execute(text("DELETE FROM sections WHERE agreement_uuid = 'a_unvalidated'"))
                    conn.execute(text("DELETE FROM xml WHERE agreement_uuid = 'a_unvalidated'"))
                    conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'a_unvalidated'"))
                clear_all_ttl_caches()

    def test_section_search_excludes_gated_unverified_rows_in_search_table(self):
        # latest_sections_search should never hold these rows; the search still drops
        # them if it does, while gated-but-verified agreements stay visible.
        hidden_section = "00000000-0000-0000-0000-000000000081"
        visible_section = "00000000-0000-0000-0000-000000000082"
        seeded = (
            ("a_lss_gated_hidden", hidden_section, 0),
            ("a_lss_gated_verified", visible_section, 1),
        )
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                for agreement_uuid, section_uuid, verified in seeded:
                    conn.execute(
                        text(
                            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, "
                            "verified, gated, url) VALUES "
                            "(:a, '2025-06-01', 'Target Gate', 'Acquirer Gate', :v, 1, 'http://example.com/gate')"
                        ),
                        {"a": agreement_uuid, "v": verified},
                    )
                    conn.execute(
                        text("INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                             "VALUES (:a, '<document/>', 1, 'verified', 1)"),
                        {"a": agreement_uuid},
                    )
                    conn.execute(
                        text(
                            "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                            "xml_content, section_standard_id, xml_version) VALUES "
                            "(:a, :s, 'ARTICLE I', 'Gate Section', '<section>GATE</section>', '[\"s-gate\"]', 1)"
                        ),
                        {"a": agreement_uuid, "s": section_uuid},
                    )
                    conn.execute(
                        text(
                            "INSERT INTO latest_sections_search ("
                            "section_uuid, agreement_uuid, filing_date, target, acquirer, verified, url, "
                            "section_standard_ids, article_title, section_title"
                            ") VALUES ("
                            ":s, :a, '2025-06-01', 'Target Gate', 'Acquirer Gate', :v, "
                            "'http://example.com/gate', '[\"s-gate\"]', 'ARTICLE I', 'Gate Section')"
                        ),
                        {"a": agreement_uuid, "s": section_uuid, "v": verified},
                    )
                    conn.execute(
                        text(
                            "INSERT INTO latest_sections_search_standard_ids "
                            "(standard_id, section_uuid, agreement_uuid) VALUES ('s-gate', :s, :a)"
                        ),
                        {"a": agreement_uuid, "s": section_uuid},
                    )

        try:
            client = self.app.test_client()
            res = client.get("/v1/sections?target=Target Gate&page=1&page_size=10")
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            returned = [row["section_uuid"] for row in body.get("results", [])]
            self.assertEqual(returned, [visible_section])
            self.assertEqual(body.get("total_count"), 1)
            # The clause-only paths count from the mapping; they must drop it too.
            for count_mode in ("auto", "exact"):
                with self.subTest(count_mode=count_mode):
                    res = client.get(
                        f"/v1/sections?standard_id=s-gate&count_mode={count_mode}&page=1&page_size=10"
                    )
                    self.assertEqual(res.status_code, 200)
                    body = res.get_json()
                    self.assertEqual(
                        [row["section_uuid"] for row in body["results"]], [visible_section]
                    )
                    self.assertEqual(body["total_count"], 1)
            res = client.get("/v1/search/agreements?standard_id=s-gate&page=1&page_size=10")
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(
                [row["agreement_uuid"] for row in body["results"]], ["a_lss_gated_verified"]
            )
            self.assertEqual(body["total_count"], 1)
        finally:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    for agreement_uuid, _, _ in seeded:
                        params = {"a": agreement_uuid}
                        conn.execute(
                            text("DELETE FROM latest_sections_search_standard_ids WHERE agreement_uuid = :a"),
                            params,
                        )
                        conn.execute(text("DELETE FROM latest_sections_search WHERE agreement_uuid = :a"), params)
                        conn.execute(text("DELETE FROM sections WHERE agreement_uuid = :a"), params)
                        conn.execute(text("DELETE FROM xml WHERE agreement_uuid = :a"), params)
                        conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = :a"), params)

    # -- Public eligibility on section reads ---------------------------------------------

    def test_section_search_and_get_section_exclude_gated_unverified_agreements(self):
        hidden_section = "00000000-0000-0000-0000-000000000091"
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, gated, url) "
                        "VALUES ('a_sec_gated', '2020-05-01', 'Hidden T', 'Hidden A', 0, 1, 'http://example.com/h')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('a_sec_gated', '<document/>', 1, 'verified', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version) VALUES "
                        f"('a_sec_gated', '{hidden_section}', 'ARTICLE I', 'Hidden', '<section>H</section>', '[\"s1\"]', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search (section_uuid, agreement_uuid, filing_date, "
                        "target, acquirer, verified, url, section_standard_ids, article_title, section_title) "
                        f"VALUES ('{hidden_section}', 'a_sec_gated', '2020-05-01', 'Hidden T', 'Hidden A', 0, "
                        "'http://example.com/h', '[\"s1\"]', 'ARTICLE I', 'Hidden')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                        f"VALUES ('s1', '{hidden_section}', 'a_sec_gated')"
                    )
                )
        try:
            client = self.app.test_client()
            for path in ("/v1/sections?year=2020&page_size=50", "/v1/sections?standard_id=s1&page_size=50"):
                with self.subTest(path=path):
                    res = client.get(path)
                    self.assertEqual(res.status_code, 200)
                    body = res.get_json()
                    uuids = [item["section_uuid"] for item in body["results"]]
                    self.assertEqual(uuids, ["00000000-0000-0000-0000-000000000001"])
                    self.assertEqual(body["total_count"], 1)
            self.assertEqual(client.get(f"/v1/sections/{hidden_section}").status_code, 404)
        finally:
            with self.app.app_context():
                with self.app_module.db.engine.begin() as conn:
                    conn.execute(text("DELETE FROM xml WHERE agreement_uuid = 'a_sec_gated'"))
                    conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'a_sec_gated'"))


if __name__ == "__main__":
    unittest.main()
