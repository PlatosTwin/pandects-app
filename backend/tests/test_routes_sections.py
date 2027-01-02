"""Section routes on the SQLite main-DB stand-in: search, counts, statement budget, get section."""

import unittest
from typing import Any, cast
from datetime import datetime, timezone
from unittest.mock import patch

from sqlalchemy import event, insert, select, text, update
from sqlalchemy.dialects import mysql
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Query

from backend.core.caching import clear_all_ttl_caches
from backend.schemas.sections import SectionsArgsSchema
from backend.services.filtering import ineligible_agreement_uuids_query
from backend.services.search_counts import search_count_store
from backend.services.sections_service import _clause_count_query
from backend.services.taxonomy_service import clear_reference_caches
from backend.services.text_search_plans import reset_text_plan_cache

from backend.tests.support.main_dataset import MainRoutesTestCase
from backend.tests.support.assertions import assert_error



class SectionRoutesTests(MainRoutesTestCase):
    def test_list_agreement_sections_index(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements/a1/sections")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("agreement_uuid"), "a1")
        results = body.get("results", [])
        self.assertEqual(results[0].get("section_uuid"), "00000000-0000-0000-0000-000000000001")
        self.assertEqual(results[0].get("standard_id"), ["s1"])

    def test_list_agreement_sections_returns_the_stored_agreement_id(self):
        # MariaDB ignores case when it compares ids. SQLite needs to be told.
        def ignore_case(_conn, _cursor, statement, parameters, _context, _many):
            return statement.replace("agreement_uuid = ?", "agreement_uuid = ? COLLATE NOCASE"), parameters

        with self.app.app_context():
            engine = self.app_module.db.engine
        event.listen(engine, "before_cursor_execute", ignore_case, retval=True)
        self.addCleanup(event.remove, engine, "before_cursor_execute", ignore_case)
        body = self.client.get("/v1/agreements/A1/sections").get_json()
        self.assertEqual(body["agreement_uuid"], "a1")
        self.assertEqual(len(body["results"]), 1)

    def test_search_basic(self):
        client = self.app.test_client()
        res = client.get("/v1/sections?year=2020&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 1)
        self.assertFalse(body.get("total_count_is_approximate"))
        self.assertEqual(len(body.get("results", [])), 1)
        self.assertEqual(body["access"]["tier"], "anonymous")
        self.assertEqual(
            body.get("results", [])[0].get("xml"),
            "<section>TEXT</section>",
        )

    def test_missing_titles_and_agreement_fields_are_returned_as_null(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "UPDATE latest_sections_search SET article_title = NULL, section_title = NULL, "
                "target = NULL, acquirer = NULL, filing_date = NULL WHERE agreement_uuid = 'a1'"
            ))
            conn.execute(text(
                "UPDATE sections SET article_title = NULL, section_title = NULL WHERE agreement_uuid = 'a1'"
            ))
        search = self.client.get("/v1/sections?agreement_uuid=a1")
        self.assertEqual(search.status_code, 200)
        section = search.get_json()["results"][0]
        for key in ("article_title", "section_title", "target", "acquirer", "year"):
            self.assertIsNone(section[key])
        detail = self.client.get(f"/v1/sections/{section['section_uuid']}")
        self.assertEqual(detail.status_code, 200)
        for key in ("article_title", "section_title"):
            self.assertIsNone(detail.get_json()[key])

    def test_sections_include_xml_allowed_for_anonymous(self):
        client = self.app.test_client()
        res = client.get("/v1/sections?include_xml=true")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].get("xml"), "<section>TEXT</section>")

    def test_unknown_session_gets_only_anonymous_access(self):
        headers = {"Authorization": "Bearer expired"}
        res = self.client.get("/v1/sections", headers=headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["access"]["tier"], "anonymous")
        assert_error(self, self.client.get("/v1/auth/me", headers=headers), 401, "unauthorized")

    def test_newly_verified_user_gets_user_tier_and_xml_immediately(self):
        client = self.app.test_client()
        with self.app.app_context():
            user = self.app_module.AuthUser()
            user.id = "00000000-0000-0000-0000-0000000000b2"
            user.email = "sections-user@example.com"
            user.password_hash = "not-used"
            user.created_at = user.email_verified_at = self.app_module._utc_now()
            self.app_module.db.session.add(user)
            self.app_module.db.session.commit()
            with self.app.test_request_context():
                session_token = self.app_module._issue_session_token(user_id=user.id)

        res = client.get(
            "/v1/sections?page_size=1",
            headers={"Authorization": f"Bearer {session_token}"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["access"]["tier"], "user")
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertIn("xml", results[0])
        self.assertEqual(results[0]["xml"], "<section>TEXT</section>")

    def test_sections_include_xml_with_api_key(self):
        client = self.app.test_client()
        with self.app.app_context():
            user = self.app_module.AuthUser()
            user.id = "00000000-0000-0000-0000-0000000000b1"
            user.email = "sections-api@example.com"
            user.password_hash = "not-used"
            user.email_verified_at = datetime.now(timezone.utc).replace(tzinfo=None)
            self.app_module.db.session.add(user)
            self.app_module.db.session.commit()
            _, api_key = self.app_module._create_api_key(user_id=user.id, name="sections")

        res = client.get(
            "/v1/sections?include_xml=true&page_size=1",
            headers={"X-API-Key": api_key},
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["access"]["tier"], "api_key")
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertIn("xml", results[0])
        self.assertEqual(results[0]["xml"], "<section>TEXT</section>")

    def test_search_by_standard_id(self):
        client = self.app.test_client()
        res = client.get("/v1/sections?standard_id=s1&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 1)
        self.assertFalse(body.get("total_count_is_approximate"))
        self.assertEqual(len(body.get("results", [])), 1)

    def test_label_for_another_agreement_does_not_match_a_section_by_uuid_alone(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "UPDATE latest_sections_search_standard_ids SET agreement_uuid = 'a2' "
                "WHERE standard_id = 's1' AND agreement_uuid = 'a1'"
            ))
        response = self.app.test_client().get(
            "/v1/sections?standard_id=s1&agreement_uuid=a1&count_mode=exact"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["results"], [])
        self.assertEqual(response.get_json()["total_count"], 0)

    def test_search_by_standard_id_matches_multi_label_sections(self):
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, section_standard_id_gold_label, xml_version) VALUES "
                        "('a2', '00000000-0000-0000-0000-000000000004', 'ARTICLE I', 'Section Multi', "
                        "'<section>MULTI</section>', '[\"fallback\"]', '[\"multi\",\"other\"]', 1)"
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
                        "'00000000-0000-0000-0000-000000000004', 'a2', '2021-02-01', NULL, NULL, NULL, "
                        "NULL, NULL, 'Target B', 'Acquirer B', NULL, NULL, NULL, NULL, 'stock', 'private', "
                        "'public', 'healthcare', 'tech', NULL, NULL, 'pending', 'hostile', 'stock_acquisition', "
                        "'financial', 1, 0, 0, 'http://example.com/a2', '[\"multi\",\"other\"]', "
                        "'ARTICLE I', 'Section Multi'"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                        "VALUES "
                        "('multi', '00000000-0000-0000-0000-000000000004', 'a2'), "
                        "('other', '00000000-0000-0000-0000-000000000004', 'a2')"
                    )
                )

        client = self.app.test_client()
        res = client.get("/v1/sections?standard_id=multi&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 1)
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].get("section_uuid"), "00000000-0000-0000-0000-000000000004")

    # -- hot-path query guards ----------------------------------------------------------
    #
    # Production runs these searches against a 448MB buffer pool, so a plan that reads
    # latest_sections_search (1.1M rows, 2.5GB) once per row or per matching section
    # passes locally in a second and times out in production at the 55s statement cap.
    # These tests pin the shape and number of statements the hot search paths issue.

    def _capture_statements(self, path: str) -> tuple[object, list[str]]:
        from sqlalchemy import event

        statements: list[str] = []

        def _record(_conn, _cursor, statement, _params, _context, _executemany):
            statements.append(" ".join(str(statement).split()))

        with self.app.app_context():
            engine = self.app_module.db.engine
        event.listen(engine, "before_cursor_execute", _record)
        try:
            res = self.app.test_client().get(path)
        finally:
            event.remove(engine, "before_cursor_execute", _record)
        self.assertEqual(res.status_code, 200, res.get_json())
        return res.get_json(), statements

    def test_hot_search_paths_stay_within_statement_budget(self):
        self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version", return_value={
            "hash": "a" * 64, "dump_ts": "release-a",
        }))
        self.enterContext(patch.dict(self.app.config, TTL_CACHE_IN_TESTS=True))
        # Every statement crosses regions on a machine away from the database
        # (~70ms each), so an added round trip on these paths is a regression.
        # Warm the same taxonomy expansion caches used in production.
        budgets = {
            "/v1/sections?page=1&page_size=25": 4,
            "/v1/sections?standard_id=s1&page=1&page_size=25": 7,
            "/v1/search/agreements?page=1&page_size=25": 4,
            "/v1/search/agreements?standard_id=s1&page=1&page_size=25": 8,
        }
        for path, budget in budgets.items():
            with self.subTest(path=path):
                # Count the warm path whatever ran before: another test may have
                # emptied the taxonomy cache (one extra SELECT) or filled the
                # search count cache (one fewer).
                clear_reference_caches()
                self.assertEqual(self.app.test_client().get(path).status_code, 200)
                search_count_store.clear()
                _, statements = self._capture_statements(path)
                self.assertLessEqual(len(statements), budget, "\n".join(statements))

    def test_ineligible_agreement_probe_is_cached_between_section_searches(self):
        self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version", return_value={
            "hash": "a" * 64, "dump_ts": "release-a",
        }))
        self.app.config["TTL_CACHE_IN_TESTS"] = True
        clear_all_ttl_caches()
        try:
            path = "/v1/sections?page=1&page_size=25"
            with patch("backend.core.caching.time") as clock:
                clock.time.return_value = clock.monotonic.return_value = 1000.0
                _, first = self._capture_statements(path)
                clock.time.return_value = clock.monotonic.return_value = 1540.0
                _, second = self._capture_statements(path)
        finally:
            self.app.config.pop("TTL_CACHE_IN_TESTS", None)
            clear_all_ttl_caches()
        probe, = [s for s in first if "gated" in s]
        self.assertIn("xml.latest", probe)
        self.assertIn("xml.status", probe)
        self.assertNotIn("xml.xml", probe)
        self.assertIn("LIMIT", probe.upper())
        self.assertNotIn("EXISTS", probe.upper())
        self.assertFalse(any("gated" in s for s in second), "\n".join(second))

    def test_the_index_lookup_runs_only_for_the_agreements_to_leave_out(self):
        models = self.app_module
        with self.app.app_context():
            session = models.db.session
            # a2 is gated, a3 is invalid, and a4 has no verified current XML. Only a5 has no section.
            session.execute(text("UPDATE agreements SET gated = 1, verified = 0 WHERE agreement_uuid = 'a2'"))
            session.execute(text("UPDATE agreements SET status = 'Invalid' WHERE agreement_uuid = 'a3'"))
            session.execute(text(
                "INSERT INTO agreements (agreement_uuid, gated, verified, url) VALUES ('a5', 1, 0, 'http://example.com')"
            ))
            session.execute(text(
                "INSERT INTO latest_sections_search (section_uuid, agreement_uuid) "
                "VALUES ('s2', 'a2'), ('s22', 'a2'), ('s3', 'a3'), ('s4', 'a4')"
            ))
            query = ineligible_agreement_uuids_query(models.LatestSectionsSearch.agreement_uuid, models.Agreements)
            self.assertEqual(sorted(value for (value,) in session.execute(query)), ["a2", "a3", "a4"])
            session.rollback()
        sql = " ".join(str(query.compile(dialect=mysql.dialect())).split())
        # Without DISTINCT, MariaDB merges the derived table and looks up every agreement.
        self.assertRegex(sql, r"FROM \(SELECT DISTINCT (\w+\.)?agreements\.agreement_uuid")
        self.assertRegex(sql, r"latest_sections_search\.agreement_uuid = unserved\.agreement_uuid LIMIT %s\) IS NOT NULL$")

    def test_clause_only_count_starts_from_labels_and_checks_section_ownership(self):
        self.test_search_by_standard_id_matches_multi_label_sections()
        body, statements = self._capture_statements(
            "/v1/sections?standard_id=s1&standard_id=multi&count_mode=exact&page=1&page_size=1"
        )
        counts = [s for s in statements if "count(distinct" in s.lower()]
        self.assertEqual(len(counts), 2, statements)
        for statement in counts:
            self.assertRegex(statement, r"FROM (\w+\.)?latest_sections_search_standard_ids JOIN (\w+\.)?latest_sections_search ")
            self.assertNotIn("xml.", statement)
            self.assertNotIn("agreements.", statement)
            for key in ("section_uuid", "agreement_uuid"):
                self.assertRegex(statement, rf"latest_sections_search\.{key} = (\w+\.)?latest_sections_search_standard_ids\.{key}")
        self.assertEqual(body["total_count"], 2)
        self.assertTrue(body["has_next"])

    def test_clause_only_counts_exclude_orphaned_and_misassigned_labels_across_pages(self):
        self.test_search_by_standard_id_matches_multi_label_sections()
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO latest_sections_search (agreement_uuid, section_uuid) VALUES ('a1', 'wrong-owner')"
            ))
            conn.execute(text(
                "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                "VALUES ('s1', 'wrong-owner', 'a3'), ('s1', 'missing', 'a3')"
            ))

        path = "/v1/sections?standard_id=s1&standard_id=multi&standard_id=other&page_size=1"
        for mode in ("auto", "exact"):
            for page in (1, 2, 3):
                with self.subTest(mode=mode, page=page):
                    response = self.client.get(f"{path}&count_mode={mode}&page={page}")
                    self.assertEqual(response.status_code, 200, response.get_json())
                    body = response.get_json()
                    self.assertEqual(body["total_count"], 2)
                    self.assertFalse(body["total_count_is_approximate"])
                    self.assertEqual(body["has_next"], page == 1)
                    self.assertEqual(len(body["results"]), int(page <= 2))
                    if mode == "exact":
                        self.assertEqual(body["total_agreement_count"], 2)

    def test_clause_only_section_count_is_distinct_and_exact_mode_counts_agreements(self):
        self.test_search_by_standard_id_matches_multi_label_sections()
        client = self.app.test_client()
        res = client.get("/v1/sections?standard_id=multi&standard_id=other&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["total_count"], 1)
        res = client.get(
            "/v1/sections?standard_id=multi&standard_id=other&count_mode=exact&page=1&page_size=10"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["total_count"], 1)
        self.assertEqual(body["total_agreement_count"], 1)

    def test_clause_deal_search_by_year_or_value_reads_only_the_mapping(self):
        by_target = self.app.test_client().get(
            "/v1/search/agreements?standard_id=s1&sort_by=target&page=1&page_size=25"
        ).get_json()
        for sort_by in ("year", "value"):
            with self.subTest(sort_by=sort_by):
                body, statements = self._capture_statements(
                    f"/v1/search/agreements?standard_id=s1&sort_by={sort_by}&page=1&page_size=25"
                )
                aggregate = [s for s in statements if "latest_sections_search_standard_ids." in s and "preview_rank" not in s]
                self.assertTrue(aggregate, statements)
                for statement in aggregate:
                    self.assertRegex(statement, r"FROM (\w+\.)?latest_sections_search_standard_ids ")
                    self.assertNotIn("latest_sections_search.", statement)
                self.assertEqual(body["total_count"], by_target["total_count"])
                self.assertEqual(
                    {r["agreement_uuid"]: r["match_count"] for r in body["results"]},
                    {r["agreement_uuid"]: r["match_count"] for r in by_target["results"]},
                )

    def test_filtered_clause_deal_search_pages_ids_before_counting_sections(self):
        path = "/v1/search/agreements?standard_id=s1&standard_id=s2&deal_type=merger&count_mode=exact"
        for filters in ("", "&year=2020", "&sort_by=value&year_min=2020&target_pe=false"):
            with self.subTest(filters=filters):
                body, statements = self._capture_statements(path + filters)
                self.assertEqual(body["total_count"], 1)
                # The first page holds the whole result. A page past the end must count it.
                past_end, counted = self._capture_statements(f"{path}{filters}&page=2")
                self.assertEqual(past_end["total_count"], 1)
                statements += counted
                aggregate = [s for s in statements if "latest_sections_search_standard_ids." in s and "preview_rank" not in s]
                self.assertEqual(len(aggregate), 3, statements)  # Two pages and one count.
                for statement in aggregate:
                    self.assertRegex(statement, r"latest_sections_search_standard_ids.agreement_uuid = (\w+\.)?agreements.agreement_uuid")
                    self.assertRegex(statement, r"LIMIT [^)]*\) IS NOT NULL")
                    self.assertNotIn("latest_sections_search_standard_ids.section_uuid", statement)
                    self.assertIn("agreements.deal_type", statement)
                    self.assertNotIn("latest_sections_search.", statement)
                previews = [s for s in statements if "preview_rank" in s]
                self.assertEqual(len(previews), 1)
                self.assertIn("latest_sections_search_standard_ids.agreement_uuid IN", previews[0])
                self.assertIn("match_count", previews[0])

    def test_search_returns_exact_total_count_for_filtered_first_page(self):
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, url, deal_type, "
                        "transaction_consideration, target_type, acquirer_type, target_industry, acquirer_industry, "
                        "deal_status, attitude, purpose, target_pe, acquirer_pe) "
                        "VALUES "
                        "('a5', '2024-01-01', 'Target E', 'Acquirer E', 1, 'http://example.com/a5', 'merger', "
                        "'cash', 'public', 'public', 'tech', 'tech', 'complete', 'friendly', 'strategic', 0, 0)"
                    )
                )
                conn.execute(text(
                    "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                    "VALUES ('a5', '<document/>', 1, 'verified', 1)"
                ))
                for idx in range(10):
                    section_uuid = f"00000000-0000-0000-0000-0000000001{idx:02d}"
                    conn.execute(
                        text(
                            "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                            "xml_content, section_standard_id, xml_version) VALUES "
                            "(:agreement_uuid, :section_uuid, 'ARTICLE I', :section_title, :xml_content, '[\"s5\"]', 1)"
                        ),
                        {
                            "agreement_uuid": "a5",
                            "section_uuid": section_uuid,
                            "section_title": f"Section {idx + 10}",
                            "xml_content": f"<section>EXTRA {idx}</section>",
                        },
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
                            ":section_uuid, 'a5', '2024-01-01', NULL, NULL, NULL, "
                            "NULL, NULL, 'Target E', 'Acquirer E', NULL, NULL, NULL, NULL, 'cash', 'public', "
                            "'public', 'tech', 'tech', NULL, NULL, 'complete', 'friendly', 'merger', "
                            "'strategic', 0, 0, 1, 'http://example.com/a5', '[\"s5\"]', 'ARTICLE I', :section_title"
                            ")"
                        ),
                        {
                            "section_uuid": section_uuid,
                            "section_title": f"Section {idx + 10}",
                        },
                    )

        client = self.app.test_client()
        res = client.get("/v1/sections?year=2024&page=1&page_size=5")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(len(body.get("results", [])), 5)
        self.assertTrue(body.get("has_next"))
        self.assertFalse(body.get("total_count_is_approximate"))
        self.assertEqual(body.get("total_count"), 10)
        self.assertEqual(body.get("total_pages"), 2)

    def _add_labeled_sections(self) -> None:
        """Three sections of a1 with two labels each, and two sections of a2 with one."""
        models = self.app_module
        other_deal = {
            "filing_date": "2021-02-01", "target": "Target B", "acquirer": "Acquirer B", "deal_type": "stock_acquisition",
            "transaction_consideration": "stock", "target_industry": "healthcare", "target_pe": 1, "xml_version": 1,
        }
        with self.app.app_context(), models.db.engine.begin() as conn:
            for agreement, labels, copies, deal in (("a1", ("s1", "multi"), 3, {}), ("a2", ("multi",), 2, other_deal)):
                ids = [f"00000000-0000-0000-{agreement}00-{n:012d}" for n in range(copies)]
                for table in (models.Sections.__table__, models.LatestSectionsSearch.__table__):
                    row = conn.execute(select(table).where(table.c.agreement_uuid == "a1")).mappings().all()[0]
                    values = {k: v for k, v in {**row, **deal, "agreement_uuid": agreement}.items() if k in row}
                    conn.execute(insert(table), [{**values, "section_uuid": section} for section in ids])
                conn.execute(insert(models.LatestSectionsSearchStandardId.__table__), [
                    {"standard_id": label, "agreement_uuid": agreement, "section_uuid": section}
                    for label in labels for section in ids
                ])

    def test_filtered_clause_count_starts_from_the_matching_agreements(self):
        self._add_labeled_sections()
        # A section with two matching labels counts once.
        for filters, total in (
            ("year=2020", 4), ("filed_after=2020-01-01", 6), ("target=Target A", 4), ("acquirer=Acquirer B", 2),
            ("target_industry=healthcare", 2), ("deal_type=merger", 4), ("transaction_consideration=stock", 2),
            ("year=2020&deal_type=merger", 4), ("year=2020&year=2021&target_pe=true", 2),
        ):
            with self.subTest(filters=filters):
                body, statements = self._capture_statements(
                    f"/v1/sections?standard_id=s1&standard_id=multi&{filters}&page_size=1&count_mode=exact"
                )
                self.assertEqual((body["total_count"], body["count_metadata"]["method"]), (total, "query_count"))
                self.assertEqual(body["total_agreement_count"], 2 if total == 6 else 1)
                counts = [s for s in statements if "count(distinct" in s.lower()]
                self.assertEqual(len(counts), 2, statements)
                for statement in counts:
                    self.assertRegex(statement, r"^SELECT count\(DISTINCT (\w+\.)?latest_sections_search_standard_ids\.")
                    self.assertRegex(
                        statement,
                        r"\) AS anon_1 JOIN (\w+\.)?latest_sections_search_standard_ids .* "
                        r"JOIN (\w+\.)?latest_sections_search ON (?!.* JOIN )",
                    )
                    self.assertNotIn("EXISTS", statement)

    def test_mariadb_keeps_the_join_order_of_the_filtered_clause_count(self):
        # With a long list of labels, MariaDB would read the whole label table first.
        deps = self.app_module._build_sections_service_deps()
        with self.app.app_context(), patch.object(Query, "scalar", autospec=True, return_value=7) as scalar:
            for filters, start in (({"year": [2020]}, "SELECT STRAIGHT_JOIN count(distinct "), ({}, "SELECT count(distinct ")):
                with self.subTest(filters=filters):
                    count = _clause_count_query(
                        deps, ["s1"], parsed_args=SectionsArgsSchema().load(filters), ineligible_uuids=()
                    )
                    self.assertEqual(count.execution_options(max_statement_time=4).count(), 7)
                    counted = scalar.call_args.args[0]
                    sql = str(counted.statement.compile(dialect=mysql.dialect()))
                    self.assertTrue(sql.lower().startswith(start.lower()), sql)
                    self.assertEqual(counted.get_execution_options()["max_statement_time"], 4)

    def test_clause_count_leaves_out_an_agreement_that_is_not_served(self):
        self._add_labeled_sections()
        models = self.app_module
        with self.app.app_context(), models.db.engine.begin() as conn:
            conn.execute(
                update(models.Agreements.__table__)
                .where(models.Agreements.__table__.c.agreement_uuid == "a2")
                .values(gated=1, verified=0)
            )
        for filters in ("", "&filed_after=2020-01-01"):
            with self.subTest(filters=filters):
                body = self.app.test_client().get(
                    f"/v1/sections?standard_id=s1&standard_id=multi{filters}&page_size=1&count_mode=exact"
                ).get_json()
                self.assertEqual((body["total_count"], body["total_agreement_count"]), (4, 1))

    def test_tax_clause_count_keeps_the_taxonomy_filter_out_of_the_outer_count(self):
        # MariaDB merges a plain derived table into COUNT(*) and then tests the
        # taxonomy EXISTS on every clause. It cannot merge one with DISTINCT.
        for query, distinct in (("tax_standard_id=tax_transfer", True), ("year=2020", False)):
            with self.subTest(query=query):
                body, statements = self._capture_statements(f"/v1/tax-clauses?{query}&page=50")
                count, = [s for s in statements if "count(" in s.lower()]
                self.assertEqual("SELECT DISTINCT" in count, distinct, count)
                self.assertFalse(body["total_count_is_approximate"])

    def test_a_count_past_its_time_budget_keeps_the_page_on_every_search(self):
        self._add_labeled_sections()
        self.addCleanup(reset_text_plan_cache)
        timeout = OperationalError("SELECT 1", {}, Exception(1969, "max_statement_time exceeded"))
        for path, pages in (
            ("/v1/sections?standard_id=s1&year=2020&page_size=1", (1, 2)),
            ("/v1/sections?year=2020&page_size=1", (1, 2)),
            ("/v1/sections?standard_id=s1&year=2020", (50, 51)),
            ("/v1/search/agreements?year=2020", (50, 51)),
            ("/v1/search/agreements?standard_id=s1", (50, 51)),
            ("/v1/tax-clauses?year=2020", (50, 51)),
        ):
            for mode in ("auto", "exact"):
                reset_text_plan_cache()
                with self.subTest(path=path, mode=mode), patch(
                    "backend.services.search_counts.exact_query_count", side_effect=timeout
                ) as count:
                    for page in pages:
                        res = self.client.get(f"{path}&count_mode={mode}&page={page}")
                        body = res.get_json()
                        self.assertEqual(res.status_code, 200, body)
                        self.assertTrue(body["total_count_is_approximate"])
                        self.assertEqual(body["count_metadata"]["method"], "filtered_lower_bound")
                        self.assertEqual(body["count_metadata"]["planning_reliability"], "low")
                    # The second page does not pay for the same failure again.
                    count.assert_called_once()

    def test_unfiltered_tax_total_is_an_estimate_when_the_exact_count_times_out(self):
        self.addCleanup(reset_text_plan_cache)
        timeout = OperationalError("SELECT 1", {}, Exception(1969, "max_statement_time exceeded"))
        clauses = self.app_module.Clauses.__table__
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            row = conn.execute(select(clauses).where(clauses.c.module == "tax")).mappings().all()[0]
            contexts = ("operative", "operative", "rep_warranty")
            conn.execute(insert(clauses), [
                {**row, "clause_uuid": f"extra-{n}", "clause_order": 10 + n, "context_type": context}
                for n, context in enumerate(contexts)
            ])

        def slow_join(query, _to_int):
            sql = str(cast(Any, query).statement)
            if "JOIN" in sql:
                raise timeout
            return cast(Any, query).count()

        for query in ("", "&include_rep_warranty=true", "&year=2020"):
            path = f"/v1/tax-clauses?page_size=1{query}"
            exact = self.client.get(path).get_json()["total_count"]
            search_count_store.clear()
            with self.subTest(query=query), patch(
                "backend.services.search_counts.exact_query_count", side_effect=slow_join
            ):
                for page in (1, 2):
                    body = self.client.get(f"{path}&page={page}").get_json()
                    self.assertTrue(body["total_count_is_approximate"])
                    metadata = (body["count_metadata"]["method"], body["count_metadata"]["planning_reliability"])
                    if query == "&year=2020":
                        self.assertEqual(metadata, ("filtered_lower_bound", "low"))
                    else:
                        self.assertEqual((body["total_count"], metadata), (exact, ("table_estimate", "medium")))

    def test_advice_for_a_search_that_is_too_broad_fits_the_match_mode(self):
        timeout = OperationalError("SELECT 1", {}, Exception(1969, "max_statement_time exceeded"))
        for path, search in (
            ("/v1/sections", "backend.services.sections_service._select_section_page"),
            ("/v1/search/agreements", "backend.services.agreements.search._search_agreements_by_text"),
        ):
            for mode in ("phrase", "all_terms", "any_terms"):
                with self.subTest(path=path, mode=mode), patch(search, side_effect=timeout):
                    res = self.client.get(f"{path}?text_query=agreement party&text_match_mode={mode}")
                    self.assertEqual(res.status_code, 422)
                    message = res.get_data(as_text=True)
                    self.assertEqual("filed_after" in message, mode == "phrase", message)
                    self.assertEqual("text_match_mode=phrase" in message, mode != "phrase", message)

    def test_unfiltered_total_is_a_table_estimate_unless_the_page_shows_more(self):
        self._add_labeled_sections()
        for rows, expected in ((488_296, (488_296, True, "table_estimate")), (1, (6, False, "query_count"))):
            with self.subTest(rows=rows), patch(
                "backend.services.sections_service.estimated_latest_sections_search_table_rows",
                return_value=rows,
            ):
                body = self.app.test_client().get("/v1/sections?page=1&page_size=1").get_json()
                self.assertTrue(body["has_next"])
                self.assertEqual(
                    (body["total_count"], body["total_count_is_approximate"], body["count_metadata"]["method"]),
                    expected,
                )

    def test_search_excludes_stale_section_versions(self):
        client = self.app.test_client()
        res = client.get("/v1/sections?standard_id=s-old&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 0)
        self.assertEqual(body.get("results", []), [])

    def test_search_excludes_old_verified_when_latest_xml_is_invalid(self):
        client = self.app.test_client()
        res = client.get("/v1/sections?standard_id=s4-old&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 0)
        self.assertEqual(body.get("results", []), [])

    def test_search_with_requested_metadata(self):
        client = self.app.test_client()
        res = client.get("/v1/sections?year=2020&metadata=deal_type&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 1)
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].get("metadata"), {"deal_type": "merger"})

    def test_search_with_every_metadata_field(self):
        from backend.schemas.sections import SECTIONS_RESULT_METADATA_FIELDS

        query = "&".join(f"metadata={field}" for field in SECTIONS_RESULT_METADATA_FIELDS)
        res = self.app.test_client().get(f"/v1/sections?year=2020&{query}")
        self.assertEqual(res.status_code, 200)
        metadata = res.get_json()["results"][0]["metadata"]
        for field in SECTIONS_RESULT_METADATA_FIELDS:
            self.assertIn(field, metadata)
        self.assertEqual(
            {field: metadata[field] for field in ("filing_date", "deal_type", "url", "transaction_price_cash", "target_pe")},
            {
                "filing_date": "2020-01-01",
                "deal_type": "merger",
                "url": "http://example.com/a1",
                "transaction_price_cash": 50000000.0,
                "target_pe": 0,
            },
        )

    def test_section_metadata_fields_are_the_agreement_metadata_columns(self):
        from backend.schemas.sections import SECTIONS_RESULT_METADATA_FIELDS
        from backend.services.agreements.metadata import AGREEMENT_METADATA_COLUMNS

        self.assertEqual(
            SECTIONS_RESULT_METADATA_FIELDS,
            tuple(
                name
                for name in AGREEMENT_METADATA_COLUMNS
                if name not in {"agreement_uuid", "year", "target", "acquirer"}
            ),
        )

    def test_search_with_invalid_metadata_field(self):
        client = self.app.test_client()
        res = client.get("/v1/sections?metadata=not_a_field&page=1&page_size=10")
        assert_error(self, res, 422, "validation_error")

    def test_sections_search_boots_and_serves_non_text_queries_without_text_index_table(self):
        with patch.object(self.app_module, "SectionTextSearch", None):
            app = self.app_module.create_test_app(
                config_overrides={
                    "MAIN_DB_SCHEMA": "",
                    "SQLALCHEMY_DATABASE_URI": self.app.config["SQLALCHEMY_DATABASE_URI"],
                    "SQLALCHEMY_BINDS": {
                        "auth": self.app.config["SQLALCHEMY_BINDS"]["auth"]["url"]
                    },
                }
            )
        client = app.test_client()

        res = client.get("/v1/sections?year=2020&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        self.assertGreater(len(res.get_json()["results"]), 0)

        res = client.get("/v1/sections?text_query=material+adverse+effect&page=1&page_size=10")
        self.assertEqual(res.status_code, 422)
        self.assertEqual(
            res.get_json(),
            {
                "error": "validation_error",
                "message": "Section text search is not available on this server yet.",
            },
        )

    def test_get_section_by_uuid(self):
        client = self.app.test_client()
        section_uuid = "00000000-0000-0000-0000-000000000001"
        res = client.get(f"/v1/sections/{section_uuid}")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("agreement_uuid"), "a1")
        self.assertEqual(body.get("section_uuid"), section_uuid)
        self.assertEqual(body.get("section_standard_id"), ["s1"])
        self.assertNotIn("articleStandardId", body)

    def test_get_section_by_uuid_rejects_stale_version(self):
        client = self.app.test_client()
        res = client.get("/v1/sections/00000000-0000-0000-0000-000000000002")
        assert_error(self, res, 404, "not_found")

    def test_get_section_by_uuid_rejects_old_verified_when_latest_xml_is_invalid(self):
        client = self.app.test_client()
        res = client.get("/v1/sections/00000000-0000-0000-0000-000000000041")
        assert_error(self, res, 404, "not_found")

    def test_get_agreement_and_get_section_carry_canonical_ids(self):
        client = self.app.test_client()
        agreement = client.get("/v1/agreements/a1").get_json()
        self.assertEqual(agreement["agreement_uuid"], "a1")
        section = client.get("/v1/sections/00000000-0000-0000-0000-000000000001").get_json()
        self.assertEqual(section["standard_id"], ["s1"])
        self.assertEqual(section["section_standard_id"], section["standard_id"])


if __name__ == "__main__":
    unittest.main()
