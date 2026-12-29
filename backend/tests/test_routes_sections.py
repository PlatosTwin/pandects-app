"""Section routes on the SQLite main-DB stand-in: search, counts, statement budget, get section."""

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from sqlalchemy import text

from backend.core.caching import clear_all_ttl_caches
from backend.services.search_counts import search_count_store
from backend.services.taxonomy_service import clear_reference_caches

from backend.tests.support.main_dataset import MainRoutesTestCase
from backend.tests.support.assertions import assert_error

_COUNT_POLICY = "backend.services.search_count_policy"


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
    # Production runs these searches against a 192MB buffer pool, so a plan that reads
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
            _, first = self._capture_statements(path)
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

    def test_clause_only_count_starts_from_labels_and_checks_section_ownership(self):
        self.test_search_by_standard_id_matches_multi_label_sections()
        body, statements = self._capture_statements(
            "/v1/sections?standard_id=s1&standard_id=multi&count_mode=exact&page=1&page_size=1"
        )
        counts = [s for s in statements if "count(" in s.lower()]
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
                aggregate = [s for s in statements if "latest_sections_search_standard_ids." in s and "preview_rank" not in s]
                self.assertEqual(len(aggregate), 2, statements)  # Page and uncached count.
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

    def _sections_total_count(self, **kwargs: object) -> tuple[int, bool]:
        from backend.services.search_count_policy import sections_total_count_metadata

        total_count, is_approximate, _method = sections_total_count_metadata(
            self.app_module._build_sections_service_deps(),
            count_mode="auto",
            **kwargs,
        )
        return total_count, is_approximate

    def test_search_total_count_metadata_uses_table_estimate_for_unfiltered_search(self):
        with (
            patch(f"{_COUNT_POLICY}.estimated_query_row_count", return_value=None),
            patch(
                f"{_COUNT_POLICY}.estimated_latest_sections_search_table_rows",
                return_value=488296,
            ),
        ):
            total_count, is_approximate = self._sections_total_count(
                query=object(),
                page=6,
                page_size=25,
                item_count=25,
                has_next=True,
                has_filters=False,
            )

        self.assertEqual(total_count, 488296)
        self.assertTrue(is_approximate)

    def test_search_total_count_metadata_uses_query_estimate_for_filtered_search_beyond_page_one(self):
        with patch(f"{_COUNT_POLICY}.estimated_query_row_count", return_value=240):
            total_count, is_approximate = self._sections_total_count(
                query=object(),
                page=6,
                page_size=25,
                item_count=25,
                has_next=True,
                has_filters=True,
            )

        self.assertEqual(total_count, 240)
        self.assertTrue(is_approximate)

    def test_search_total_count_metadata_uses_exact_count_for_filtered_first_page(self):
        query = MagicMock()
        ordered_query = MagicMock()
        query.order_by.return_value = ordered_query
        ordered_query.count.return_value = 37

        total_count, is_approximate = self._sections_total_count(
            query=query,
            page=1,
            page_size=25,
            item_count=25,
            has_next=True,
            has_filters=True,
        )

        query.order_by.assert_called_once_with(None)
        ordered_query.count.assert_called_once_with()
        self.assertEqual(total_count, 37)
        self.assertFalse(is_approximate)

    def test_search_total_count_metadata_uses_exact_count_when_estimate_is_too_small(self):
        query = MagicMock()
        ordered_query = MagicMock()
        query.order_by.return_value = ordered_query
        ordered_query.count.return_value = 163
        with patch(f"{_COUNT_POLICY}.estimated_query_row_count", return_value=120):
            total_count, is_approximate = self._sections_total_count(
                query=query,
                page=6,
                page_size=25,
                item_count=25,
                has_next=True,
                has_filters=True,
            )

        self.assertEqual(total_count, 163)
        self.assertFalse(is_approximate)

    def test_unfiltered_table_estimate_cannot_undercount_observed_matches(self):
        query = MagicMock()
        query.order_by.return_value.count.return_value = 163
        with patch(f"{_COUNT_POLICY}.estimated_latest_sections_search_table_rows", return_value=120):
            total_count, is_approximate = self._sections_total_count(
                query=query,
                page=6,
                page_size=25,
                item_count=25,
                has_next=True,
                has_filters=False,
            )
        self.assertEqual(total_count, 163)
        self.assertFalse(is_approximate)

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
