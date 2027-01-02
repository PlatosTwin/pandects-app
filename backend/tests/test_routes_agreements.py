"""Agreement routes on the SQLite main-DB stand-in: index, list, bulk, summaries, search, reader index."""

import base64
import gzip
import json
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.core.caching import clear_all_ttl_caches
from backend.core.pagination import MAX_PAGING_VALUE
from backend.schemas.public_api import AgreementResponseSchema
from backend.services.redaction import MAX_NEIGHBOR_SECTIONS
from backend.services.search_counts import search_count_store

from backend.tests.support.main_dataset import MainRoutesTestCase
from backend.tests.support.assertions import assert_error


class AgreementRoutesTests(MainRoutesTestCase):
    def test_agreements_index_treats_company_prefixes_literally(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "UPDATE agreement_index_summary SET target = '3% Corporation', "
                "acquirer = 'A_B Holdings' WHERE agreement_uuid = 'a2'"
            ))
        client = self.app.test_client()
        for query, expected in (
            ("3", ["a2"]), ("3%", ["a2"]), ("A_", ["a2"]),
            ("%", []), ("_", []), ("2022", ["a3"]),
        ):
            with self.subTest(query=query):
                response = client.get("/v1/agreements-index", query_string={"query": query})
                self.assertEqual(response.status_code, 200)
                body = response.get_json()
                self.assertEqual(body["total_count"], len(expected))
                self.assertEqual([row["agreement_uuid"] for row in body["results"]], expected)

    def test_agreements_index_pagination(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements-index?page=1&page_size=2")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 2)
        self.assertEqual(body.get("total_pages"), 1)
        self.assertEqual(len(body.get("results", [])), 2)

    def test_agreements_index_rechecks_eligibility_before_counting_or_paging(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text("UPDATE agreements SET gated = 1 WHERE agreement_uuid IN ('a2', 'a3')"))
            conn.execute(text("UPDATE agreement_index_summary SET verified = 1 - verified"))
        # The unverified row sorts first and would displace the eligible verified row.
        page = self.client.get("/v1/agreements-index?sort_direction=asc&page_size=1").get_json()
        self.assertEqual(page["total_count"], 1)
        self.assertFalse(page["has_next"])
        self.assertEqual([row["agreement_uuid"] for row in page["results"]], ["a3"])
        self.assertTrue(page["results"][0]["verified"])
        self.assertEqual(page["results"][0]["consideration_type"], "assets")
        for query in ("2021", "Target B", "Acquirer B"):
            with self.subTest(query=query):
                filtered = self.client.get("/v1/agreements-index", query_string={"query": query}).get_json()
                self.assertEqual(filtered["total_count"], 0)
                self.assertEqual(filtered["results"], [])
        self.assertEqual(self.client.get("/v1/agreements-summary").get_json()["processed_agreements"], 1)

    def test_agreements_index_excludes_invalid_or_superseded_records(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text("UPDATE agreements SET status = 'invalid' WHERE agreement_uuid = 'a2'"))
            conn.execute(text("UPDATE xml SET latest = 0 WHERE agreement_uuid = 'a3'"))
            conn.execute(text(
                "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                "VALUES ('a3', '<document/>', 2, NULL, 1)"
            ))
        page = self.client.get("/v1/agreements-index").get_json()
        self.assertEqual(page["total_count"], 0)
        self.assertEqual(page["results"], [])
        self.assertEqual(self.client.get("/v1/agreements-summary").get_json()["processed_agreements"], 0)

    def test_empty_page_past_the_end_does_not_inflate_exact_pagination(self):
        for path in ("/v1/sections", "/v1/search/agreements", "/v1/agreements-index"):
            with self.subTest(path=path):
                response = self.client.get(f"{path}?page=8&page_size=5")
                body = response.get_json()
                self.assertTrue(0 < body["total_count"] <= 5)
                self.assertEqual(body["results"], [])
                self.assertEqual(body["total_pages"], 1)
                self.assertEqual(body["prev_num"], 1)
                self.assertFalse(body["has_next"])

    def test_agreements_index_includes_deal_terms(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements-index?page=1&page_size=10&sort_by=year&sort_dir=asc")
        self.assertEqual(res.status_code, 200)
        rows = {row["agreement_uuid"]: row for row in res.get_json()["results"]}
        self.assertEqual(rows["a2"]["consideration_type"], "stock")
        self.assertEqual(rows["a2"]["total_consideration"], 150000000.0)
        self.assertEqual(rows["a3"]["consideration_type"], "assets")
        self.assertNotIn("target_industry", rows["a2"])

    def test_oversized_page_size_clamps_to_tier_max(self):
        client = self.app.test_client()
        with self.app.app_context():
            user = self.app_module.AuthUser()
            user.id = "00000000-0000-0000-0000-0000000000c1"
            user.email = "page-size-api@example.com"
            user.password_hash = "not-used"
            user.email_verified_at = datetime.now(timezone.utc).replace(tzinfo=None)
            self.app_module.db.session.add(user)
            self.app_module.db.session.commit()
            _, api_key = self.app_module._create_api_key(user_id=user.id, name="page-size")

        for path in ("/v1/agreements-index", "/v1/search/agreements", "/v1/sections"):
            anonymous = client.get(f"{path}?page=1&page_size=10000")
            self.assertEqual(anonymous.status_code, 200, path)
            self.assertEqual(anonymous.get_json()["page_size"], 10, path)
            keyed = client.get(f"{path}?page=1&page_size=10000", headers={"X-API-Key": api_key})
            self.assertEqual(keyed.status_code, 200, path)
            self.assertEqual(keyed.get_json()["page_size"], 100, path)

    def test_agreements_summary_includes_latest_filing_date(self):
        clear_all_ttl_caches()
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_overview_summary ("
                        "singleton_key INTEGER NOT NULL PRIMARY KEY, "
                        "metadata_covered_agreements INTEGER NULL, "
                        "metadata_coverage_pct REAL NULL, "
                        "taxonomy_covered_sections INTEGER NULL, "
                        "taxonomy_coverage_pct REAL NULL, "
                        "latest_filing_date TEXT NULL)"
                    )
                )
                conn.execute(text("DELETE FROM agreement_overview_summary"))
                conn.execute(
                    text(
                        "INSERT INTO agreement_overview_summary "
                        "(singleton_key, metadata_covered_agreements, metadata_coverage_pct, taxonomy_covered_sections, taxonomy_coverage_pct, latest_filing_date) VALUES "
                        "(1, 123, 61.5, 4567, 87.2, '2023-04-01')"
                    )
                )
        client = self.app.test_client()
        res = client.get("/v1/agreements-summary")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("agreements"), 4)
        self.assertEqual(body.get("sections"), 3)
        self.assertEqual(body.get("pages"), 12)
        self.assertEqual(body.get("latest_filing_date"), "2023-04-01")

    def test_agreements_summary_includes_processed_agreements(self):
        clear_all_ttl_caches()
        client = self.app.test_client()
        res = client.get("/v1/agreements-summary")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        # Every eligible agreement ingested vs. the browsable rows in agreement_index_summary.
        self.assertEqual(body.get("agreements"), 4)
        self.assertEqual(body.get("processed_agreements"), 2)

    def test_agreements_summary_still_serves_ingested_totals_when_index_is_unavailable(self):
        with (
            patch("backend.services.agreements.summaries.indexed_agreements_query", side_effect=SQLAlchemyError),
            self.assertLogs("backend.services.agreements.summaries", level="WARNING"),
        ):
            response = self.client.get("/v1/agreements-summary")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["agreements"], 4)
        self.assertIsNone(response.get_json()["processed_agreements"])

    def test_agreements_bulk_cursor_pagination(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements?page_size=2")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(len(body.get("results", [])), 2)
        self.assertTrue(body.get("has_next"))
        cursor = body.get("next_cursor")
        self.assertIsInstance(cursor, str)
        padded = str(cursor) + ("=" * (-len(str(cursor)) % 4))
        decoded = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        self.assertEqual(decoded.get("agreement_uuid"), "a2")

        res_next = client.get(f"/v1/agreements?page_size=2&cursor={cursor}")
        self.assertEqual(res_next.status_code, 200)
        body_next = res_next.get_json()
        results_next = body_next.get("results", [])
        self.assertEqual(len(results_next), 1)
        self.assertEqual(results_next[0].get("agreement_uuid"), "a3")
        self.assertFalse(body_next.get("has_next"))
        self.assertIsNone(body_next.get("next_cursor"))

    def test_agreements_bulk_include_xml_forbidden_for_anonymous(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements?include_xml=true")
        assert_error(self, res, 403, "forbidden")

    def test_agreements_bulk_include_xml_with_api_key(self):
        client = self.app.test_client()
        with self.app.app_context():
            user = self.app_module.AuthUser()
            user.id = "00000000-0000-0000-0000-0000000000a1"
            user.email = "bulk-api@example.com"
            user.password_hash = "not-used"
            user.email_verified_at = datetime.now(timezone.utc).replace(tzinfo=None)
            self.app_module.db.session.add(user)
            self.app_module.db.session.commit()
            _, api_key = self.app_module._create_api_key(user_id=user.id, name="bulk")

        res = client.get(
            "/v1/agreements?include_xml=true&page_size=1",
            headers={"X-API-Key": api_key},
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertIn("xml", results[0])
        self.assertIn("<document>", results[0]["xml"])

    def test_agreements_bulk_filters(self):
        client = self.app.test_client()
        res = client.get(
            "/v1/agreements"
            "?year=2021"
            "&deal_type=stock_acquisition"
            "&transaction_price_total=100M%20-%20250M"
            "&transaction_price_stock=100M%20-%20250M"
            "&target_pe=true"
            "&acquirer_pe=false"
            "&transaction_consideration=stock"
            "&target_type=private"
            "&acquirer_type=public"
            "&target_counsel=Wilson%20Sonsini%20Goodrich%20%26%20Rosati"
            "&acquirer_counsel=Wiggin%20%26%20Dana"
            "&target_industry=healthcare"
            "&acquirer_industry=tech"
            "&deal_status=pending"
            "&attitude=hostile"
            "&purpose=financial"
            "&page_size=10"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].get("agreement_uuid"), "a2")

    def test_search_filters_include_enabled_metadata_fields(self):
        client = self.app.test_client()
        res = client.get(
            "/v1/sections"
            "?transaction_price_total=0%20-%20100M"
            "&transaction_price_cash=0%20-%20100M"
            "&transaction_consideration=cash"
            "&target_type=public"
            "&acquirer_type=public"
            "&target_counsel=Wilson%20Sonsini%20Goodrich%20%26%20Rosati"
            "&acquirer_counsel=Wiggin%20%26%20Dana"
            "&target_industry=tech"
            "&acquirer_industry=tech"
            "&deal_status=complete"
            "&attitude=friendly"
            "&purpose=strategic"
            "&target_pe=false"
            "&acquirer_pe=false"
            "&page=1&page_size=10"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 1)
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].get("section_uuid"), "00000000-0000-0000-0000-000000000001")

    def test_agreements_bulk_year_field_uses_filing_date_prefix(self):
        try:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, url) "
                            "VALUES ('a_time', '2024-01-15T12:30:45', 'Target Time', 'Acquirer Time', 1, 'http://example.com/a_time')"
                        )
                    )
                    conn.execute(
                        text(
                            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                            "('a_time', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000051\"><text>TIME</text></section></article></document>', 1, 'verified', 1)"
                        )
                    )

            client = self.app.test_client()
            res = client.get("/v1/agreements?agreement_uuid=a_time&page_size=10")
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            results = body.get("results", [])
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].get("year"), 2024)
        finally:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM xml WHERE agreement_uuid = 'a_time'"))
                    conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'a_time'"))

    def test_agreements_bulk_section_uuid_filter(self):
        client = self.app.test_client()
        res = client.get(
            "/v1/agreements?section_uuid=00000000-0000-0000-0000-000000000001&page_size=10"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].get("agreement_uuid"), "a1")

    def test_agreements_bulk_section_uuid_filter_excludes_stale_section(self):
        client = self.app.test_client()
        res = client.get(
            "/v1/agreements?section_uuid=00000000-0000-0000-0000-000000000002&page_size=10"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("results", []), [])

    def test_agreements_bulk_section_uuid_filter_excludes_old_verified_when_latest_invalid(self):
        client = self.app.test_client()
        res = client.get(
            "/v1/agreements?section_uuid=00000000-0000-0000-0000-000000000041&page_size=10"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("results", []), [])

    def test_agreements_bulk_rejects_standard_id_filter(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements?standard_id=s1")
        assert_error(self, res, 400, "bad_request")

    def test_sections_and_deals_normalize_taxonomy_id_case(self):
        client = self.app.test_client()
        for route in ("/v1/sections", "/v1/search/agreements"):
            with self.subTest(route=route):
                lower = client.get(route + "?standard_id=s1&count_mode=exact").get_json()
                mixed = client.get(route + "?standard_id=S1&count_mode=exact").get_json()
                self.assertGreater(lower["total_count"], 0)
                self.assertEqual(mixed["total_count"], lower["total_count"])

    def test_search_agreements_returns_aggregated_matches(self):
        client = self.app.test_client()
        res = client.get("/v1/search/agreements?standard_id=s1&page=1&page_size=10")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("total_count"), 1)
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].get("agreement_uuid"), "a1")
        self.assertEqual(results[0].get("match_count"), 1)
        self.assertEqual(
            results[0].get("matched_sections", [])[0].get("section_uuid"),
            "00000000-0000-0000-0000-000000000001",
        )

    def test_filtered_clause_search_counts_distinct_sections_and_pages_eligible_deals(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text("UPDATE agreements SET deal_type = 'merger' WHERE agreement_uuid = 'a_text_gated'"))
            conn.execute(text(
                "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                "VALUES ('s2', '00000000-0000-0000-0000-000000000011', 'a2')"
            ))

        path = "/v1/search/agreements?standard_id=s1&standard_id=s2&deal_type=merger&count_mode=exact&page_size=1"
        for filters, expected, total, has_next in (
            ("", "a1", 1, False),
            ("&target_counsel=Wilson%20Sonsini%20Goodrich%20%26%20Rosati", "a1", 1, False),
            ("&acquirer_counsel=Absent%20Firm", None, 0, False),
            ("&year=2021", None, 0, False),
            ("&deal_type=stock_acquisition&page=1", "a2", 2, True),
            ("&deal_type=stock_acquisition&page=2", "a1", 2, False),
            ("&deal_type=stock_acquisition&year=2021", "a2", 1, False),
        ):
            with self.subTest(filters=filters):
                response = self.client.get(path + filters)
                self.assertEqual(response.status_code, 200, response.get_json())
                body = response.get_json()
                self.assertEqual(body["total_count"], total)
                self.assertFalse(body["total_count_is_approximate"])
                self.assertEqual(body["has_next"], has_next)
                self.assertEqual(
                    [(r["agreement_uuid"], r["match_count"], len(r["matched_sections"])) for r in body["results"]],
                    [(expected, 1, 1)] if expected else [],
                )

    def test_clause_previews_count_all_matches_and_show_three_in_document_order(self):
        rows = [{"id": f"example-{n}", "position": n} for n in (4, 1, 3, 2)]
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO sections (agreement_uuid, section_uuid, xml_version, article_order, "
                "section_order, xml_content) VALUES ('a1', :id, 2, 1, :position, '<section/>')"
            ), rows)
            conn.execute(text(
                "INSERT INTO latest_sections_search (agreement_uuid, section_uuid, filing_date, target, "
                "acquirer, verified, url, section_standard_ids) VALUES "
                "('a1', :id, '2020-01-01', 'T', 'A', 1, 'http://x', '[\"example\"]')"
            ), rows)
            conn.execute(text(
                "INSERT INTO latest_sections_search_standard_ids (agreement_uuid, section_uuid, "
                "standard_id) VALUES ('a1', :id, 'example')"
            ), rows)
        path = "/v1/search/agreements?standard_id=example&deal_type=merger"
        response = self.client.get(path)
        self.assertEqual(response.status_code, 200)
        result, = response.get_json()["results"]
        self.assertEqual(result["match_count"], 4)
        self.assertEqual(
            [row["section_uuid"] for row in result["matched_sections"]],
            ["example-1", "example-2", "example-3"],
        )

        # The fourth section still has current XML and a label, but section
        # search cannot return it once the search row belongs elsewhere or is gone.
        for change in ("UPDATE latest_sections_search SET agreement_uuid='a2'", "DELETE FROM latest_sections_search"):
            with self.subTest(change=change):
                with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                    conn.execute(text(f"{change} WHERE section_uuid='example-4'"))
                assert_error(self, self.client.get(path), 503, "service_unavailable")

    def test_agreement_search_rejects_stale_matches_beyond_the_preview_limit(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        rows = [{"id": f"extra-{n}", "position": n} for n in (2, 3, 4)]
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO sections (agreement_uuid, section_uuid, xml_version, article_order, "
                "section_order, xml_content) VALUES ('a1', :id, 2, 1, :position, '<section>Termination fee</section>')"
            ), rows)
            conn.execute(text(
                "INSERT INTO latest_sections_search (agreement_uuid, section_uuid, filing_date, target, "
                "acquirer, verified, url, section_standard_ids) VALUES "
                "('a1', :id, '2020-01-01', 'T', 'A', 1, 'http://x', '[\"s1\"]')"
            ), rows)
            conn.execute(text(
                "INSERT INTO latest_sections_search_standard_ids (agreement_uuid, section_uuid, "
                "standard_id) VALUES ('a1', :id, 's1')"
            ), rows)
            conn.execute(text(
                "INSERT INTO section_text_search (section_uuid, agreement_uuid, xml_version, "
                "normalized_text, updated_at) VALUES (:id, 'a1', 2, 'termination fee', '2026-10-01')"
            ), rows)

        with self._sqlite_text_search():
            for state in ("current", "superseded", "missing"):
                with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                    if state == "superseded":
                        # The section and text index agree with each other, but not with the reader.
                        conn.execute(text("UPDATE sections SET xml_version = 1 WHERE section_uuid = 'extra-4'"))
                        conn.execute(text("UPDATE section_text_search SET xml_version = 1 WHERE section_uuid = 'extra-4'"))
                    elif state == "missing":
                        conn.execute(text("DELETE FROM sections WHERE section_uuid = 'extra-4'"))
                for query in ("standard_id=s1", "text_query=termination+fee", "text_query=fee&text_match_mode=all_terms"):
                    with self.subTest(state=state, query=query):
                        path = f"/v1/search/agreements?{query}&page_size=1&count_mode=exact"
                        first = self.client.get(path)
                        self.assertEqual(first.status_code, 200)
                        self.assertEqual(first.get_json()["total_count"], 2)
                        self.assertEqual(first.get_json()["results"][0]["agreement_uuid"], "a2")
                        second = self.client.get(path + "&page=2")
                        if state == "current":
                            result, = second.get_json()["results"]
                            self.assertEqual(result["match_count"], 4)
                            self.assertEqual(len(result["matched_sections"]), 3)
                            self.assertEqual(result["matched_sections"][-1]["section_uuid"], "extra-3")
                        else:
                            assert_error(self, second, 503, "service_unavailable")

    def test_search_agreements_section_uuid_filter(self):
        client = self.app.test_client()
        res = client.get(
            "/v1/search/agreements?section_uuid=00000000-0000-0000-0000-000000000001&page=1&page_size=10"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        results = body.get("results", [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].get("agreement_uuid"), "a1")

    def _seed_industry_agreements(self, *, industry: str, count: int, filing_dates=None):
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                for idx in range(count):
                    uuid = f"{industry}-{idx:02d}"
                    filing_date = (
                        filing_dates[idx] if filing_dates is not None else "2020-01-01"
                    )
                    conn.execute(
                        text(
                            "INSERT INTO agreements (agreement_uuid, filing_date, target, "
                            "acquirer, verified, url, target_industry) VALUES "
                            "(:u, :filing_date, :t, :a, 1, :url, :industry)"
                        ),
                        {
                            "u": uuid,
                            "filing_date": filing_date,
                            "t": f"Target {idx}",
                            "a": f"Acquirer {idx}",
                            "url": f"http://example.com/{uuid}",
                            "industry": industry,
                        },
                    )
                    conn.execute(
                        text(
                            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                            "VALUES (:u, '<document><article><section uuid=\"s\">"
                            "<text>Z</text></section></article></document>', 1, 'verified', 1)"
                        ),
                        {"u": uuid},
                    )

    def test_search_agreements_total_count_is_exact_and_stable_on_every_page(self):
        # The agreements grid must show the true total on every page, never the
        # "p to q of q+1" lower bound that past count rewrites regressed into.
        self._seed_industry_agreements(industry="zcount", count=10)
        client = self.app.test_client()

        seen_totals: list[int | None] = []
        for page in (1, 2, 3, 4):
            res = client.get(
                f"/v1/search/agreements?target_industry=zcount&page={page}&page_size=3"
            )
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            seen_totals.append(body.get("total_count"))
            self.assertFalse(body.get("total_count_is_approximate"))

        self.assertEqual(seen_totals, [10, 10, 10, 10])
        # Page 2 (items 4-6, more to come) must not collapse to upper-bound + 1.
        self.assertNotEqual(seen_totals[1], (2 - 1) * 3 + 3 + 1)

    def test_search_agreements_count_is_cached_across_pages(self):
        import backend.services.search_counts as search_counts

        self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version", return_value={
            "hash": "a" * 64, "dump_ts": "release-a",
        }))

        self._seed_industry_agreements(industry="zcache", count=6)
        client = self.app.test_client()

        original = search_counts.exact_query_count
        with patch.object(
            search_counts, "exact_query_count", side_effect=original
        ) as spy:
            first = client.get(
                "/v1/search/agreements?target_industry=zcache&page=1&page_size=2"
            )
            second = client.get(
                "/v1/search/agreements?target_industry=zcache&page=2&page_size=2"
            )

        self.assertEqual(first.get_json().get("total_count"), 6)
        self.assertEqual(second.get_json().get("total_count"), 6)
        # One COUNT for both pages: the second page reuses the cached total.
        self.assertEqual(spy.call_count, 1)

    def test_search_agreements_count_mode_exact_bypasses_cache(self):
        import backend.services.search_counts as search_counts

        self._seed_industry_agreements(industry="zexact", count=6)
        client = self.app.test_client()

        original = search_counts.exact_query_count
        with patch.object(
            search_counts, "exact_query_count", side_effect=original
        ) as spy:
            client.get(
                "/v1/search/agreements"
                "?target_industry=zexact&page=1&page_size=2&count_mode=exact"
            )
            client.get(
                "/v1/search/agreements"
                "?target_industry=zexact&page=2&page_size=2&count_mode=exact"
            )

        # count_mode=exact is authoritative: it never serves a cached total.
        self.assertEqual(spy.call_count, 2)

    def test_search_agreements_date_range_filters(self):
        self._seed_industry_agreements(
            industry="zdate",
            count=3,
            filing_dates=["2010-01-01", "2011-01-01", "2012-01-01"],
        )
        client = self.app.test_client()

        def total(query: str) -> int:
            res = client.get(f"/v1/search/agreements?target_industry=zdate&{query}")
            self.assertEqual(res.status_code, 200)
            return res.get_json().get("total_count")

        self.assertEqual(total("year_min=2011"), 2)
        self.assertEqual(total("year_max=2010"), 1)
        self.assertEqual(total("filed_after=2011-06-01"), 1)
        self.assertEqual(total("filed_before=2011-06-01"), 2)
        self.assertEqual(total("year_min=2011&year_max=2011"), 1)

    def test_agreements_index_year_query_matches_timestamp_like_filing_date(self):
        try:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, url) "
                            "VALUES ('a_index_time', '2024-06-30 08:15:00', 'Target Index', 'Acquirer Index', 1, 'http://example.com/a_index_time')"
                        )
                    )
                    conn.execute(
                        text(
                            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                            "('a_index_time', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000061\"><text>INDEX</text></section></article></document>', 1, 'verified', 1)"
                        )
                    )
                    conn.execute(
                        text(
                            "INSERT INTO agreement_index_summary (agreement_uuid, year, target, acquirer, verified) "
                            "VALUES ('a_index_time', 2024, 'Target Index', 'Acquirer Index', 1)"
                        )
                    )

            client = self.app.test_client()
            res = client.get("/v1/agreements-index?query=2024&page=1&page_size=10")
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            results = body.get("results", [])
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].get("agreement_uuid"), "a_index_time")
            self.assertEqual(results[0].get("year"), 2024)
        finally:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM agreement_index_summary WHERE agreement_uuid = 'a_index_time'"))
                    conn.execute(text("DELETE FROM xml WHERE agreement_uuid = 'a_index_time'"))
                    conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'a_index_time'"))

    def test_agreements_index_excludes_latest_xml_pending_verification(self):
        try:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, url) "
                            "VALUES ('a_index_pending_xml', '2024-07-01', 'Target Pending XML', 'Acquirer Pending XML', 1, 'http://example.com/a_index_pending_xml')"
                        )
                    )
                    conn.execute(
                        text(
                            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                            "('a_index_pending_xml', '<document><article><section uuid=\"00000000-0000-0000-0000-000000000062\"><text>PENDING</text></section></article></document>', 1, NULL, 1)"
                        )
                    )

            client = self.app.test_client()
            res = client.get("/v1/agreements-index?query=Target Pending XML&page=1&page_size=10")
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body.get("results", []), [])
            self.assertEqual(body.get("total_count"), 0)
        finally:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM xml WHERE agreement_uuid = 'a_index_pending_xml'"))
                    conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'a_index_pending_xml'"))

    def test_get_agreement_rejects_old_verified_when_latest_xml_is_invalid(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements/a4")
        assert_error(self, res, 404, "not_found")

    def test_agreement_detail_allows_missing_parties_and_filing_date(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "UPDATE agreements SET target = NULL, acquirer = NULL, filing_date = NULL "
                "WHERE agreement_uuid = 'a1'"
            ))
        for headers, expected_text in (({}, "[REDACTED]"), (self._api_key_headers(), "KEEP")):
            with self.subTest(expected_text=expected_text):
                response = self.client.get("/v1/agreements/a1", headers=headers)
                self.assertEqual(response.status_code, 200)
                body = response.get_json()
                for field in ("target", "acquirer", "filing_date", "year"):
                    self.assertIsNone(body[field])
                self.assertEqual(body["url"], "http://example.com/a1")
                self.assertIn(expected_text, body["xml"])
                self.assertEqual(AgreementResponseSchema().validate(body), {})

    def test_agreement_redaction_for_anonymous(self):
        client = self.app.test_client()
        res = client.get(
            "/v1/agreements/a1?focus_section_uuid=00000000-0000-0000-0000-000000000001&neighbor_sections=0"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertTrue(body.get("is_redacted"))
        xml = body.get("xml", "")
        self.assertIn("[REDACTED]", xml)

    def test_agreement_redaction_window_out_of_range_is_400_for_anonymous(self):
        res = self.app.test_client().get("/v1/agreements/a1?neighbor_sections=9")
        self.assertEqual(res.status_code, 400)
        self.assertEqual(
            res.get_json(),
            {"error": "bad_request", "message": "neighbor_sections must be between 0 and 5."},
        )

    def test_api_document_gives_the_neighbor_range_that_the_route_enforces(self):
        spec = self.client.get("/openapi.json").get_json()
        for path in ("/v1/agreements/{agreement_uuid}", "/v1/agreements/{agreement_uuid}/reader-index"):
            with self.subTest(path=path):
                schema = next(
                    p["schema"] for p in spec["paths"][path]["get"]["parameters"] if p["name"] == "neighbor_sections"
                )
                self.assertEqual((schema["minimum"], schema["maximum"]), (0, MAX_NEIGHBOR_SECTIONS))

    def test_an_unknown_record_id_gets_a_message_about_the_id(self):
        unknown = "00000000-0000-0000-0000-0000000000ff"
        for path, message in (
            (f"/v1/agreements/{unknown}", "No agreement has this agreement_uuid."),
            (f"/v1/agreements/{unknown}/sections", "No agreement has this agreement_uuid."),
            (f"/v1/agreements/{unknown}/tax-clauses", "No agreement has this agreement_uuid."),
            (f"/v1/agreements/{unknown}/reader-index", "No reader index exists for this agreement_uuid."),
            (f"/v1/sections/{unknown}", "No section has this section_uuid."),
            (f"/v1/sections/{unknown}/tax-clauses", "No section has this section_uuid."),
        ):
            with self.subTest(path=path):
                body = assert_error(self, self.client.get(path), 404, "not_found")
                self.assertEqual(body["message"], message)

    def test_open_agreement_is_readable_in_full_by_everyone(self):
        payload = self._seed_reader_index()
        client = self.app.test_client()
        with patch("backend.services.redaction.OPEN_AGREEMENT_UUIDS", frozenset({"a1"})):
            for query in ("", f"?focus_section_uuid={self._KEEP}&neighbor_sections=0"):
                with self.subTest(query=query):
                    body = client.get(f"/v1/agreements/a1{query}").get_json()
                    self.assertNotIn("is_redacted", body)
                    self.assertNotIn("[REDACTED]", body["xml"])
                    index = client.get(f"/v1/agreements/a1/reader-index{query}")
                    self.assertEqual(index.get_json(), payload)
                    self.assertEqual(index.headers["ETag"], 'W/"2-0.4.0"')
            other = client.get("/v1/agreements/a2").get_json()
            self.assertTrue(other["is_redacted"])
        # The exception is for that agreement only while it is listed.
        self.assertTrue(client.get("/v1/agreements/a1").get_json()["is_redacted"])

    def test_open_agreement_ids_match_in_either_case(self):
        from backend.services.redaction import OPEN_AGREEMENT_UUIDS, is_open_agreement

        self.assertEqual(OPEN_AGREEMENT_UUIDS, {"0fda38e0-7c88-50ad-ae06-b69ce29d868e"})
        self.assertTrue(is_open_agreement(" 0FDA38E0-7C88-50AD-AE06-B69CE29D868E "))
        self.assertFalse(is_open_agreement("a1"))

    _KEEP = "00000000-0000-0000-0000-000000000001"
    _HIDE = "00000000-0000-0000-0000-000000000003"

    def _seed_reader_index(self, *, xml_version: int = 2) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": 1,
            "enricher": "0.4.0",
            "agreement_uuid": "a1",
            "xml_version": xml_version,
            "outline": [
                {
                    "id": "s1.2",
                    "kind": "section",
                    "label": "1.2",
                    "title": "Definitions",
                    "anchor": {"s": self._HIDE},
                    "inferred": True,
                    "children": [
                        {
                            "id": "s1.2(a)",
                            "kind": "sub",
                            "label": "1.2(a)",
                            "title": "HIDE",
                            "anchor": {"s": self._HIDE, "t": 0},
                            "inferred": True,
                        }
                    ],
                }
            ],
            "terms": [
                {
                    "id": 0,
                    "term": "Company",
                    "decls": [{"anchor": {"s": self._HIDE, "t": 0}, "span": [0, 4], "kind": "paren", "in": "Section 1.2"}],
                    "confidence": "high",
                }
            ],
            "uses": {f"{self._KEEP}/0": [[0, 4, 0]], f"{self._HIDE}/0": [[0, 4, 0]]},
            "xrefs": [
                {"at": {"s": self._KEEP, "t": 0}, "span": [0, 4], "text": "Section 1.2", "status": "resolved", "target": "s1.2"},
                {"at": {"s": self._HIDE, "t": 0}, "span": [0, 4], "text": "Section 1.1", "status": "unresolved"},
            ],
            "stats": {"n_terms": 1},
        }
        raw = json.dumps(payload).encode("utf-8")
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO reader_index (agreement_uuid, xml_version, enricher_version, payload_gz) "
                        "VALUES ('a1', :v, '0.4.0', :p)"
                    ),
                    {"v": xml_version, "p": gzip.compress(raw)},
                )
        return payload

    def _api_key_headers(self) -> dict[str, str]:
        with self.app.app_context():
            user = self.app_module.AuthUser()
            user.id = "00000000-0000-0000-0000-0000000000b7"
            user.email = "reader-index@example.com"
            user.password_hash = "not-used"
            user.email_verified_at = datetime.now(timezone.utc).replace(tzinfo=None)
            self.app_module.db.session.add(user)
            self.app_module.db.session.commit()
            _, api_key = self.app_module._create_api_key(user_id=user.id, name="reader-index")
        return {"X-API-Key": api_key}

    def test_reader_index_404_without_a_row_for_the_served_version(self):
        client = self.app.test_client()
        self.assertEqual(client.get("/v1/agreements/a1/reader-index").status_code, 404)
        # a row for an older XML version is not served
        _ = self._seed_reader_index(xml_version=1)
        self.assertEqual(client.get("/v1/agreements/a1/reader-index").status_code, 404)
        self.assertEqual(client.get("/v1/agreements/missing/reader-index").status_code, 404)

    def test_reader_index_absent_when_the_table_is_not_in_the_schema(self):
        # prod gets the table with a later push; until then the model is None and the endpoint 404s
        from dataclasses import replace

        from backend.services.agreements import reads

        _ = self._seed_reader_index()
        with self.app.app_context():
            deps = self.app_module._build_route_deps()[1]
            self.assertIsNotNone(
                reads.get_reader_index_row(deps, "a1", include_payload=False, include_xml=False)
            )
            no_table = replace(deps, ReaderIndex=None)
            self.assertIsNone(
                reads.get_reader_index_row(no_table, "a1", include_payload=True, include_xml=True)
            )

    def test_reader_index_full_for_authenticated_callers(self):
        payload = self._seed_reader_index()
        client = self.app.test_client()
        headers = self._api_key_headers()
        res = client.get("/v1/agreements/a1/reader-index", headers=headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), payload)
        self.assertEqual(res.headers["Cache-Control"], "private, no-cache")
        etag = res.headers["ETag"]
        self.assertEqual(etag, 'W/"2-0.4.0"')

        gz = client.get("/v1/agreements/a1/reader-index", headers={**headers, "Accept-Encoding": "gzip"})
        self.assertEqual(gz.headers.get("Content-Encoding"), "gzip")
        self.assertEqual(json.loads(gzip.decompress(gz.get_data())), payload)

        refused = client.get("/v1/agreements/a1/reader-index", headers={**headers, "Accept-Encoding": "gzip;q=0"})
        self.assertIsNone(refused.headers.get("Content-Encoding"))
        self.assertEqual(refused.get_json(), payload)

        cached = client.get("/v1/agreements/a1/reader-index", headers={**headers, "If-None-Match": etag})
        self.assertEqual(cached.status_code, 304)

    def test_reader_index_redacts_for_anonymous_callers(self):
        _ = self._seed_reader_index()
        client = self.app.test_client()
        res = client.get(f"/v1/agreements/a1/reader-index?focus_section_uuid={self._KEEP}&neighbor_sections=0")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertTrue(body["is_redacted"])
        self.assertEqual(body["terms"][0]["decls"], [{"redacted": True, "label": "Section 1.2"}])
        self.assertEqual(list(body["uses"]), [f"{self._KEEP}/0"])
        self.assertEqual(body["terms"][0]["use_count"], 2)
        self.assertEqual([x["text"] for x in body["xrefs"]], ["Section 1.2"])
        self.assertEqual(body["outline"][0]["children"][0]["title"], "")
        # an inferred number is not hidden text: the flag stays on both nodes
        self.assertTrue(body["outline"][0]["inferred"])
        self.assertTrue(body["outline"][0]["children"][0]["inferred"])
        self.assertNotIn("HIDE", res.get_data(as_text=True))
        # the redacted variant has its own validator: redaction rules version and window
        self.assertEqual(res.headers["ETag"], f'W/"2-0.4.0-r5-{self._KEEP}-0"')
        self.assertEqual(
            client.get("/v1/agreements/a1/reader-index").headers["ETag"], 'W/"2-0.4.0-r5--1"'
        )

        wide = client.get(f"/v1/agreements/a1/reader-index?focus_section_uuid={self._KEEP}&neighbor_sections=1")
        self.assertEqual(len(wide.get_json()["xrefs"]), 2)
        self.assertEqual(client.get("/v1/agreements/a1/reader-index?neighbor_sections=9").status_code, 400)

    def test_agreement_trends_summary(self):
        client = self.app.test_client()
        res = client.get("/v1/agreement-trends")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertIsInstance(body, dict)

        ownership = body.get("ownership", {})
        mix_by_year = ownership.get("mix_by_year", [])
        self.assertEqual(
            mix_by_year,
            [
                {
                    "year": 2020,
                    "public_deal_count": 1,
                    "private_deal_count": 0,
                    "public_total_transaction_value": 50000000.0,
                    "private_total_transaction_value": 0.0,
                },
                {
                    "year": 2021,
                    "public_deal_count": 0,
                    "private_deal_count": 1,
                    "public_total_transaction_value": 0.0,
                    "private_total_transaction_value": 150000000.0,
                },
                {
                    "year": 2022,
                    "public_deal_count": 0,
                    "private_deal_count": 1,
                    "public_total_transaction_value": 0.0,
                    "private_total_transaction_value": 300000000.0,
                },
            ],
        )

        buyer_matrix = ownership.get("buyer_type_matrix", [])
        matrix_by_key = {
            (row["target_bucket"], row["buyer_bucket"]): row for row in buyer_matrix
        }
        self.assertEqual(matrix_by_key[("public", "public_buyer")]["deal_count"], 1)
        self.assertEqual(matrix_by_key[("private", "public_buyer")]["deal_count"], 1)
        self.assertEqual(matrix_by_key[("private", "private_equity")]["deal_count"], 1)
        self.assertEqual(
            ownership.get("deal_size_by_year", []),
            [
                {
                    "year": 2020,
                    "public_deal_count": 1,
                    "private_deal_count": 0,
                    "public_p25_transaction_value": 50000000.0,
                    "public_median_transaction_value": 50000000.0,
                    "public_p75_transaction_value": 50000000.0,
                    "private_p25_transaction_value": None,
                    "private_median_transaction_value": None,
                    "private_p75_transaction_value": None,
                },
                {
                    "year": 2021,
                    "public_deal_count": 0,
                    "private_deal_count": 1,
                    "public_p25_transaction_value": None,
                    "public_median_transaction_value": None,
                    "public_p75_transaction_value": None,
                    "private_p25_transaction_value": 150000000.0,
                    "private_median_transaction_value": 150000000.0,
                    "private_p75_transaction_value": 150000000.0,
                },
                {
                    "year": 2022,
                    "public_deal_count": 0,
                    "private_deal_count": 1,
                    "public_p25_transaction_value": None,
                    "public_median_transaction_value": None,
                    "public_p75_transaction_value": None,
                    "private_p25_transaction_value": 300000000.0,
                    "private_median_transaction_value": 300000000.0,
                    "private_p75_transaction_value": 300000000.0,
                },
            ],
        )

        industries = body.get("industries", {})
        by_year = industries.get("target_industries_by_year", [])
        self.assertIn(
            {
                "year": 2020,
                "industry": "Crop Production",
                "deal_count": 1,
                "total_transaction_value": 50000000.0,
            },
            by_year,
        )
        self.assertIn(
            {
                "target_industry": "Mining, Quarrying, and Oil and Gas Extraction",
                "acquirer_industry": "Crop Production",
                "deal_count": 1,
                "total_transaction_value": 150000000.0,
            },
            industries.get("pairings", []),
        )


    # -- Unified agreement filter chain ------------------------------------------------

    def _agreement_uuids(self, path: str) -> list[str]:
        res = self.app.test_client().get(path)
        self.assertEqual(res.status_code, 200, res.get_json())
        return sorted(item["agreement_uuid"] for item in res.get_json().get("results", []))

    def test_list_agreements_accepts_year_and_filing_date_ranges(self):
        # a4's latest XML is invalid, so it never appears; a1/a2/a3 filed 2020/2021/2022.
        self.assertEqual(self._agreement_uuids("/v1/agreements?year_min=2021&page_size=10"), ["a2", "a3"])
        self.assertEqual(self._agreement_uuids("/v1/agreements?year_max=2020&page_size=10"), ["a1"])
        # filed_after is inclusive and filed_before exclusive, as on /v1/sections.
        self.assertEqual(
            self._agreement_uuids(
                "/v1/agreements?filed_after=2021-02-01&filed_before=2022-03-01&page_size=10"
            ),
            ["a2"],
        )
        res = self.app.test_client().get("/v1/agreements?filed_after=2021/02/01")
        assert_error(self, res, 422, "validation_error")

    def test_filing_dates_require_real_calendar_days_and_canonical_format(self):
        for path in ("/v1/agreements", "/v1/search/agreements", "/v1/sections"):
            for field in ("filed_after", "filed_before"):
                for invalid in ("2021-02-29", "2020-04-31", "2020-13-01", "20200229", "2020-W09-6"):
                    with self.subTest(path=path, field=field, invalid=invalid):
                        response = self.client.get(path, query_string={field: invalid})
                        assert_error(self, response, 422, "validation_error")
                        message = response.get_json()["message"]
                        self.assertIn(field, message)
                        self.assertIn("YYYY-MM-DD", message)
            with self.subTest(path=path):
                self.assertEqual(
                    self._agreement_uuids(f"{path}?filed_after=2020-01-01&filed_before=2020-02-29"),
                    ["a1"],
                )
                self.assertEqual(self._agreement_uuids(f"{path}?filed_before=2020-01-01"), [])

    def test_agreement_filters_agree_across_list_and_search_routes(self):
        cases = [
            "year=2021",
            "year_min=2021&year_max=2022",
            "filed_after=2020-06-01",
            "target_type=private",
            "deal_status=complete&deal_status=pending",
            "target_pe=true",
            "transaction_price_total=100M - 250M",
            "target_counsel=Wilson Sonsini Goodrich %26 Rosati",
            "target_industry=tech&acquirer_industry=tech",
            "transaction_consideration=assets",
        ]
        for case in cases:
            with self.subTest(case=case):
                listed = self._agreement_uuids(f"/v1/agreements?{case}&page_size=50")
                searched = self._agreement_uuids(f"/v1/search/agreements?{case}&page_size=50")
                self.assertEqual(listed, searched)
                self.assertTrue(listed, f"case {case!r} should match at least one agreement")

    def test_a_price_on_a_range_boundary_belongs_to_the_range_above(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "UPDATE agreements SET transaction_price_total = '100000000' WHERE agreement_uuid = 'a1'"
            ))
        self.assertIn("a1", self._agreement_uuids("/v1/agreements?transaction_price_total=100M - 250M"))
        self.assertNotIn("a1", self._agreement_uuids("/v1/agreements?transaction_price_total=0 - 100M"))

    def test_blank_identifier_filters_do_not_return_unfiltered_results(self):
        for path, extra_ids in (
            ("/v1/sections", ("standard_id",)),
            ("/v1/search/agreements", ("standard_id",)),
            ("/v1/agreements", ()),
            ("/v1/tax-clauses", ("clause_uuid", "tax_standard_id")),
        ):
            for field in ("agreement_uuid", "section_uuid", *extra_ids):
                with self.subTest(path=path, field=field):
                    response = self.client.get(path, query_string={field: " "})
                    assert_error(self, response, 422, "validation_error")
                    self.assertIn(field, response.get_json()["message"])

    def test_counsel_filters_reject_empty_names_including_mixed_lists(self):
        for path in ("/v1/agreements", "/v1/search/agreements", "/v1/sections", "/v1/tax-clauses"):
            for field in ("target_counsel", "acquirer_counsel"):
                for values in ([""], ["  "], ["Example LLP", ""]):
                    with self.subTest(path=path, field=field, values=values):
                        response = self.client.get(path, query_string={field: values})
                        assert_error(self, response, 422, "validation_error")
                        self.assertIn(field, response.get_json()["message"])

    def test_search_rejects_alternate_spellings_instead_of_dropping_filters(self):
        for path in ("/v1/agreements", "/v1/search/agreements", "/v1/sections", "/v1/tax-clauses"):
            for key, hint in (
                ("year[]", "year"), ("year[1]", "year"), ("Year", "year"),
                ("target_counsel[]", "target_counsel"), ("targetCounsel", "target_counsel"),
                ("q", "text_query"), ("match", "text_match_mode"),
            ):
                with self.subTest(path=path, key=key):
                    response = self.client.get(path, query_string={"year": "2021", key: "2020"})
                    assert_error(self, response, 422, "validation_error")
                    message = response.get_json()["message"]
                    self.assertIn(hint, message)
                    if hint in ("year", "target_counsel"):
                        self.assertEqual("brackets" in message, "[" in key, message)
            for key in ("agreementUuid", "page_size[]"):
                with self.subTest(path=path, key=key):
                    response = self.client.get(path, query_string={key: "1"})
                    assert_error(self, response, 422, "validation_error")
                    self.assertNotIn("repeat", response.get_json()["message"])
            valid = self.client.get(path + "?year=2020&year=2021&utm_source=example")
            self.assertEqual(valid.status_code, 200, valid.get_json())

    def test_conflicting_single_value_filters_never_silently_pick_the_first(self):
        for path in ("/v1/agreements", "/v1/search/agreements", "/v1/sections", "/v1/tax-clauses"):
            for field, values in (("agreement_uuid", ["a1", "a2"]), ("page_size", ["10", "25"])):
                with self.subTest(path=path, field=field):
                    response = self.client.get(path, query_string={field: values})
                    assert_error(self, response, 422, "validation_error")
                    self.assertIn(field, response.get_json()["message"])
            same = self.client.get(path + "?agreement_uuid=a1&agreement_uuid=a1")
            self.assertEqual(same.status_code, 200)

    def test_agreement_index_rejects_search_filters_but_accepts_query(self):
        response = self.client.get("/v1/agreements-index?year=2020")
        assert_error(self, response, 422, "validation_error")
        self.assertIn("query", response.get_json()["message"])
        self.assertEqual(self.client.get("/v1/agreements-index?query=2020").status_code, 200)

    def test_wrong_search_route_never_drops_a_known_filter(self):
        for path in ("/v1/agreements", "/v1/search/agreements", "/v1/sections", "/v1/tax-clauses"):
            fields = {"any_counsel": "target_counsel"}
            if path != "/v1/tax-clauses":
                fields.update(clause_uuid="/v1/tax-clauses", include_rep_warranty="/v1/tax-clauses")
            else:
                fields.update(text_match_mode="/v1/sections")
            for field, hint in fields.items():
                with self.subTest(path=path, field=field):
                    response = self.client.get(path, query_string={field: "1", "year": "2021"})
                    assert_error(self, response, 422, "validation_error")
                    self.assertIn(field, response.get_json()["message"])
                    self.assertIn(hint, response.get_json()["message"])

    def test_detail_lists_direct_filtered_or_paginated_requests_to_search(self):
        for path, hint, field in (
            ("/v1/agreements/a1/sections", "/v1/sections?agreement_uuid=", "standard_id"),
            ("/v1/agreements/a1/tax-clauses", "/v1/tax-clauses?agreement_uuid=", "tax_standard_id"),
            ("/v1/sections/00000000-0000-0000-0000-000000000001/tax-clauses",
             "/v1/tax-clauses?section_uuid=", "tax_standard_id"),
        ):
            self.assertEqual(self.client.get(path + "?utm_source=docs").status_code, 200)
            for param in (field, "page", "page_size", "year", "target_counsel"):
                with self.subTest(path=path, param=param):
                    response = self.client.get(path, query_string={param: "1"})
                    assert_error(self, response, 422, "validation_error")
                    self.assertIn(param, response.get_json()["message"])
                    self.assertIn(hint, response.get_json()["message"])

    def test_invalid_pe_filters_do_not_return_unfiltered_results(self):
        client = self.app.test_client()
        for path in ("/v1/sections", "/v1/search/agreements", "/v1/agreements", "/v1/tax-clauses"):
            for field in ("target_pe", "acquirer_pe"):
                with self.subTest(path=path, field=field):
                    response = client.get(path, query_string={field: ["false", "yes"]})
                    self.assertEqual(response.status_code, 422)
                    message = response.get_json()["message"]
                    self.assertIn(f"{field}[1]", message)
                    self.assertIn("true, false", message)

    def test_unknown_price_bucket_is_rejected_with_valid_values(self):
        from backend.services.filtering import TRANSACTION_PRICE_BUCKETS

        client = self.app.test_client()
        paths = ("/v1/sections", "/v1/search/agreements", "/v1/agreements", "/v1/tax-clauses")
        fields_ = (
            "transaction_price_total",
            "transaction_price_stock",
            "transaction_price_cash",
            "transaction_price_assets",
            "transaction_price_rollover",
            "transaction_price_buyer_owned",
        )
        for path in paths:
            for field in fields_:
                with self.subTest(path=path, field=field):
                    res = client.get(f"{path}?{field}=100M - 250M&{field}=1B - 5B&page_size=10")
                    self.assertEqual(res.status_code, 422)
                    body = res.get_json()
                    self.assertEqual(body["error"], "validation_error")
                    message = body["message"]
                    self.assertTrue(message.startswith(f"{field}[1]: "), message)
                    self.assertIn("'1B - 5B'", message)
                    self.assertNotIn("'100M - 250M'", message)
                    for bucket in TRANSACTION_PRICE_BUCKETS:
                        self.assertIn(bucket, message)
            with self.subTest(path=path, valid=True):
                res = client.get(f"{path}?transaction_price_total=1B - 2B&page_size=10")
                self.assertEqual(res.status_code, 200, res.get_json())

    def test_agreement_filters_agree_between_sections_and_agreement_search(self):
        # Only a1 has a latest section in the search index, so the section route and the
        # clause-scoped agreement search must both keep or both drop it.
        for case, expected in (("year=2020", ["a1"]), ("year=2021", []), ("target_pe=false", ["a1"])):
            with self.subTest(case=case):
                res = self.app.test_client().get(f"/v1/sections?{case}&page_size=50")
                self.assertEqual(res.status_code, 200)
                section_agreements = sorted(
                    {item["agreement_uuid"] for item in res.get_json().get("results", [])}
                )
                searched = self._agreement_uuids(
                    f"/v1/search/agreements?{case}&standard_id=s1&page_size=50"
                )
                self.assertEqual(section_agreements, expected)
                self.assertEqual(searched, expected)

    def test_agreement_filter_predicates_are_empty_without_filters(self):
        from backend.services.filtering import agreement_filter_predicates, has_agreement_filters

        with self.app.app_context():
            agreements = self.app_module.Agreements
            empty = agreement_filter_predicates(
                agreements,
                {"year": [], "target": [], "year_min": None, "filed_after": "  "},
                agreement_counsel=self.app_module.AgreementCounsel,
                counsel=self.app_module.Counsel,
            )
            self.assertEqual(empty, [])
            self.assertFalse(has_agreement_filters({"year": [], "filed_before": None}))
            self.assertTrue(has_agreement_filters({"year_min": 2020}))
            self.assertTrue(has_agreement_filters({"target_pe": ["false"]}))
            predicates = agreement_filter_predicates(
                agreements,
                {"year": [2020, 2021], "filed_after": "2020-01-01", "target_pe": ["true"]},
                agreement_counsel=self.app_module.AgreementCounsel,
                counsel=self.app_module.Counsel,
            )
            self.assertEqual(len(predicates), 3)

    # -- /v1/search/agreements -----------------------------------------------------------

    def test_search_agreements_sorts_numeric_values_before_paging_with_missing_last(self):
        self._seed_industry_agreements(industry="prices", count=5)
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(
                text("UPDATE agreements SET transaction_price_total = :price WHERE agreement_uuid = :id"),
                [
                    {"id": f"prices-{i:02d}", "price": price}
                    for i, price in enumerate(["9000000", None, "100000000", "9000000", "9000000.01"])
                ],
            )
        client = self.app.test_client()
        for direction, expected in (("desc", [2, 4, 3, 0, 1]), ("asc", [0, 3, 4, 2, 1])):
            with self.subTest(direction=direction):
                ids = []
                for page in (1, 2):
                    res = client.get(
                        "/v1/search/agreements?target_industry=prices&sort_by=value"
                        f"&sort_direction={direction}&page_size=3&page={page}"
                    )
                    self.assertEqual(res.status_code, 200, res.get_json())
                    self.assertEqual(res.get_json()["total_count"], 5)
                    ids.extend(row["agreement_uuid"] for row in res.get_json()["results"])
                self.assertEqual(ids, [f"prices-{i:02d}" for i in expected])

    def test_value_sort_is_specific_to_deal_search(self):
        for path in ("/v1/sections", "/v1/tax-clauses"):
            with self.subTest(path=path):
                res = self.app.test_client().get(f"{path}?sort_by=value")
                self.assertEqual(res.status_code, 422)
                self.assertIn("sort_by", json.dumps(res.get_json()))

    def test_filters_copied_to_other_endpoints_do_not_silently_broaden_results(self):
        for path, fields in (
            ("/v1/agreements", {
                "query": "target", "text_query": "/v1/search/agreements", "page": "next_cursor",
                "sort_by": "/v1/search/agreements", "sort_direction": "/v1/search/agreements",
                "sort_dir": "sort_direction", "tax_standard_id": "/v1/tax-clauses",
            }),
            ("/v1/sections", {
                "query": "text_query", "sort_dir": "sort_direction", "tax_standard_id": "standard_id",
                "cursor": "page_size",
            }),
            ("/v1/tax-clauses", {
                "query": "target", "text_query": "/v1/sections", "standard_id": "tax_standard_id",
                "year_min": "Repeat year", "year_max": "Repeat year", "filed_after": "filing year",
                "filed_before": "filing year", "sort_dir": "sort_direction", "cursor": "page_size",
            }),
        ):
            with self.subTest(path=path, field="utm_source"):
                self.assertEqual(self.client.get(path + "?utm_source=docs").status_code, 200)
            for field, guidance in fields.items():
                with self.subTest(path=path, field=field):
                    response = self.client.get(path, query_string={field: "1"})
                    assert_error(self, response, 422, "validation_error")
                    message = response.get_json()["message"]
                    self.assertIn(field, message)
                    self.assertIn(guidance, message)

    def test_agreement_search_explains_unsupported_parameters(self):
        for field, value, guidance in (
            ("metadata", "deal_type", "already includes"),
            ("query", "Target Z", "text_query"),
            ("sort_dir", "asc", "sort_direction"),
            ("tax_standard_id", "tax_transfer", "/v1/tax-clauses"),
            ("cursor", "next", "page_size"),
        ):
            with self.subTest(field=field):
                response = self.client.get("/v1/search/agreements", query_string={field: value})
                assert_error(self, response, 422, "validation_error")
                message = response.get_json()["message"]
                self.assertIn(field, message)
                self.assertIn(guidance, message)

    def test_agreement_search_tolerates_legacy_xml_flag_and_tracking_parameters(self):
        response = self.client.get(
            "/v1/search/agreements?include_xml=false&utm_source=docs&sort_direction=asc"
        )
        self.assertEqual(response.status_code, 200)
        rows = response.get_json()["results"]
        self.assertEqual([row["year"] for row in rows], [2020, 2021, 2022])
        self.assertTrue(all("xml" not in row for row in rows))

    def test_search_agreements_direct_path_reports_dump_version(self):
        dump = {"hash": "abc123", "dump_ts": "2026-10-01T00:00:00Z"}
        with patch("backend.services.dumps.fetch_latest_dump_version", return_value=dump):
            client = self.app.test_client()
            with_dump = client.get("/v1/search/agreements?year=2020").get_json()
            without_dump = client.get("/v1/search/agreements?year=2020&include_dump=false").get_json()
        self.assertEqual(with_dump.get("dump_version"), dump)
        self.assertNotIn("dump_version", without_dump)
        self.assertIn("count_metadata", with_dump)

    def _seed_text_search_rows(self) -> None:
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                conn.execute(
                    text(
                        "UPDATE sections SET xml_content = '<section><text>Parent shall pay the "
                        "Reverse Termination Fee upon any termination.</text></section>', "
                        "article_order = 1, section_order = 1 "
                        "WHERE section_uuid = '00000000-0000-0000-0000-000000000001'"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, gated, url) "
                        "VALUES ('a_text_gated', '2021-06-01', 'Gated Target', 'Gated Acquirer', 0, 1, 'http://example.com/g')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('a_text_gated', '<document/>', 1, 'verified', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, xml_version, article_order, section_order) VALUES "
                        "('a2', '00000000-0000-0000-0000-000000000011', 'ARTICLE VIII', 'Termination Fee', "
                        "'<section><text>The Company shall pay a termination fee.</text></section>', '[\"s1\"]', 1, 8, 2), "
                        "('a_text_gated', '00000000-0000-0000-0000-000000000081', 'ARTICLE VIII', 'Fee', "
                        "'<section><text>Reverse termination fee.</text></section>', '[\"s1\"]', 1, 8, 1)"
                    )
                )
                for agreement_uuid, section_uuid, filing_date, title in (
                    ("a2", "00000000-0000-0000-0000-000000000011", "2021-02-01", "Termination Fee"),
                    ("a_text_gated", "00000000-0000-0000-0000-000000000081", "2021-06-01", "Fee"),
                ):
                    conn.execute(
                        text(
                            "INSERT INTO latest_sections_search (section_uuid, agreement_uuid, filing_date, "
                            "target, acquirer, verified, url, section_standard_ids, article_title, section_title) "
                            "VALUES (:section_uuid, :agreement_uuid, :filing_date, 'T', 'A', 0, 'http://x', "
                            "'[\"s1\"]', 'ARTICLE VIII', :title)"
                        ),
                        {
                            "section_uuid": section_uuid,
                            "agreement_uuid": agreement_uuid,
                            "filing_date": filing_date,
                            "title": title,
                        },
                    )
                conn.execute(
                    text(
                        "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                        "VALUES ('s1', '00000000-0000-0000-0000-000000000011', 'a2'), "
                        "('s1', '00000000-0000-0000-0000-000000000081', 'a_text_gated')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO section_text_search (section_uuid, agreement_uuid, xml_version, "
                        "normalized_text, updated_at) VALUES "
                        "('00000000-0000-0000-0000-000000000001', 'a1', 2, "
                        "'parent shall pay the reverse termination fee upon any termination', '2026-10-01'), "
                        "('00000000-0000-0000-0000-000000000011', 'a2', 1, "
                        "'the company shall pay a termination fee', '2026-10-01'), "
                        "('00000000-0000-0000-0000-000000000081', 'a_text_gated', 1, "
                        "'reverse termination fee', '2026-10-01')"
                    )
                )

    def _clear_text_search_rows(self) -> None:
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                conn.execute(text("DELETE FROM section_text_search"))
                conn.execute(text("DELETE FROM xml WHERE agreement_uuid = 'a_text_gated'"))
                conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'a_text_gated'"))

    def _sqlite_text_search(self):
        """Stand in for MariaDB FULLTEXT and POSIX REGEXP on the SQLite test database."""
        import contextlib
        import re

        from sqlalchemy import and_, event, func, or_

        from backend.core.text_search import searchable_form

        def fake_match(column, *, against: str, in_boolean_mode: bool):
            # InnoDB splits a possessive and drops its short suffix. Keep
            # the service's literal checks in place after this broad scan.
            self.assertTrue(in_boolean_mode)
            words = re.findall(r"\w{3,}", against)
            likes = [func.searchable_form(column).like(f"%{word}%") for word in words]
            return and_(*likes) if against.startswith("+") else or_(*likes)

        def regexp(pattern: str, value: str | None) -> bool:
            if value is None:
                return False
            translated = (
                pattern.replace("[[:<:]]", r"\b").replace("[[:>:]]", r"\b").replace("[:alnum:]", "a-zA-Z0-9")
            )
            return re.search(translated, value, re.IGNORECASE) is not None

        def on_connect(dbapi_connection, _record) -> None:
            dbapi_connection.create_function("regexp", 2, regexp)
            dbapi_connection.create_function("searchable_form", 1, searchable_form)

        @contextlib.contextmanager
        def active():
            from backend.services.text_search_plans import reset_text_plan_cache

            reset_text_plan_cache()
            with self.app.app_context():
                engine = self.app_module.db.engine
                event.listen(engine, "connect", on_connect)
                engine.dispose()
            try:
                with patch("backend.services.text_search_plans.mysql_match", fake_match):
                    yield
            finally:
                with self.app.app_context():
                    engine = self.app_module.db.engine
                    event.remove(engine, "connect", on_connect)
                    engine.dispose()
                reset_text_plan_cache()

        return active()

    def test_a_page_beyond_the_database_range_is_a_validation_error(self):
        paths = ("/v1/sections", "/v1/search/agreements", "/v1/tax-clauses", "/v1/agreements-index")
        for path in paths:
            with self.subTest(path=path):
                last = self.client.get(f"{path}?page={MAX_PAGING_VALUE}&page_size=100")
                self.assertEqual((last.status_code, last.get_json()["results"]), (200, []))
                # Each route keeps its own form of the validation error.
                invalid = self.client.get(f"{path}?page=abc").status_code
                for page in (MAX_PAGING_VALUE + 1, 2**63, 10**30):
                    response = self.client.get(f"{path}?page={page}")
                    assert_error(self, response, invalid, "validation_error")

    def test_agreement_search_remembers_a_plan_for_each_sort_order(self):
        from backend.services import text_search_plans
        from backend.services.agreements import search

        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        keys = {}
        with self._sqlite_text_search(), patch.object(
            search, "fetch_with_text_plan_race", wraps=text_search_plans.fetch_with_text_plan_race
        ) as race:
            for sort_by in ("year", "target", "acquirer", "value"):
                for direction in ("asc", "desc"):
                    with self.subTest(sort_by=sort_by, direction=direction):
                        response = self.client.get(
                            f"/v1/search/agreements?text_query=termination+fee&sort_by={sort_by}&sort_direction={direction}"
                        )
                        self.assertEqual(response.status_code, 200)
                        args = race.call_args.kwargs
                        self.assertIsNotNone(text_search_plans._remembered_text_plan(args["cache_key"]))
                        keys[sort_by, direction] = args["cache_key"]
        self.assertNotEqual(keys["year", "asc"], keys["year", "desc"])
        self.assertEqual(len(set(keys.values())), 3)

    def test_every_match_mode_ignores_accents_and_names_the_match(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            for agreement, clause in (
                ("a1", "Societe Generale is the agent."),
                ("a2", "Notice goes to Société Générale."),
            ):
                conn.execute(
                    text("UPDATE section_text_search SET normalized_text = :words WHERE agreement_uuid = :id"),
                    {"words": clause.casefold(), "id": agreement},
                )
                conn.execute(
                    text("UPDATE sections SET xml_content = :xml WHERE agreement_uuid = :id"),
                    {"xml": f"<section><text>{clause}</text></section>", "id": agreement},
                )

        with self._sqlite_text_search():
            for query in ("societe generale", "Société Générale"):
                for mode in ("phrase", "all_terms", "any_terms"):
                    for endpoint in ("sections", "search/agreements"):
                        with self.subTest(endpoint=endpoint, mode=mode, query=query):
                            params = {"text_query": query, "text_match_mode": mode}
                            body = self.client.get(f"/v1/{endpoint}", query_string=params).get_json()
                            rows = {row["agreement_uuid"]: row for row in body["results"]}
                            self.assertEqual(set(rows), {"a1", "a2"})
                    matched = {
                        key: " ".join(row["matched_sections"][0]["matched_terms"]) for key, row in rows.items()
                    }
                    self.assertEqual(matched, {"a1": "Societe Generale", "a2": "Société Générale"})

    def test_straight_and_curly_apostrophes_match_each_other_and_nothing_else(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            for agreement, clause in (
                ("a1", "The Borrower, with consent, may defer."),
                ("a2", "The Borrower’s consent requires O'Neil's signature."),
            ):
                conn.execute(
                    text("UPDATE section_text_search SET normalized_text = :words WHERE agreement_uuid = :id"),
                    {"words": clause.casefold(), "id": agreement},
                )
                conn.execute(
                    text("UPDATE sections SET xml_content = :xml WHERE agreement_uuid = :id"),
                    {"xml": f"<section><text>{clause}</text></section>", "id": agreement},
                )

        with self._sqlite_text_search():
            for endpoint in ("sections", "search/agreements"):
                for mode, query, expected in (
                    ("all_terms", "borrower’s consent", ["a2"]),
                    ("all_terms", "borrower's consent", ["a2"]),
                    ("all_terms", "borrower’s O’Neil's", ["a2"]),
                    ("all_terms", "borrower’s O'Nei*", ["a2"]),
                    ("all_terms", "borrower's lender's", []),
                    ("any_terms", "borrower's", ["a2"]),
                    ("any_terms", "lender's def*", ["a1"]),
                    ("any_terms", "borrower’s defer", ["a2", "a1"]),
                    ("phrase", "borrower’s consent", ["a2"]),
                    ("phrase", "borrower's consent requires o’neil's", ["a2"]),
                ):
                    with self.subTest(endpoint=endpoint, mode=mode, query=query):
                        params = {"text_query": query, "text_match_mode": mode, "count_mode": "exact"}
                        response = self.client.get(f"/v1/{endpoint}", query_string=params)
                        body = response.get_json()
                        self.assertEqual(response.status_code, 200, body)
                        self.assertEqual([row["agreement_uuid"] for row in body["results"]], expected)
                        self.assertEqual(body["total_count"], len(expected))
                        if endpoint == "search/agreements" and query == "borrower's consent":
                            preview = body["results"][0]["matched_sections"][0]
                            self.assertEqual(preview["matched_terms"], ["Borrower’s", "consent"])

                # An empty page forces both endpoints to count the full matching set.
                params = {"text_query": "borrower’s", "text_match_mode": "all_terms", "count_mode": "exact"}
                page = self.client.get(f"/v1/{endpoint}", query_string={**params, "page": 2}).get_json()
                self.assertEqual(page["total_count"], 1)
                self.assertFalse(page["total_count_is_approximate"])
            scoped = self.client.get("/v1/sections", query_string={**params, "standard_id": "s1"}).get_json()
            self.assertEqual(scoped["total_count"], 1)
            self.assertEqual(scoped["total_agreement_count"], 1)

    def test_filtered_terms_count_the_whole_set_once_and_release_slot_before_xml(self):
        from contextlib import contextmanager

        from backend.services import sections_service

        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            # One section has both labels. The gated agreement also matches.
            conn.execute(text(
                "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                "VALUES ('s2', '00000000-0000-0000-0000-000000000011', 'a2')"
            ))

        calls = []

        @contextmanager
        def slot(_engine):
            calls.append("lock")
            try:
                yield
            finally:
                calls.append("unlock")

        hydrate = sections_service._hydrate_section_rows

        def fetch_details(*args, **kwargs):
            calls.append("xml")
            return hydrate(*args, **kwargs)

        with (
            self._sqlite_text_search(),
            patch.object(sections_service, "fulltext_slot", slot),
            patch.object(sections_service, "_hydrate_section_rows", fetch_details),
            patch.object(sections_service, "_section_total_count") as count,
        ):
            for mode in ("all_terms", "any_terms"):
                path = f"/v1/sections?text_query=termination+fee&text_match_mode={mode}&standard_id=s1&standard_id=s2"
                for page, expected in ((1, "a2"), (2, "a1")):
                    calls.clear()
                    response = self.client.get(f"{path}&page_size=1&page={page}&count_mode=exact")
                    body = response.get_json()
                    self.assertEqual(response.status_code, 200, body)
                    self.assertEqual([r["agreement_uuid"] for r in body["results"]], [expected])
                    self.assertEqual(body["total_count"], 2)
                    self.assertEqual(body["total_agreement_count"], 2)
                    self.assertFalse(body["total_count_is_approximate"])
                    self.assertEqual(body["has_next"], page == 1)
                    self.assertEqual(calls, ["lock", "unlock", "xml"])
                scoped = self.client.get(f"{path}&year_min=2021").get_json()
                self.assertEqual(scoped["total_count"], 1)
                self.assertEqual(scoped["results"][0]["agreement_uuid"], "a2")
            count.assert_not_called()

    def test_keyword_results_reject_matches_from_a_different_xml_version(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        with self._sqlite_text_search():
            with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                conn.execute(text(
                    "UPDATE section_text_search SET xml_version = 1, normalized_text = 'superseded clause' "
                    "WHERE agreement_uuid = 'a1'"
                ))
            for endpoint in ("search/agreements", "sections"):
                with self.subTest(endpoint=endpoint):
                    path = f"/v1/{endpoint}?text_match_mode=all_terms&text_query="
                    self.assertEqual(self.client.get(path + "termination").status_code, 200)
                    stale = self.client.get(path + "superseded")
                    assert_error(self, stale, 503, "service_unavailable")

    def test_search_excludes_pending_xml_before_counting_and_paging(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            # The old version is verified, but the new one is still pending.
            conn.execute(text("UPDATE xml SET status = NULL WHERE agreement_uuid = 'a1' AND version = 2"))
        with self._sqlite_text_search():
            for endpoint in ("search/agreements", "sections"):
                for query in ("standard_id=s1", "text_query=termination+fee", "text_query=fee&text_match_mode=all_terms"):
                    with self.subTest(endpoint=endpoint, query=query):
                        path = f"/v1/{endpoint}?{query}&page_size=1&count_mode=exact"
                        for direction in ("asc", "desc"):
                            first = self.client.get(f"{path}&sort_direction={direction}")
                            body = first.get_json()
                            self.assertEqual(first.status_code, 200, body)
                            self.assertEqual([row["agreement_uuid"] for row in body["results"]], ["a2"])
                            self.assertEqual(body["total_count"], 1)
                            self.assertFalse(body["has_next"])
                        second = self.client.get(f"{path}&page=2")
                        body = second.get_json()
                        self.assertEqual(second.status_code, 200, body)
                        self.assertEqual(body["results"], [])
                        self.assertEqual(body["total_count"], 1)
                        if endpoint == "sections":
                            self.assertEqual(body["total_agreement_count"], 1)

    def test_deal_previews_reject_stale_sections_only_on_the_affected_page(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        with self._sqlite_text_search():
            for state in ("superseded", "missing"):
                with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                    if state == "superseded":
                        conn.execute(text("UPDATE xml SET latest = 0, status = 'verified' WHERE agreement_uuid = 'a1'"))
                        conn.execute(text(
                            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                            "VALUES ('a1', '<document/>', 3, 'verified', 1)"
                        ))
                    else:
                        conn.execute(text("DELETE FROM sections WHERE agreement_uuid = 'a1'"))
                for query in ("standard_id=s1", "text_query=termination+fee"):
                    with self.subTest(state=state, query=query):
                        path = f"/v1/search/agreements?{query}&page_size=1&sort_by=year&sort_direction=desc"
                        first = self.client.get(f"{path}&page=1")
                        self.assertEqual(first.status_code, 200, first.get_json())
                        row = first.get_json()["results"][0]
                        self.assertEqual(row["agreement_uuid"], "a2")
                        self.assertIn("termination fee", row["matched_sections"][0]["snippet"].lower())
                        second = self.client.get(f"{path}&page=2")
                        body = assert_error(self, second, 503, "service_unavailable")
                        self.assertIn("section index", str(body["message"]))
                        self.assertNotIn("results", body)

    def test_search_agreements_sorts_clause_and_keyword_matches_by_deal_value(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text("UPDATE agreements SET transaction_price_total = 2000000000 WHERE agreement_uuid = 'a1'"))
        with self._sqlite_text_search():
            client = self.app.test_client()
            for query in (
                "standard_id=s1",
                "standard_id=s1&year=2020&year=2021",
                "text_query=termination+fee",
                "text_query=termination+fee&text_match_mode=all_terms",
            ):
                with self.subTest(query=query):
                    res = client.get(f"/v1/search/agreements?sort_by=value&{query}")
                    self.assertEqual(res.status_code, 200, res.get_json())
                    rows = res.get_json()["results"]
                    self.assertEqual([row["agreement_uuid"] for row in rows], ["a1", "a2"])
                    self.assertEqual([row["match_count"] for row in rows], [1, 1])

    def test_search_agreements_applies_text_query(self):
        self._seed_text_search_rows()
        try:
            with self._sqlite_text_search():
                client = self.app.test_client()

                phrase = client.get(
                    "/v1/search/agreements?text_query=reverse+termination+fee&page_size=10"
                )
                self.assertEqual(phrase.status_code, 200, phrase.get_json())
                body = phrase.get_json()
                # a_text_gated matches too, but is gated and unverified.
                self.assertEqual([r["agreement_uuid"] for r in body["results"]], ["a1"])
                self.assertEqual(body["total_count"], 1)
                self.assertFalse(body["total_count_is_approximate"])
                self.assertEqual(body["count_metadata"]["method"], "query_count")
                first = body["results"][0]
                self.assertEqual(first["match_count"], 1)
                preview = first["matched_sections"][0]
                self.assertEqual(preview["section_uuid"], "00000000-0000-0000-0000-000000000001")
                self.assertEqual(preview["standard_id"], ["s1"])
                self.assertIn("Reverse Termination Fee", preview["snippet"])
                self.assertEqual(preview["matched_terms"], ["Reverse Termination Fee"])

                all_terms = client.get(
                    "/v1/search/agreements?text_query=termination+fee&text_match_mode=all_terms"
                    "&sort_by=year&sort_direction=asc&page_size=10"
                )
                self.assertEqual(all_terms.status_code, 200, all_terms.get_json())
                self.assertEqual(
                    [r["agreement_uuid"] for r in all_terms.get_json()["results"]], ["a1", "a2"]
                )

                filtered = client.get(
                    "/v1/search/agreements?text_query=termination+fee&text_match_mode=all_terms"
                    "&year=2021&standard_id=s1&page_size=10"
                )
                self.assertEqual(
                    [r["agreement_uuid"] for r in filtered.get_json()["results"]], ["a2"]
                )

                paged = client.get(
                    "/v1/search/agreements?text_query=termination+fee&text_match_mode=all_terms"
                    "&sort_by=year&sort_direction=asc&page=2&page_size=1"
                )
                paged_body = paged.get_json()
                self.assertEqual([r["agreement_uuid"] for r in paged_body["results"]], ["a2"])
                self.assertEqual(paged_body["total_count"], 2)

                none = client.get("/v1/search/agreements?text_query=indemnification&page_size=10")
                self.assertEqual(none.get_json()["results"], [])
                self.assertEqual(none.get_json()["total_count"], 0)
        finally:
            self._clear_text_search_rows()

    def test_search_agreements_text_query_too_expensive_is_a_422(self):
        from sqlalchemy.exc import InternalError, OperationalError

        def interrupted(statement: str) -> InternalError:
            return InternalError(statement, {}, Exception(188, "Operation was interrupted by end user"))

        for error, status in (
            (OperationalError("SELECT 1", {}, Exception(1969, "max_statement_time exceeded")), 422),
            # The FULLTEXT engine reports the same limit as error 188.
            (interrupted("SET STATEMENT max_statement_time=8 FOR SELECT 1"), 422),
            (interrupted("SELECT 1"), 503),
        ):
            with self.subTest(error=str(error)), patch(
                "backend.services.agreements.search._search_agreements_by_text", side_effect=error
            ):
                res = self.app.test_client().get("/v1/search/agreements?text_query=material+adverse+effect")
                self.assertEqual(res.status_code, status)
                if status == 422:
                    self.assertIn("text_query", json.dumps(res.get_json()).lower())
                    # The site offers "Try again" for this 422 only, and knows it by these words
                    # (isSearchTimeout in frontend/client/hooks/use-search.ts).
                    self.assertIn("within the time limit", res.get_json()["message"])

    def test_search_agreements_text_count_falls_back_to_lower_bound(self):
        self._seed_text_search_rows()
        try:
            with self._sqlite_text_search(), patch(
                "backend.services.text_search_plans.budgeted_exact_count", return_value=None
            ):
                res = self.app.test_client().get(
                    "/v1/search/agreements?text_query=termination+fee&text_match_mode=all_terms"
                    "&page=1&page_size=1"
                )
            body = res.get_json()
            self.assertEqual(res.status_code, 200, body)
            self.assertTrue(body["total_count_is_approximate"])
            self.assertEqual(body["count_metadata"]["method"], "filtered_lower_bound")
            self.assertEqual(body["count_metadata"]["planning_reliability"], "low")
            self.assertEqual(body["total_count"], 2)
            self.assertTrue(body["has_next"])
        finally:
            self._clear_text_search_rows()

    def test_common_words_get_a_page_without_an_automatic_count(self):
        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        client = self.app.test_client()
        for endpoint in ("search/agreements", "sections"):
            path = f"/v1/{endpoint}?text_query=termination+fee&page_size=1"
            for limit, method in ((0, "filtered_lower_bound"), (1000, "query_count")):
                with (
                    self.subTest(endpoint=endpoint, limit=limit),
                    self._sqlite_text_search(),
                    patch("backend.services.text_search_plans._CANDIDATE_LIMIT", limit),
                ):
                    search_count_store.clear()
                    exact = client.get(f"{path}&count_mode=exact").get_json()
                    search_count_store.clear()
                    body = client.get(path).get_json()
                    self.assertEqual(body["results"], exact["results"])
                    self.assertTrue(body["has_next"])
                    self.assertEqual(exact["count_metadata"]["method"], "query_count")
                    self.assertEqual(body["count_metadata"]["method"], method)
                    # Two match, so the bound after a page of one is the total too.
                    self.assertEqual((body["total_count"], exact["total_count"]), (2, 2))

    def test_a_phrase_search_counts_the_sections_of_its_date_range(self):
        from backend.services import text_search_plans

        self._seed_text_search_rows()
        self.addCleanup(self._clear_text_search_rows)
        answers: list[bool] = []

        def spy(*args, **kwargs):
            answers.append(text_search_plans.has_short_date_range(*args, **kwargs))
            return answers[-1]

        for service, endpoint in (("agreements.search", "search/agreements"), ("sections_service", "sections")):
            for limit, short in ((0, False), (1000, True)):
                text_search_plans.reset_text_plan_cache()
                with (
                    self.subTest(endpoint=endpoint, limit=limit),
                    self._sqlite_text_search(),
                    patch("backend.services.text_search_plans._CANDIDATE_LIMIT", 0),
                    patch("backend.services.text_search_plans._BOUNDED_SCAN_SECTIONS", limit),
                    patch(f"backend.services.{service}.has_short_date_range", side_effect=spy),
                ):
                    answers.clear()
                    response = self.client.get(
                        f"/v1/{endpoint}?text_query=termination+fee&text_match_mode=phrase&year_min=2001"
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(answers, [short])

    def test_past_end_text_search_does_not_claim_the_offset_as_a_lower_bound(self):
        self._seed_text_search_rows()
        try:
            with self._sqlite_text_search(), patch(
                "backend.services.text_search_plans.budgeted_exact_count", return_value=None
            ):
                response = self.client.get(
                    "/v1/search/agreements?text_query=termination+fee&text_match_mode=all_terms"
                    "&page=25&page_size=1"
                )
            body = response.get_json()
            self.assertEqual(response.status_code, 200, body)
            self.assertEqual(body["results"], [])
            self.assertFalse(body["has_next"])
            self.assertLessEqual(body["total_count"], 2)
            self.assertTrue(body["total_count_is_approximate"])
        finally:
            self._clear_text_search_rows()

    def test_text_search_answers_503_when_fulltext_slots_are_busy(self):
        # Keyword searches share a server-wide cap on concurrent FULLTEXT queries
        # (prod MariaDB was OOM-killed by several at once); a full cap is a retryable 503.
        from backend.core.fulltext_slots import FULLTEXT_BUSY_MESSAGE, FulltextSearchBusy

        import contextlib

        @contextlib.contextmanager
        def busy(_engine):
            raise FulltextSearchBusy()
            yield

        client = self.app.test_client()
        with (
            patch("backend.services.agreements.search.fulltext_slot", busy),
            patch("backend.services.sections_service.fulltext_slot", busy),
        ):
            for path in (
                "/v1/search/agreements?text_query=material+adverse+effect",
                "/v1/sections?text_query=material+adverse+effect",
            ):
                res = client.get(path)
                self.assertEqual(res.status_code, 503, (path, res.get_json()))
                self.assertEqual(res.headers.get("Retry-After"), "5")
                self.assertIn(FULLTEXT_BUSY_MESSAGE, json.dumps(res.get_json()))
            # Searches without a keyword never take a slot.
            self.assertEqual(client.get("/v1/search/agreements?page_size=1").status_code, 200)
            self.assertEqual(client.get("/v1/sections?page_size=1").status_code, 200)

    # -- Response and parameter normalization --------------------------------------------

    def test_agreements_index_accepts_sort_direction_and_legacy_sort_dir(self):
        client = self.app.test_client()

        def order(query: str) -> list[str]:
            res = client.get(f"/v1/agreements-index?sort_by=year&page_size=10&{query}")
            self.assertEqual(res.status_code, 200, res.get_json())
            return [item["agreement_uuid"] for item in res.get_json()["results"]]

        self.assertEqual(order("sort_direction=asc"), ["a2", "a3"])
        self.assertEqual(order("sort_dir=asc"), ["a2", "a3"])
        self.assertEqual(order(""), ["a3", "a2"])
        # sort_direction wins when both are sent.
        self.assertEqual(order("sort_direction=desc&sort_dir=asc"), ["a3", "a2"])
        # Same 400 this route has always returned for an invalid sort_dir.
        self.assertEqual(client.get("/v1/agreements-index?sort_direction=up").status_code, 400)


if __name__ == "__main__":
    unittest.main()
