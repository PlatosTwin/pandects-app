"""Reference-data routes: filter options, summaries, counsel, NAICS."""

import unittest
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import text
from sqlalchemy.dialects import mysql as mysql_dialect

from backend.core.caching import clear_all_ttl_caches
from backend.models.main_db import agreement_year_expr, year_from_filing_date_value

from backend.tests.support.main_dataset import MainRoutesTestCase


class ReferenceDataRoutesTests(MainRoutesTestCase):
    def test_filter_options_include_counsel_lists(self):
        clear_all_ttl_caches()
        client = self.app.test_client()
        res = client.get("/v1/filter-options")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertIn(
            "Wilson Sonsini Goodrich & Rosati",
            body.get("target_counsels", []),
        )
        self.assertIn("Goodwin Procter", body.get("target_counsels", []))
        self.assertIn("Wiggin & Dana", body.get("acquirer_counsels", []))
        self.assertIn("clause_types", body)
        self.assertIsInstance(body.get("clause_types"), dict)

    def test_filter_options_can_limit_fields(self):
        clear_all_ttl_caches()
        client = self.app.test_client()
        res = client.get(
            "/v1/filter-options?fields=target_counsels&fields=acquirer_industries"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(
            set(body.keys()),
            {"target_counsels", "acquirer_industries", "industry_labels"},
        )
        # "tech" is not a NAICS code, so it gets no label.
        self.assertEqual(body["industry_labels"], {})
        self.assertIn("Goodwin Procter", body.get("target_counsels", []))
        self.assertIn("tech", body.get("acquirer_industries", []))

    def test_filter_options_can_request_clause_types(self):
        clear_all_ttl_caches()
        client = self.app.test_client()
        res = client.get("/v1/filter-options?fields=clause_types")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(set(body.keys()), {"clause_types"})
        self.assertIsInstance(body.get("clause_types"), dict)

    def test_filter_option_values_endpoint_searches_targets(self):
        client = self.app.test_client()
        res = client.get("/v1/filter-options/target?query=Target%20A&limit=5")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertIn("Target A", body.get("options", []))
        self.assertLessEqual(len(body.get("options", [])), 5)
        hidden_res = client.get("/v1/filter-options/target?query=Target%20Hidden")
        self.assertEqual(hidden_res.status_code, 200)
        self.assertEqual(hidden_res.get_json().get("options", []), [])

    def test_company_picker_finds_a_later_word_after_the_names_that_start_with_it(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO agreement_filter_option_summary "
                "(field_name, option_value, agreement_count) VALUES "
                "('acquirers', 'Another Disney Fund', 1), ('acquirers', 'Disney Channel LLC', 1), "
                "('acquirers', 'The Walt Disney Co.', 1), ('targets', 'Disney Stores', 1)"
            ))
        for query, limit, expected in (
            ("Disney", 100, ["Disney Channel LLC", "Another Disney Fund", "The Walt Disney Co."]),
            ("Disney", 2, ["Disney Channel LLC", "Another Disney Fund"]),
            ("Walt Disney Company", 100, ["The Walt Disney Co."]),
        ):
            with self.subTest(query=query, limit=limit):
                response = self.client.get(
                    "/v1/filter-options/acquirer", query_string={"query": query, "limit": limit}
                )
                self.assertEqual(response.get_json()["options"], expected)

    def test_company_picker_matches_literal_prefixes(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO agreement_filter_option_summary "
                "(field_name, option_value, agreement_count) VALUES "
                "('targets', 'X% Industries', 1), ('acquirers', 'Y_! Holdings', 1)"
            ))
        for field, prefix, expected in (
            ("target", "X%", ["X% Industries"]),
            ("acquirer", "Y_", ["Y_! Holdings"]),
            ("acquirer", "Y_!", ["Y_! Holdings"]),
            ("target", "%", []),
        ):
            with self.subTest(field=field, prefix=prefix):
                response = self.client.get(f"/v1/filter-options/{field}", query_string={"query": prefix})
                self.assertEqual(response.get_json()["options"], expected)

    def test_agreements_deal_types_summary(self):
        client = self.app.test_client()
        res = client.get("/v1/agreements-deal-types-summary")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(
            body.get("years"),
            [
                {"year": 2020, "deal_type": "merger", "count": 1},
                {"year": 2021, "deal_type": "stock_acquisition", "count": 2},
            ],
        )

    def test_counsel_leaderboards_aggregate_variants_and_multi_firm_entries(self):
        client = self.app.test_client()
        res = client.get("/v1/counsel-leaderboards")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()

        buy_side = body.get("buy_side", {})
        sell_side = body.get("sell_side", {})

        buy_top_by_count = buy_side.get("top_by_count", [])
        self.assertEqual(buy_top_by_count[0]["counsel"], "Wiggin & Dana")
        self.assertEqual(buy_top_by_count[0]["deal_count"], 2)
        self.assertEqual(buy_top_by_count[0]["total_transaction_value"], 200000000.0)

        buy_top_by_value = buy_side.get("top_by_value", [])
        self.assertEqual(
            buy_top_by_value[0],
            {
                "counsel": "Skadden, Arps, Slate, Meagher & Flom",
                "deal_count": 1,
                "total_transaction_value": 300000000.0,
                "years": [
                    {
                        "year": 2022,
                        "deal_count": 1,
                        "total_transaction_value": 300000000.0,
                    }
                ],
            },
        )

        sell_top_by_count = sell_side.get("top_by_count", [])
        self.assertEqual(sell_top_by_count[0]["counsel"], "Wilson Sonsini Goodrich & Rosati")
        self.assertEqual(sell_top_by_count[0]["deal_count"], 2)
        self.assertEqual(sell_top_by_count[0]["total_transaction_value"], 200000000.0)
        self.assertEqual(
            sell_top_by_count[0]["years"],
            [
                {
                    "year": 2020,
                    "deal_count": 1,
                    "total_transaction_value": 50000000.0,
                },
                {
                    "year": 2021,
                    "deal_count": 1,
                    "total_transaction_value": 150000000.0,
                },
            ],
        )

        self.assertTrue(
            any(
                row["counsel"] == "Goodwin Procter"
                and row["deal_count"] == 1
                and row["total_transaction_value"] == 50000000.0
                for row in sell_top_by_count
            )
        )
        self.assertEqual(
            buy_side.get("annual", [])[0],
            {
                "year": 2022,
                "top_by_count": [
                    {
                        "counsel": "Skadden, Arps, Slate, Meagher & Flom",
                        "deal_count": 1,
                        "total_transaction_value": 300000000.0,
                        "years": [
                            {
                                "year": 2022,
                                "deal_count": 1,
                                "total_transaction_value": 300000000.0,
                            }
                        ],
                    }
                ],
                "top_by_value": [
                    {
                        "counsel": "Skadden, Arps, Slate, Meagher & Flom",
                        "deal_count": 1,
                        "total_transaction_value": 300000000.0,
                        "years": [
                            {
                                "year": 2022,
                                "deal_count": 1,
                                "total_transaction_value": 300000000.0,
                            }
                        ],
                    }
                ],
            },
        )

    def test_agreements_status_summary_includes_overview_metrics(self):
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_status_summary ("
                        "year INTEGER NOT NULL, color TEXT NOT NULL, current_stage TEXT NOT NULL, count INTEGER NOT NULL)"
                    )
                )
                conn.execute(text("DROP TABLE IF EXISTS agreement_overview_summary"))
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
                conn.execute(text("DELETE FROM agreement_status_summary"))
                conn.execute(text("DELETE FROM agreement_overview_summary"))
                conn.execute(text("DELETE FROM agreements"))
                conn.execute(
                    text(
                        "INSERT INTO agreement_status_summary (year, color, current_stage, count) VALUES "
                        "(2023, 'green', 'processed', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_overview_summary "
                        "(singleton_key, metadata_covered_agreements, metadata_coverage_pct, taxonomy_covered_sections, taxonomy_coverage_pct, latest_filing_date) VALUES "
                        "(1, 123, 61.5, 4567, 87.2, '2023-04-01')"
                    )
                )
                conn.execute(text("DELETE FROM agreement_metadata_field_coverage_summary"))
                conn.execute(
                    text(
                        "INSERT INTO agreement_metadata_field_coverage_summary ("
                        "field_name, label, ingested_eligible_agreements, ingested_covered_agreements, "
                        "ingested_coverage_pct, processed_eligible_agreements, processed_covered_agreements, "
                        "processed_coverage_pct, note"
                        ") VALUES "
                        "('transaction_price_cash', 'Cash price', 2, 1, 50.0, 1, 1, 100.0, 'Only applies to cash or mixed deals.'), "
                        "('transaction_price_stock', 'Stock price', 1, 1, 100.0, 1, 1, 100.0, 'Only applies to stock or mixed deals.'), "
                        "('transaction_price_assets', 'Asset price', 0, 0, NULL, 0, 0, NULL, 'Shown only against mixed deals; null can still be valid when no asset component exists.'), "
                        "('target_counsel', 'Target counsel', 3, 3, 100.0, 2, 2, 100.0, 'Optional in sourcing, but counted when present.'), "
                        "('acquirer_counsel', 'Acquirer counsel', 3, 2, 66.7, 2, 1, 50.0, 'Optional in sourcing, but counted when present.'), "
                        "('target_pe', 'Target PE', 3, 1, 33.3, 2, 1, 50.0, 'Optional in sourcing, but counted when present.'), "
                        "('purpose', 'Purpose', 3, 1, 33.3, 2, 1, 50.0, 'Optional in sourcing, but counted when present.')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreements ("
                        "agreement_uuid, filing_date, target, acquirer, verified, gated, url, "
                        "transaction_consideration, transaction_price_total, transaction_price_cash, "
                        "transaction_price_stock, transaction_price_assets, target_type, acquirer_type, "
                        "target_counsel, acquirer_counsel, target_pe, acquirer_pe, "
                        "target_industry, acquirer_industry, announce_date, "
                        "close_date, deal_status, attitude, deal_type, purpose"
                        ") VALUES "
                        "('cash_complete', '2023-04-01', 'Target Cash', 'Acquirer Cash', 1, 0, 'http://example.com/cash_complete', "
                        "'cash', '100', '100', NULL, NULL, 'public', 'private', "
                        "'Target Counsel LLP', 'Acquirer Counsel LLP', 1, 0, '52', '51', "
                        "'2023-01-01', '2023-03-01', 'complete', 'friendly', 'merger', 'strategic'), "
                        "('stock_missing_optional', '2023-04-02', 'Target Stock', 'Acquirer Stock', 1, 0, 'http://example.com/stock_missing_optional', "
                        "'stock', '250', NULL, '250', NULL, 'private', 'public', "
                        "'Target Counsel LLP', NULL, NULL, NULL, NULL, '54', "
                        "'2023-02-01', NULL, 'pending', NULL, 'stock_acquisition', NULL), "
                        "('cash_ingested_only', '2023-04-03', 'Target Pending', 'Acquirer Pending', 0, 0, 'http://example.com/cash_ingested_only', "
                        "'cash', '175', NULL, NULL, NULL, 'public', 'private', "
                        "'Target Counsel LLP', 'Acquirer Counsel LLP', NULL, NULL, '31', '32', "
                        "'2023-02-15', NULL, 'pending', NULL, 'merger', NULL)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, xml, version, status, latest) VALUES "
                        "('cash_complete', '<document><article><section uuid=\"10000000-0000-0000-0000-000000000001\"><text>CASH</text></section></article></document>', 1, 'verified', 1), "
                        "('stock_missing_optional', '<document><article><section uuid=\"10000000-0000-0000-0000-000000000002\"><text>STOCK</text></section></article></document>', 1, 'verified', 1)"
                    )
                )

        client = self.app.test_client()
        res = client.get("/v1/agreements-status-summary")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body.get("latest_filing_date"), "2023-04-01")
        self.assertEqual(body.get("metadata_covered_agreements"), 123)
        self.assertEqual(body.get("metadata_coverage_pct"), 61.5)
        self.assertEqual(body.get("taxonomy_covered_sections"), 4567)
        self.assertEqual(body.get("taxonomy_coverage_pct"), 87.2)
        self.assertEqual(
            [row["field"] for row in body.get("metadata_field_coverage", [])],
            [
                "transaction_price_cash",
                "transaction_price_stock",
                "transaction_price_assets",
                "target_counsel",
                "acquirer_counsel",
                "target_pe",
                "purpose",
            ],
        )
        metadata_field_coverage = {
            row["field"]: row for row in body.get("metadata_field_coverage", [])
        }
        self.assertEqual(
            metadata_field_coverage["transaction_price_cash"]["ingested_eligible_agreements"], 2
        )
        self.assertEqual(
            metadata_field_coverage["transaction_price_cash"]["ingested_covered_agreements"], 1
        )
        self.assertEqual(metadata_field_coverage["transaction_price_cash"]["ingested_coverage_pct"], 50.0)
        self.assertEqual(
            metadata_field_coverage["transaction_price_cash"]["processed_eligible_agreements"], 1
        )
        self.assertEqual(
            metadata_field_coverage["transaction_price_cash"]["processed_covered_agreements"], 1
        )
        self.assertEqual(metadata_field_coverage["transaction_price_cash"]["processed_coverage_pct"], 100.0)
        self.assertEqual(
            metadata_field_coverage["transaction_price_stock"]["ingested_eligible_agreements"], 1
        )
        self.assertEqual(
            metadata_field_coverage["transaction_price_stock"]["ingested_covered_agreements"], 1
        )
        self.assertEqual(metadata_field_coverage["transaction_price_stock"]["ingested_coverage_pct"], 100.0)
        self.assertEqual(
            metadata_field_coverage["transaction_price_stock"]["processed_eligible_agreements"], 1
        )
        self.assertEqual(
            metadata_field_coverage["transaction_price_stock"]["processed_covered_agreements"], 1
        )
        self.assertEqual(metadata_field_coverage["transaction_price_stock"]["processed_coverage_pct"], 100.0)
        self.assertEqual(
            metadata_field_coverage["transaction_price_assets"]["ingested_eligible_agreements"], 0
        )
        self.assertEqual(
            metadata_field_coverage["transaction_price_assets"]["ingested_covered_agreements"], 0
        )
        self.assertIsNone(metadata_field_coverage["transaction_price_assets"]["ingested_coverage_pct"])
        self.assertEqual(
            metadata_field_coverage["transaction_price_assets"]["processed_eligible_agreements"], 0
        )
        self.assertEqual(
            metadata_field_coverage["transaction_price_assets"]["processed_covered_agreements"], 0
        )
        self.assertIsNone(metadata_field_coverage["transaction_price_assets"]["processed_coverage_pct"])
        self.assertEqual(metadata_field_coverage["target_counsel"]["ingested_covered_agreements"], 3)
        self.assertEqual(metadata_field_coverage["target_counsel"]["ingested_coverage_pct"], 100.0)
        self.assertEqual(metadata_field_coverage["target_counsel"]["processed_covered_agreements"], 2)
        self.assertEqual(metadata_field_coverage["target_counsel"]["processed_coverage_pct"], 100.0)
        self.assertEqual(metadata_field_coverage["acquirer_counsel"]["ingested_covered_agreements"], 2)
        self.assertEqual(metadata_field_coverage["acquirer_counsel"]["ingested_coverage_pct"], 66.7)
        self.assertEqual(metadata_field_coverage["acquirer_counsel"]["processed_covered_agreements"], 1)
        self.assertEqual(metadata_field_coverage["acquirer_counsel"]["processed_coverage_pct"], 50.0)
        self.assertEqual(metadata_field_coverage["target_pe"]["processed_covered_agreements"], 1)
        self.assertEqual(metadata_field_coverage["purpose"]["processed_covered_agreements"], 1)

    def test_agreements_status_summary_excludes_gated_unverified_from_latest_filing_date(self):
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS agreement_status_summary ("
                        "year INTEGER NOT NULL, color TEXT NOT NULL, current_stage TEXT NOT NULL, count INTEGER NOT NULL)"
                    )
                )
                conn.execute(text("DROP TABLE IF EXISTS agreement_overview_summary"))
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
                conn.execute(text("DELETE FROM agreement_status_summary"))
                conn.execute(text("DELETE FROM agreement_overview_summary"))
                conn.execute(
                    text(
                        "INSERT INTO agreement_status_summary (year, color, current_stage, count) VALUES "
                        "(2023, 'green', 'processed', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreement_overview_summary "
                        "(singleton_key, metadata_covered_agreements, metadata_coverage_pct, taxonomy_covered_sections, taxonomy_coverage_pct, latest_filing_date) VALUES "
                        "(1, 20, 50.0, 300, 75.0, '2023-04-01')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, gated, url) "
                        "VALUES ('a_gated_pending', '2025-06-01', 'Target Pending', 'Acquirer Pending', 0, 1, 'http://example.com/a_gated_pending')"
                    )
                )

        try:
            client = self.app.test_client()
            res = client.get("/v1/agreements-status-summary")
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body.get("latest_filing_date"), "2023-04-01")
            self.assertEqual(body.get("metadata_covered_agreements"), 20)
            self.assertEqual(body.get("metadata_coverage_pct"), 50.0)
            self.assertEqual(body.get("taxonomy_covered_sections"), 300)
            self.assertEqual(body.get("taxonomy_coverage_pct"), 75.0)
        finally:
            with self.app.app_context():
                engine = self.app_module.db.engine
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM agreement_status_summary"))
                    conn.execute(text("DELETE FROM agreement_overview_summary"))
                    conn.execute(text("DELETE FROM agreement_metadata_field_coverage_summary"))
                    conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'a_gated_pending'"))

    def test_mysql_agreement_year_expr_avoids_str_to_date(self):
        mysql_bind = SimpleNamespace(dialect=SimpleNamespace(name="mysql"))
        with (
            self.app.app_context(),
            patch.object(self.app_module.db.session, "get_bind", return_value=mysql_bind),
        ):
            compiled = str(
                agreement_year_expr().compile(
                    dialect=mysql_dialect.dialect(),
                    compile_kwargs={"literal_binds": True},
                )
            )

        compiled_sql = compiled.lower()
        self.assertIn("substr(", compiled_sql)
        self.assertNotIn("str_to_date", compiled_sql)

    def test_year_from_filing_date_value_accepts_date_objects(self):
        self.assertEqual(
            year_from_filing_date_value(datetime(2024, 1, 1, 12, 0, 0)),
            2024,
        )
        self.assertEqual(year_from_filing_date_value(date(2023, 6, 1)), 2023)

    def test_naics_hierarchy(self):
        client = self.app.test_client()
        res = client.get("/v1/naics")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(
            body,
            {
                "sectors": [
                    {
                        "sector_code": "11",
                        "sector_desc": "Agriculture, Forestry, Fishing and Hunting",
                        "sector_group": "Natural Resources and Mining",
                        "super_sector": "Goods-Producing Industries",
                        "sub_sectors": [
                            {
                                "sub_sector_code": "111",
                                "sub_sector_desc": "Crop Production",
                            },
                            {
                                "sub_sector_code": "112",
                                "sub_sector_desc": "Animal Production",
                            },
                        ],
                    },
                    {
                        "sector_code": "21",
                        "sector_desc": "Mining, Quarrying, and Oil and Gas Extraction",
                        "sector_group": "Natural Resources and Mining",
                        "super_sector": "Goods-Producing Industries",
                        "sub_sectors": [
                            {
                                "sub_sector_code": "211",
                                "sub_sector_desc": "Oil and Gas Extraction",
                            }
                        ],
                    },
                ]
            },
        )

    def test_counsel_reference_list(self):
        # Neither a firm with no link nor one named only on an unserved agreement (a4) is listed.
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO counsel (counsel_id, canonical_name, canonical_name_normalized) "
                    "VALUES (8, 'Folded Spelling', 'folded spelling')"
                )
            )
        client = self.app.test_client()
        res = client.get("/v1/counsel")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(
            body,
            {
                "counsel": [
                    {
                        "counsel_id": 2,
                        "canonical_name": "Goodwin Procter",
                    },
                    {
                        "counsel_id": 4,
                        "canonical_name": "Skadden, Arps, Slate, Meagher & Flom",
                    },
                    {
                        "counsel_id": 5,
                        "canonical_name": "Wachtell, Lipton, Rosen & Katz",
                    },
                    {
                        "counsel_id": 3,
                        "canonical_name": "Wiggin & Dana",
                    },
                    {
                        "counsel_id": 1,
                        "canonical_name": "Wilson Sonsini Goodrich & Rosati",
                    },
                ]
            },
        )


    def test_agreements_summary_logs_a_missing_overview_table(self):
        # The base dataset drops agreement_overview_summary.
        with self.assertLogs("backend.services.agreements.summaries", level="WARNING") as logs:
            res = self.app.test_client().get("/v1/agreements-summary")
        self.assertEqual(res.status_code, 200)
        self.assertIsNone(res.get_json()["latest_filing_date"])
        self.assertIn("agreement_overview_summary_read_failed", logs.output[0])

    def test_metadata_field_coverage_rows_follow_the_display_order(self):
        from backend.services.agreements.summaries import metadata_field_coverage_sort_key

        display_order = [
            "transaction_consideration",
            "transaction_price_total",
            "transaction_price_cash",
            "transaction_price_stock",
            "transaction_price_assets",
            "target_type",
            "acquirer_type",
            "target_counsel",
            "acquirer_counsel",
            "target_pe",
            "acquirer_pe",
            "target_industry",
            "acquirer_industry",
            "announce_date",
            "close_date",
            "deal_status",
            "attitude",
            "deal_type",
            "purpose",
        ]
        rows = [{"field_name": name} for name in ["zz_unknown", "aa_unknown", *reversed(display_order)]]
        self.assertEqual(
            [row["field_name"] for row in sorted(rows, key=metadata_field_coverage_sort_key)],
            [*display_order, "aa_unknown", "zz_unknown"],
        )

    def test_reference_routes_set_public_cache_headers(self):
        client = self.app.test_client()
        expected = {
            "/v1/taxonomy": "public, max-age=21600",
            "/v1/taxonomy/counts": "public, max-age=21600",
            "/v1/taxonomy/tax-clauses": "public, max-age=21600",
            "/v1/taxonomy/tax-clauses/counts": "public, max-age=21600",
            "/v1/naics": "public, max-age=21600",
            "/v1/counsel": "public, max-age=21600",
            "/v1/filter-options": "public, max-age=21600",
            "/v1/agreements-summary": "public, max-age=60",
            "/v1/agreements-deal-types-summary": "public, max-age=60",
            "/v1/changelog": "public, max-age=300",
        }
        version = {"hash": "a" * 64, "dump_ts": "release-a"}
        for marker in (version, None):
            with patch("backend.services.dumps.fetch_latest_dump_version", return_value=marker):
                for path, cache_control in expected.items():
                    with self.subTest(path=path, verified=bool(marker)):
                        res = client.get(path)
                        self.assertEqual(res.status_code, 200)
                        self.assertEqual(res.headers.get("Cache-Control"), cache_control if marker else "no-store")
                        self.assertEqual(res.mimetype, "application/json")

    def test_unavailable_changelog_is_not_cached(self):
        with patch("backend.services.reference_data_service.changelog_response", return_value=None):
            res = self.app.test_client().get("/v1/changelog")
        self.assertEqual(res.status_code, 503)
        self.assertNotIn("Cache-Control", res.headers)


if __name__ == "__main__":
    unittest.main()
